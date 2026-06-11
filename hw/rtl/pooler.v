`timescale 1ns / 1ps

/*
* pooler.v
*
* Implements the functionality behind a max-pooling layer in a traditional convolutional neural network. The
* max-pooler takes in an activation map via a stream of pixels and outputs a down-sized stream of outputs that
* represent the most relevant pixels within their respective 'neighborhoods'. A neighborhood, or pooling window
* is defined by the size of the parameter p, which is the size of the pooling window. Each pooling window within 
* the activation map will produce a singular valid output.
*
* The logic behind the pooler module centralizes around the comparator, which takes input data in the form of
* a singular pixel and compares the color value with the correctly determined maximum pixel within its own neighborhood.
* The logic surrounding the comparison revolves around a maximum register that stores the running maximum within the
* current row being processed (each pooling window has 2 rows in MNIST), and a shift register that stores the maximum
* within the last row. The control unit determines the selection between the max register and the shift register to
* route to the comparator to 'fight' the incoming data.
*/

module pooler #(
    parameter m = 9'd26,  //size of input activation map (26 wide for MNIST)
    parameter p = 9'd2,   //size of pooling window
    parameter N = 8       //width of data
) (
    input clk,
    input ce,
    input master_rst,
    input [N-1:0] data_in,
    output [N-1:0] data_out,
    output end_op,
    output valid_op
);

//datapath control signals
wire rst_max, ld_sr, global_rst;
wire [1:0] sel;

//outputs for comparator, shift register, max register, and 
wire [N-1:0] comp_op;
wire [N-1:0] sr_op;
wire [N-1:0] max_reg_op;
wire [N-1:0] mux_out;

//instantiates the pooler control unit
pooler_control_unit #(m, p) pcu(
    .clk(clk),
    .master_rst(master_rst),
    .ce(ce),
    .sel(sel),
    .rst_max(rst_max),
    .valid_op(valid_op),
    .ld_sr(ld_sr),
    .global_rst(global_rst),
    .end_op(end_op)
);

//instantiates comparator
comparator #(.N(N)) cmp(
    .ce(ce),         
    .ip1(data_in),
    .ip2(mux_out),
    .comp_op(comp_op)
);

//instantiates max register
max_reg #(.N(N)) max(               
    .clk(clk),
    .ce(ce),
    .din(comp_op),
    .rst_max(rst_max),
    .master_rst(master_rst),
    .reg_op(max_reg_op)
);

//instantiates variable shift register
//saves all running maxes for intermediate rows before the bottom row!
variable_shift_reg #(.WIDTH(N), .SIZE((m / p))) SR (                         
    .clk(clk),                                   
    .ce(ld_sr),                                
    .rst(global_rst || master_rst),        
    .data_in(comp_op),         
    .data_out(sr_op)                                     
);

//instantiates mux selecting between max register and shift register to handle wrap-around logic
input_mux #(.N(N)) mux(                   
    .ip1(sr_op),                       
    .ip2(max_reg_op),
    .sel(sel),
    .op(mux_out)
);

//assigns the of the pooler module to the output of the max register which holds the maximum value in the current window
assign data_out = comp_op;

endmodule

/*
* the central control unit of the pooling unit, updating all of the internal hardware siganls between the different
* modules within the pooler unit
*/
module pooler_control_unit #(
    parameter m = 9'd26,    //width of image post-convolution
    parameter p = 9'd2      //width of pooling window
) (
    input clk,
    input ce,
    input master_rst,
    output reg sel,         //mux input selection signal (between shift register and max register)
    output reg rst_max,     //reset signal for max register
    output reg valid_op,    //signal for valid output
    output reg ld_sr,       //signal for loading shift register
    output reg global_rst,  //global reset signal used in controlling the counters
    output reg end_op       //signal indicating end of operation
);

reg [7:0] row_count = 0;      //counter for number of rows processed within current window (between 0 and 1 for MNIST)
reg [7:0] col_count = 0;      //counter for number of columns processed within current window (between 0 and 25 for MNIST)
reg [7:0] count = 0;          //master counter to control row_count and col_count
reg [7:0] pooledrows_count;   //counter for number of rows pooled (between 0 and m / p)

/*
* combinational logic block to immediately update the internal hardware signals
* based on the status of the row and column counters which both indicate the location
* of the pixel being processed by the hardware pipeline
*/
always @(*) begin
    //default states
    sel = 0;
    rst_max = 0;
    valid_op = 0;
    ld_sr = 0;

    if(ce) begin
        //bottom row, current pixel is NOT a boundary pixel:
        //route comparator to shift-reg which holds the maximum of the top row
        if (((col_count + 1) % p != 0) && (row_count == p - 1)) begin
            sel = 1;
        end

        //current pixel is a boundary pixel:
        //pull rst_max high so on next clock cycle current max reg doesn't interfere
        if ((col_count + 1) % p == 0) begin
            rst_max = 1;
        end

        //current pixel is a boundary pixel:
        //pull ld_sr high so shift register can hold on to last max reg value
        if ((col_count + 1) % p == 0) begin
            ld_sr = 1;
        end

        //bottom row, current pixel IS a boundary pixel:
        //pull valid_op high since that neighborhood has a definitive max now
        if (((col_count + 1) % p == 0) && (row_count == p - 1)) begin
            valid_op = 1;
        end
    end
end

/*
* sequential logic block to update the counters and indicate the end of operation
* for the hardware pipeline.
*/
always @(posedge clk) begin
    if(master_rst) begin
        row_count <= 0;
        col_count <= 32'hffffffff; 
        count <= 32'hffffffff;
        pooledrows_count <= 0;
        global_rst <= 0;
        end_op <= 0;
    end
    else if(ce) begin
        //2nd to last pixel in the entire row of windows:
        //fire global_rst high to coincide with the processing of the last pixel in the window row,
        //so next clock cycle everything is reset for a new row of windows
        if(((col_count + 1) % p != 0) && (col_count == m - 2) && (row_count == p - 1)) begin
            global_rst <= 1;
        end else begin
            global_rst <= 0;
        end

        //reach the end of the all the rows of windows
        //done with processing the entire image
        if(pooledrows_count == m / p) begin
            end_op <= 1;
        end else begin
            end_op <= 0;
        end

        //logic to update counters
        if(global_rst) begin
            row_count <= 0;
            col_count <= 0;
            count <= 0;
            pooledrows_count <= pooledrows_count + 1'd1;
        end 
        else begin
            //wrap to bottom row of current windows
            if(((col_count + 1) % p == 0) && (count == m / p - 1) && (row_count != p - 1)) begin
                col_count <= 0;
                row_count <= row_count + 1'd1;
                count <= 0;
            end
            //normal horizontal slide
            else begin
                col_count <= col_count + 1'd1;
                if(((col_count + 1) % p == 0) && (count != m / p - 1)) begin
                    count <= count + 1'd1;
                end
            end
        end
    end
end

endmodule