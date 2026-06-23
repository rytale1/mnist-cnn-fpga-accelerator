`timescale 1ns / 1ps

/*
* convolver.v
*
* Implements the functionality behind a basic convolutional layer in a CNN by sliding a kernel (1-D vector of weights) across
* the input image. The image is streamed into the convolver module pixel by pixel, with a systolic array of MAC modules effectively
* performing the convolution operation managed by an efficient hardware pipeline. Each convolution output is connected to the
* conv_op output wire, which is a single integer to form the activation map outside of the convolutional layer.
*
* The five parameters specify specific qualities of the data-set used to train the model, which in this case is the simple handwritten
* digit data-set MNIST.
*
* Two signals, valid_conv and end_conv are also connected to the module to indicate that the current convolution operation has concluded
* and is a valid convolution operation. 
*/
module convolver #(
    parameter n = 9'd28, //default activation map size on MNIST
    parameter k = 9'd3,  //kernel size
    parameter s = 1,     //stride length
    parameter N = 8,     //total bit width
    parameter Q = 4      //number of fractional bits
) (
    input clk,                                  //clock
    input ce,                                   //clock enable
    input global_rst,                           //global reset
    input [N - 1:0] activation,                 //single incoming pixel value
    input [(k * k) * N - 1:0] weights1,         //9 weights inside the kernel
    output [N - 1:0] conv_op,                   //convolution output (single integer)
    output valid_conv,                          //convolution operation was valid
    output end_conv                             //image has been cleared
);

wire signed [31:0] sum [0:k*k];    //running sum for MAC operations until end of convolution is reached
wire [N-1:0] weight [0:k*k-1];     //9 weights stored in a multi-dimensional vector; makes up the kernel

//slice the massive vector containing the weights amongst the new multi-dimensional vector
generate
    genvar l;
    for(l = 0; l < k * k; l = l + 1) begin
        assign weight[l][N-1:0] = weights1[N*l +: N];
    end
endgenerate

assign sum[0] = 0;   //reset sum to 0

/*
*allocate MAC units for each operation for every pixel along the activation map aligned with the kernel
*
*since the kernel is 2-dimensional but is currently stored 1-dimensionally, we must implement logic 
*to correctly translate the dimensions
*/
generate
    genvar i;
    for(i = 0; i < k*k; i = i + 1) begin: MAC
        if((i + 1) % k == 0) begin  //case 1: end of the row
            //special case for the very last operation in the convolver
            //in this case, we just assign the output to the final output conv_op
            // (Note: Modified to assign to sum[i+1] first for the 16-to-8 bit saturation check!)
            if(i == k*k - 1) begin
                (* use_dsp = "yes" *) //confirm FPGA DSP-slice utilization
                //fires a the final MAC operation
                mac_manual #(.N(N), .Q(Q), .ACC_W(32)) mac(
                    .clk(clk),
                    .ce(ce),
                    .sclr(global_rst),
                    .a(activation),
                    .b(weight[i]),
                    .c(sum[i]),
                    .p(sum[i+1])
                );
            end
            else begin
                wire [31:0] tmp2; 
                (* use_dsp = "yes" *)
                //fires a MAC operation and puts the output into another temporary register
                mac_manual #(.N(N), .Q(Q), .ACC_W(32)) mac(
                    .clk(clk),
                    .ce(ce),
                    .sclr(global_rst),
                    .a(activation),
                    .b(weight[i]),
                    .c(sum[i]),
                    .p(tmp2)
                );
                //takes the current sum and stalls it inside of a line buffer until the clock updates to the subsequent row inside of the kernel window
                //ex. 3 pixels processed in first row, must wait for the rest of the 25 pixels (MNIST) before we reach the correct pixel on the second row
                variable_shift_reg #(.WIDTH(32), .SIZE(n - k)) line_buffer ( // THE FIX: Line buffer set to 16 bits
                    .data_in(tmp2),   
                    .clk(clk),
                    .ce(ce),
                    .rst(global_rst),
                    .data_out(sum[i + 1])
                );
            end
        end
        else begin  //case 2: middle or beginning of the row
            (* use_dsp = "yes" *)
            mac_manual #(.N(N), .Q(Q), .ACC_W(32)) mac2(
                .clk(clk),
                .ce(ce),
                .sclr(global_rst),
                .a(activation),
                .b(weight[i]),
                .c(sum[i]),
                .p(sum[i + 1])
            );
        end
    end
endgenerate

//final saturation logic
//safely clamp the final 16-bit 3x3 sum down to 8 bits for the conv_op output wire
wire signed [31:0] scaled_sum = sum[k*k] >>> Q; 
assign conv_op = (scaled_sum > 32'sd127)  ? 8'sd127 :
                 (scaled_sum < -32'sd128) ? -8'sd128 :
                 scaled_sum[7:0];

/*
* sequential logic below makes sense of the 1D stream of pixels that represent the 
* two dimensional image data, and manages the stride of the kernel sliding across the immage.
*
* clk_count counts the number of clock cycles
* conv_count counts the number of valid convolution outputs
* wrap_count counts the number of times the kernel wraps into the next row from the edge of the current row
* row_count counts the number of rows of the output
*
* en1 flags the pipeline status (filled/unfilled)
* en2 flags a valid convolution operation (starts as high)
* en3 flags alignment between the current output and the strided grid
*/
reg [31:0] clk_count, conv_count, wrap_count, row_count;
reg en1, en2, en3;

always @(posedge clk) begin
    //reset logic, note en2 is pulled high because the convolutions at the beginning are valid
    if(global_rst) begin
        clk_count <= 0;
        conv_count <= 0;
        wrap_count <= 0;
        row_count <= 0;
        en1 <= 0;
        en2 <= 1'b1;
        en3 <= 0;
    //logic to pull en1 high the instant the first window is finished processing
    //pipeline is then pumping valid conv_op every clock cycle
    end else if(ce) begin
        if(clk_count == (k - 1) * n + k - 1) begin  //number of clock cycles for the first pixel to flow through the MACs
            en1 <= 1'b1;    //pipeline is filled
            clk_count <= clk_count + 1'b1;
        end else begin
            clk_count <= clk_count + 1'b1;
        end
    end
    //logic to pull en2 low for when the convolutions are invalid (pulling data from the next row)
    if(en1 && en2) begin
        if(conv_count == n - k) begin
            conv_count <= 0;
            en2 <= 0;       //rightmost edge is reached (takes n-k clock cycles starting from the very left)
            row_count <= row_count + 1'b1;
        end else begin
            conv_count <= conv_count + 1'b1;
        end
    end
    //rightmost edge is reached, hardware enters a waiting state
    if(~en2) begin
        //for k = 3, hardware will wait 1 clock cycle for the kernel to be perfectly aligned on the starting position of next row
        if(wrap_count == k - 2) begin
            wrap_count <= 0;
            en2 <= 1'b1;    //convolution is once again validified
        end else begin
            wrap_count <= wrap_count + 1'b1;
        end
    end
    //logic for pulling en3 high whenever the conv_op is matches the current stride grid
    if(
    ( ((conv_count + 1) % s == 0) && (row_count % s == 0) ) ||
    (wrap_count == k - 2) &&
    (row_count % s == 0) ||
    (clk_count == (k - 1)* n + k - 1)
    ) begin
        en3 <= 1'b1;
    end else begin
        en3 <= 0;
    end
end

assign end_conv = (clk_count >= n * n + 2) ? 1'b1 : 1'b0; //high if entire image has been cleared
assign valid_conv = (en1 && en2 && en3); //high if the pipelined is activated, the kernel isn't wrapped around, and the pixel lands cleanly on stride grid arrangement

endmodule