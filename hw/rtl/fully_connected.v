`timescale 1ns / 1ps

/*
* Implements the functionality of a fully connected layer in a traditional convolutional neural network. Takes
* a set of weights from a pre-trained model as well as a set of static biases. Input data is streamed into this
* module from the pooler module in the form of individual input pixels. Each pixel is mapped to all of the classes
* in the dataset (10 in MNIST) and is added to a vector of accumulated sums. In the end, each class will have an
* relative score across all of the pixels from the pooler module (169 in MNIST) and will be fed into the argmax
* module to finally determine the class of the digit.
*/

module fully_connected #(
    parameter N = 8,
    parameter NUM_INPUTS = 169,  //13 * 13 after pooling layer
    parameter NUM_CLASSES = 10   //10 digits for MNIST
) (
    input clk,
    input ce,
    input global_rst,
    input [N-1:0] data_in,                                       //input data from pooler
    input [NUM_INPUTS * NUM_CLASSES * N - 1 : 0] weights2,       //packet of weights streamed in that maps the current pixel to its 10 classes

    input [N-1:0] bias_0, input [N-1:0] bias_1,     //static biases for each class
    input [N-1:0] bias_2, input [N-1:0] bias_3,     
    input [N-1:0] bias_4, input [N-1:0] bias_5, 
    input [N-1:0] bias_6, input [N-1:0] bias_7, 
    input [N-1:0] bias_8, input [N-1:0] bias_9, 

    output [N-1:0] score_0, output [N-1:0] score_1, //scores for each class (digits 0 through 9)
    output [N-1:0] score_2, output [N-1:0] score_3,
    output [N-1:0] score_4, output [N-1:0] score_5,
    output [N-1:0] score_6, output [N-1:0] score_7,
    output [N-1:0] score_8, output [N-1:0] score_9,

    output reg valid_fc                             //indication of valid fully-connected output
);

//counter that logs the current pixel being processed from the pooling layer
reg [7:0] pixels_count;

//slice the correct corresponding 10-weight chunk for current pixel
wire [NUM_CLASSES * N - 1 : 0] current_weights;
assign current_weights = weights2[pixels_count * NUM_CLASSES * N +: NUM_CLASSES * N];

//unpack the weight chunk into a multi-dimensional vector for easy calculation
wire [N-1:0] weights [0:9];
generate
    genvar w;
    for(w = 0; w < 10; w = w + 1) begin: UNPACK
        assign weights[w] = current_weights[N * w +: N];
    end
endgenerate

//sequential logic block to update valid_fc
always @(posedge clk) begin
    if(global_rst) begin
        pixels_count <= 0;
        valid_fc <= 0;
    end else if(ce) begin
        //finished processing all of the 169 pixels from pooling layer
        if(pixels_count == NUM_INPUTS - 1) begin    
            pixels_count <= 0;
            valid_fc <= 1;
        //increment counter
        end else begin
            pixels_count <= pixels_count + 1;
            valid_fc <= 0;
        end
    end else begin
        valid_fc <= 0;
    end
end

//MAC accumulation: these multi-dimensional vectors store the intermediate score for each digit
//32-bit width ensures no overflow
wire [31:0] mac_accum[0:9];
wire [31:0] mac_c_port[0:9];

//expand the biases to 32 bits to ensure calculation fluency
wire [31:0] biases_wide[0:9];
assign biases_wide[0] = {{24{bias_0[7]}}, bias_0} <<< 4;
assign biases_wide[1] = {{24{bias_1[7]}}, bias_1} <<< 4;
assign biases_wide[2] = {{24{bias_2[7]}}, bias_2} <<< 4;
assign biases_wide[3] = {{24{bias_3[7]}}, bias_3} <<< 4;
assign biases_wide[4] = {{24{bias_4[7]}}, bias_4} <<< 4;
assign biases_wide[5] = {{24{bias_5[7]}}, bias_5} <<< 4;
assign biases_wide[6] = {{24{bias_6[7]}}, bias_6} <<< 4;
assign biases_wide[7] = {{24{bias_7[7]}}, bias_7} <<< 4;
assign biases_wide[8] = {{24{bias_8[7]}}, bias_8} <<< 4;
assign biases_wide[9] = {{24{bias_9[7]}}, bias_9} <<< 4;

//gen loop to assign the c port to the mac unit (the addend after the multiplication):
//on pixels_count == 0 (before any pixels are processed) feed the biases 
//by pre-loading the biases at the beginning, we avoid an extra clock cycle of adding the bias at the end of the calculation
generate
    genvar b;
    for (b = 0; b < 10; b = b + 1) begin: PORT_C
        assign mac_c_port[b] = (pixels_count == 0 && !valid_fc) ? biases_wide[b] : mac_accum[b];
    end
endgenerate

//main array of MAC units that dictate the core functionality of this fully-connected layer:
//each MAC unit is clocked, and performs the following operation:
//current accumulation of class = input pixel * weight of class + last accumulated sum
generate
    genvar i;
    for (i = 0; i < 10; i = i + 1) begin: CORE
        mac_manual #(.N(N), .Q(4), .ACC_W(32)) fc_mac (
            .clk(clk), .ce(ce), .sclr(global_rst),
            .a(data_in), .b(weights[i]), .c(mac_c_port[i]), .p(mac_accum[i])
        );
    end
endgenerate

//scaling and saturation logic
generate
    genvar s;
    for(s = 0; s < 10; s = s + 1) begin: SCORE_SCALER
        //arithmetic right shift by 4 units: divide by 2^4 = 16
        //ensures we get the correct scaled result when crunching down to an 8-bit wide output
        wire signed [31:0] scaled_sum = $signed(mac_accum[s]) >>> 4; 
        
        //if result is greater than 127, cap it at 127
        //if result is less than -128, cap it at -128
        wire [7:0] saturated_score = (scaled_sum > 32'sd127)  ? 8'sd127 :
                                     (scaled_sum < -32'sd128) ? -8'sd128 :
                                     scaled_sum[7:0];
    end
endgenerate

//assign the scores from the final saturated score calculated from logic directly above
assign score_0 = SCORE_SCALER[0].saturated_score;
assign score_1 = SCORE_SCALER[1].saturated_score;
assign score_2 = SCORE_SCALER[2].saturated_score;
assign score_3 = SCORE_SCALER[3].saturated_score;
assign score_4 = SCORE_SCALER[4].saturated_score;
assign score_5 = SCORE_SCALER[5].saturated_score;
assign score_6 = SCORE_SCALER[6].saturated_score;
assign score_7 = SCORE_SCALER[7].saturated_score;
assign score_8 = SCORE_SCALER[8].saturated_score;
assign score_9 = SCORE_SCALER[9].saturated_score;

endmodule