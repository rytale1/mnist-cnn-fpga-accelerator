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
    input [N-1:0] data_in,                          //input data from pooler
    input [NUM_CLASSES * N - 1 : 0] weights2        //packet of weights streamed in that maps the current pixel to its 10 classes

    input [N-1:0] bias_0, input [N-1:0] bias_1,     //static biases for each class
    input [N-1:0] bias_2, input [N-1:0] bias_3, 
    input [N-1:0] bias_4, input [N-1:0] bias_5, 
    input [N-1:0] bias_6, input [N-1:0] bias_7, 
    input [N-1:0] bias_8, input [N-1:0] bias_9, 

    output [N-1:0] score_0, output [N-1:0] score_1, //scores for each class
    output [N-1:0] score_2, output [N-1:0] score_3,
    output [N-1:0] score_4, output [N-1:0] score_5,
    output [N-1:0] score_6, output [N-1:0] score_7,
    output [N-1:0] score_8, output [N-1:0] score_9,

    output reg valid_fc                             //indication of valid fully-connected output
);

//unpack the weights and assign to multi-dimensional vector
wire [N-1:0] weights [0:9];
generate
    genvar w;
    for(w = 0; w < 10; w = w + 1) begin: UNPACK
        assign weights[w] = weights2[N * w +: N];
    end
endgenerate

reg [7:0] pixels_count;

//sequential logic block to update valid_fc
always @(posedge clk) begin
    if(global_rst) begin
        pixels_count <= 0;
        valid_fc <= 0;
    end else if(ce) begin
        if(pixels_count == NUM_INPUTS - 1) begin    
            pixels_count <= 0;
            valid_fc <= 1;
        end else begin
            pixels_count <= pixels_count + 1;
            valid_fc <= 0;
        end
    end else begin
        valid_fc <= 0;
    end
end

wire [N-1:0] mac_accum[0:9];
wire [N-1:0] mac_c_port[0:9];
wire [N-1:0] biases[0:9] = {bias_9, bias_8, bias_7, bias_6, bias_5, bias_4, bias_3, bias_2, bias_1, bias_0};

//gen loop to assign the c port to the mac unit (the addend after the multiplication):
//on pixels_count == 0 (before any pixels are processed) feed the biases
//by pre-loading the biases at the beginning, we avoid an extra clock cycle of adding the bias at the end of the calculation
generate
    genvar b;
    for (b = 0; b < 10; b = b + 1) begin: PORT_C
        assign mac_c_port[b] = (pixels_count == 0 && !valid_fc) ? biases[b] : mac_accum[b];
    end
endgenerate

//main array of MAC units that dictate the core functionality of this fully-connected layer:
//each MAC unit is clocked, and performs the following operation:
//current accumulation of class = input pixel * weight of class + last accumulated sum
generate
    genvar i;
    for (i = 0; i < 10; i = i + 1) begin: CORE
        mac_manual #(.N(N), .Q(Q)) fc_mac (
            .clk(clk), .ce(ce), .sclr(global_rst),
            .a(data_in), .b(weights[i]), .c(mac_c_port[i]), .p(mac_accum[i])
        );
    end
endgenerate

//assign the scores
assign score_0 = mac_accum[0]; assign score_1 = mac_accum[1]; assign score_2 = mac_accum[2];
assign score_3 = mac_accum[3]; assign score_4 = mac_accum[4]; assign score_5 = mac_accum[5];
assign score_6 = mac_accum[6]; assign score_7 = mac_accum[7]; assign score_8 = mac_accum[8];
assign score_9 = mac_accum[9];

endmodule