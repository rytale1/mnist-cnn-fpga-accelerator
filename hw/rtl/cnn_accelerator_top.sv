`timescale 1ns / 1ps

/*
* cnn_accelerator_top.sv
*
* A fully-functional hardware-accelerated convolutional neural network (CNN) consisting of 1 convolutional layer, 1 pooling layer, 
* and 1 fully-connected layer. 
*
* The weights are pre-trained on the MNIST dataset using PyTorch with the same parameters (check sw/training.py for detailed info).
* The role of the hardware is to accelerate the model inference process by expediting the calculations mainly in the convolution 
* process (convolver.v). 
*
* Image data is streamed into this top module through the AXI4-Stream data communication interface,
*
*/

module cnn_accelerator_top #(
    parameter n = 9'd28,        //width of input image
    parameter k = 9'd3,         //width of convolution kernel
    parameter p = 9'd2,         //width of pooling window
    parameter s = 1,            //length of convolution stride
    parameter N = 8,            //bit width of activations/weights
    parameter Q = 4,            //number of decimal bits used in fixed-point representation
    parameter NUM_CLASSES = 10  //number of classes for the prediction (10 in MNIST)
) (
    input clk,
    input global_rst,
    input ce,
    input [N-1:0] activation,
    input [(k * k) * N - 1:0] weights1,
    input [((n - k + 1)/2) * ((n - k + 1)/2) * NUM_CLASSES * N - 1 : 0] weights2,
    input [N-1:0] bias_0, bias_1, bias_2, bias_3, bias_4, 
                  bias_5, bias_6, bias_7, bias_8, bias_9,

    output [3:0] prediction
);

//convolution i/o
logic [N - 1:0] conv_op;
logic valid_conv, end_conv;
logic valid_pool_ip;

//ReLU i/o
logic [N - 1:0] relu_op;

//pooler i/o
logic [N - 1:0] pooler_op;
logic valid_pool_op, end_pool;

//fully-connected i/o
logic [N-1:0] score_0, score_1, score_2, score_3, score_4,
score_5, score_6, score_7, score_8, score_9;
logic valid_fc;

//instantiates convolution engine for convolutional layer
convolver #(.n(n), .k(k), .s(s), .N(N), .Q(Q)) conv(
    .clk(clk), .ce(ce), 
    .weights1(weights1), 
    .global_rst(global_rst), 
    .activation(activation), 
    .conv_op(conv_op), 
    .end_conv(end_conv), 
    .valid_conv(valid_conv)
);

//IMPORTANT: check if we can send current output from convolver to relu and pooler!
//the output of the convolver is fed immediately to relu and pooler
//if end_conv is high, then we have reached the end of the convolution and further junk data should NOT be fed to the next modules!
assign valid_pool_ip = valid_conv && (!end_conv);

//instantiates ReLU activation function module
relu #(.N(N)) act(                               
    .din_relu(conv_op),
    .dout_relu(relu_op)
);

//instantiates pooler module for pooling layer
//pooler is only enabled when the input is valid! check valid_pool_ip logic above
pooler #(.N(N), .Q(Q), .m(n-k+1), .p(p)) pool(
    .clk(clk), .ce(valid_pool_ip), .master_rst(global_rst),
    .data_in(relu_op),
    .data_out(pooler_op),
    .valid_op(valid_pool_op),
    .end_op(end_pool)
);

//instantiates fully_connected module for fully-connected layer
fully_connected #(.N(N), .NUM_INPUTS(((n-k+1)/2) * ((n-k+1)/2)), .NUM_CLASSES(NUM_CLASSES)) fc (
    .clk(clk), .ce(valid_pool_op), .global_rst(global_rst),
    .data_in(pooler_op),
    .weights2(weights2),
    .bias_0(bias_0), .bias_1(bias_1), .bias_2(bias_2), .bias_3(bias_3), .bias_4(bias_4),
    .bias_5(bias_5), .bias_6(bias_6), .bias_7(bias_7), .bias_8(bias_8), .bias_9(bias_9),
    .score_0(score_0), .score_1(score_1), .score_2(score_2), .score_3(score_3), .score_4(score_4), 
    .score_5(score_5), .score_6(score_6), .score_7(score_7), .score_8(score_8), .score_9(score_9), 
    .valid_fc(valid_fc)
);

//instantiates argmax module
//this gives the output of entire network!
argmax #(.N(N)) predict (
    .score_0(score_0), .score_1(score_1), .score_2(score_2), .score_3(score_3), .score_4(score_4), 
    .score_5(score_5), .score_6(score_6), .score_7(score_7), .score_8(score_8), .score_9(score_9), 
    .predicted_digit(prediction)
);

endmodule