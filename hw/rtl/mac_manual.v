`timescale 1ns / 1ps
/*
* mac_manual.v
*
* The core multiply-accumulate operation (MAC) required for the math behind the convolution operation
* defined in the convolver module.
*
* input: global signals, the operands in the MAC operation a * b + c
* output: the accumulated sum p = a * b + c
*
*/

module mac_manual #(
    parameter N = 8,   
    parameter Q = 4,
    parameter ACC_W = 32 
) (
    input clk, sclr, ce,
    //a and b represents the intermediate multiplicand and multipliers, should be kept at 8-bit width
    //to accurately reflect our quantized design philosophy
    input [N-1:0] a,    
    input [N-1:0] b,
    //c represents the accumulated sum, should be expanded to 32-bits to ensure no overflow with
    //massive accumulations required by the convolver and fully-connected modules
    input [ACC_W-1:0] c,
    output reg [ACC_W-1:0] p
);

//attach signed flag since input is treated as unsigned
wire signed [15:0] raw_product = $signed(a) * $signed(b);
wire signed [ACC_W:0] wide_sum = $signed(c) + raw_product;

always @(posedge clk or posedge sclr) begin
    if(sclr) begin
        p <= 0;
    end
    else if(ce) begin
        p <= wide_sum[ACC_W-1:0];
    end
end
endmodule