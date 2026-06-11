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
* source: https://thedatabus.in/fixed-point/#fixed-point-multiplication
*/
module mac_manual #(
    parameter N = 8,   
    parameter Q = 4    
) (
    input clk, sclr, ce,
    input [N-1:0] a,
    input [N-1:0] b,
    input [N-1:0] c,
    output reg [N-1:0] p
);

wire [N-1:0] acc_sum;   //the accumulated sum!
wire [N-1:0] m;         //intermediate multiplication output
wire mul_overflow;      //overflow flag

//instantiate quantized multiplication unit
//input: a, b
//output: a * b
qmult #(.Q(Q), .N(N)) mul (
    .a(a), 
    .b(b), 
    .q_result(m), 
    .overflow(mul_overflow)
);

//instantiate quantized addition unit
//input: a * b, c
//output: a * b + c
qadd #(.Q(Q), .N(N)) add (
    .a(m), 
    .b(c), 
    .c(acc_sum)
);

always @(posedge clk or posedge sclr) begin
    if(sclr) begin
        p <= 0;
    end
    else if(ce) begin
        p <= acc_sum;
    end
end

endmodule

module qmult #(
    parameter Q = 4,
    parameter N = 8
) (
    input [N-1:0] a,
    input [N-1:0] b,
    output [N-1:0] q_result, 
    output overflow              
);

wire [2*N-1:0] f_result;       
wire [N-1:0] multiplicand;
wire [N-1:0] multiplier;
wire [N-1:0] a_2cmp, b_2cmp;
wire [N-2:0] quantized_result, quantized_result_2cmp;

assign a_2cmp = {1'b0, (~a[N-2:0]) + 1'b1};  
assign b_2cmp = {1'b0, (~b[N-2:0]) + 1'b1};  

assign multiplicand = (a[N-1]) ? a_2cmp : a;              
assign multiplier   = (b[N-1]) ? b_2cmp : b;

assign q_result[N-1] = a[N-1] ^ b[N-1]; 

//multiply the positive magnitudes
assign f_result = multiplicand[N-2:0] * multiplier[N-2:0]; 

//quantize by extracting the windows around the fractional bits
assign quantized_result = f_result[N-2+Q : Q]; 

//create the negative version if needed
assign quantized_result_2cmp = (~quantized_result[N-2:0]) + 1'b1;  

assign q_result[N-2:0] = (q_result[N-1]) ? quantized_result_2cmp : quantized_result; 

//flags overflow if remaining higher integer bits contain data
assign overflow = (f_result[2*N-2 : N-1+Q] > 0) ? 1'b1 : 1'b0;

endmodule

module qadd #(
    parameter Q = 4,
    parameter N = 8
) (
    input [N-1:0] a,
    input [N-1:0] b,
    output [N-1:0] c
);
//temporary vector 1-bit wider to catch carry/overflow flags
wire signed [N:0] sum_extended;

//treat the inputs as signed vectors for the addition
assign sum_extended = $signed(a) + $signed(b);

//checks if the sign bits mismatch, pinning to 127 or -128
assign c = (sum_extended[N] != sum_extended[N-1]) ? (sum_extended[N] ? {1'b1, {(N-1){1'b0}}} : {1'b0, {(N-1){1'b1}}}) : sum_extended[N-1:0];

endmodule