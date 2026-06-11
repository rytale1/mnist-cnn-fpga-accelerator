`timescale 1ns / 1ps

/*
* relu.v
*
* The ReLU activation function is a fundamental building block in deep learning. It
* introduces non-linearity by clipping all negative numbers to zero while letting
* positive numbers pass through.
*
* Non-linear classifiers are important because it allows the model to identify much
* more complex problems like the curves in the digits.
*
* relu(x) = max(0, x)
*/

module relu #(
    parameter N = 8
) (
    input [N - 1 : 0] din_relu,
    output [N - 1 : 0] dout_relu
);

//if positive, assign input to output; if not, assign 0 to output
assign dout_relu = (din_relu[N - 1] == 0) ? din_relu : 0;

endmodule