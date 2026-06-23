`timescale 1ns / 1ps

/*
* pooler_mux.v
*
* Simple multiplexer used in the datapath of the pooler to select between the max register and the shift register
*/

module input_mux #(parameter N = 16)(
    input [N-1:0] ip1,
    input [N-1:0] ip2,
    input sel,
    output [N-1:0] op
    );

assign op = sel ? ip1 : ip2;

endmodule