`timescale 1ns / 1ps

/*
* max_reg.v
*
* simple register that stores the running maximum value in a row during the pooling operation
*/
module max_reg #(parameter N = 8) (
    input clk,
    input ce,
    input [N-1:0] din,
    input rst_max,
    input master_rst,
    output reg [N-1:0] reg_op
);

always@(posedge clk) 
begin
    if(master_rst)
        reg_op <= 0;
    else 
    begin
        if(ce) 
        begin
            if(rst_max) begin
                reg_op <=0;
            end
            else begin
                reg_op <= din;
            end
        end
    end
end

endmodule