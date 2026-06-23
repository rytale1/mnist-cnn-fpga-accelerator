`timescale 1ns / 1ps

/*
* argmax.v
*
* Simple combinational module that allows 10 inputs for each score for each digit in the MNIST dataset. The output
* is the digit pertaining to the largest score, and thus the predicted digit.
*
* Takes in the ten scores from the fully-connected layer and simply outputs the digit corresponding to the maximum
* score at that moment.
*/

module argmax #(
    parameter N = 8
) (
    //scores from the fully-connected layer
    input [N-1:0] score_0, input [N-1:0] score_1,
    input [N-1:0] score_2, input [N-1:0] score_3, 
    input [N-1:0] score_4, input [N-1:0] score_5, 
    input [N-1:0] score_6, input [N-1:0] score_7, 
    input [N-1:0] score_8, input [N-1:0] score_9, 

    output reg [3:0] predicted_digit 
);

reg signed [N-1:0] max_score;
reg [3:0] temp_max; //temporarily stores the predicted digit as we cascade through the blocking assignments

always @(*) begin
    //default to 0
    max_score = score_0;
    temp_max = 4'd0;

    if ($signed(score_1) > max_score) begin
        max_score = score_1;
        temp_max = 4'd1;
    end
    
    if ($signed(score_2) > max_score) begin
        max_score = score_2;
        temp_max = 4'd2;
    end
    
    if ($signed(score_3) > max_score) begin
        max_score = score_3;
        temp_max = 4'd3;
    end
    
    if ($signed(score_4) > max_score) begin
        max_score = score_4;
        temp_max = 4'd4;
    end
    
    if ($signed(score_5) > max_score) begin
        max_score = score_5;
        temp_max = 4'd5;
    end
    
    if ($signed(score_6) > max_score) begin
        max_score = score_6;
        temp_max = 4'd6;
    end
    
    if ($signed(score_7) > max_score) begin
        max_score = score_7;
        temp_max = 4'd7;
    end
    
    if ($signed(score_8) > max_score) begin
        max_score = score_8;
        temp_max = 4'd8;
    end
    
    if ($signed(score_9) > max_score) begin
        max_score = score_9;
        temp_max = 4'd9;
    end

    //assign the output
    predicted_digit = temp_max;
end
    
endmodule