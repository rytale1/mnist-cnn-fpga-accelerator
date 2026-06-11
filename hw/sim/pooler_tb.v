`timescale 1ns / 1ps

module pooler_tb;

    // Parameters scaled down for quick, clear waveform debugging
    parameter m = 9'd4;   // 4x4 Input Matrix
    parameter p = 9'd2;   // 2x2 Pooling Window
    parameter N = 8;      // 8-bit Data Width
    parameter Q = 4;      // 4 Fractional Bits

    // Testbench Wires and Regs
    reg clk;
    reg ce;
    reg master_rst;
    reg [N-1:0] data_in;
    
    wire [N-1:0] data_out;
    wire end_op;
    wire valid_op;

    // Instantiate Unit Under Test (UUT)
    pooler #(
        .m(m),
        .p(p),
        .N(N)
    ) uut (
        .clk(clk),
        .ce(ce),
        .master_rst(master_rst),
        .data_in(data_in),
        .data_out(data_out),
        .end_op(end_op),
        .valid_op(valid_op)
    );

    // Clock Generation (50MHz -> 20ns period)
    always #10 clk = ~clk;

    // Input Data Array representing a 4x4 image matrix
    // Storing test values:
    // [  5,  12,  20,   3 ]
    // [  8,   2,   1,  15 ]
    // [ 30,   7,  45,  19 ]
    // [  4,  11,  13,  99 ]
    reg [N-1:0] test_matrix [0:15];
    integer i;

    initial begin
        // Initialize Matrix Values
        test_matrix[0]  = 8'd5;   test_matrix[1]  = 8'd12;  test_matrix[2]  = 8'd20;  test_matrix[3]  = 8'd3;
        test_matrix[4]  = 8'd8;   test_matrix[5]  = 8'd2;   test_matrix[6]  = 8'd1;   test_matrix[7]  = 8'd15;
        test_matrix[8]  = 8'd30;  test_matrix[9]  = 8'd7;   test_matrix[10] = 8'd45;  test_matrix[11] = 8'd19;
        test_matrix[12] = 8'd4;   test_matrix[13] = 8'd11;  test_matrix[14] = 8'd13;  test_matrix[15] = 8'd99;

        // Initialize Inputs
        clk = 0;
        ce = 0;
        master_rst = 1;
        data_in = 0;

        // Hold master reset for 2 clock cycles
        #20;
        master_rst = 0;
        #10;
        ce = 1; // Turn on Clock Enable

        // Stream the 16 pixels sequentially down the pipeline
        for (i = 0; i < 16; i = i + 1) begin
            data_in = test_matrix[i];
            #20; // Wait 1 clock cycle period
        end

        // Clean up and stop simulation
        ce = 0;
        data_in = 0;
        #100;
        $finish;
    end

endmodule