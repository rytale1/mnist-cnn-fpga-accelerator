`timescale 1ns / 1ps

module convolver_tb;

    // Standardized Parameters (Matching your N=8, Q=4 layout)
    parameter n = 28;  // MNIST Image size
    parameter k = 3;   // Kernel window size
    parameter s = 1;   // Stride length
    parameter N = 8;   // Total bits per value
    parameter Q = 4;   // Fixed-point fractional bits

    // Inputs to UUT
    reg clk;
    reg ce;
    reg [N-1:0] activation;
    reg [(k * k) * N - 1:0] weight1; 
    reg global_rst;

    // Outputs from UUT
    wire [N-1:0] conv_op;            
    wire end_conv;
    wire valid_conv;
    
    integer i;
    parameter clkp = 40; // 40ns clock period (25 MHz simulation clock)

    // Instantiate the Unit Under Test (UUT) using Named Parameters
    convolver #(
        .n(n),
        .k(k),
        .s(s),
        .N(N),
        .Q(Q)
    ) uut (
        .clk(clk), 
        .ce(ce), 
        .weight1(weight1), 
        .global_rst(global_rst), 
        .activation(activation), 
        .conv_op(conv_op), 
        .end_conv(end_conv), 
        .valid_conv(valid_conv)
    );

    // Clock Generation Logic
    always #(clkp/2) clk = ~clk;      

    initial begin
        // Initialize Inputs
        clk = 0;
        ce = 0;
        weight1 = 0;
        global_rst = 0;
        activation = 0;
        
        // Wait 100 ns for lines to settle safely
        #100;
        
        // Apply Global Synchronous Reset
        global_rst = 1;
        #clkp; // Hold reset active for 1 complete clock cycle
        global_rst = 0; 
        #10;   
        
        // Enable the module processing clock engine
        ce = 1;
        
        // Setup your target weights using 8-bit hex formatting (Q=4 fixed point layout)
        weight1 = {8'h08, 8'h07, 8'h06, 8'h05, 8'h04, 8'h03, 8'h02, 8'h01, 8'h00}; 

        // CHANGED: Expanded the loop from 255 to 800 to fit a full 28x28 image (784 pixels)
        // plus safety margins to witness the final 'end_conv' flag firing high.
        for(i = 0; i < 800; i = i + 1) begin
            activation = i[N-1:0]; 
            @(posedge clk); 
        end
        
        // Turn off clock enable and halt simulation execution window
        ce = 0;
        $stop;
    end 
    
endmodule