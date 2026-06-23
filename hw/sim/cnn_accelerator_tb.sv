`timescale 1ns / 1ps

module cnn_accelerator_tb;

    // --- Parameters ---
    parameter N = 8;
    parameter NUM_CLASSES = 10;
    parameter W1_WIDTH = (3 * 3) * N;
    parameter W2_WIDTH = (13 * 13) * NUM_CLASSES * N;
    
    // --- Testbench Control Wires ---
    logic clk;
    logic global_rst;
    logic ce;
    logic [N-1:0] activation;
    logic [3:0] prediction;
    
    // --- FIXED: Explicitly declared the missing bias and weight nets ---
    logic [W1_WIDTH-1:0] weights1; 
    logic [W2_WIDTH-1:0] weights2;
    logic [N-1:0] bias_0, bias_1, bias_2, bias_3, bias_4;
    logic [N-1:0] bias_5, bias_6, bias_7, bias_8, bias_9;

    // --- Testbench Storage Arrays for Hex Files ---
    logic [7:0] conv_weight_mem [0:8];     // 9 lines total (3x3 kernel)
    logic [7:0] fc_weight_mem   [0:1689];  // 1690 lines total (169 inputs * 10 classes)
    logic [7:0] fc_bias_mem     [0:9];     // 10 lines total (10 classes)
    logic [7:0] image_memory [0:783]; // 784 bytes to hold the MNIST frame

    // 1. Instantiate your pure mathematical core
    cnn_accelerator_top uut (
        .clk(clk), .global_rst(global_rst), .ce(ce),
        .activation(activation),
        .weights1(weights1), .weights2(weights2),
        .bias_0(bias_0), .bias_1(bias_1), .bias_2(bias_2), .bias_3(bias_3), .bias_4(bias_4),
        .bias_5(bias_5), .bias_6(bias_6), .bias_7(bias_7), .bias_8(bias_8), .bias_9(bias_9),
        .prediction(prediction)
    );

    // 2. Clock Generator (100 MHz)
    always #5 clk = ~clk;

    // 3. Stimulus Driver Loop
    initial begin
        clk = 0;
        global_rst = 1;
        ce = 0;
        activation = 0;
        weights1 = '0;
        weights2 = '0;
        
        #40; 

        $readmemh("C:/Users/rxias/cool_stuff/pynq_cnn_accelerator/hw/sim/conv_weights.hex", conv_weight_mem);
        $readmemh("C:/Users/rxias/cool_stuff/pynq_cnn_accelerator/hw/sim/fc_weights.hex",   fc_weight_mem);
        $readmemh("C:/Users/rxias/cool_stuff/pynq_cnn_accelerator/hw/sim/fc_biases.hex",    fc_bias_mem);
        $readmemh("C:/Users/rxias/cool_stuff/pynq_cnn_accelerator/hw/sim/test_image.hex",   image_memory);
        $display("--- All hardware weights and biases loaded into simulation memory! ---");
        $display("Center pixels of loaded image: %h %h %h", image_memory[406], image_memory[407], image_memory[408]);
        //pack the convolver weights
        for (int i = 0; i < 9; i++) begin
            weights1[(i * 8) +: 8] = conv_weight_mem[i];
        end

        //pack the fully-connected weights
        for (int i = 0; i < 1690; i++) begin
            weights2[(i * 8) +: 8] = fc_weight_mem[i];
        end

        //route the biases
        bias_0 = fc_bias_mem[0];
        bias_1 = fc_bias_mem[1];
        bias_2 = fc_bias_mem[2];
        bias_3 = fc_bias_mem[3];
        bias_4 = fc_bias_mem[4];
        bias_5 = fc_bias_mem[5];
        bias_6 = fc_bias_mem[6];
        bias_7 = fc_bias_mem[7];
        bias_8 = fc_bias_mem[8];
        bias_9 = fc_bias_mem[9];

        #40;
        global_rst = 0; //release reset cleanly now that buses are stable
        #20;
        
        //simulate streaming in the actual MNIST image pixels
        for (int i = 0; i < 784; i++) begin
            @(posedge clk);
            ce = 1;
            activation = image_memory[i]; 
        end
        
        //flush pipline to let the final pixel reach the ArgMax.
        for (int i = 0; i < 20; i++) begin
            @(posedge clk);
            ce = 1;
            activation = 0; 
        end
        
        //stop streaming and wait
        @(posedge clk);
        ce = 0;
        
        #500; //allow remaining cycles to ripple down to ArgMax
        $display("Simulation Finished! Final Core Prediction: %d", prediction);
        $display("--- FINAL HARDWARE SCORES ---");
        $display("Score 0 (Digit 0): %d", $signed(uut.fc.score_0));
        $display("Score 1 (Digit 1): %d", $signed(uut.fc.score_1));
        $display("Score 2 (Digit 2): %d", $signed(uut.fc.score_2));
        $display("Score 3 (Digit 3): %d", $signed(uut.fc.score_3));
        $display("Score 4 (Digit 4): %d", $signed(uut.fc.score_4));
        $display("Score 5 (Digit 6): %d", $signed(uut.fc.score_5));
        $display("Score 6 (Digit 6): %d", $signed(uut.fc.score_6));
        $display("Score 7 (Digit 7): %d", $signed(uut.fc.score_7));
        $display("Score 8 (Digit 8): %d", $signed(uut.fc.score_8));
        $display("Score 9 (Digit 9): %d", $signed(uut.fc.score_9));
        #500;
        $finish;
    end

endmodule