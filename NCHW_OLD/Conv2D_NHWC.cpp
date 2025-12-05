// #pragma once
// #include "Utils.h"

// template<typename T, int KERNEL_SIZE, int NUM_IN_CH, int NUM_OUT_CH>
// inline T multiply_accumulate(T window[KERNEL_SIZE][KERNEL_SIZE],
//                             const T kernel[NUM_OUT_CH][NUM_IN_CH][KERNEL_SIZE][KERNEL_SIZE], 
//                             int out_ch, int in_ch)
// {
//     T result = 0.0f;
//     for (int i = 0; i < KERNEL_SIZE; i++)
//     {
//         for (int j = 0; j < KERNEL_SIZE; j++)
//         {
//             #pragma HLS PIPELINE II=1
//             result += window[i][j] * kernel[out_ch][in_ch][i][j];
//         }
//     }
//     return result;
// }

// template<typename T, int KERNEL_SIZE, int WIDTH, int NUM_IN_CH, int NUM_OUT_CH, int STRIDE>
// inline void Conv2D(hls::stream<T> &input, 
//                         hls::stream<T> &output, 
//                         const T kernel[NUM_OUT_CH][NUM_IN_CH][KERNEL_SIZE][KERNEL_SIZE])
// {
//     T window[KERNEL_SIZE][KERNEL_SIZE];
//     T accumulator[NUM_OUT_CH];  // Only store one spatial position at a time!
//     // #pragma HLS ARRAY_PARTITION variable=accumulator complete dim=1
    
//     LineBuffer<T, WIDTH, KERNEL_SIZE> line_buf[NUM_IN_CH];
//     // #pragma HLS ARRAY_PARTITION variable=line_buf complete dim=1
    
//     assert(KERNEL_SIZE <= MAX_KERNEL_SIZE);
//     constexpr int HALF_KERNEL = ((KERNEL_SIZE - 1) / 2);
//     assert(WIDTH <= MAX_WIDTH);
//     assert(NUM_IN_CH <= MAX_CH);
//     assert(NUM_OUT_CH <= MAX_CH);

//     // Initialize line buffers for all input channels
//     INIT_LINE_BUFS:
//     for (int in_ch = 0; in_ch < NUM_IN_CH; in_ch++)
//     {
//         line_buf[in_ch].init();
//     }

//     // Pre-load line buffers (KERNEL_SIZE-1 rows) for all channels
//     INIT_LOAD_ROWS:
//     for (int row = HALF_KERNEL; row < KERNEL_SIZE - 1; row++)
//     {
//         INIT_LOAD_COLS:
//         for (int col = 0; col < WIDTH; col++)
//         {
//             INIT_LOAD_CHANNELS:
//             for (int in_ch = 0; in_ch < NUM_IN_CH; in_ch++)
//             {
//                 #pragma HLS PIPELINE II=1
//                 line_buf[in_ch].internal_buffer[row][col] = input.read();
//             }
//         }
//     }

//     // Main processing loop - spatial first, then channels (NHWC order)
//     ROW_LOOP:
//     for (int row = 0; row < WIDTH; row++)
//     {
//         #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
        
//         // Load new row into line buffers for all channels
//         LOAD_NEW_ROW:
//         for (int col = 0; col < WIDTH; col++)
//         {
//             for (int in_ch = 0; in_ch < NUM_IN_CH; in_ch++)
//             {
//               #pragma HLS PIPELINE II=1

//                 if (row + HALF_KERNEL < WIDTH)
//                 {
//                     line_buf[in_ch].internal_buffer[KERNEL_SIZE - 1][col] = input.read();
//                 }
//                 else
//                 {
//                     line_buf[in_ch].internal_buffer[KERNEL_SIZE - 1][col] = 0.0f;
//                 }
//             }
//         }

//         COL_LOOP:
//         for (int col = 0; col < WIDTH; col++)
//         {
//             #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
            
//             // Initialize accumulators for this spatial position
//             INIT_ACC:
//             for (int oc = 0; oc < NUM_OUT_CH; oc++)
//             {
//                 // #pragma HLS UNROLL
//                 accumulator[oc] = 0.0f;
//             }

//             // Process all input channels for this spatial position
//             INPUT_CH_LOOP:
//             for (int in_ch = 0; in_ch < NUM_IN_CH; in_ch++)
//             {
                
//                 // Build window from line buffer for this input channel
//                 WINDOW_BUILDING:
//                 for (int wy = 0; wy < KERNEL_SIZE; ++wy)
//                 {
//                     // #pragma HLS UNROLL
//                         #pragma HLS PIPELINE II=1

//                     for (int wx = 0; wx < KERNEL_SIZE; ++wx)
//                     {
//                         // #pragma HLS PIPELINE II=1
//                         int ix = (int)col + wx - HALF_KERNEL;
//                         if (ix >= 0 && ix < (int)WIDTH)
//                         {
//                             window[wy][wx] = line_buf[in_ch].internal_buffer[wy][ix];
//                         }
//                         else
//                         {
//                             window[wy][wx] = 0.0f;
//                         }
//                     }
//                 }

//                 // Accumulate for all output channels
//                 OUTPUT_CH_LOOP:
//                 for (int out_ch = 0; out_ch < NUM_OUT_CH; out_ch++)
//                 {
//                     // #pragma HLS UNROLL
//                 #pragma HLS PIPELINE II=1
//                     accumulator[out_ch] += multiply_accumulate<T, KERNEL_SIZE, NUM_IN_CH, NUM_OUT_CH>(
//                         window, kernel, out_ch, in_ch);
//                 }
//             }

//             // Write out all channels for this spatial position (NHWC order)
//             WRITE_OUTPUT_CH:
//             for (int out_ch = 0; out_ch < NUM_OUT_CH; out_ch++)
//             {
//                 #pragma HLS PIPELINE II=1
//                 output.write(ReLu<T>(accumulator[out_ch]));
//             }
//         }

//         // Shift line buffers up for all channels
//         ROW_SHIFT_UP:
//         for (int line_row = 0; line_row < KERNEL_SIZE - 1; line_row++)
//         {
//             for (int col = 0; col < WIDTH; col++)
//             {
//                 for (int in_ch = 0; in_ch < NUM_IN_CH; in_ch++)
//                 {
//                     #pragma HLS PIPELINE II=1
//                     line_buf[in_ch].internal_buffer[line_row][col] = 
//                         line_buf[in_ch].internal_buffer[line_row + 1][col];
//                 }
//             }
//         }
//     }
// }


//////////////
