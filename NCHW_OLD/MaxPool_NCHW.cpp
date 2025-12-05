// #pragma once
// #include "Utils.h"

// // #define POOL_SIZE 2
// // #define WIDTH 32
// // #define HALF_POOL ((POOL_SIZE - 1) / 2)
// // #define MAX_IMG_CH 96

// template<typename T, int POOL_SIZE>
// inline T get_max(T window[POOL_SIZE][POOL_SIZE])
// {
//     T max_val = window[0][0];
//     for (int i = 0; i < POOL_SIZE; i++)
//     {
//         for (int j = 0; j < POOL_SIZE; j++)
//         {
//             if(window[i][j]>max_val)
//                 max_val=window[i][j];
//         }
//     }
//     return max_val;
// }
// template<typename T,int POOL_SIZE, int WIDTH ,int NUM_IN_CH, int STRIDE>
// inline void MaxPool(hls::stream<T> &input, hls::stream<T> &output)
// {
// // #pragma HLS INTERFACE axis port = input
// // #pragma HLS INTERFACE axis port = output
// // #pragma HLS INTERFACE s_axilite port = WIDTH bundle = CTRL
// // #pragma HLS INTERFACE s_axilite port = NUM_IN_CH bundle = CTRL
// // #pragma HLS INTERFACE s_axilite port = STRIDE bundle = CTRL
// // #pragma HLS INTERFACE s_axilite port = return bundle = CTRL

//     // T line_buf[KERNEL_SIZE][WIDTH];
//     T window[POOL_SIZE][POOL_SIZE];
//     LineBuffer<T, WIDTH, POOL_SIZE> line_buf;
//     constexpr int HALF_POOL=((POOL_SIZE - 1) / 2);
//     // assert(WIDTH <= WIDTH);
//     // assert(NUM_IN_CH <= MAX_IMG_CH);
//     assert(STRIDE>0);
// CHANNEL_LOOP:
//     for (int ch = 0; ch < NUM_IN_CH; ch++)
//     {
// // #pragma HLS PIPELINE
//         line_buf.init();

//     INIT_LOAD:
//         for (int row = HALF_POOL; row < POOL_SIZE - 1; row++)
//         {
//             for (int col = 0; col < WIDTH; col++)
//             {
//                 #pragma HLS PIPELINE II = 1
//                 line_buf.internal_buffer[row][col] = input.read();
//             }
//         }
//     ROW_LOOP:
//         for (int row = 0; row < WIDTH; row++)
//         {
//             #pragma HLS LOOP_TRIPCOUNT min = 1 max = WIDTH
//             if (row + HALF_POOL < WIDTH-1)
//             {
//                 for (int col = 0; col < WIDTH; col++)
//                 {
//                     #pragma HLS LOOP_TRIPCOUNT min = 1 max = WIDTH
//                     #pragma HLS PIPELINE II = 1
//                     line_buf.internal_buffer[POOL_SIZE - 1][col] = input.read();
//                 }
//             }
//             else
//             {
//                 for (int col = 0; col < WIDTH; col++)
//                 {
//                     #pragma HLS LOOP_TRIPCOUNT min = 1 max = WIDTH
//                     #pragma HLS PIPELINE II = 1
//                     line_buf.internal_buffer[POOL_SIZE - 1][col] = 0.0f;
//                 }
//             }
//         if((row - HALF_POOL) % STRIDE == 0){
//             COL_LOOP:
//                 for (int col = 0; col < WIDTH-HALF_POOL; col+=STRIDE)
//                 {
//                     #pragma HLS LOOP_TRIPCOUNT min = 1 max = WIDTH
//                 WINDOW_BUILDING:
//                     for (int wy = 0; wy < POOL_SIZE; ++wy)
//                     {
//                         // #pragma HLS UNROLL
//                             #pragma HLS PIPELINE II = 1

//                         for (int wx = 0; wx < POOL_SIZE; ++wx)
//                         {
//                             // #pragma HLS PIPELINE II = 1
//                             int ix = col + wx;
//                             if (ix>=0 && ix < WIDTH)
//                             {
//                                 window[wy][wx] = line_buf.internal_buffer[wy][ix];
//                             }
//                             else
//                             {
//                                 window[wy][wx] = 0.0f;
//                             }
//                             // std::cout << "window: " << window[wy][wx] << " ix " << ix << std::endl;
//                         }
//                     }
//                     T result = get_max<T>(window);
//                     output.write(result);
//                     // output.write(multiply_accumulate(window));
//                 }
//         }
//         ROW_SHIFT_UP:
//             // for (int shift = 0; shift < STRIDE; shift++)
//             // {
//                 for (int line_row = 0; line_row < POOL_SIZE - 1; line_row++)
//                 {
//                     for (int col = 0; col < WIDTH; col++)
//                     {
//                         #pragma HLS LOOP_TRIPCOUNT min = 1 max = WIDTH
//                         #pragma HLS PIPELINE II = 1
//                         line_buf.internal_buffer[line_row][col] = line_buf.internal_buffer[line_row + 1][col];
//                     }
//                 }
//             // }
//         }
//     }
// }