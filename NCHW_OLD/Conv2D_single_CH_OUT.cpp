// #pragma once
// #include "Utils.h"


// template<typename T, int KERNEL_SIZE>
// T multiply_accumulate(T window[KERNEL_SIZE][KERNEL_SIZE],const T kernel[KERNEL_SIZE][KERNEL_SIZE])
// {
//     T result = 0.0f;
//     for (int i = 0; i < KERNEL_SIZE; i++)
//     {
//         for (int j = 0; j < KERNEL_SIZE; j++)
//         {
//             result += window[i][j] * kernel[i][j];
//         }
//     }
//     return result;
// }
// template<typename T, int KERNEL_SIZE, int WIDTH ,int NUM_IN_CH, int NUM_OUT_CH, int STRIDE>
// void Conv2D(hls::stream<T> &input, hls::stream<T> &output, const T kernel[KERNEL_SIZE][KERNEL_SIZE])
// {

//     // const T kernel[num_out_ch][NUM_IN_CH][KERNEL_SIZE][KERNEL_SIZE];
//     // T line_buf[KERNEL_SIZE][IMG_WIDTH];
//     T window[KERNEL_SIZE][KERNEL_SIZE];
//     LineBuffer<T, WIDTH, KERNEL_SIZE> line_buf;
//     constexpr int HALF_KERNEL = ((KERNEL_SIZE - 1) / 2);
//     // assert(WIDTH<=MAX_INPUT_WIDTH);
//     // assert(NUM_IN_CH<=MAX_CH);

// CHANNEL_LOOP:
//     for (int ch = 0; ch < NUM_IN_CH; ch++)
//     {
//         #pragma HLS PIPELINE
//         line_buf.init();

//     INIT_LOAD:
//         for (int row = HALF_KERNEL; row < KERNEL_SIZE - 1; row++)
//         {
//             for (int col = 0; col < WIDTH; col++)
//             {
//                 #pragma HLS PIPELINE II=1
//                 // window[row][col]=input.read();
//                 // line_buf[row + 1][col] = input.read();
//                 line_buf.internal_buffer[row][col] = input.read(); 
//             }
//         }

//     ROW_LOOP:
//         for (int row = 0; row < WIDTH; row++)
//         {
//             #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
//             if (row + HALF_KERNEL < WIDTH)
//             {
//                 for (int col = 0; col < WIDTH; col++)
//                 {
//                     #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
//                     #pragma HLS PIPELINE II=1
//                     line_buf.internal_buffer[KERNEL_SIZE - 1][col] = input.read();
//                 }
//             }
//             else
//             {
//                 for (int col = 0; col < WIDTH; col++)
//                 {
//                     #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
//                     #pragma HLS PIPELINE II=1
//                     line_buf.internal_buffer[KERNEL_SIZE - 1][col] = 0.0f;
//                 }
//             }
//         COL_LOOP:
//             for (int col = 0; col < WIDTH; col++)
//             {
//                 #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
//                 WINDOW_BUILDING:
//                 for (int wy = 0; wy < KERNEL_SIZE; ++wy)
//                 {
// #pragma HLS UNROLL
//                     for (int wx = 0; wx < KERNEL_SIZE; ++wx)
//                     {
//                         #pragma HLS PIPELINE II=1
//                         int ix = (int)col + wx - HALF_KERNEL;
//                         if (ix >= 0 && ix < (int)WIDTH)
//                         {
//                             window[wy][wx] = line_buf.internal_buffer[wy][ix];
//                         }
//                         else
//                         {
//                             window[wy][wx] = 0.0f;
//                         }
//                         std::cout<<"window: "<<window[wy][wx]<<" ix "<<ix<<std::endl;
//                     }
//                 }
//                 T result = multiply_accumulate<T,KERNEL_SIZE>(window, kernel);
//                 output.write(ReLu<T>(result));
//                 // output.write(multiply_accumulate(window));
//             }
//             ROW_SHIFT_UP:
//             for (int line_row = 0; line_row < KERNEL_SIZE - 1; line_row++)
//             {
//                 for (int col = 0; col < WIDTH; col++)
//                 {
//                     #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
//                     #pragma HLS PIPELINE II=1
//                     line_buf.internal_buffer[line_row][col] = line_buf.internal_buffer[line_row + 1][col];
//                 }
//             }
//         }
//     }
// }