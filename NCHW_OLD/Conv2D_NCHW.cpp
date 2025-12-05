// #pragma once
// #include "Utils.h"


// template<typename T, int KERNEL_SIZE, int NUM_IN_CH, int NUM_OUT_CH>
// inline T multiply_accumulate(T window[KERNEL_SIZE][KERNEL_SIZE],const T kernel[NUM_OUT_CH][NUM_IN_CH][KERNEL_SIZE][KERNEL_SIZE], int out_ch, int in_ch)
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
// template<typename T, int KERNEL_SIZE, int WIDTH ,int NUM_IN_CH, int NUM_OUT_CH, int STRIDE>
// inline void Conv2D(hls::stream<T> &input, hls::stream<T> &output, const T kernel[NUM_OUT_CH][NUM_IN_CH][KERNEL_SIZE][KERNEL_SIZE])
// {

//     // const T kernel[num_out_ch][NUM_IN_CH][KERNEL_SIZE][KERNEL_SIZE];
//     // T line_buf[KERNEL_SIZE][IMG_WIDTH];
//     T window[KERNEL_SIZE][KERNEL_SIZE];
//     T accumulator[NUM_OUT_CH][WIDTH][WIDTH];
//     LineBuffer<T, WIDTH, KERNEL_SIZE> line_buf;
//     assert(KERNEL_SIZE<=MAX_KERNEL_SIZE);
//     constexpr int HALF_KERNEL = ((KERNEL_SIZE - 1) / 2);
//     assert(WIDTH<=MAX_WIDTH);
//     assert(NUM_IN_CH<=MAX_CH);
//     assert(NUM_OUT_CH<=MAX_CH);
//     INPUT_CHANNEL_LOOP:
//         for (int in_ch = 0; in_ch < NUM_IN_CH; in_ch++)
//         {
//             // #pragma HLS PIPELINE
//             line_buf.init();

//         INIT_LOAD:
//             for (int row = HALF_KERNEL; row < KERNEL_SIZE - 1; row++)
//             {
//                 for (int col = 0; col < WIDTH; col++)
//                 {
//                     #pragma HLS PIPELINE II=1
//                     // window[row][col]=input.read();
//                     // line_buf[row + 1][col] = input.read();
//                     line_buf.internal_buffer[row][col] = input.read(); 
//                 }
//             }

//         ROW_LOOP:
//             for (int row = 0; row < WIDTH; row++)
//             {
//                 #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
//                 // #pragma HLS PIPELINE
//                 if (row + HALF_KERNEL < WIDTH)
//                 {
//                     for (int col = 0; col < WIDTH; col++)
//                     {
//                         #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
//                         #pragma HLS PIPELINE II=1
//                         line_buf.internal_buffer[KERNEL_SIZE - 1][col] = input.read();
//                     }
//                 }
//                 else
//                 {
//                     for (int col = 0; col < WIDTH; col++)
//                     {
//                         #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
//                         #pragma HLS PIPELINE II=1
//                         line_buf.internal_buffer[KERNEL_SIZE - 1][col] = 0.0f;
//                     }
//                 }
//             COL_LOOP:
//                 for (int col = 0; col < WIDTH; col++)
//                 {
//                     #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
//                     // #pragma HLS PIPELINE II=1
//                     WINDOW_BUILDING:
//                     for (int wy = 0; wy < KERNEL_SIZE; ++wy)
//                     {
//                     #pragma HLS UNROLL
//                         for (int wx = 0; wx < KERNEL_SIZE; ++wx)
//                         {
//                             #pragma HLS PIPELINE II=1
//                             int ix = (int)col + wx - HALF_KERNEL;
//                             if (ix >= 0 && ix < (int)WIDTH)
//                             {
//                                 window[wy][wx] = line_buf.internal_buffer[wy][ix];
//                             }
//                             else
//                             {
//                                 window[wy][wx] = 0.0f;
//                             }
//                             // std::cout<<"window: "<<window[wy][wx]<<" ix "<<ix<<std::endl;
//                         }
//                     }
//                     // T result = multiply_accumulate<T,KERNEL_SIZE,NUM_IN_CH,NUM_OUT_CH>(window, kernel,out_ch,in_ch);
//                     // output.write(ReLu<T>(result));
//                     // output.write(multiply_accumulate(window));
//                     OUTPUT_CH_LOOP:
//                     for (int out_ch = 0; out_ch < NUM_OUT_CH; out_ch++){
//                         #pragma HLS PIPELINE II=1
//                         accumulator[out_ch][row][col]+=multiply_accumulate<T,KERNEL_SIZE,NUM_IN_CH,NUM_OUT_CH>(window, kernel,out_ch,in_ch);
//                     }
//                 }
//                 ROW_SHIFT_UP:
//                 for (int line_row = 0; line_row < KERNEL_SIZE - 1; line_row++)
//                 {
//                     for (int col = 0; col < WIDTH; col++)
//                     {
//                         #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
//                         #pragma HLS PIPELINE II=1
//                         line_buf.internal_buffer[line_row][col] = line_buf.internal_buffer[line_row + 1][col];
//                     }
//                 }
//             }
//         }
//         WRITE_OUTPUT_CH:
//         for (int out_ch = 0; out_ch < NUM_OUT_CH; out_ch++){
//             WRITE_OUTPUT_ROW:
//             for(int row = 0; row < WIDTH; row++)
//             {
//                 WRITE_OUTPUT_COL:
//                 for(int col = 0; col < WIDTH; col++)
//                 {
//                     #pragma HLS PIPELINE II=1
//                     output.write(ReLu<T>(accumulator[out_ch][row][col]));
//                 }
//             }
//         }

// }


/*
#pragma once
#include "Utils.h"


template<typename T, int KERNEL_SIZE, int NUM_IN_CH, int NUM_OUT_CH>
inline T multiply_accumulate(T window[KERNEL_SIZE][KERNEL_SIZE],const T kernel[NUM_OUT_CH][NUM_IN_CH][KERNEL_SIZE][KERNEL_SIZE], int out_ch, int in_ch)
{
    T result = 0.0f;
    for (int i = 0; i < KERNEL_SIZE; i++)
    {
        for (int j = 0; j < KERNEL_SIZE; j++)
        {
            #pragma HLS PIPELINE II=1
            result += window[i][j] * kernel[out_ch][in_ch][i][j];
        }
    }
    return result;
}
template<typename T, int KERNEL_SIZE, int HEIGHT, int WIDTH, int NUM_IN_CH, int NUM_OUT_CH, int STRIDE>
inline void Conv2D(
    hls::stream<T>& input,
    hls::stream<T>& output,
    T* weights_base,      
    int weight_offset       
)
{
    T window[KERNEL_SIZE][KERNEL_SIZE];
    T accumulator[NUM_OUT_CH][WIDTH][WIDTH];
    LineBuffer<T, WIDTH, KERNEL_SIZE> line_buf;

    assert(KERNEL_SIZE <= MAX_KERNEL_SIZE);
    constexpr int HALF_KERNEL = ((KERNEL_SIZE - 1) / 2);
    assert(WIDTH <= MAX_WIDTH);
    assert(NUM_IN_CH <= MAX_CH);
    assert(NUM_OUT_CH <= MAX_CH);

    T kernel_local[NUM_OUT_CH][NUM_IN_CH][KERNEL_SIZE][KERNEL_SIZE];
    #pragma HLS ARRAY_PARTITION variable=kernel_local complete dim=2

    for (int out_ch = 0; out_ch < NUM_OUT_CH; out_ch++) {
        for (int in_ch = 0; in_ch < NUM_IN_CH; in_ch++) {
            int offset = weight_offset 
                       + out_ch * NUM_IN_CH * KERNEL_SIZE * KERNEL_SIZE 
                       + in_ch * KERNEL_SIZE * KERNEL_SIZE;
            for (int ky = 0; ky < KERNEL_SIZE; ky++) {
                for (int kx = 0; kx < KERNEL_SIZE; kx++) {
                    #pragma HLS PIPELINE II=1
                    kernel_local[out_ch][in_ch][ky][kx] = 
                        weights_base[offset + ky * KERNEL_SIZE + kx];
                }
            }
        }
    }

    INPUT_CHANNEL_LOOP:
    for (int in_ch = 0; in_ch < NUM_IN_CH; in_ch++) {
        line_buf.init();

        INIT_LOAD:
        for (int row = HALF_KERNEL; row < KERNEL_SIZE - 1; row++) {
            for (int col = 0; col < WIDTH; col++) {
                #pragma HLS PIPELINE II=1
                line_buf.internal_buffer[row][col] = input.read(); 
            }
        }

        ROW_LOOP:
        for (int row = 0; row < WIDTH; row++) {
            #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
            if (row + HALF_KERNEL < WIDTH) {
                for (int col = 0; col < WIDTH; col++) {
                    #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
                    #pragma HLS PIPELINE II=1
                    line_buf.internal_buffer[KERNEL_SIZE - 1][col] = input.read();
                }
            } else {
                for (int col = 0; col < WIDTH; col++) {
                    #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
                    #pragma HLS PIPELINE II=1
                    line_buf.internal_buffer[KERNEL_SIZE - 1][col] = 0.0f;
                }
            }

            COL_LOOP:
            for (int col = 0; col < WIDTH; col++) {
                #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
                WINDOW_BUILDING:
                for (int wy = 0; wy < KERNEL_SIZE; ++wy) {
                    #pragma HLS UNROLL
                    for (int wx = 0; wx < KERNEL_SIZE; ++wx) {
                        #pragma HLS PIPELINE II=1
                        int ix = (int)col + wx - HALF_KERNEL;
                        if (ix >= 0 && ix < (int)WIDTH) {
                            window[wy][wx] = line_buf.internal_buffer[wy][ix];
                        } else {
                            window[wy][wx] = 0.0f;
                        }
                    }
                }

                OUTPUT_CH_LOOP:
                for (int out_ch = 0; out_ch < NUM_OUT_CH; out_ch++) {
                    #pragma HLS PIPELINE II=1
                    accumulator[out_ch][row][col] += 
                        multiply_accumulate<T, KERNEL_SIZE, NUM_IN_CH, NUM_OUT_CH>(
                            window, kernel_local, out_ch, in_ch
                        );
                }
            }

            ROW_SHIFT_UP:
            for (int line_row = 0; line_row < KERNEL_SIZE - 1; line_row++) {
                for (int col = 0; col < WIDTH; col++) {
                    #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
                    #pragma HLS PIPELINE II=1
                    line_buf.internal_buffer[line_row][col] = 
                        line_buf.internal_buffer[line_row + 1][col];
                }
            }
        }
    }

    WRITE_OUTPUT_CH:
    for (int out_ch = 0; out_ch < NUM_OUT_CH; out_ch++) {
        WRITE_OUTPUT_ROW:
        for (int row = 0; row < WIDTH; row++) {
            WRITE_OUTPUT_COL:
            for (int col = 0; col < WIDTH; col++) {
                #pragma HLS PIPELINE II=1
                output.write(ReLu<T>(accumulator[out_ch][row][col]));
            }
        }
    }
}
*/

/*
#pragma once
#include "Utils.h"

template <typename T, int KERNEL_SIZE, int NUM_IN_CH, int NUM_OUT_CH>
inline T multiply_accumulate(T window[KERNEL_SIZE][KERNEL_SIZE][NUM_IN_CH], const T kernel[NUM_OUT_CH][KERNEL_SIZE][KERNEL_SIZE][NUM_IN_CH], int out_ch)
{
    T result = 0;
    for (int i = 0; i < KERNEL_SIZE; i++)
    {
        for (int j = 0; j < KERNEL_SIZE; j++)
        {
            for (int in_ch = 0; in_ch < NUM_IN_CH; in_ch++)
            {
#pragma HLS PIPELINE II = 1
                result += window[i][j][in_ch] * kernel[out_ch][i][j][in_ch];
            }
        }
    }
    return result;
}
template <typename T, int KERNEL_SIZE, int HEIGHT, int WIDTH, int NUM_IN_CH, int NUM_OUT_CH, int STRIDE>
inline void Conv2D(
    hls::stream<T> &input,
    hls::stream<T> &output,
    T *weights_base,
    int weight_offset)
{

    assert(KERNEL_SIZE <= MAX_KERNEL_SIZE);
    // constexpr int HALF_KERNEL = ((KERNEL_SIZE - 1) / 2);
    constexpr int HALF_KERNEL = KERNEL_SIZE / 2;
    constexpr int HEIGHT_OUTPUT = (HEIGHT - KERNEL_SIZE) / STRIDE + 1;
    constexpr int WIDTH_OUTPUT = (WIDTH - KERNEL_SIZE) / STRIDE + 1;
    assert(WIDTH <= MAX_WIDTH);
    assert(NUM_IN_CH <= MAX_CH);
    assert(NUM_OUT_CH <= MAX_CH);

    T window[KERNEL_SIZE][KERNEL_SIZE][NUM_IN_CH];
    T accumulator[WIDTH_OUTPUT][NUM_OUT_CH];
    // LineBuffer<T, WIDTH, KERNEL_SIZE> line_buf;
    T LineBuffer[KERNEL_SIZE][WIDTH][NUM_IN_CH];
    T kernel_local[NUM_OUT_CH][KERNEL_SIZE][KERNEL_SIZE][NUM_IN_CH];
    // #pragma HLS ARRAY_PARTITION variable = kernel_local complete dim = 2

    for (int out_ch = 0; out_ch < NUM_OUT_CH; out_ch++)
    {
        for (int ky = 0; ky < KERNEL_SIZE; ky++)
        {
            for (int kx = 0; kx < KERNEL_SIZE; kx++)
            {
                for (int in_ch = 0; in_ch < NUM_IN_CH; in_ch++)
                {
#pragma HLS PIPELINE II = 1
                    int addr = weight_offset + out_ch * NUM_IN_CH * KERNEL_SIZE * KERNEL_SIZE + ky * KERNEL_SIZE * NUM_IN_CH + kx * NUM_IN_CH + in_ch;
                    kernel_local[out_ch][ky][kx][in_ch] =
                        weights_base[addr];
                }
            }
        }
    }

    // line_buf.init();

INIT_LOAD:
    for (int row = 0; row < KERNEL_SIZE - 1; row++)
    {
        for (int col = 0; col < WIDTH; col++)
        {
            for (int in_ch = 0; in_ch < NUM_IN_CH; in_ch++)
            {
#pragma HLS PIPELINE II = 1
                // if (row == 0 && col < (HALF_KERNEL))
                LineBuffer[row][col][in_ch] = (col < HALF_KERNEL) ? input.read() : 0;
                // line_buf.internal_buffer[row][col] = input.read();
            }
        }
    }
ROW_LOOP:
    for (int row = 0; row < HEIGHT; row++)
    {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = HEIGHT
    // if (row + HALF_KERNEL < WIDTH)
    // {
    FILL_ROW:
        for (int col = 0; col < WIDTH; col++)
        {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = WIDTH
            for (int in_ch = 0; in_ch < NUM_IN_CH; in_ch++)
            {
#pragma HLS PIPELINE II = 1
                // line_buf.internal_buffer[KERNEL_SIZE - 1][col][in_ch] = input.read();
                LineBuffer[KERNEL_SIZE - 1][col][in_ch] = input.read();
            }
        }
        // ACC reset for new output row
    ACC_RESET_LOOP:
        for (int out_col = 0; out_col < WIDTH_OUTPUT; out_col++)
        {
            for (int out_ch = 0; out_ch < NUM_OUT_CH; out_ch++)
            {
                accumulator[out_col][out_ch] = 0;
            }
        }
    COL_LOOP:
        for (int col = 0; col < WIDTH; col++)
        {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = WIDTH
        WINDOW_BUILDING:
            for (int wy = 0; wy < KERNEL_SIZE; ++wy)
            {
// #pragma HLS UNROLL
                for (int wx = 0; wx < KERNEL_SIZE; ++wx)
                {
                    for (int in_ch = 0; in_ch < NUM_IN_CH; in_ch++)
                    {
#pragma HLS PIPELINE II = 1
                        int ix = (int)col + wx - HALF_KERNEL;
                        if (ix >= 0 && ix < (int)WIDTH)
                        {
                            // window[wy][wx] = line_buf.internal_buffer[wy][ix];
                            window[wy][wx][in_ch] = LineBuffer[wy][ix][in_ch];
                        }
                        else
                        {
                            window[wy][wx][in_ch] = 0;
                        }
                    }
                }
            }
        OUTPUT_CH_MAC_LOOP:
            for (int out_ch = 0; out_ch < NUM_OUT_CH; out_ch++)
            {
#pragma HLS PIPELINE II = 1
                accumulator[col][out_ch] +=
                    multiply_accumulate<T, KERNEL_SIZE, NUM_IN_CH, NUM_OUT_CH>(
                        window, kernel_local, out_ch);
            }

        WRITE_OUTPUT:
            for (int out_col = 0; out_col < WIDTH_OUTPUT; out_col++)
                for (int out_ch = 0; out_ch < NUM_OUT_CH; out_ch++)
                {
#pragma HLS PIPELINE II = 1
                    output.write(ReLu<T>(accumulator[out_col][out_ch]));
                }
        }

    LINE_BUFFER_SHIFT_UP:
        for (int line_row = 0; line_row < KERNEL_SIZE - 1; line_row++)
        {
            for (int col = 0; col < WIDTH; col++)
            {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = WIDTH
                for (int in_ch = 0; in_ch < NUM_IN_CH; in_ch++)
                {
#pragma HLS PIPELINE II = 1
                    // line_buf.internal_buffer[line_row][col] =
                    //     line_buf.internal_buffer[line_row + 1][col];
                    LineBuffer[line_row][col][in_ch] = LineBuffer[line_row + 1][col][in_ch];
                }
            }
        }
    }
}

*/