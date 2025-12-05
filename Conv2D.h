#pragma once
#include "Utils.h"

// Assume TILE_OC divides NUM_OUT_CH (e.g., 8, 16, 32)
#ifndef TILE_OC
#define TILE_OC_IN 8
#endif

template <typename T, int KERNEL_SIZE, int NUM_IN_CH, int NUM_OUT_CH>
inline T multiply_accumulate(
    T window[KERNEL_SIZE][KERNEL_SIZE][NUM_IN_CH],
    const T kernel[NUM_OUT_CH][KERNEL_SIZE][KERNEL_SIZE][NUM_IN_CH],
    int out_ch)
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
template <typename T, int KERNEL_SIZE, int HEIGHT, int WIDTH, int NUM_IN_CH,
          int NUM_OUT_CH, int STRIDE, int TILE_OC = TILE_OC_IN>
inline void Conv2D(hls::stream<T> &input, hls::stream<T> &output,
                   T *weights_base, int weight_offset)
{
    constexpr int HALF_KERNEL = KERNEL_SIZE / 2;
    constexpr int HEIGHT_OUT = (HEIGHT - KERNEL_SIZE) / STRIDE + 1;
    constexpr int WIDTH_OUT = (WIDTH - KERNEL_SIZE) / STRIDE + 1;

    assert(KERNEL_SIZE <= MAX_KERNEL_SIZE);
    assert(WIDTH <= MAX_WIDTH);
    assert(NUM_IN_CH <= MAX_CH);
    assert(NUM_OUT_CH <= MAX_CH);
    assert(NUM_OUT_CH % TILE_OC == 0);

    // Line Buffer: [K][W][Cin]
    T LineBuffer[KERNEL_SIZE][WIDTH][NUM_IN_CH];
//   #pragma HLS BIND_STORAGE variable=LineBuffer type=ram_2p impl=BRAM
// #pragma HLS ARRAY_PARTITION variable = LineBuffer complete dim = 3

// Initialize top padding
INIT_PAD:
    for (int r = 0; r < KERNEL_SIZE - 1; ++r)
    {
        for (int c = 0; c < WIDTH; ++c)
        {
            for (int ic = 0; ic < NUM_IN_CH; ++ic)
            {
#pragma HLS PIPELINE II = 1
                LineBuffer[r][c][ic] = (r < HALF_KERNEL) ? 0 : input.read();
            }
        }
    }

// Main: tile over output channels
TILE_LOOP:
    for (int oc_tile = 0; oc_tile < NUM_OUT_CH; oc_tile += TILE_OC)
    {
        // Load only TILE_OC kernels: [TILE_OC][K][K][Cin]
        T kernel_tile[TILE_OC][KERNEL_SIZE][KERNEL_SIZE][NUM_IN_CH];
        // #pragma HLS BIND_STORAGE variable=kernel_tile type=ram_2p impl=BRAM

        // #pragma HLS ARRAY_PARTITION variable=kernel_tile complete dim=4

    LOAD_KERNEL_TILE:
        for (int t = 0; t < TILE_OC; ++t)
        {
            int oc = oc_tile + t;
            for (int ky = 0; ky < KERNEL_SIZE; ++ky)
            {
                for (int kx = 0; kx < KERNEL_SIZE; ++kx)
                {
                    for (int ic = 0; ic < NUM_IN_CH; ++ic)
                    {
#pragma HLS PIPELINE II = 1
                        int addr = weight_offset +
                                   oc * KERNEL_SIZE * KERNEL_SIZE * NUM_IN_CH +
                                   ky * KERNEL_SIZE * NUM_IN_CH + kx * NUM_IN_CH + ic;
                        kernel_tile[t][ky][kx][ic] = weights_base[addr];
                    }
                }
            }
        }

    // Process all output pixels *for this tile*
    ROW_LOOP:
        for (int y = 0; y < HEIGHT; ++y)
        {
        // Fill current row
        FILL_ROW:
            for (int x = 0; x < WIDTH; ++x)
            {
                for (int ic = 0; ic < NUM_IN_CH; ++ic)
                {
#pragma HLS PIPELINE II = 1
                    LineBuffer[KERNEL_SIZE - 1][x][ic] = input.read();
                }
            }

            // If valid output row
            if (y >= HALF_KERNEL && ((y - HALF_KERNEL) % STRIDE == 0))
            {
                int out_y = (y - HALF_KERNEL) / STRIDE;

                // Accumulator
                T acc[WIDTH_OUT][TILE_OC];
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 2

            // Reset
            ACC_RST:
                for (int ox = 0; ox < WIDTH_OUT; ++ox)
                    for (int t = 0; t < TILE_OC; ++t)
                        acc[ox][t] = 0;

            // Compute each output column
            COL_LOOP:
                for (int ox = 0; ox < WIDTH_OUT; ++ox)
                {
                    int cx = HALF_KERNEL + ox * STRIDE;

                    // Build window [K][K][Cin]
                    T window[KERNEL_SIZE][KERNEL_SIZE][NUM_IN_CH];
                    // #pragma HLS ARRAY_PARTITION variable = window complete dim = 3

                WIN_BUILD:
                    for (int wy = 0; wy < KERNEL_SIZE; ++wy)
                        for (int wx = 0; wx < KERNEL_SIZE; ++wx)
                            for (int ic = 0; ic < NUM_IN_CH; ++ic)
                            {
// #pragma HLS UNROLL
                                int src_x = cx + wx - HALF_KERNEL;
                                window[wy][wx][ic] = (src_x >= 0 && src_x < WIDTH)
                                                         ? LineBuffer[wy][src_x][ic]
                                                         : 0;
                            }

                // MAC for this tile
                MAC_TILE:
                    for (int t = 0; t < TILE_OC; ++t)
                    {
                        //     int32_t sum = acc[ox][t];
                        // MAC_INNER:
                        //     for (int wy = 0; wy < KERNEL_SIZE; ++wy)
                        //         for (int wx = 0; wx < KERNEL_SIZE; ++wx)
                        //             for (int ic = 0; ic < NUM_IN_CH; ++ic)
                        //             {
                        // #pragma HLS PIPELINE II = 1 // innermost pipelined
                        acc[ox][t] =
                            multiply_accumulate<T, KERNEL_SIZE, NUM_IN_CH, TILE_OC>(
                                window, kernel_tile, t);
                        // }
                        // acc[ox][t] = sum;
                    }
                }

            // Write this row’s tile output in NHWC order
            WRITE_TILE_ROW:
                for (int ox = 0; ox < WIDTH_OUT; ++ox)
                {
                    for (int t = 0; t < TILE_OC; ++t)
                    {
#pragma HLS PIPELINE II = 1
                        T val = ReLu<T>(acc[ox][t]);
                        output.write(val);
                    }
                }
            }

        // Shift line buffer up
        SHIFT_UP:
            for (int r = 0; r < KERNEL_SIZE - 1; ++r)
                for (int x = 0; x < WIDTH; ++x)
                    for (int ic = 0; ic < NUM_IN_CH; ++ic)
                    {
#pragma HLS PIPELINE II = 1
                        LineBuffer[r][x][ic] = LineBuffer[r + 1][x][ic];
                    }
        }
    }
}
