#pragma once
#include "Utils.h"

// #define POOL_SIZE 2
// #define WIDTH 32
// #define HALF_POOL ((POOL_SIZE - 1) / 2)
// #define MAX_IMG_CH 96

template<typename T, int POOL_SIZE>
inline T get_max(T window[POOL_SIZE][POOL_SIZE])
{
    T max_val = window[0][0];
    for (int i = 0; i < POOL_SIZE; i++)
    {
        for (int j = 0; j < POOL_SIZE; j++)
        {
            if(window[i][j]>max_val)
                max_val=window[i][j];
        }
    }
    return max_val;
}
#pragma once
#include "Utils.h"

// Assumes NHWC streaming: for each (h,w), stream c=0..NUM_IN_CH-1
template <typename T, int POOL_SIZE, int HEIGHT, int WIDTH, int NUM_IN_CH, int STRIDE>
inline void MaxPool(hls::stream<T> &input, hls::stream<T> &output)
{
    // HLS pragmas (uncomment for synthesis)
    // #pragma HLS INTERFACE axis port = input
    // #pragma HLS INTERFACE axis port = output
    // #pragma HLS INTERFACE s_axilite port = return bundle = CTRL

    constexpr int HALF_POOL = (POOL_SIZE - 1) / 2;
    constexpr int HEIGHT_OUT = (HEIGHT - POOL_SIZE) / STRIDE + 1;
    constexpr int WIDTH_OUT  = (WIDTH  - POOL_SIZE) / STRIDE + 1;

    // Line buffer: [POOL_SIZE rows][WIDTH cols][NUM_IN_CH channels]
    T LineBuffer[POOL_SIZE][WIDTH][NUM_IN_CH];
    // #pragma HLS BIND_STORAGE variable=LineBuffer type=ram_2p impl=BRAM
    // #pragma HLS ARRAY_PARTITION variable=LineBuffer complete dim=3

    // Initialize line buffer with zeros for top padding
    INIT_PAD:
    for (int r = 0; r < POOL_SIZE - 1; ++r) {
        for (int c = 0; c < WIDTH; ++c) {
            for (int ch = 0; ch < NUM_IN_CH; ++ch) {
                #pragma HLS PIPELINE II = 1
                LineBuffer[r][c][ch] = (r < HALF_POOL) ? T(0) : input.read();
            }
        }
    }

    ROW_LOOP:
    for (int h = 0; h < HEIGHT; ++h) {
        // Load current row (h) into bottom of line buffer
        FILL_ROW:
        for (int w = 0; w < WIDTH; ++w) {
            for (int ch = 0; ch < NUM_IN_CH; ++ch) {
                #pragma HLS PIPELINE II = 1
                LineBuffer[POOL_SIZE - 1][w][ch] = input.read();
            }
        }

        // Check if current row contributes to output (after top padding & stride)
        if (h >= HALF_POOL && ((h - HALF_POOL) % STRIDE == 0)) {
            int out_h = (h - HALF_POOL) / STRIDE;

            // For each output column position
            COL_LOOP:
            for (int out_w = 0; out_w < WIDTH_OUT; ++out_w) {
                int center_w = HALF_POOL + out_w * STRIDE;

                // Extract pooling window: [POOL_SIZE][POOL_SIZE][NUM_IN_CH]
                T window[POOL_SIZE][POOL_SIZE][NUM_IN_CH];
                // #pragma HLS ARRAY_PARTITION variable=window complete dim=3

                WIN_BUILD:
                for (int py = 0; py < POOL_SIZE; ++py) {
                    for (int px = 0; px < POOL_SIZE; ++px) {
                        for (int ch = 0; ch < NUM_IN_CH; ++ch) {
                            #pragma HLS PIPELINE II = 1
                            int src_x = center_w + px - HALF_POOL; // = center_w - HALF_POOL + px = out_w*STRIDE + px
                            bool valid_x = (src_x >= 0 && src_x < WIDTH);
                            bool valid_y = (h - HALF_POOL + py - (POOL_SIZE - 1)) >= 0 &&
                                           (h - HALF_POOL + py) < HEIGHT;
                            // But since we only activate when h >= HALF_POOL and line buffer has POOL_SIZE rows,
                            // and we shift each row, valid_y is implicitly ensured by line buffer content.
                            // We zero-pad out-of-bound spatial positions.
                            if (valid_x) {
                                window[py][px][ch] = LineBuffer[py][src_x][ch];
                            } else {
                                window[py][px][ch] = T(0);
                            }
                        }
                    }
                }

                // Per-channel max over spatial window
                T pooled[NUM_IN_CH];
                // #pragma HLS ARRAY_PARTITION variable=pooled complete

                CHANNEL_MAX:
                for (int ch = 0; ch < NUM_IN_CH; ++ch) {
                    #pragma HLS UNROLL  factor = 2
                    T max_val = window[0][0][ch];
                    for (int py = 0; py < POOL_SIZE; ++py) {
                        for (int px = 0; px < POOL_SIZE; ++px) {
                            if (window[py][px][ch] > max_val) {
                                max_val = window[py][px][ch];
                            }
                        }
                    }
                    pooled[ch] = max_val;
                }

                // Output in NHWC order: for this (out_h, out_w), write all channels
                WRITE_OUT:
                for (int ch = 0; ch < NUM_IN_CH; ++ch) {
                    #pragma HLS PIPELINE II = 1
                    output.write(pooled[ch]);
                }
            }
        }

        // Shift line buffer up by one row
        SHIFT_UP:
        for (int r = 0; r < POOL_SIZE - 1; ++r) {
            for (int w = 0; w < WIDTH; ++w) {
                for (int ch = 0; ch < NUM_IN_CH; ++ch) {
                    #pragma HLS PIPELINE II = 1
                    LineBuffer[r][w][ch] = LineBuffer[r + 1][w][ch];
                }
            }
        }
    }
}