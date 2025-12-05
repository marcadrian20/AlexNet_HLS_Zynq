#pragma once
#include <cstdint>
#include "hls_stream.h"
#include <sys/types.h>
#include <iostream>
#include <cassert>

#define MAX_OUT_CH 512
#define MAX_INPUT_CH 512
#define MAX_CH 512
#define MAX_WIDTH 32
#define MAX_KERNEL_SIZE 11

template<typename T, uint32_t WIDTH, uint32_t KERNEL_HEIGHT>
struct LineBuffer 
{
    T internal_buffer[KERNEL_HEIGHT][WIDTH];
    // #pragma HLS ARRAY_PARTITION variable=internal_buffer dim=2 type=complete

    uint32_t row_idx;
    LineBuffer()
    {
        // #pragma HLS ARRAY_PARTITION variable=internal_buffer dim=2 type=complete
    }
    void init(){
        row_idx=0;
        for(int i=0;i<KERNEL_HEIGHT;i++)
        {
            #pragma HLS LOOP_TRIPCOUNT min=1 max=KERNEL_HEIGHT
            for(int j=0;j<WIDTH;j++)
            {
                #pragma HLS LOOP_TRIPCOUNT min=1 max=WIDTH
                #pragma HLS PIPELINE
                internal_buffer[i][j]=0;
            }
        }
    }
    void shift_row(T new_row[WIDTH])
    {
        for(int i=KERNEL_HEIGHT-1;i>0;i--)
        {
            for(int j=0;j<WIDTH;j++)
            {
                #pragma HLS PIPELINE
                internal_buffer[i][j]=internal_buffer[i-1][j];
            }
        }
        for(int j=0;j<WIDTH;j++)
        {
            internal_buffer[0][j]=new_row[j];
        }
    }
    T get(uint32_t row,uint32_t col){return internal_buffer[row][col];}
};

template<typename T>
inline T ReLu(T input)
{
    #pragma HLS INLINE
    return (input>(T)0)?input:(T)0;
}

template<typename T, int NUM_OUT_CH, int NUM_IN_CH, int KERNEL_SIZE>
inline void load_kernel(
    T* weights_base,         // base pointer
    int weight_offset,   // offset in elements (not bytes!)
    T kernel_local[NUM_OUT_CH][KERNEL_SIZE][KERNEL_SIZE][NUM_IN_CH]
) {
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
}