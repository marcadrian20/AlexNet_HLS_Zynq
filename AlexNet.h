#pragma once
#include "hls_half.h"
#include "hls_math.h"
#include "Utils.h"
#include "Conv2D.h"
#include "Maxpool.h"
#include "DenseLayer.h"
// #include <ap_axi_sdata.h>

#define MAX_BATCH_SIZE 16
typedef struct alignas(8) RawData
{
    half data[4];
}RawData;
#define MAX_KERNEL_SIZE 11
// #define Num_Layers 5
// void RELU(hls::stream<float> &input, hls::stream<float> &output, uint32_t batch_size);
// template<typename T>
void Softmax(hls::stream<float> &input, hls::stream<float> &output, uint32_t batch_size);
// void AlexNet_AXIM( RawData *input,RawData *output );
void AlexNet_AXIS(hls::stream<float> &input,hls::stream<float> &output);



//Layer One
// #define 