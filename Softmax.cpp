// #include "AlexNet.h"
// #include <cassert>
// #include <cstdint>
// #include <cstring>
// #include <hls_math.h>
// #include <hls_stream.h>

// // template<typename T>
// void Softmax(hls::stream<float> &input,hls::stream<float> &output, uint32_t batch_size)
// {

//     float vector_buffer[MAX_BATCH_SIZE];
//     #pragma HLS ARRAY_PARTITION variable=vector_buffer type=complete
//     assert(batch_size<=MAX_BATCH_SIZE);
//     float Sum=0.0f;
//     INPUT_LOAD:
//     for(int i=0;i<batch_size;i++)
//     {
//         #pragma HLS PIPELINE
//         #pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_BATCH_SIZE
//         vector_buffer[i]=input.read();
//     }
//     COMPUTE_EXPONENTIAL:
//     for(int i=0;i<batch_size;i++)
//     {
//         #pragma HLS PIPELINE
//         #pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_BATCH_SIZE
//         vector_buffer[i]=hls::exp(vector_buffer[i]);
//         Sum+=vector_buffer[i];
//     }

//     COMPUTE_DIVISION:
//     for(int i=0;i<batch_size;i++)
//     {
//         #pragma HLS PIPELINE II=1
//         #pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_BATCH_SIZE
//         output.write(vector_buffer[i]/Sum);
//     }

// }
// // void read_input(hls::stream<int> &input,hls::stream<int> &output, uint32_t batch_size)
// // {
// //     READ_INPUT:
// //         for(int i=0;i<batch_size;i++)
// //     {
// //         // #pragma HLS PIPELINE II=1
// //         #pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_BATCH_SIZE
// //         output.write(input.read());        
// //     }
// // }
// // void compute_exponential(hls::stream<int> &input,hls::stream<int> &output, uint32_t batch_size)
// // {
// //     int Sum=0.0f;
// //     COMPUTE_EXPONENTIAL:
// //         for(int i=0;i<batch_size;i++)
// //     {
// //         // #pragma HLS PIPELINE
// //         #pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_BATCH_SIZE
// //         output.write(input.read());        
// //     }
// // }
// // void Softmax(hls::stream<int> &input,hls::stream<int> &output, uint32_t batch_size)
// // {
// //     static hls::stream<int> inter_stream_1;
// //     static hls::stream<int> inter_stream_2;
// //     #pragma HLS DATAFLOW
// //     assert(batch_size<=MAX_BATCH_SIZE);
// //     read_input(input,inter_stream_1,batch_size);

// // }