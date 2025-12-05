#include "Utils.h"
#define MAX_OUT 
template<typename T, int IN_SIZE, int OUT_SIZE>
inline void DenseLayer(hls::stream<T> &input, hls::stream<T> &output, T* bias_memory, T* weight_memory)
{
    T input_buffer[IN_SIZE];
    #pragma HLS ARRAY_PARTITION variable=input_buffer complete
    for(int i=0;i<IN_SIZE;i++)
    {
        #pragma HLS PIPELINE II=1
        input_buffer[i]=input.read();
    }
    for(int i=0; i<OUT_SIZE; i++)
    {
        T acc=bias_memory[i];
        for(int j=0;j<IN_SIZE;j++)
        {
            // #pragma HLS PIPELINE
            acc+=input_buffer[j]*weight_memory[i*IN_SIZE+j];
        }
        output.write(acc);
    }
}
