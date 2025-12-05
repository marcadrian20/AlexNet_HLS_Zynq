#include "AlexNet.h"

void AlexNet_AXIS(hls::stream<int8_t> &input,hls::stream<int8_t> &output, int8_t *weight_memory)
{
    #pragma HLS INTERFACE axis port = input
    #pragma HLS INTERFACE axis port = output
    #pragma HLS INTERFACE m_axi offset=slave port=weight_memory bundle=gmem0 max_read_burst_length=256 
    #pragma HLS INTERFACE s_axilite port = return bundle = CTRL
    // #pragma HLS INTERFACE s_axilite port = width bundle = CTRL
    // #pragma HLS INTERFACE s_axilite port = num_channels bundle = CTRL
    // #pragma HLS INTERFACE s_axilite port = stride bundle = CTRL
    int offset_layer1=0;
    int offset_layer2=2592;
    int offset_layer3=offset_layer2+221184;
    int offset_layer4=offset_layer3+884736;
    int offset_layer5=offset_layer4+1327104;

    int offset_fc_weights_layer1=offset_layer5+884736;
    int offset_fc_bias_layer1=offset_fc_weights_layer1+4194304;
    int offset_fc_weights_layer2=offset_layer5+1024;
    int offset_fc_bias_layer2=offset_fc_weights_layer2+524288;
    int offset_fc_weights_layer3=offset_layer5+512;
    int offset_fc_bias_layer3=offset_fc_weights_layer2+5120;
    
    
    // #pragma HLS DATAFLOW
    hls::stream<int8_t> inter_stream("inter_stream");
    hls::stream<int8_t> inter_stream2("inter_stream2");
    hls::stream<int8_t> inter_stream3("inter_stream3");
    hls::stream<int8_t> inter_stream4("inter_stream4");
    hls::stream<int8_t> inter_stream5("inter_stream5");
    hls::stream<int8_t> inter_stream6("inter_stream6");
    hls::stream<int8_t> inter_stream7("inter_stream7");
    hls::stream<int8_t> inter_stream8("inter_stream8");
    hls::stream<int8_t> inter_stream9("inter_stream9");
    hls::stream<int8_t> inter_stream10("inter_stream10");
    hls::stream<int8_t> inter_stream11("inter_stream11");
    hls::stream<int8_t> inter_stream12("inter_stream12");

    // static int8_t weights[10][16];
    // static int8_t biases[10];
    // const int8_t kernel[96][3][3][3] = {{{
    //     {0.1f, 0.2f, 0.1f},
    //     {0.2f, 0.4f, 0.2f},
    //     {0.1f, 0.2f, 0.1f}
    //     }}};
    // const int8_t kernel[96][3][3][3] = {{{
    //     {0, 1, 2},
    //     {3, 4, 5},
    //     {6, 7, 8}
    //     }}};
    //     const int8_t kernel_layer2[256][96][3][3] = {{{
    //    {0, 1, 2},
    //     {3, 4, 5},
    //     {6, 7, 8}
    //     }}};
    //     const int8_t kernel_layer3[384][256][3][3] = {{{
    //     {0, 1, 2},
    //     {3, 4, 5},
    //     {6, 7, 8}
    //     }}};
    //     const int8_t kernel_layer4[384][384][3][3] = {{{
    //     {0, 1, 2},
    //     {3, 4, 5},
    //     {6, 7, 8}
    //     }}};
    //     const int8_t kernel_layer5[256][384][3][3] = {{{
    //     {0, 1, 2},
    //     {3, 4, 5},
    //     {6, 7, 8}
    //     }}};
    Conv2D<int8_t,3,32,32,3,96,1>(input, inter_stream, weight_memory,0);
    MaxPool<int8_t,2,32,32,96,2>(inter_stream, inter_stream2); 
    Conv2D<int8_t,3,16,16,96,256,1>(inter_stream2, inter_stream3, weight_memory,offset_layer2);
    MaxPool<int8_t,2,16,16,256,2>(inter_stream3, inter_stream4); 
    Conv2D<int8_t,3,8,8,256,384,1>(inter_stream4, inter_stream5, weight_memory,offset_layer3);
    Conv2D<int8_t,3,8,8,384,384,1>(inter_stream5, inter_stream6, weight_memory,offset_layer4);
    Conv2D<int8_t,3,8,8,384,256,1>(inter_stream6, inter_stream7, weight_memory,offset_layer5);
    MaxPool<int8_t,2,8,8,256,2>(inter_stream7, output); 
    // // // Softmax(, hls::stream<float> &output, uint32_t batch_size)
    // DenseLayer<int8_t,4096,1024>(inter_stream8,output,&weight_memory[offset_fc_weights_layer1],&weight_memory[offset_fc_bias_layer1]);
    // DenseLayer<int8_t,1024,512>(inter_stream9,inter_stream10,&weight_memory[offset_fc_weights_layer2],&weight_memory[offset_fc_bias_layer2]);
    // DenseLayer<int8_t,512,10>(input_stream10,output,&weight_memory[offset_fc_weights_layer3],&weight_memory[offset_fc_bias_layer3]);
}

