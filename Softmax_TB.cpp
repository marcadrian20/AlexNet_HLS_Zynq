#include "AlexNet.h"
#include <iostream>
#include <ostream>
#include "hls_half.h"
// #include "Conv2D_TB.cpp"
void CONV_TB();
void SOFTMAX_TB();
void MAXPOOL_TB();
void ALEX_TB();
void DenseLayer_TB();
int main() {
    // SOFTMAX_TB();
    // CONV_TB();
    // MAXPOOL_TB();
    ALEX_TB();
    // DenseLayer_TB();

    return 0;
}
// void SOFTMAX_TB()
// {
//     uint32_t batch_size=4;
//     float Input_Vector[4];
//     float Output_Vector[4];
//     hls::stream<float> input_stream;
//     hls::stream<float> output_stream;

//         Input_Vector[0]=1.5f;
//         Input_Vector[1]=0.5f;
//         Input_Vector[2]=0.1f;
//         Input_Vector[3]=0.0f;
//     for(int i=0;i<batch_size;i++)
//     {
//         std::cout<<"writing values "<<Input_Vector[i]<<std::endl;
//         input_stream.write(Input_Vector[i]);
//     }
//     Softmax(input_stream,output_stream,batch_size);
//     for(int i=0;i<batch_size;i++)
//     {
//         Output_Vector[i]=output_stream.read();
//         std::cout << "Output: "<<Output_Vector[i] <<std::endl;
//     }
// }
// void CONV_TB() {
//     // Define image size (4x4 input)
//     uint32_t img_width = 8;
//     uint32_t img_height = 8;
//     // uint32_t batch_size = img_width * img_height;
    
//     float Input_Image[8][8];
//     float Output_Image[30][30];
//     hls::stream<float> input_stream;
//     hls::stream<float> output_stream;
    
//     // Create a simple test image (4x4)
//     std::cout << "===== Input Image =====" << std::endl;
//     for(int y = 0; y < img_height; y++) {
//         for(int x = 0; x < img_width; x++) {
//             Input_Image[y][x] = (float)(y * img_width + x + 1);  // Values 1-16
//             // std::cout << Input_Image[y][x] << " ";
//         }
//         std::cout << std::endl;
//     }
    
//     // Write input to stream
//     std::cout << "\n===== Writing to stream =====" << std::endl;
//     for(int y = 0; y < img_height; y++) {
//         for(int x = 0; x < img_width; x++) {
//             std::cout << "Writing: " << Input_Image[y][x] << std::endl;
//             input_stream.write(Input_Image[y][x]);
//         }
//     }
    
//     // Execute Conv2D
//     std::cout << "\n===== Executing Conv2D =====" << std::endl;
//     Conv2D<float,3,8,1,1,1>(input_stream, output_stream);
    
//     // Read output from stream
//     std::cout << "\n===== Output Image =====" << std::endl;
//     // std::cout<<output_stream.read();
//     for(int y = 0; y < img_height; y++) {
//         for(int x = 0; x < img_width; x++) {
//             Output_Image[y][x] = output_stream.read();
//             std::cout << "Output[" << y << "][" << x << "]: " 
//                       << Output_Image[y][x] << std::endl;
//         }
//     }
    
//     // Print output as grid
//     std::cout << "\n===== Output Grid =====" << std::endl;
//     for(int y = 0; y < img_height; y++) {
//         for(int x = 0; x < img_width; x++) {
//             std::cout << Output_Image[y][x] << " ";
//         }
//         std::cout << std::endl;
//     }
// }
// void MAXPOOL_TB() {
//     // Define image size (5x5 input)
//     uint32_t img_width = 8;
//     uint32_t img_height = 8;
//     uint32_t stride = 2;
    
//     float Input_Image[8][8];
//     float Output_Image[4][4];
//     hls::stream<float> input_stream("input_stream");
//     hls::stream<float> output_stream("output_stream");
    
//     // Create a simple test image (5x5)
//     std::cout << "\n===== MaxPool Input Image (5x5) =====" << std::endl;
//     for(int y = 0; y < img_height; y++) {
//         for(int x = 0; x < img_width; x++) {
//             Input_Image[y][x] = (float)(y * img_width + x + 1);  // Values 1-25
//             std::cout << Input_Image[y][x] << " ";
//         }
//         std::cout << std::endl;
//     }
    
//     // Write input to stream
//     std::cout << "\n===== Writing to stream =====" << std::endl;
//     for(int y = 0; y < img_height; y++) {
//         for(int x = 0; x < img_width; x++) {
//             std::cout << "Writing: " << Input_Image[y][x] << std::endl;
//             input_stream.write(Input_Image[y][x]);
//         }
//     }
    
//     // Execute MaxPool with stride 2
//     std::cout << "\n===== Executing MaxPool (2x2 kernel, stride=2) =====" << std::endl;
//     MaxPool<float,2,8,1,2>(input_stream, output_stream);
    
//     // Read output from stream
//     std::cout << "\n===== Output Image =====" << std::endl;
//     uint32_t out_size = (img_width + stride - 1) / stride;  // Calculate output size
//     for(int y = 0; y < 4; y++) {
//         for(int x = 0; x < 4; x++) {
//             Output_Image[y][x] = output_stream.read();
//             std::cout << "Output[" << y << "][" << x << "]: " 
//                       << Output_Image[y][x] << std::endl;
//         }
//     }
    
//     // Print output as grid
//     std::cout << "\n===== Output Grid =====" << std::endl;
//     for(int y = 0; y < 4; y++) {
//         for(int x = 0; x < 4; x++) {
//             std::cout << Output_Image[y][x] << " ";
//         }
//         std::cout << std::endl;
//     }
// }

void ALEX_TB() {
    // Define image size (4x4 input)
    uint32_t img_width = 8;
    uint32_t img_height = 8;
    // uint32_t batch_size = img_width * img_height;
    
    float Input_Image[8][8];
    float Output_Image[30][30];
    hls::stream<float> input_stream("input_stream");
    hls::stream<float> output_stream("output_stream");
    hls::stream<float> inter_stream("inter_stream");
 
    std::cout << "===== Input Image =====" << std::endl;
    for(int y = 0; y < img_height; y++) {
        for(int x = 0; x < img_width; x++) {
            Input_Image[y][x] = (float)(y * img_width + x + 1);  // Values 1-16
            // std::cout << Input_Image[y][x] << " ";
        }
        std::cout << std::endl;
    }
    
    // Write input to stream
    std::cout << "\n===== Writing to stream =====" << std::endl;
    for(int y = 0; y < img_height; y++) {
        for(int x = 0; x < img_width; x++) {
            // std::cout << "Writing: " << Input_Image[y][x] << std::endl;
            input_stream.write(Input_Image[y][x]);
        }
    }
    
    // Execute Conv2D
    std::cout << "\n===== Executing Conv2D =====" << std::endl;
    // Conv2D<float,3,8,1,1,1>(input_stream, inter_stream);
    // MaxPool<float,2,8,1,2>(inter_stream,output_stream);
    AlexNet_AXIS(input_stream,output_stream);
    // Read output from stream
    std::cout << "\n===== Output Image =====" << std::endl;
    // std::cout<<output_stream.read();
    for(int y = 0; y < 4; y++) {
        for(int x = 0; x < 4; x++) {
            Output_Image[y][x] = output_stream.read();
            std::cout << "Output[" << y << "][" << x << "]: " 
                      << Output_Image[y][x] << std::endl;
        }
    }
    
    // Print output as grid
    std::cout << "\n===== Output Grid =====" << std::endl;
    for(int y = 0; y < 4; y++) {
        for(int x = 0; x < 4; x++) {
            std::cout << Output_Image[y][x] << " ";
        }
        std::cout << std::endl;
    }
}

// void DenseLayer_TB() {
//     // Dense layer parameters
//     const int IN_SIZE = 16;   // Input size (flattened from 4x4 pooling output)
//     const int OUT_SIZE = 10;  // Output size (10 units)
    
//     // Create streams
//     hls::stream<float> input_stream("input_stream");
//     hls::stream<float> output_stream("output_stream");
    
//     // Define predictable weights and biases
//     float weights[OUT_SIZE][IN_SIZE];
//     float biases[OUT_SIZE];
    
//     // Initialize weights with simple pattern (0.1, 0.2, 0.3, ...)
//     std::cout << "===== Weights =====" << std::endl;
//     int counter = 1;
//     for(int in = 0; in < IN_SIZE; in++) {
//         for(int out = 0; out < OUT_SIZE; out++) {
//             weights[out][in] = counter * 0.1f;
//             counter++;
//             std::cout << weights[out][in] << " ";
//         }
//     }
    
//     // Initialize biases (0.1, 0.2, ..., 1.0)
//     std::cout << "===== Biases =====" << std::endl;
//     for(int i = 0; i < OUT_SIZE; i++) {
//         biases[i] = (i + 1) * 0.1f;
//         std::cout << biases[i] << " ";
//     }
//     std::cout << std::endl;
    
//     // Create input data (flattened pooled output from your previous layer)
//     // Using values from your pooled result
//     float input_data[IN_SIZE] = {
//         16, 19, 22.4, 24,
//         41.6, 44.8, 48.8, 49.6,
//         67.2, 70.4, 73.6, 75.2, 
//         80, 83.2, 86.4, 88
//     };
    
//     // Write input to stream
//     std::cout << "\n===== Input Data (Flattened) =====" << std::endl;
//     for(int i = 0; i < IN_SIZE; i++) {
//         input_stream.write(input_data[i]);
//         std::cout << input_data[i] << " ";
//     }
//     std::cout << std::endl;
    
//     // Call DenseLayer function
//     std::cout << "\n===== Calling DenseLayer =====" << std::endl;
//     DenseLayer<float, IN_SIZE, OUT_SIZE>(input_stream, output_stream, biases, weights);
    
//     // Read and display output
//     std::cout << "\n===== Dense Layer Output =====" << std::endl;
//     float output_data[OUT_SIZE];
//     for(int i = 0; i < OUT_SIZE; i++) {
//         output_data[i] = output_stream.read();
//         std::cout << "Output[" << i << "] = " << output_data[i] << std::endl;
//     }
    
//     std::cout << "\n===== Test Complete =====" << std::endl;
// }