// 用 C++ 让引擎算一张图。输入是 dump_input.py 存好的 input.bin。
#include <NvInfer.h>          // TensorRT
#include <cuda_runtime_api.h> // CUDA：管理显存、队列，函数名都以 cuda 开头

#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <vector>

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << msg << "\n";
        }
    }
};

// 把整个文件读进内存。打不开时返回空的 vector。
std::vector<char> read_file(const char *path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

int main() {
    // 1. 读引擎并还原，和 load_engine.cpp 一样。
    std::vector<char> data = read_file("../runs/wildlife/weights/best_fp16.engine");
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(data.data(), data.size()));
    if (!engine) {
        std::cerr << "读引擎失败\n";
        return 1;
    }
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());

    // 2. 内存里的输入和输出。
    const size_t input_bytes = 1 * 3 * 640 * 640 * sizeof(float);
    std::vector<char> input = read_file("input.bin");
    if (input.size() != input_bytes) {
        std::cerr << "input.bin 不对，先运行 dump_input.py\n";
        return 1;
    }
    std::vector<float> output(8 * 8400); // 8 行、8400 列，一行接一行排成一串
    const size_t output_bytes = output.size() * sizeof(float);

    // 3. 在显存里申请两块地方，相当于显存版的 malloc。
    void *input_gpu = nullptr;
    void *output_gpu = nullptr;
    if (cudaMalloc(&input_gpu, input_bytes) != cudaSuccess ||
        cudaMalloc(&output_gpu, output_bytes) != cudaSuccess) {
        std::cerr << "申请显存失败\n";
        return 1;
    }

    // 4. 输入：内存 → 显存。参数是（目的地，来源，字节数，方向）。
    cudaMemcpy(input_gpu, input.data(), input_bytes, cudaMemcpyHostToDevice);

    // 5. 设置地址、执行、等算完，和 run_trt.py 一样。
    context->setTensorAddress("images", input_gpu);
    context->setTensorAddress("output0", output_gpu);
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    if (!context->enqueueV3(stream)) { // 相当于 execute_async_v3
        std::cerr << "执行失败\n";
        return 1;
    }
    cudaStreamSynchronize(stream);

    // 6. 输出：显存 → 内存。
    // 参数是（目的地，来源），方向的名字是“来源 To 目的地”，顺序相反。
    cudaMemcpy(output.data(), output_gpu, output_bytes, cudaMemcpyDeviceToHost);

    // 7. 前 4 行是框的位置，从第 4 行起是 4 个类别的分数，找出最大的。
    std::cout << "最高置信度：" << *std::max_element(output.begin() + 4 * 8400, output.end())
              << "\n";

    // 8. 把输出存下来，给 decode.cpp 用。
    std::ofstream out_file("output.bin", std::ios::binary);
    out_file.write(reinterpret_cast<const char *>(output.data()), output_bytes);

    cudaStreamDestroy(stream);
    cudaFree(input_gpu); // 相当于显存版的 free
    cudaFree(output_gpu);
    return 0;
}
