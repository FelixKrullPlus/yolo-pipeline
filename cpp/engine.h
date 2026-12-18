// 把 infer.cpp 的步骤包成一个类，相当于 Python 的 TrtSession。
#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << msg << "\n";
        }
    }
};

// CUDA 函数失败时只返回错误码，不会自己停下，所以每次都检查。
inline void check(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA：") + cudaGetErrorString(error));
    }
}

// 一块显存。构造时申请，析构时自动释放（RAII）。
class GpuBuffer {
  public:
    explicit GpuBuffer(size_t bytes) { check(cudaMalloc(&ptr_, bytes)); }
    ~GpuBuffer() { cudaFree(ptr_); }
    GpuBuffer(const GpuBuffer &) = delete; // 不能拷贝，否则同一块显存会释放两次
    GpuBuffer &operator=(const GpuBuffer &) = delete;
    void *get() const { return ptr_; }

  private:
    void *ptr_ = nullptr;
};

class Engine {
  public:
    explicit Engine(const std::string &path)
        : input_gpu_(INPUT_SIZE * sizeof(float)), output_gpu_(OUTPUT_SIZE * sizeof(float)) {
        std::ifstream file(path, std::ios::binary);
        std::vector<char> data{std::istreambuf_iterator<char>(file),
                               std::istreambuf_iterator<char>()};
        if (data.empty()) {
            throw std::runtime_error("读不到引擎文件：" + path);
        }
        runtime_.reset(nvinfer1::createInferRuntime(logger_));
        engine_.reset(runtime_->deserializeCudaEngine(data.data(), data.size()));
        if (!engine_) {
            throw std::runtime_error("还原引擎失败：" + path);
        }
        context_.reset(engine_->createExecutionContext());
        context_->setTensorAddress("images", input_gpu_.get());
        context_->setTensorAddress("output0", output_gpu_.get());
        check(cudaStreamCreate(&stream_));
    }
    ~Engine() { cudaStreamDestroy(stream_); }
    Engine(const Engine &) = delete;
    Engine &operator=(const Engine &) = delete;

    // 输入一张前处理好的图，返回 8×8400 个数。
    std::vector<float> run(const std::vector<float> &input) {
        if (input.size() != INPUT_SIZE) {
            throw std::runtime_error("输入的大小不对");
        }
        std::vector<float> output(OUTPUT_SIZE);
        check(cudaMemcpy(input_gpu_.get(), input.data(), INPUT_SIZE * sizeof(float),
                         cudaMemcpyHostToDevice));
        if (!context_->enqueueV3(stream_)) {
            throw std::runtime_error("执行失败");
        }
        check(cudaStreamSynchronize(stream_));
        check(cudaMemcpy(output.data(), output_gpu_.get(), OUTPUT_SIZE * sizeof(float),
                         cudaMemcpyDeviceToHost));
        return output;
    }

  private:
    static const size_t INPUT_SIZE = 3 * 640 * 640;
    static const size_t OUTPUT_SIZE = 8 * 8400;

    // 析构的顺序和声明相反：context 先释放，logger 最后。
    Logger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    GpuBuffer input_gpu_;
    GpuBuffer output_gpu_;
    cudaStream_t stream_ = nullptr;
};
