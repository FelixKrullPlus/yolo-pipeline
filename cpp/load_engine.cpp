// 用 C++ 读 TensorRT 引擎，打印输入和输出的名字。
#include <NvInfer.h> // TensorRT

#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <vector>

// TensorRT 有消息要打印时，会调用这个类的 log()。
// “: public nvinfer1::ILogger” = 按 TensorRT 规定的样子来写这个类。
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kWARNING) { // 数字越小越严重：只打印警告和错误
            std::cerr << msg << "\n";
        }
    }
};

int main() {
    const char *path = "../runs/wildlife/weights/best_fp16.engine";

    // 1. 把整个引擎文件读进内存。binary = 按二进制读，相当于 Python 的 "rb"。
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "打不开：" << path << "\n";
        return 1;
    }
    // 从文件开头一直读到结尾，每个字节放进 vector。
    std::vector<char> data{std::istreambuf_iterator<char>(file),
                           std::istreambuf_iterator<char>()};
    std::cout << "引擎文件：" << data.size() << " 字节\n";

    // 2. 创建 Runtime。函数返回裸指针，用完要 delete，所以交给 unique_ptr 管。
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));

    // 3. 把内存里的字节还原成引擎。
    // data.data() 是首字节的地址，data.size() 是字节数。
    std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(data.data(), data.size()));
    if (!engine) {
        std::cerr << "读引擎失败\n";
        return 1;
    }

    // 4. 打印引擎的输入和输出。
    for (int i = 0; i < engine->getNbIOTensors(); i++) {
        std::cout << engine->getIOTensorName(i) << "\n";
    }
    return 0;
}
