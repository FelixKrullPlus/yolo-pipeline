// 从引擎的输出里挑出置信度超过 0.25 的候选框。输入是 infer 存好的 output.bin。
#include "postprocess.h"

#include <fstream>
#include <iostream>
#include <vector>

int main() {
    std::vector<float> output(8 * NUM_BOXES);
    std::ifstream file("output.bin", std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(output.data()),
                   output.size() * sizeof(float))) {
        std::cerr << "output.bin 不对，先运行 ./build/infer\n";
        return 1;
    }

    std::vector<Candidate> found = decode(output, 0.25f);
    std::cout << "8400 个里留下 " << found.size() << " 个\n";
    for (const Candidate &c : found) {
        std::cout << NAMES[c.cls] << " " << c.conf << "  中心 (" << c.cx << ", " << c.cy
                  << ") 宽 " << c.w << " 高 " << c.h << "\n";
    }
    return 0;
}
