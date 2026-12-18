// 从引擎的输出里挑出置信度超过 0.25 的候选框。输入是 infer 存好的 output.bin。
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

const int NUM_BOXES = 8400; // 每行 8400 个数，一个候选框一列
const int NUM_CLASSES = 4;
const std::vector<std::string> NAMES = {"buffalo", "elephant", "rhino", "zebra"};

// 一个候选框。位置是 640×640 图上的中心和宽高，还没有还原到原图。
struct Candidate {
    int cls;    // 类别编号
    float conf; // 置信度
    float cx, cy, w, h;
};

std::vector<Candidate> decode(const std::vector<float> &output, float threshold) {
    std::vector<Candidate> result;
    for (int i = 0; i < NUM_BOXES; i++) { // 第 i 个候选框
        // 找 4 个分数里最高的：conf 记最高分，cls 记它是第几种动物。
        float conf = 0;
        int cls = 0;
        for (int k = 0; k < NUM_CLASSES; k++) {
            // 第 k 种动物的分数在第 4 + k 行、第 i 个。
            float score = output[(4+k)*NUM_BOXES+i];
            if (score > conf) {
                conf = score;
                cls = k;
            }
        }
        if (conf > threshold) {
            // 前 4 行是位置，也是同样的算法：行号 × 8400 + i。
            result.push_back({cls, conf, output[0 * NUM_BOXES + i],
                              output[1 * NUM_BOXES + i], output[2 * NUM_BOXES + i],
                              output[3 * NUM_BOXES + i]});
        }
    }
    return result;
}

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
