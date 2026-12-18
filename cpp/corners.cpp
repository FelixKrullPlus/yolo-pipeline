// 检查坐标还原：先用手算过的例子，再用真实的框。
#include "postprocess.h"

#include <iostream>

void print(const Box &b) {
    std::cout << b.x1 << " " << b.y1 << " " << b.x2 << " " << b.y2 << "\n";
}

int main() {
    // 你手算的题：原图 1280×720，中心 (200, 240)，宽 80，高 100。
    Candidate hand = {0, 0.9f, 200, 240, 80, 100};
    std::cout << "手算的框：";
    print(to_corners(hand, 0.5, 0, 140, 1280, 720));
    std::cout << "应为：    320 100 480 300\n";

    // 真实图片（原图 1000×562）里置信度最高的大象。
    Candidate elephant = {1, 0.915508f, 130.875f, 323.5f, 219.5f, 183.25f};
    std::cout << "大象的框：";
    print(to_corners(elephant, 0.64, 0, 140, 1000, 562));
    std::cout << "Python：  33.0078 143.427 375.977 429.501\n";
    return 0;
}
