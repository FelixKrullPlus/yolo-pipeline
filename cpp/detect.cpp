// 完整的 C++ 检测程序：读图 → 前处理 → 推理 → 后处理 → 画框。
// 用法（在 cpp 文件夹里）：./build/detect 图片路径
#include "detector.h"

#include <iostream>
#include <vector>

int main(int argc, char *argv[]) {
    if (argc != 2) {
        std::cerr << "用法：" << argv[0] << " 图片路径\n";
        return 1;
    }
    cv::Mat img = cv::imread(argv[1]);
    if (img.empty()) {
        std::cerr << "读不到图片：" << argv[1] << "\n";
        return 1;
    }

    Engine engine("../runs/wildlife/weights/best_fp16.engine");
    std::vector<Box> boxes = detect(engine, img);

    std::cout << "检测到 " << boxes.size() << " 个\n";
    for (const Box &b : boxes) {
        std::cout << NAMES[b.cls] << " " << b.conf << "  (" << b.x1 << ", " << b.y1
                  << ") (" << b.x2 << ", " << b.y2 << ")\n";
        cv::rectangle(img, cv::Point(b.x1, b.y1), cv::Point(b.x2, b.y2),
                      cv::Scalar(0, 255, 0), 3);
        cv::putText(img, NAMES[b.cls], cv::Point(b.x1, b.y1 + 30),
                    cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 255, 0), 2);
    }
    cv::imwrite("result.jpg", img);
    std::cout << "画好框的图：cpp/result.jpg\n";
    return 0;
}
