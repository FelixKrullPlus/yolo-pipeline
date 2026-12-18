// 检测全部验证图，把框写进 boxes.txt，给 compare_cpp.py 对答案。
// 每行：图片名（用制表符隔开）类别 置信度 x1 y1 x2 y2
#include "detector.h"

#include <filesystem> // C++17：列出文件夹里的文件
#include <fstream>
#include <iomanip>
#include <iostream>

int main() {
    Engine engine("../runs/wildlife/weights/best_fp16.engine");
    std::ofstream out("boxes.txt");
    out << std::setprecision(9); // float 写 9 位有效数字，读回来不会变
    int images = 0, total = 0;
    for (const auto &entry :
         std::filesystem::directory_iterator("../data/african-wildlife/images/val")) {
        if (entry.path().extension() != ".jpg") {
            continue;
        }
        cv::Mat img = cv::imread(entry.path().string());
        for (const Box &b : detect(engine, img)) {
            out << entry.path().filename().string() << "\t" << b.cls << "\t" << b.conf
                << "\t" << b.x1 << "\t" << b.y1 << "\t" << b.x2 << "\t" << b.y2 << "\n";
            total++;
        }
        images++;
    }
    std::cout << "图片 " << images << " 张，框 " << total << " 个，存到 boxes.txt\n";
    return 0;
}
