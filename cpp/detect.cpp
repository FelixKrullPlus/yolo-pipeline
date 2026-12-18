// 完整的 C++ 检测程序：读图 → 前处理 → 推理 → 后处理 → 画框。
// 用法（在 cpp 文件夹里）：./build/detect 图片路径
#include "engine.h"
#include "nms.h"
#include "postprocess.h"
#include "preprocess.h"

#include <iostream>
#include <map>
#include <vector>

std::vector<Box> detect(Engine &engine, const cv::Mat &img) {
    // 1. 前处理
    LetterboxResult lb = letterbox(img, 640);
    std::vector<float> input = to_input(lb.img);

    // 2. 推理
    std::vector<float> output = engine.run(input);

    // 3. 后处理：挑出候选框，还原到原图，按类别分组
    std::map<int, std::vector<Box>> groups; // 类别编号 → 这一类的所有框
    for (const Candidate &c : decode(output, 0.25f)) {
        Box box = to_corners(c, lb.scale, lb.left, lb.top, img.cols, img.rows);
        groups[box.cls].push_back(box);
    }

    // 4. 每一类分开做 NMS，留下的都放进 result
    std::vector<Box> result;
    for (const auto &item : groups) { // item.first 是类别编号，item.second 是这一类的框
        // NMS：每一堆重叠的框只留置信度最高的。IoU 超过 0.5 就算重叠。
        for (const Box &box : nms(item.second, 0.5f)) {
            result.push_back(box);
        }
    }
    return result;
}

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
