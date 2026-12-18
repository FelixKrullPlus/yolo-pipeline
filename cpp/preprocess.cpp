// 把图片变成引擎要的一串小数，再和 Python 存的 input.bin 对答案。
#include "preprocess.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>

int main() {
    // 1. 你手算过的 3 个像素（1 行 3 列）。
    cv::Mat tiny(1, 3, CV_8UC3); // CV_8UC3：每个像素 3 个 0–255 的数
    tiny.at<cv::Vec3b>(0, 0) = {1, 2, 3};
    tiny.at<cv::Vec3b>(0, 1) = {4, 5, 6};
    tiny.at<cv::Vec3b>(0, 2) = {7, 8, 9};
    std::cout << "3 个像素：";
    for (float v : to_input(tiny)) {
        std::cout << std::round(v * 255) << " "; // 乘回 255，方便看
    }
    std::cout << "\n应为：    3 6 9 2 5 8 1 4 7\n";

    // 2. 真实的图片。
    cv::Mat img = cv::imread("../data/african-wildlife/images/val/3 (234).jpg");
    if (img.empty()) {
        std::cerr << "读不到图片\n";
        return 1;
    }
    std::vector<float> ours = to_input(letterbox(img, 640).img);

    // 读 Python 的答案，直接放进 float 的 vector。
    std::vector<float> answer(3 * 640 * 640);
    std::ifstream file("input.bin", std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(answer.data()),
                   answer.size() * sizeof(float))) {
        std::cerr << "input.bin 不对，先运行 dump_input.py\n";
        return 1;
    }

    // 逐个比较，记下最大的差。
    float max_diff = 0;
    for (size_t i = 0; i < ours.size(); i++) {
        max_diff = std::max(max_diff, std::abs(ours[i] - answer[i]));
    }
    std::cout << "真实图片：" << ours.size() << " 个数，和 Python 最大差 " << max_diff
              << "\n";
    return 0;
}
