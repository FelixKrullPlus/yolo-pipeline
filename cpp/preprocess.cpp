// 把图片变成引擎要的一串小数，再和 Python 存的 input.bin 对答案。
#include "letterbox.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>

// 把 OpenCV 的图片（一个像素接一个像素，BGR）变成引擎要的排列
// （一个颜色接一个颜色，RGB），每个数再除以 255。
std::vector<float> to_input(const cv::Mat &img) {
    std::vector<float> out;
    out.reserve(3 * img.rows * img.cols); // 提前留好位置，避免反复扩容
    for (int c = 0; c < 3; c++) { // 引擎要的颜色顺序：c = 0 是 R，1 是 G，2 是 B
        for (int row = 0; row < img.rows; row++) {
            for (int col = 0; col < img.cols; col++) {
                // 这个像素的三个数：pixel[0] 是 B，pixel[1] 是 G，pixel[2] 是 R。
                // Vec3b = 3 个 unsigned char（0–255）。
                const cv::Vec3b &pixel = img.at<cv::Vec3b>(row, col);
                // c = 0、1、2 时分别取 pixel[2]、[1]、[0]，也就是 R、G、B。
                out.push_back(pixel[2-c] / 255.0f);
            }
        }
    }
    return out;
}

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
