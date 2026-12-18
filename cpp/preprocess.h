// 前处理：把 letterbox 后的图片变成引擎要的一串小数。
#pragma once

#include "letterbox.h"

#include <vector>

// 把 OpenCV 的图片（一个像素接一个像素，BGR）变成引擎要的排列
// （一个颜色接一个颜色，RGB），每个数再除以 255。
inline std::vector<float> to_input(const cv::Mat &img) {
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
