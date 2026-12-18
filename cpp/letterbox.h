// letterbox：等比缩小，空的地方补灰边。来自 cpp-practice/33_letterbox。
#pragma once // 同一个文件里重复 include 时只算一次

#include <algorithm>
#include <opencv2/opencv.hpp>

// Python 版一次返回 4 个值；C++ 函数只能返回 1 个，所以打包成一个结构体
struct LetterboxResult {
    cv::Mat img;    // size×size 的图
    double scale;   // 缩放倍数
    int left;       // 左边灰边宽
    int top;        // 上边灰边高
};

inline LetterboxResult letterbox(const cv::Mat &img, int size) {
    // 1.0 * 让它按小数除；int 除以 int 会丢掉小数部分
    double scale = std::min(1.0 * size / img.cols, 1.0 * size / img.rows);

    int new_w = cvRound(img.cols * scale);   // cvRound：OpenCV 的四舍五入，返回 int
    int new_h = cvRound(img.rows * scale);

    cv::Mat resized;
    cv::resize(img, resized, cv::Size(new_w, new_h));

    int left = (size - new_w) / 2;   // int 除以 int，自动只留整数部分，相当于 Python 的 //
    int top = (size - new_h) / 2;
    int right = size - new_w - left;
    int bottom = size - new_h - top;

    // 四周补边，结果写进 out；Scalar 是（B, G, R）三个通道的颜色
    cv::Mat out;
    cv::copyMakeBorder(resized, out, top, bottom, left, right, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));
    return {out, scale, left, top};   // 按结构体里的顺序填 4 个成员
}
