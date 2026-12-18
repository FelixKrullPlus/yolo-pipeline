// 分段计时：前处理、推理、后处理各要多少毫秒。
#include "detector.h"

#include <algorithm>
#include <chrono> // C++ 自带的计时工具
#include <iostream>
#include <vector>

// 现在的时间，单位毫秒。相当于 Python 的 time.perf_counter() * 1000。
double now_ms() {
    auto t = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double, std::milli>(t).count();
}

// 中位数：排序后正中间的数。
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    cv::Mat img = cv::imread("../data/african-wildlife/images/val/3 (234).jpg");
    if (img.empty()) {
        std::cerr << "读不到图片\n";
        return 1;
    }
    Engine engine("../runs/wildlife/weights/best_fp16.engine");

    std::vector<double> pre, infer, post; // 每一圈三段各自的用时
    for (int i = 0; i < 120; i++) {
        double t0 = now_ms();
        LetterboxResult lb = letterbox(img, 640);
        std::vector<float> input = to_input(lb.img);
        double t1 = now_ms();
        std::vector<float> output = engine.run(input); // 包括搬进、搬出显存
        double t2 = now_ms();
        std::vector<Box> boxes = postprocess(output, lb, img.cols, img.rows);
        double t3 = now_ms();

        if (i < 20) {
            continue; // 前 20 圈是预热，不记录
        }
        // 每一段的用时 = 结束时间 - 开始时间
        pre.push_back(t1 - t0);
        infer.push_back(t2 - t1);
        post.push_back(t3 - t2);
    }
    if (infer.empty() || post.empty()) {
        std::cerr << "infer 和 post 还是空的，先完成 TODO\n";
        return 1;
    }

    std::cout << "前处理 " << median(pre) << " ms\n";
    std::cout << "推理   " << median(infer) << " ms\n";
    std::cout << "后处理 " << median(post) << " ms\n";
    std::cout << "合计   " << median(pre) + median(infer) + median(post) << " ms\n";
    return 0;
}
