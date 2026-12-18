// 后处理：从引擎的输出里挑出框，再还原到原图。
#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

inline const int NUM_BOXES = 8400; // 每行 8400 个数，一个候选框一列
inline const int NUM_CLASSES = 4;
inline const std::vector<std::string> NAMES = {"buffalo", "elephant", "rhino", "zebra"};

// 一个候选框。位置是 640×640 图上的中心和宽高，还没有还原到原图。
struct Candidate {
    int cls;    // 类别编号
    float conf; // 置信度
    float cx, cy, w, h;
};

inline std::vector<Candidate> decode(const std::vector<float> &output, float threshold) {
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

// 原图上的一个框：左上角 (x1, y1)，右下角 (x2, y2)。
struct Box {
    int cls;
    float conf;
    float x1, y1, x2, y2;
};

// c 是 640×640 图上的候选框；scale、left、top 是 letterbox 返回的；
// width、height 是原图的宽和高。
inline Box to_corners(const Candidate &c, double scale, int left, int top, int width,
                      int height) {
    // 缩放后的宽高取过整，实际倍数和 scale 差一点点，所以用取整后的大小重新算。
    double scale_x = std::lrint(width * scale) / (double)width; // lrint：四舍五入成整数
    double scale_y = std::lrint(height * scale) / (double)height;

    // 中心往两边各走一半 → 减灰边 → 除以倍数
    double x1 = (c.cx - c.w / 2 - left) / scale_x;
    double x2 = (c.cx + c.w / 2 - left) / scale_x;
    double y1 = (c.cy - c.h /2 - top) / scale_y;
    double y2 = (c.cy + c.h /2 - top) / scale_y;

    // 框可能稍微超出图片，裁到图片范围内。
    // std::clamp(数, 最小, 最大)：小于最小就变成最小，大于最大就变成最大。
    return {c.cls,
            c.conf,
            (float)std::clamp(x1, 0.0, (double)width),
            (float)std::clamp(y1, 0.0, (double)height),
            (float)std::clamp(x2, 0.0, (double)width),
            (float)std::clamp(y2, 0.0, (double)height)};
}
