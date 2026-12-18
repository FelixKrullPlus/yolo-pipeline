// IoU 和 NMS。来自 cpp-practice/31_nms，已和 Python 版对过答案。
#pragma once

#include "postprocess.h" // Box

#include <algorithm>
#include <vector>

// 交并比：重叠面积 / 合起来的面积
inline float iou(const Box &a, const Box &b) {
    float w = std::min(a.x2, b.x2) - std::max(a.x1, b.x1);
    float h = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);
    if (w <= 0 || h <= 0) {
        return 0.0f; // 没有重叠
    }
    float inter = w * h;
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (area_a + area_b - inter);
}

// 留下分数最高的，删掉和它重叠太多的，重复到没有框为止。
inline std::vector<Box> nms(std::vector<Box> boxes, float threshold) {
    std::sort(boxes.begin(), boxes.end(),
              [](const Box &a, const Box &b) { return a.conf > b.conf; });
    std::vector<Box> keep;
    while (!boxes.empty()) {
        Box best = boxes[0];
        keep.push_back(best);
        boxes.erase(boxes.begin());
        auto new_end =
            std::remove_if(boxes.begin(), boxes.end(), [best, threshold](const Box &b) {
                return iou(best, b) > threshold;
            });
        boxes.erase(new_end, boxes.end());
    }
    return keep;
}
