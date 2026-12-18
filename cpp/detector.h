// 把各个零件接起来：前处理 → 推理 → 后处理。
#pragma once

#include "engine.h"
#include "nms.h"
#include "postprocess.h"
#include "preprocess.h"

#include <map>
#include <vector>

// 后处理：引擎的输出 → 原图上的框。lb 是 letterbox 的结果，width、height 是原图大小。
inline std::vector<Box> postprocess(const std::vector<float> &output,
                                    const LetterboxResult &lb, int width, int height) {
    // 挑出候选框，还原到原图，按类别分组
    std::map<int, std::vector<Box>> groups; // 类别编号 → 这一类的所有框
    for (const Candidate &c : decode(output, 0.25f)) {
        Box box = to_corners(c, lb.scale, lb.left, lb.top, width, height);
        groups[box.cls].push_back(box);
    }

    // 每一类分开做 NMS，留下的都放进 result
    std::vector<Box> result;
    for (const auto &item : groups) { // item.first 是类别编号，item.second 是这一类的框
        // NMS：每一堆重叠的框只留置信度最高的。IoU 超过 0.5 就算重叠。
        for (const Box &box : nms(item.second, 0.5f)) {
            result.push_back(box);
        }
    }
    return result;
}

inline std::vector<Box> detect(Engine &engine, const cv::Mat &img) {
    LetterboxResult lb = letterbox(img, 640);
    std::vector<float> input = to_input(lb.img);
    std::vector<float> output = engine.run(input);
    return postprocess(output, lb, img.cols, img.rows);
}
