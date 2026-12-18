"""在全部验证图上，逐框比较 FP32 引擎和另一个引擎。用 trt 环境运行。

用法：python compare_engines.py fp16    或    python compare_engines.py int8
"""

import argparse
from pathlib import Path

import cv2

from iou import iou
from run_onnx import NAMES, detect
from trt_session import TrtSession

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["fp16", "int8"])  # 和 FP32 比较的引擎
    kind = parser.parse_args().kind
    name = kind.upper()  # 打印时用的大写名字

    fp32 = TrtSession("runs/wildlife/weights/best.engine")
    other = TrtSession(f"runs/wildlife/weights/best_{kind}.engine")

    images = sorted(Path("data/african-wildlife/images/val").glob("*.jpg"))
    total_32 = total_other = matched = 0
    min_iou, max_conf_diff, max_pixel_diff = 1.0, 0.0, 0.0
    for path in images:
        img = cv2.imread(str(path))
        boxes_32 = detect(fp32, img)
        # 另一个引擎检测同一张图。
        boxes_other = detect(other, img)
        total_32 += len(boxes_32)
        total_other += len(boxes_other)

        # 下面和 compare.py 一样：给每个 FP32 的框找同类别、IoU 最高的框，
        # IoU 超过 0.9 才算对上。
        rest = list(boxes_other)
        for k, conf, box in boxes_32:
            same = [b for b in rest if b[0] == k]
            best = max(same, key=lambda b: iou(b[2], box), default=None)
            if best is None or iou(best[2], box) <= 0.9:
                print("没对上：", path.name, NAMES[k], round(conf, 3))
                continue
            rest.remove(best)
            matched += 1
            min_iou = min(min_iou, iou(best[2], box))
            max_conf_diff = max(max_conf_diff, abs(best[1] - conf))
            diff = max(abs(p - q) for p, q in zip(best[2], box))
            max_pixel_diff = max(max_pixel_diff, diff)
        for k, conf, box in rest:
            print(f"{name} 多出：", path.name, NAMES[k], round(conf, 3))

    print(f"图片 {len(images)} 张；框：FP32 {total_32}，{name} {total_other}")
    print(f"对上 {matched} 个；其中最小 IoU {min_iou:.4f}")
    print(f"最大置信度差 {max_conf_diff:.4f}；最大坐标差 {max_pixel_diff:.2f} 像素")
