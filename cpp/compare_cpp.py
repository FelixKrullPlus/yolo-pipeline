"""C++ 版和 Python 版用同一个 FP16 引擎，在全部验证图上逐框对比。用 trt 环境运行。

先运行 ./build/detect_all 生成 boxes.txt。
"""

import sys
from collections import defaultdict
from pathlib import Path

import cv2

here = Path(__file__).resolve().parent
repo = here.parent
sys.path.insert(0, str(repo))

from iou import iou
from run_onnx import detect
from trt_session import TrtSession

cpp = defaultdict(list)  # 图片名 → C++ 版的框
for line in open(here / "boxes.txt"):
    name, cls, *numbers = line.rstrip("\n").split("\t")
    conf, *box = map(float, numbers)
    cpp[name].append((int(cls), conf, tuple(box)))

session = TrtSession(str(repo / "runs/wildlife/weights/best_fp16.engine"))
total_py = matched = 0
max_conf_diff = max_pixel_diff = 0.0
images = sorted((repo / "data/african-wildlife/images/val").glob("*.jpg"))
for path in images:
    rest = list(cpp[path.name])
    for k, conf, box in detect(session, cv2.imread(str(path))):
        total_py += 1
        same = [b for b in rest if b[0] == k]
        best = max(same, key=lambda b: iou(b[2], box), default=None)
        if best is None or iou(best[2], box) <= 0.9:
            print("没对上：", path.name, k, round(conf, 3))
            continue
        rest.remove(best)
        matched += 1
        max_conf_diff = max(max_conf_diff, abs(best[1] - conf))
        max_pixel_diff = max(max_pixel_diff, *(abs(p - q) for p, q in zip(best[2], box)))

total_cpp = sum(len(v) for v in cpp.values())
print(f"图片 {len(images)} 张；框：Python {total_py}，C++ {total_cpp}，对上 {matched}")
print(f"最大置信度差 {max_conf_diff:.6f}；最大坐标差 {max_pixel_diff:.4f} 像素")
