"""把一张图做完前处理，存成 input.bin，给 C++ 程序当输入。用 trt 或 dl 环境运行。"""

import sys
from pathlib import Path

import cv2

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))  # 让 import 找得到上一级文件夹里的 run_onnx.py

from run_onnx import preprocess

img = cv2.imread(str(here.parent / "data/african-wildlife/images/val/3 (234).jpg"))
x = preprocess(img)[0]
x.tofile(here / "input.bin")  # 只存数字本身，不存形状
print("形状：", x.shape, "类型：", x.dtype, "字节数：", x.nbytes)
