"""用 TensorRT 引擎算一张图，和 ONNX Runtime 的作用一样。用 trt 环境运行。"""

import cupy as cp  # 用法和 numpy 几乎一样，但数组放在显存里
import cv2
import numpy as np
import tensorrt as trt

from letterbox import letterbox

#ENGINE = "runs/wildlife/weights/best.engine"
ENGINE = "runs/wildlife/weights/best_fp16.engine"
IMAGE = "data/african-wildlife/images/val/3 (234).jpg"

# 1. 读引擎文件，交给 Runtime 还原成引擎。这里不用再构建，所以很快。
runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
with open(ENGINE, "rb") as f:
    engine = runtime.deserialize_cuda_engine(f.read())
if engine is None:
    raise SystemExit("读引擎失败")

# 2. context：执行时用的工作区，存中间结果。引擎本身只是“程序”，不存数据。
context = engine.create_execution_context()

# 3. 前处理：和 run_onnx.py 的 preprocess 一样。
img = cv2.imread(IMAGE)
if img is None:
    raise SystemExit(f"读不到图片：{IMAGE}")
img, scale, left, top = letterbox(img, 640)
x = np.transpose(img[:, :, ::-1], (2, 0, 1))  # BGR → RGB，再把通道放到最前面
x = np.ascontiguousarray(np.float32(x)[None] / 255)  # (1, 3, 640, 640)

# 4. 输入从内存复制到显存；输出在显存里先留好位置。
x_gpu = cp.asarray(x)  # 内存 → 显存
out_gpu = cp.empty((1, 8, 8400), dtype=cp.float32)  # 只占位置，里面的数还没有意义

# 5. 告诉 TensorRT 输入在哪、结果写到哪。.data.ptr 是这块显存的地址。
context.set_tensor_address("images", x_gpu.data.ptr)
# 输出也一样：把输出 "output0" 的地址设成 out_gpu 的地址。
context.set_tensor_address("output0", out_gpu.data.ptr)
# 6. 开始算。stream 是显卡的任务队列。
#    async = 把任务放进队列就返回，不等它算完，所以要用 synchronize() 等。
stream = cp.cuda.Stream()
if not context.execute_async_v3(stream.ptr):
    raise SystemExit("执行失败")
stream.synchronize()

# 7. 结果从显存复制回内存，变成普通的 numpy 数组。
out = cp.asnumpy(out_gpu)
print("输出形状：", out.shape)
print("最高置信度：", out[0, 4:].max())  # 第 0 张图，第 4 行起是 4 个类别的分数
