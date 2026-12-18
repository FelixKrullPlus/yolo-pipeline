"""测 TensorRT 引擎算一张图要多久（只算网络，不含前后处理和搬数据）。用 trt 环境运行。

用法：python bench_trt.py fp32（或 fp16、int8）
"""

import argparse
import time

import cupy as cp
import numpy as np
import tensorrt as trt

parser = argparse.ArgumentParser()
parser.add_argument("kind", choices=["fp32", "fp16", "int8"])
kind = parser.parse_args().kind
name = "best.engine" if kind == "fp32" else f"best_{kind}.engine"
ENGINE = "runs/wildlife/weights/" + name

# 这一段和 run_trt.py 一样：读引擎、准备显存、设置地址。
runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
with open(ENGINE, "rb") as f:
    engine = runtime.deserialize_cuda_engine(f.read())
if engine is None:
    raise SystemExit("读引擎失败")
context = engine.create_execution_context()
# 只测速度，不看结果，所以用随机数当图片。
x_gpu = cp.asarray(np.random.rand(1, 3, 640, 640).astype(np.float32))
out_gpu = cp.empty((1, 8, 8400), dtype=cp.float32)
context.set_tensor_address("images", x_gpu.data.ptr)
context.set_tensor_address("output0", out_gpu.data.ptr)
stream = cp.cuda.Stream()
cp.cuda.Device().synchronize()  # 等上面的准备工作做完，不算进计时

# 连续算 120 次，每次的用时（毫秒）存进 times。
times = []
for _ in range(120):
    stream.synchronize()  # 先等上一张算完，保证计时开始时队列是空的
    start = time.perf_counter()
    context.execute_async_v3(stream.ptr)
    # 等显卡算完。不等的话，量到的只是“放进队列”的时间（约 0.3 ms）。
    stream.synchronize()
    times.append((time.perf_counter() - start) * 1000)  # 秒 → 毫秒
stream.synchronize()  # 退出前确保显卡上的任务都做完了

print(f"第 1 次：{times[0]:.2f} ms")
# 中位数：排序后正中间的数，不容易被偶尔特别慢的一次带偏。
print(f"后 100 次的中位数：{np.median(times[20:]):.2f} ms")
