"""把 ONNX 变成 TensorRT 引擎。用 trt 环境运行。

用法：python build_engine.py fp32（或 fp16、int8；int8 要先运行 quantize.py）
"""

import argparse
import time

import tensorrt as trt  # pip 装的 tensorrt-cu12，不是 Python 自带的

WEIGHTS = "runs/wildlife/weights/"
parser = argparse.ArgumentParser()
parser.add_argument("kind", choices=["fp32", "fp16", "int8"])
kind = parser.parse_args().kind
ONNX = WEIGHTS + ("best_int8.onnx" if kind == "int8" else "best.onnx")
ENGINE = WEIGHTS + ("best.engine" if kind == "fp32" else f"best_{kind}.engine")

# Logger：负责打印信息。WARNING = 只打印警告和错误。
logger = trt.Logger(trt.Logger.WARNING)

# 1. Builder：构建器，相当于 g++。
builder = trt.Builder(logger)

# 2. network：TensorRT 自己的网络结构，刚创建时是空的，里面一层也没有。
network = builder.create_network()

# 3. OnnxParser：读 ONNX 的工具。parse() 把读到的每一层填进 network，
#    成功返回 True，失败返回 False。失败时它不会抛异常，所以要自己检查。
onnx_parser = trt.OnnxParser(network, logger)
with open(ONNX, "rb") as f:  # rb = 按二进制读
    ok = onnx_parser.parse(f.read())
if not ok:
    for i in range(onnx_parser.num_errors):
        print(onnx_parser.get_error(i))
    raise SystemExit("读 ONNX 失败")
print("network 里的层数：", network.num_layers)

# 4. config：构建选项，相当于 g++ 的 -O2、-Wall。
config = builder.create_builder_config()
if kind != "fp32":
    # 允许用小数计算的层改用 FP16。int8 时，没有量化的层也能因此变快。
    config.set_flag(trt.BuilderFlag.FP16)

# 5. 构建引擎：融合层，并在显卡上试跑不同的算法，所以比较慢。
print("开始构建……")
start = time.perf_counter()
# 调用 builder 的 build_serialized_network(网络, 选项)，结果存进 engine。
# 它返回引擎的二进制数据，失败时返回 None。
engine = builder.build_serialized_network(network, config)
print(f"用时 {time.perf_counter() - start:.1f} 秒")
if engine is None:
    raise SystemExit("构建失败")

# 6. 存成文件，以后直接读它，不用再构建。
with open(ENGINE, "wb") as f:  # wb = 按二进制写
    f.write(engine)
print("引擎存到：", ENGINE)
