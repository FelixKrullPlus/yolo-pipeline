"""用校准图片量出每层的范围，把 best.onnx 量化成 best_int8.onnx。用 dl 环境运行。"""

import random
from pathlib import Path

import cv2
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from run_onnx import MODEL, preprocess

PREPARED = "runs/wildlife/weights/best_prepared.onnx"
INT8 = "runs/wildlife/weights/best_int8.onnx"


class ImageReader(CalibrationDataReader):
    """一张一张地提供校准图片。量化工具会反复调用 get_next()，直到它返回 None。"""

    def __init__(self, paths):
        self.paths = iter(paths)  # iter：记住取到哪里了，next() 每次取下一个

    def get_next(self):
        path = next(self.paths, None)  # 取完了就得到 None
        if path is None:
            return None
        x = preprocess(cv2.imread(str(path)))[0]  # 前处理要和检测时完全一样
        return {"images": x}


if __name__ == "__main__":
    images = sorted(Path("data/african-wildlife/images/train").glob("*.jpg"))
    random.seed(0)  # 固定种子，每次抽到同一批
    # 从 images 里随机抽 100 张，返回一个新列表。
    chosen = random.sample(images, 100)
    print(f"训练集 {len(images)} 张，用来校准的 {len(chosen)} 张")
    if not chosen:
        raise SystemExit("还没有选校准图片")

    quant_pre_process(MODEL, PREPARED)  # 整理一下模型结构，方便量化
    quantize_static(
        PREPARED,
        INT8,
        ImageReader(chosen),
        op_types_to_quantize=["Conv"],  # 只量化卷积，其他层仍用小数
        per_channel=True,  # 卷积的每个输出通道各用一个权重 scale，误差更小
        activation_type=QuantType.QInt8,  # 中间结果用 int8
        weight_type=QuantType.QInt8,  # 权重用 int8
        extra_options={
            # 范围取成正负对称（例如 -2.54 到 2.54），TensorRT 只支持这种。
            "ActivationSymmetric": True,
            "WeightSymmetric": True,
            "QuantizeBias": False,  # 偏置（y = wx + b 的 b）仍用小数
        },
    )
    print("存到：", INT8)
