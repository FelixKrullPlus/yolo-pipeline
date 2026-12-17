"""不用 ultralytics，只用 onnxruntime 检测一张图：前处理 → 网络 → 后处理。"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort  # 运行 .onnx 文件的库

from letterbox import letterbox
from nms import nms

NAMES = ["buffalo", "elephant", "rhino", "zebra"]
MODEL = "runs/wildlife/weights/best.onnx"


def preprocess(img):
    """img：cv2 读进来的图 (高, 宽, 3)，BGR，0–255 的整数。

    返回 (1, 3, 640, 640) 的输入，以及还原坐标要用的倍数、左灰边、上灰边。
    """
    img, scale, left, top = letterbox(img, 640)
    img = img[:, :, ::-1]  # BGR → RGB
    # (高, 宽, 通道) → (通道, 高, 宽)
    img = np.transpose(img, (2, 0, 1))
    # 0–255 的整数 → 0–1 的 float32
    img = np.float32(img) / 255
    # 最前面加一维，变成 (1, 3, 640, 640)
    img = np.expand_dims(img, axis=0)
    return np.ascontiguousarray(img), scale, left, top  # 在内存里排整齐，数值不变


def to_corners(box, scale, left, top, width, height):
    """box：640×640 图上的 (中心x, 中心y, 宽, 高)。返回原图上的 (x1, y1, x2, y2)。"""
    cx, cy, w, h = box
    # 从中心往两边各走一半，得到左上角和右下角。
    x1, x2 = cx - w / 2, cx + w / 2
    y1, y2 = cy - h / 2, cy + h / 2
    # 缩放后的宽高取过整，所以用取整后的大小算实际倍数，和 scale 差一点点。
    # 直接用 scale 的话，验证图上的框最多会偏约 1 个像素。
    scale_x = round(width * scale) / width
    scale_y = round(height * scale) / height
    # 倒着还原 letterbox：先减灰边，再除以倍数。
    x1, x2 = (x1 - left) / scale_x, (x2 - left) / scale_x
    y1, y2 = (y1 - top) / scale_y, (y2 - top) / scale_y
    # 框可能稍微超出图片，裁到图片范围内：x 在 0 到 width，y 在 0 到 height。
    x1, x2 = (min(max(x, 0), width) for x in (x1, x2))
    y1, y2 = (min(max(y, 0), height) for y in (y1, y2))
    return float(x1), float(y1), float(x2), float(y2)


def detect(session, img, conf_threshold=0.25, iou_threshold=0.5):
    """返回一个列表，每个元素是 (类别编号, 置信度, (x1, y1, x2, y2))。"""
    x, scale, left, top = preprocess(img)
    # run(要哪些输出, {输入的名字: 数据})；None = 全都要。返回列表，我们只有一个输出，取 [0]。
    out = session.run(None, {"images": x})[0]  # (1, 8, 8400)

    pred = out[0].T  # 去掉“1 张图”那一维，再转置：一行一个候选框 (8400, 8)
    scores = pred[:, 4:]  # 每行后 4 个数：4 个类别的分数
    conf = scores.max(axis=1)  # 每行最高的分 = 置信度
    cls = scores.argmax(axis=1)  # 最高分在第几个 = 类别编号

    keep = conf > conf_threshold
    pred, conf, cls = pred[keep], conf[keep], cls[keep]

    height, width = img.shape[:2]
    boxes = [to_corners(p[:4], scale, left, top, width, height) for p in pred]

    results = []
    for k in range(len(NAMES)):
        # 每个类别分开做 NMS：大象的框不应该删掉犀牛的框。
        ids = [i for i in range(len(boxes)) if cls[i] == k]
        for j in nms([boxes[i] for i in ids], [conf[i] for i in ids], iou_threshold):
            i = ids[j]  # j 是在这个类别里的编号，换回总的编号
            results.append((k, float(conf[i]), boxes[i]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "image", nargs="?", default="data/african-wildlife/images/val/3 (234).jpg"
    )
    args = parser.parse_args()

    # CPUExecutionProvider = 用 CPU 算。
    session = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    img = cv2.imread(args.image)
    if img is None:  # cv2.imread 读不到图时不报错，只返回 None
        raise SystemExit(f"读不到图片：{args.image}")

    print("类别       置信度    x1    y1    x2    y2")
    for k, conf, (x1, y1, x2, y2) in detect(session, img):
        print(f"{NAMES[k]:<10} {conf:.2f}  {x1:5.0f} {y1:5.0f} {x2:5.0f} {y2:5.0f}")
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, (0, 255, 0), 3)
        text = f"{NAMES[k]} {conf:.2f}"
        cv2.putText(img, text, (p1[0], p1[1] + 30), 0, 1, (0, 255, 0), 2)

    Path("output").mkdir(exist_ok=True)
    cv2.imwrite("output/onnx.jpg", img)
    print("画好框的图：output/onnx.jpg")
