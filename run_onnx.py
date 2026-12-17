"""不用 ultralytics，只用 onnxruntime 跑一张图，看清网络真正的输入和输出。"""

from pathlib import Path

import cv2  # opencv-python，读图和缩放
import numpy as np
import onnxruntime as ort  # 运行 .onnx 文件的库

from nms import nms

NAMES = ["buffalo", "elephant", "rhino", "zebra"]


def preprocess(img):
    """img：cv2 读进来的图 (高, 宽, 3)，BGR，0–255 的整数。返回 (1, 3, 640, 640)。"""
    # 先直接压成 640×640，动物会有点变形；以后换成 letterbox。
    img = cv2.resize(img, (640, 640))
    img = img[:, :, ::-1]  # BGR → RGB
    # (高, 宽, 通道) → (通道, 高, 宽)
    img = np.transpose(img, (2, 0, 1))
    # 0–255 的整数 → 0–1 的 float32
    img = np.float32(img) / 255
    # 最前面加一维，变成 (1, 3, 640, 640)
    img = np.expand_dims(img, axis=0)
    return np.ascontiguousarray(img)  # 在内存里排整齐，数值不变


def to_corners(box, width, height):
    """box：640×640 图上的 (中心x, 中心y, 宽, 高)。返回原图上的 (x1, y1, x2, y2)。"""
    cx, cy, w, h = box
    # 从中心往两边各走一半，得到左上角和右下角。
    x1, x2 = cx - w / 2, cx + w / 2
    y1, y2 = cy - h / 2, cy + h / 2
    # 从 640×640 换回原图大小。两个方向压缩的比例不同，要分开乘。
    sx, sy = width / 640, height / 640
    return x1 * sx, y1 * sy, x2 * sx, y2 * sy


if __name__ == "__main__":
    # 读模型。CPUExecutionProvider = 用 CPU 算。
    session = ort.InferenceSession(
        "runs/wildlife/weights/best.onnx", providers=["CPUExecutionProvider"]
    )

    img = cv2.imread("data/african-wildlife/images/val/3 (234).jpg")
    x = preprocess(img)
    print("输入：", x.shape, x.dtype, f"最小 {x.min():.2f} 最大 {x.max():.2f}")

    # run(要哪些输出, {输入的名字: 数据})；None = 全都要。返回列表，我们只有一个输出，取 [0]。
    # "images" 是导出时定好的输入名。
    out = session.run(None, {"images": x})[0]
    print("输出：", out.shape)

    pred = out[0].T  # 去掉“1 张图”那一维，再转置：一行一个候选框 (8400, 8)
    scores = pred[:, 4:]  # 每行后 4 个数：4 个类别的分数
    conf = scores.max(axis=1)  # 每行最高的分 = 置信度
    cls = scores.argmax(axis=1)  # 最高分在第几个 = 类别编号

    keep = conf > 0.25
    pred, conf, cls = pred[keep], conf[keep], cls[keep]
    print(f"\n置信度超过 0.25 的候选框：{len(pred)} 个")

    height, width = img.shape[:2]  # 原图大小
    boxes = [to_corners(p[:4], width, height) for p in pred]

    print("NMS 以后：\n类别       置信度    x1    y1    x2    y2")
    for k in range(len(NAMES)):
        # 每个类别分开做 NMS：大象的框不应该删掉犀牛的框。
        ids = [i for i in range(len(boxes)) if cls[i] == k]
        for j in nms([boxes[i] for i in ids], [conf[i] for i in ids], 0.5):
            i = ids[j]  # j 是在这个类别里的编号，换回总的编号
            x1, y1, x2, y2 = boxes[i]
            print(f"{NAMES[k]:<10} {conf[i]:.2f}  {x1:5.0f} {y1:5.0f} {x2:5.0f} {y2:5.0f}")
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(img, p1, p2, (0, 255, 0), 3)
            text = f"{NAMES[k]} {conf[i]:.2f}"
            cv2.putText(img, text, (p1[0], p1[1] + 30), 0, 1, (0, 255, 0), 2)

    Path("output").mkdir(exist_ok=True)
    cv2.imwrite("output/onnx.jpg", img)
    print("\n画好框的图：output/onnx.jpg")
