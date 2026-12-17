"""不用 ultralytics，只用 onnxruntime 跑一张图，看清网络真正的输入和输出。"""

import cv2  # opencv-python，读图和缩放
import numpy as np
import onnxruntime as ort  # 运行 .onnx 文件的库

NAMES = ["buffalo", "elephant", "rhino", "zebra"]


def preprocess(img):
    """img：cv2 读进来的图 (高, 宽, 3)，BGR，0–255 的整数。返回 (1, 3, 640, 640)。"""
    # 先直接压成 640×640，动物会有点变形；以后换成 letterbox。
    img = cv2.resize(img, (640, 640))
    # TODO 1：BGR 换成 RGB（把最后一维倒过来）
    img = img[:,:,::-1]
    # TODO 2：(高, 宽, 通道) 换成 (通道, 高, 宽)
    img = np.array(img)
    img = np.transpose(img,(2,0,1))
    # TODO 3：换成 float32，再除以 255，变成 0–1 的小数
    img = np.float32(img) / 255
    # TODO 4：最前面加一维，变成 (1, 3, 640, 640)
    img = np.expand_dims(img,axis=[0])
    return np.ascontiguousarray(img)  # 在内存里排整齐，数值不变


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
    print(f"\n{len(pred)} 个候选框里，置信度超过 0.25 的有 {keep.sum()} 个：")
    print("类别       置信度   中心x 中心y   宽    高")
    for (cx, cy, w, h), c, k in zip(pred[keep, :4], conf[keep], cls[keep]):
        print(f"{NAMES[k]:<10} {c:.2f}   {cx:5.0f} {cy:5.0f} {w:5.0f} {h:5.0f}")
