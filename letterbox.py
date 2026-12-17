"""letterbox：等比缩小，空的地方补灰边，动物不变形。"""

import cv2


def letterbox(img, size=640):
    """返回 4 个值：size×size 的图、缩放倍数、左边灰边宽、上边灰边高。

    后三个是还原坐标时要用的。
    """
    height, width = img.shape[:2]

    # TODO 1：缩放倍数。宽和高各有一个倍数：size / width、size / height。
    # 两边都要放得进 size×size，应该取较大的还是较小的？
    scale = ...

    # TODO 2：缩小后的宽和高。像素个数必须是整数，用 round(...) 四舍五入。
    new_w = ...
    new_h = ...

    img = cv2.resize(img, (new_w, new_h))  # 注意 cv2 这里是（宽, 高）

    # 灰边平分到两边；总数是奇数时，右边和下边多 1 个像素。
    left = (size - new_w) // 2  # // 是除完只留整数部分
    top = (size - new_h) // 2
    right = size - new_w - left
    bottom = size - new_h - top

    # 在四周补边，返回补好的新图。114 是 YOLO 训练时用的灰色，这里保持一致。
    img = cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return img, scale, left, top


if __name__ == "__main__":
    img = cv2.imread("data/african-wildlife/images/val/3 (234).jpg")
    out, scale, left, top = letterbox(img)
    print("原图（高, 宽, 通道）：", img.shape)
    print("结果：", out.shape, " 倍数", scale, " 左", left, " 上", top)
    print("应为： (640, 640, 3)  倍数 0.64  左 0  上 140")
    cv2.imwrite("output/letterbox.jpg", out)
