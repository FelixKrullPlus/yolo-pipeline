"""NMS：一堆重叠的框里，只留分数最高的，去掉重复框。"""

from iou import iou


def nms(boxes, scores, threshold=0.5):
    """只处理同一个类别的框。

    boxes：每个框是 (x1, y1, x2, y2)；scores：每个框的置信度，顺序和 boxes 对应。
    返回一个列表：留下来的框的编号，按置信度从高到低。
    """
    # 还没处理的框的编号，按置信度从高到低排。
    # range(4) 是编号 0 1 2 3；key 告诉 sorted “按 scores[i] 比大小”；reverse=True 是从大到小。
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    keep = []
    while order:  # 列表不空就继续
        best = order[0]  # 剩下的框里，置信度最高的那个的编号
        # TODO 1：把 best 放进 keep

        # TODO 2：更新 order，只保留“不重复”的框。
        # 从 order[1:]（除 best 以外的）里，挑出和 best 的 IoU <= threshold 的编号。
        order = ...

    return keep


if __name__ == "__main__":
    # 就是手算的 A B C D，故意打乱顺序
    names = ["D", "B", "A", "C"]
    boxes = [
        (214, 165, 578, 449),
        (22, 161, 238, 481),
        (22, 164, 238, 484),
        (212, 165, 578, 485),
    ]
    scores = [0.64, 0.90, 0.94, 0.78]

    for t in (0.5, 0.9):
        print(f"门槛 {t}：留下", [names[i] for i in nms(boxes, scores, t)])
    print("应为：0.5 留下 A C；0.9 留下 A C D")
