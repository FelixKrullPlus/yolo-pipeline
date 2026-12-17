"""在 African Wildlife（4 种动物）上训练 YOLOv8n。"""

import argparse
from pathlib import Path

from ultralytics import YOLO

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--name", default="wildlife")
    args = parser.parse_args()

    # 不从随机的 w 开始，而是接着已经在 COCO（80 类日常物体）上训练好的 w 继续训练。
    # 它已经会找边缘、形状，所以一千张图、几分钟就够。这叫微调（fine-tuning）。
    model = YOLO("yolov8n.pt")

    # 以前手写的 forward、算损失、backward、step、zero_grad 循环，都在 train() 里面。
    model.train(
        data="wildlife.yaml",
        epochs=args.epochs,
        imgsz=640,  # 图片等比缩放到长边 640 再送进网络
        batch=16,  # 每批 16 张
        seed=0,
        project=str(Path("runs").resolve()),  # 结果存到 runs/<name>/
        name=args.name,
        exist_ok=True,  # 同名就覆盖；不写的话会另建 wildlife2、wildlife3
    )
