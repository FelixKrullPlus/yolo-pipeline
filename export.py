"""把训练好的模型从 .pt 导出成 ONNX。"""

from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("runs/wildlife/weights/best.pt")  # 验证集上分数最好的那一轮
    # 返回导出文件的路径（字符串）。
    path = model.export(format="onnx", imgsz=640)
    print("导出到：", path)
