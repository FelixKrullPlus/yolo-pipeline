"""用训练好的 YOLOv8n 检测一张图，打印每个框，并存一张画好框的图。"""

from pathlib import Path

from ultralytics import YOLO  # pip 安装的库，dl 环境里已经有

# yolov8n：YOLO 第 8 代，n = nano，最小的一档。
# .pt 是 PyTorch 存下来的 w 和 b；本地没有时会自动下载（约 6 MB）。
model = YOLO("yolov8n.pt")

# 返回一个列表，一张图对应一个 Results；只给了一张图，所以取 [0]。
result = model("images/bus.jpg", verbose=False)[0]

height, width = result.orig_shape
print(f"图片大小：宽 {width}，高 {height}")
print(f"能认出的类别：{len(result.names)} 种")
print(f"找到的框：{len(result.boxes)} 个\n")

print("类别         置信度   x1    y1    x2    y2")
for box in result.boxes:
    name = result.names[int(box.cls)]  # box.cls 是类别编号，names 把编号换成名字
    conf = float(box.conf)  # 置信度，0 到 1
    x1, y1, x2, y2 = box.xyxy[0].tolist()  # 左上角 (x1, y1)，右下角 (x2, y2)
    print(f"{name:<12} {conf:.2f}  {x1:5.0f} {y1:5.0f} {x2:5.0f} {y2:5.0f}")

Path("output").mkdir(exist_ok=True)
result.save("output/bus.jpg")
print("\n画好框的图：output/bus.jpg")
