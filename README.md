# yolo-pipeline：自己写 YOLOv8 的前后处理

微调 YOLOv8n 识别 4 种非洲动物，导出 ONNX，再**不依赖 PyTorch 和 ultralytics**，只用 onnxruntime、NumPy 和 OpenCV 完成检测。letterbox、IoU、NMS 和坐标还原都是自己写的，并和 ultralytics 逐框对比。

这是我学习端侧部署的练习项目，之后会改写成 C++，用到 TensorRT 和 RK3588 上。

## 结果

### 和 ultralytics 逐框对比

两边用同一个 ONNX 文件，在 220 张验证图上检测（置信度 > 0.25，NMS 的 IoU 门槛 0.5，CPU 推理）：

| | 自己写的 | ultralytics |
|---|---|---|
| 框的总数 | 389 | 389 |
| 对上的框 | 389（全部） | |
| 最大置信度差 | 0.000000 | |
| 最大坐标差 | 0.0000 像素 | |

**中间出现过的差异**：第一版坐标最大差 0.97 像素。原因是 letterbox 缩放后的宽高会四舍五入成整数，实际倍数和算出来的 `scale` 有一点点差别；改用取整后的实际倍数还原坐标，就完全一致了。

### 训练

在 COCO 预训练的 YOLOv8n 上微调 20 轮，640×640，验证集 220 张图：

| 类别 | 精确率 | 召回率 | mAP50 | mAP50-95 |
|---|---|---|---|---|
| 全部 | 0.944 | 0.885 | 0.943 | 0.768 |
| buffalo 水牛 | 0.970 | 0.830 | 0.929 | 0.743 |
| elephant 大象 | 0.908 | 0.881 | 0.937 | 0.754 |
| rhino 犀牛 | 0.940 | 0.914 | 0.949 | 0.792 |
| zebra 斑马 | 0.957 | 0.913 | 0.957 | 0.781 |

## 流程

```text
原图
→ letterbox：等比缩小，补灰边到 640×640
→ BGR→RGB，通道放最前，除以 255        (1, 3, 640, 640)
→ ONNX 网络                            (1, 8, 8400)
→ 丢掉置信度 ≤ 0.25 的候选框
→ 中心点+宽高 → 两个角，减灰边，除以倍数，裁到图片范围内
→ 每个类别分别做 NMS
→ 原图上的框
```

输出的 `8` = 4 个位置数（中心 x、中心 y、宽、高）+ 4 个类别分数；`8400` = 80×80 + 40×40 + 20×20 个格子，每格一个候选框。

## 运行

需要 Python 3.10、ultralytics、onnx、onnxslim、onnxruntime 和 opencv-python。先下载数据集（约 100 MB）：

```bash
mkdir -p data/african-wildlife
curl -L -o data/aw.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/african-wildlife.zip
unzip -q data/aw.zip -d data/african-wildlife
```

```bash
python train.py            # 微调 20 轮，RTX 3060 笔记本显卡约几分钟
python export.py           # 导出 ONNX
python run_onnx.py 图片路径  # 检测一张图，结果存到 output/onnx.jpg
python compare.py          # 在验证集上和 ultralytics 逐框对比
```

| 文件 | 内容 |
|---|---|
| `letterbox.py` | 等比缩放并补灰边 |
| `iou.py` | 两个框的交并比 |
| `nms.py` | 去掉重复框 |
| `run_onnx.py` | 完整的前处理、推理、后处理 |
| `compare.py` | 和 ultralytics 逐框对比 |
| `train.py`、`export.py` | 训练和导出 |
| `detect.py` | 直接用 ultralytics 检测一张图，作为入门示例 |

## 局限

- NMS 用 Python 循环写成，重在看懂原理，没有优化速度，也没有测过耗时。
- 只验证了前后处理和 ultralytics 一致；模型没有在单独的测试集上打分。
- 一次只处理一张图。

## 来源

- 数据集：[African Wildlife](https://docs.ultralytics.com/datasets/detect/african-wildlife)，Ultralytics 整理，CC BY 4.0
- 训练、导出和参考结果：[ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0），示例图 `images/bus.jpg` 也来自它
