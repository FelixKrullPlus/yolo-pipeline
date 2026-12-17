"""在全部验证图上，把自己写的前后处理和 ultralytics 逐框对比。两边用同一个 ONNX 文件。"""

from pathlib import Path

import cv2
import onnxruntime as ort
from ultralytics import YOLO

from iou import iou
from run_onnx import MODEL, detect

if __name__ == "__main__":
    session = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    reference = YOLO(MODEL, task="detect")

    images = sorted(Path("data/african-wildlife/images/val").glob("*.jpg"))
    total_ours = total_ref = matched = 0
    min_iou, max_conf_diff, max_pixel_diff = 1.0, 0.0, 0.0
    for path in images:
        img = cv2.imread(str(path))
        ours = detect(session, img, 0.25, 0.5)
        r = reference(img, conf=0.25, iou=0.5, device="cpu", verbose=False)[0]
        ref = [(int(b.cls), float(b.conf), tuple(b.xyxy[0].tolist())) for b in r.boxes]
        total_ours += len(ours)
        total_ref += len(ref)

        # 给每个参考框找同类别、IoU 最高、还没用过的自己的框；IoU 超过 0.9 才算对上。
        rest = list(ours)
        for k, conf, box in ref:
            same = [o for o in rest if o[0] == k]
            best = max(same, key=lambda o: iou(o[2], box), default=None)
            if best is None or iou(best[2], box) <= 0.9:
                print("没对上：", path.name, reference.names[k], round(conf, 3))
                continue
            rest.remove(best)
            matched += 1
            min_iou = min(min_iou, iou(best[2], box))
            max_conf_diff = max(max_conf_diff, abs(best[1] - conf))
            diff = max(abs(a - b) for a, b in zip(best[2], box))
            max_pixel_diff = max(max_pixel_diff, diff)

    print(f"图片 {len(images)} 张；框：自己 {total_ours}，ultralytics {total_ref}")
    print(f"对上 {matched} 个；其中最小 IoU {min_iou:.6f}")
    print(f"最大置信度差 {max_conf_diff:.6f}；最大坐标差 {max_pixel_diff:.4f} 像素")
