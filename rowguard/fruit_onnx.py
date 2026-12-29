"""Optional OpenCV DNN adapter for decoded YOLOv8 / YOLO11 detection heads (no built-in NMS)."""

from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np


def decode(output, classes, side, shape, threshold):
    h, w = shape[:2]
    ratio = min(side / w, side / h)
    top = (side - round(h * ratio)) // 2
    left = (side - round(w * ratio)) // 2
    arr = np.asarray(output)
    if arr.ndim != 3 or arr.shape[0] != 1 or arr.shape[1] != 4 + classes:
        raise ValueError(f"Expected YOLO detection output [1,{4+classes},N], got {arr.shape}")
    boxes = []
    scores = []
    # 大模型每帧有上万候选。先矢量化筛分，再把少数保留框映射回原图。
    rows = arr[0].T
    probabilities = rows[:, 4:].max(axis=1)
    good = (probabilities >= threshold) & np.isfinite(rows).all(axis=1)
    for row, conf in zip(rows[good], probabilities[good]):
        score = float(conf)
        if score > 1:
            raise ValueError("Expected class probabilities, not logits")
        x, y, bw, bh = map(float, row[:4])
        x0 = max(0, round((x - bw / 2 - left) / ratio))
        x1 = min(w, round((x + bw / 2 - left) / ratio))
        y0 = max(0, round((y - bh / 2 - top) / ratio))
        y1 = min(h, round((y + bh / 2 - top) / ratio))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        boxes.append([x0, y0, x1 - x0, y1 - y0])
        scores.append(score)
    # 多个成熟度输出也视作同一种物体。颜色统一用原始果面重新投票。
    if not boxes:
        return []
    keep = cv.dnn.NMSBoxes(boxes, scores, threshold, 0.45)
    results = []
    for j in np.asarray(keep).reshape(-1):
        x, y, bw, bh = boxes[j]
        results.append(dict(x1=x, y1=y, x2=x + bw, y2=y + bh, score=scores[j]))
    return results


class TomatoONNX:
    """Supply a local model whose categories all describe tomato fruit."""

    kind = "onnx"

    def __init__(self, path, classes=1, side=640, threshold=0.25):
        if not 0 < threshold < 1 or classes < 1 or not 128 <= side <= 4096 or side % 32:
            raise ValueError("Invalid ONNX input size, class count or confidence")
        raw = np.fromfile(path, dtype=np.uint8)
        self.config = dict(
            name=Path(path).name,
            sha256=sha256(raw).hexdigest(),
            classes=classes,
            input_size=side,
            threshold=threshold,
            nms_iou=0.45,
        )
        self.model = cv.dnn.readNetFromONNX(raw)
        self.side = side
        self.classes = classes
        self.threshold = threshold

    def __call__(self, image):
        h, w = image.shape[:2]
        side = self.side
        ratio = min(side / w, side / h)
        a, b = round(w * ratio), round(h * ratio)
        x, y = (side - a) // 2, (side - b) // 2
        canvas = np.full((side, side, 3), 114, "u1")
        canvas[y : y + b, x : x + a] = cv.resize(image, (a, b))
        self.model.setInput(cv.dnn.blobFromImage(canvas, scalefactor=1 / 255, swapRB=True))
        return decode(self.model.forward(), self.classes, side, image.shape, self.threshold)
