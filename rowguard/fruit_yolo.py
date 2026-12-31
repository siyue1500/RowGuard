"""Optional trusted local Ultralytics detector. Import only when --yolo is selected."""

from hashlib import sha256
import os
from pathlib import Path


class TomatoYOLO:
    def __init__(self, path, side=1920, threshold=0.25, device=None, nms=0.50, max_det=200):
        path = Path(path).resolve()
        if not path.is_file() or path.suffix.lower() != ".pt":
            raise ValueError(f"Expected an existing local tomato .pt file: {path}")
        if (
            not 0 < threshold < 1
            or not 0 < nms < 1
            or not 128 <= side <= 4096
            or side % 32
            or max_det < 1
        ):
            raise ValueError("Invalid YOLO size, confidence, NMS or maximum detections")
        os.environ.setdefault("YOLO_OFFLINE", "true")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        try:
            import ultralytics
        except ImportError as exc:
            raise ValueError('Install the YOLO extra with python -m pip install ".[yolo]"') from exc
        # .pt 必须来自可信来源。只接受本地单类检测器，避免把通用模型的其他类别计为果实。
        self.model = ultralytics.YOLO(str(path))
        if self.model.task != "detect" or len(self.model.names) != 1:
            raise ValueError("Use a single-class tomato detection checkpoint")
        self.config = dict(
            name=path.name,
            sha256=sha256(path.read_bytes()).hexdigest(),
            ultralytics=ultralytics.__version__,
            input_size=side,
            threshold=threshold,
            device=device,
            nms_iou=nms,
            max_det=max_det,
        )

    def __call__(self, bgr, *, side=None):
        cfg = self.config
        result = self.model.predict(
            bgr,
            verbose=False,
            save=False,
            device=cfg["device"],
            imgsz=cfg["input_size"] if side is None else side,
            conf=cfg["threshold"],
            iou=cfg["nms_iou"],
            max_det=cfg["max_det"],
        )[0]
        return [row[:5] for row in result.boxes.data.cpu().tolist()]
