"""Run a reproducible single-photo test of the opt-in pretrained detector."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .fruit_onnx import TomatoONNX
from .fruit_vision import detect_frame
from .io_utils import write
from .tomato_model import MODEL_SIDE, get_verified, tomato_model

# Braggimedia, CC0. The URL, source page and scope of this test are in docs/detectors.md.
PHOTO_URL = "https://upload.wikimedia.org/wikipedia/commons/f/f1/Grape_tomatoes_on_the_vine.JPG"
PHOTO_SHA256 = "328e6cdd29a35230783a3c0f627d032558f3b599a99fd05cf20d93672b07bfbf"


def run(out):
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Choose an empty directory for the detector demo")
    detector = TomatoONNX(tomato_model(), side=MODEL_SIDE)
    data = get_verified(PHOTO_URL, 101574, PHOTO_SHA256)
    image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("Sample image is unreadable")
    boxes = detector(image)
    candidates = detect_frame(image, boxes=boxes)
    # 只有单帧 RGB，无法判断距离或执行轨迹去重。这里仅画模型原始候选框。
    result = dict(
        model=detector.config,
        photo=PHOTO_URL,
        photo_sha256=PHOTO_SHA256,
        detections=boxes,
        refined_candidates=len(candidates),
    )
    for box in boxes:
        x, y = box["x1"], box["y1"]
        cv.rectangle(image, (x, y), (box["x2"] - 1, box["y2"] - 1), (255, 244, 20), 2)
        label = f"tomato {box['score']:.2f}"
        for ink, thickness in [((8, 8, 8), 4), ((255, 255, 255), 1)]:
            cv.putText(
                image,
                label,
                (x, max(18, y - 7)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.55,
                ink,
                thickness,
                cv.LINE_AA,
            )
    out.mkdir(parents=True, exist_ok=True)
    write(out / "detections.jpg", image)
    (out / "detections.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{len(boxes)} RGB boxes, {len(candidates)} refined candidates. No depth or track count.")
    print((out / "detections.jpg").resolve())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    try:
        run(parser.parse_args().out)
    except (ValueError, OSError, cv.error) as exc:
        parser.error(str(exc))
