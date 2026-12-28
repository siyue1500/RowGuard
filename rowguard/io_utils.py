"""Manifest I/O. All coordinates are in native pixels. Depth is uint16 mm."""

import json
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2 as cv


def read(path):
    img = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Cannot read {path}")
    return img


def write(path, img):
    opts = (
        [
            cv.IMWRITE_JPEG_QUALITY,
            93,
            cv.IMWRITE_JPEG_OPTIMIZE,
            1,
            cv.IMWRITE_JPEG_SAMPLING_FACTOR,
            cv.IMWRITE_JPEG_SAMPLING_FACTOR_444,
        ]
        if path.suffix == ".jpg"
        else []
    )
    ok, data = cv.imencode(path.suffix, img, opts)
    if not ok:
        raise IOError(path)
    data.tofile(path)


def inside(depth, near, far):
    return (depth >= max(1, near)) & (depth <= far)


def planes(root, entry):
    rgb = read(root / entry["rgb"])
    z = read(root / entry["depth"])
    src = read(root / entry["source"]) if "source" in entry else np.zeros_like(z, dtype=np.uint8)
    if (
        z.ndim != 2
        or z.dtype != np.uint16
        or rgb.shape != (*z.shape, 3)
        or rgb.dtype != np.uint8
        or src.shape != z.shape
        or src.dtype != np.uint8
    ):
        raise ValueError("Expected aligned BGR8, uint16 mm, uint8 source")
    return rgb, z, src


class Scene:
    def __init__(self, file, near, far):
        self.root = file.parent
        self.doc = json.loads(file.read_text(encoding="utf-8-sig"))
        if self.doc["version"] != 1 or not 0 <= near < far <= 65535:
            raise ValueError("Check manifest version and depth band")
        self.s = self.doc.get("scale", 1)
        if not isinstance(self.s, int) or self.s < 1:
            raise ValueError("Use an integer pixel scale >=1")
        self.near, self.far = near, far
        self.frames = self.doc["frames"]
        self.frame = lru_cache(maxsize=6 if self.s == 1 else 3)(self._frame)
        self.tracks = self.doc.get("tracks", [])
        if not self.frames:
            raise ValueError("No source views")
        if len(set(t["id"] for t in self.tracks)) != len(self.tracks):
            raise ValueError("Duplicate track IDs")
        for t in self.tracks:
            if not t["obs"] or len({o["i"] for o in t["obs"]}) != len(t["obs"]):
                raise ValueError("Need distinct frame observations")
            for a in t["obs"]:
                if not 0 <= a["i"] < len(self.frames) or a["r"] <= 0:
                    raise ValueError("Invalid observation")
        doc = self.doc["panorama"]
        self.rgb, self.z, self.src = planes(self.root, doc)
        valid = inside(self.z, near, far)
        if "mask" in doc:
            strict = read(self.root / doc["mask"]) > 0
            preview = read(self.root / doc["visual"]) > 0 if "visual" in doc else strict
            if (
                strict.shape != valid.shape
                or preview.shape != valid.shape
                or np.any(strict & ~preview)
            ):
                raise ValueError("Invalid mask sizes or inclusion")
            self.mask = strict & valid
            self.overlay = preview & ~strict
        else:
            self.mask = valid
            self.overlay = np.zeros_like(valid)
        self.rgb[~(self.mask | self.overlay)] = 0
        self.h, self.w = self.z.shape

    def _frame(self, i):
        return planes(self.root, self.frames[i])
