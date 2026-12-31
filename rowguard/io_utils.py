"""Manifest I/O. All coordinates are in native pixels. Depth is uint16 mm."""

import csv
import json
from functools import lru_cache
import numpy as np
import cv2 as cv


def table(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as dst:
        out = csv.DictWriter(dst, fieldnames=fields, extrasaction="ignore")
        out.writeheader()
        out.writerows(rows)


def read(path):
    # 保留原位深。若用普通彩色读取，16 位毫米深度会丢失。fromfile 也方便读取中文路径。
    img = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Cannot read {path}")
    return img


def write(path, img):
    # 仅 JPEG 使用有损压缩。4:4:4 保留色度采样分辨率，仍有量化损失。分析时读 PNG。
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
    # 逐像素返回布尔数组。两端都包含，但 0 表示无测量，不能把它当作最近的物体。
    return (depth >= max(1, near)) & (depth <= far)


def planes(root, entry):
    # 三个数组的同一个 [y, x] 必须指向同一条视线。变量名 rgb，实际采用 OpenCV 的 BGR 顺序。
    rgb = read(root / entry["rgb"])
    z = read(root / entry["depth"])
    # 来源缺省为 0（未知）。深度非零并不表示可作为传感器实测票。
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
        # s 是像素尺度。半径、窗口跟它缩放，毫米阈值不跟着变。
        self.s = self.doc.get("scale", 1)
        if not isinstance(self.s, int) or self.s < 1:
            raise ValueError("Use an integer pixel scale >=1")
        self.near, self.far = near, far
        self.frames = self.doc["frames"]
        # 一条轨迹可能反复访问相邻照片，缓存最近帧以避免把整条序列都装入内存。
        self.frame = lru_cache(maxsize=6 if self.s == 1 else 3)(self._frame)
        self.tracks = self.doc.get("tracks", [])
        if not self.frames:
            raise ValueError("No source views")
        if len(set(t["id"] for t in self.tracks)) != len(self.tracks):
            raise ValueError("Duplicate track IDs")
        for t in self.tracks:
            # 同一条轨迹每帧最多一个观测，否则同一张照片可能被重复计票。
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
            # mask 用于深度统计，overlay 只供展示。严格掩码即使由外部提供，也要再过距离筛选。
            self.mask = strict & valid
            self.overlay = preview & ~strict
        else:
            self.mask = valid
            self.overlay = np.zeros_like(valid)
        self.rgb[~(self.mask | self.overlay)] = 0
        self.h, self.w = self.z.shape

    def _frame(self, i):
        return planes(self.root, self.frames[i])
