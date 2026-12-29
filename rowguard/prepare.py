"""Validate a CSV of aligned RGB-D frames and write a scanline strip manifest."""

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from .io_utils import planes, write
from .ownership import Controller


def _reference(path, root):
    """Keep the source image in place. Across Windows drives use its absolute path."""
    try:
        return Path(os.path.relpath(path, root)).as_posix()
    except ValueError:
        return path.as_posix()


def _frames(file, out, sensor_depth):
    columns = {"rgb", "depth", "origin"}
    if not sensor_depth:
        columns.add("source")
    with file.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        if sorted(rows.fieldnames or []) != sorted(columns):
            raise ValueError(
                "Use CSV columns rgb,depth,origin,source or omit source and pass "
                "--sensor-depth only for raw sensor measurements"
            )
        for row in rows:
            if None in row or not all((v or "").strip() for v in row.values()):
                raise ValueError(f"Missing or extra CSV field on line {rows.line_num}")
            try:
                origin = int(row.pop("origin"))
            except ValueError as exc:
                raise ValueError(f"Expected integer pixel origin on line {rows.line_num}") from exc
            entry = {"origin": origin}
            for key, value in row.items():
                path = (file.parent / value.strip()).resolve()
                if not path.is_file():
                    raise FileNotFoundError(f"CSV line {rows.line_num}, missing {key}: {path}")
                entry[key] = _reference(path, out)
            yield entry


def _check_sweep(frames, scale):
    if not 2 <= len(frames) <= 65535:
        raise ValueError("Expected 2 to 65535 frames")
    origins = [frame["origin"] for frame in frames]
    if origins[0] < origins[-1]:
        origins.reverse()
    if any(a < b for a, b in zip(origins, origins[1:])):
        raise ValueError("Use monotone origins from a single sweep")
    if origins[0] - origins[-1] > 65500:
        raise ValueError("Sweep exceeds the maximum panorama width")
    # 和 scanline 使用相同的光心选择规则。停拍时允许重复位置，不重复铺图。
    pos = [round((origins[0] - x) / scale) for x in origins]
    centers = Controller([], pos, scale).centers
    if (720 + pos[-1]) * scale > 65500:
        raise ValueError("Sweep exceeds the maximum panorama width")
    if any(not 16 <= b[1] - a[1] <= 200 for a, b in zip(centers, centers[1:])):
        raise ValueError("Selected camera centre intervals must be 16..200 reference pixels")


def prepare(file, out, *, scale=1, reference_mm=800, sensor_depth=False):
    """Validate a single group without changing the images or estimating camera motion."""
    file, out = Path(file).resolve(), Path(out).resolve()
    if type(scale) is not int or scale not in (1, 3):
        raise ValueError("Use scale 1 or 3")
    if type(reference_mm) not in (int, float) or not 0 < reference_mm <= 65535:
        raise ValueError("Expected a positive reference distance up to 65535 mm")
    if type(sensor_depth) is not bool:
        raise ValueError("sensor_depth must be a boolean")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Choose a new or empty output directory")
    frames = list(_frames(file, out, sensor_depth))
    _check_sweep(frames, scale)
    out.mkdir(parents=True, exist_ok=True)
    size = None
    # 逐帧检查，避免整组 4K 图像占满内存。所有输入通过后才发布来源图和清单。
    with TemporaryDirectory(dir=out) as work:
        tmp = Path(work)
        if sensor_depth:
            (tmp / "source").mkdir()
        for i, frame in enumerate(frames):
            try:
                _, z, _ = planes(out, frame)
            except (OSError, ValueError, cv.error) as exc:
                raise ValueError(f"Frame {i}: {exc}") from exc
            h, w = z.shape
            if w != 720 * scale or h % scale or not 900 * scale <= h <= 1280 * scale:
                raise ValueError(f"Frame {i}: expected 720 by 900..1280 pixels times scale")
            if size is not None and size != z.shape:
                raise ValueError(f"Frame {i}: all views must have the same dimensions")
            size = z.shape
            if sensor_depth:
                # 只有调用方明确声明原始传感器深度时才生成实测标记。无效值 0 保持未知。
                frame["source"] = f"source/{i:05d}.png"
                write(tmp / frame["source"], (z != 0).astype(np.uint8))
        config = dict(scale=scale, reference_mm=reference_mm, frames=frames)
        manifest = tmp / "strip.json"
        manifest.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        if sensor_depth:
            (tmp / "source").rename(out / "source")
        return manifest.rename(out / "strip.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="UTF-8 table with rgb,depth,origin,source columns")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--scale", type=int, choices=(1, 3), default=1)
    parser.add_argument("--reference-mm", type=float, default=800, help="Motion reference in mm")
    parser.add_argument(
        "--sensor-depth",
        action="store_true",
        help="Omit the source column and declare every nonzero depth a raw sensor reading",
    )
    args = parser.parse_args(argv)
    try:
        path = prepare(
            args.csv,
            args.out,
            scale=args.scale,
            reference_mm=args.reference_mm,
            sensor_depth=args.sensor_depth,
        )
    except (OSError, ValueError, csv.Error, cv.error) as exc:
        parser.error(str(exc))
    print(path)


if __name__ == "__main__":
    main()
