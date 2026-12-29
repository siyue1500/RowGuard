"""Five aligned synthetic views for the research pipeline. No field images required."""

from pathlib import Path
import argparse
import csv
import json

import cv2 as cv
import numpy as np

from .io_utils import write


def fixture(folder):
    folder = Path(folder)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise ValueError("Choose an empty directory")
    folder.mkdir(parents=True, exist_ok=True)
    rgb = np.full((900, 1040, 3), (16, 23, 16), np.uint8)
    z = np.full(rgb.shape[:2], 1690, np.uint16)
    # 已知深度 800 mm 对应参考平面。相邻视图向左平移 80 像素，果心随之向右移动。
    for i, x in enumerate([240, 405, 481, 554, 632, 817]):
        y = 140 + 70 * (i % 3)
        for image, color in ((rgb, (49, 119, 68)), (z, 800)):
            cv.line(image, (x + 42, 0), (x, y + 110), color, 7)
        for k in range(3):
            center = (x + (-12 if k % 2 else 12), y + 33 * k)
            cv.circle(rgb, center, 15, (19, 43 + 15 * k, 215 - 6 * i), -1)
            cv.circle(rgb, (center[0] - 5, center[1] - 4), 3, (209, 225, 247), -1)
            cv.circle(z, center, 15, 800, -1)
    entries = []
    for i, origin in enumerate(range(320, -1, -80)):
        sl = np.s_[:, origin : origin + 720]
        frame = dict(origin=origin)
        for name, layer in (
            ("rgb", rgb[sl]),
            ("depth", z[sl]),
            ("source", np.ones_like(z[sl], np.uint8)),
        ):
            frame[name] = f"{name}-{i}.png"
            write(folder / frame[name], layer)
        entries.append(frame)
    # 同时导出可编辑的 CSV，供 prepare 命令验证真实数据的接入格式。
    with (folder / "frames.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["rgb", "depth", "origin", "source"])
        writer.writeheader()
        writer.writerows(entries)
    file = folder / "strip.json"
    file.write_text(json.dumps(dict(frames=entries), indent=2), encoding="utf8")
    return file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(fixture(parser.parse_args().out))
