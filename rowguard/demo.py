"""Generate a deterministic, non-photographic RGB-D fixture without external files."""

from pathlib import Path
import json
import numpy as np
import cv2 as cv
from .io_utils import write


def fixture(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # 先构造已知答案的场景，再故意破坏一小块。这样可以逐像素检查有没有修错地方。
    h, w = 180, 480
    v, u = np.indices((h, w), dtype="f")
    rgb = np.full((h, w, 3), (13, 22, 16), np.uint8)
    depth = np.full((h, w), 1740, np.uint16)
    for x, y, bgr, z in [
        (100, 80, [25, 54, 216], 760),
        (215, 82, [54, 199, 148], 672),
        (280, 93, [18, 124, 229], 730),
        (365, 63, [30, 49, 218], 820),
    ]:
        dx, dy = u - x, v - y
        disc = dx * dx + dy * dy < 17**2
        light = (
            0.73
            + 0.23 * np.sqrt(np.clip(1 - (dx * dx + dy * dy) / 289, 0, 1))
            + 0.11 * (-dx - dy) / 17
        )
        flash = 155 * np.exp(-((dx + 4) ** 2 + (dy + 4) ** 2) / 12)
        values = light[:, :, None] * np.array(bgr) + flash[:, :, None]
        rgb[disc] = np.uint8(np.clip(values[disc], 0, 255))
        depth[disc] = z
    depth_source = np.ones((h, w), "uint8")
    frames = []
    obs = []
    # 从 480 宽的长图截出 5 个 320 宽的窗口。果心全局 X=215，帧内 x=215-x0。
    for i, x0 in enumerate([160, 120, 80, 40, 0]):
        z = depth[:, x0 : x0 + 320].copy()
        # 只改第 2 号帧的深度，保留颜色。切片右端不包含，因此 7×7 共 49 个像素。
        if i == 2:
            z[79:86, 201 - x0 : 208 - x0] = 1610
        entry = dict(
            rgb=f"view-{i}.png", depth=f"depth-{i}.png", source=f"source-{i}.png", origin=x0
        )
        for key, a in [
            ("rgb", rgb[:, x0 : x0 + 320]),
            ("depth", z),
            ("source", depth_source[:, x0 : x0 + 320]),
        ]:
            write(folder / entry[key], a)
        frames.append(entry)
        obs.append(dict(i=i, x=215 - x0, y=82, r=16, z=672, q=1 - abs(i - 2) * 0.1))
    (folder / "strip.json").write_text(json.dumps(dict(frames=frames), indent=2))
    # 另一条独立测试直接提供带同样错误的长图。观察 [82, 204]，真值 672 mm，输入 1610 mm。
    fault = depth.copy()
    fault[79:86, 201:208] = 1610
    write(folder / "base.png", rgb)
    write(folder / "mm.png", fault)
    write(folder / "origin.png", depth_source)
    yy, xx = np.indices((101, 101), "f")
    # 单位映射使采样位置不变，把本例的几何变形因素排除，专门测试缺口修复。
    sensor = np.stack([xx, yy], -1)
    np.savez(
        folder / "registration.npz",
        cam=sensor,
        base=sensor,
        confidence=np.ones(xx.shape, bool),
        center=[50, 50],
    )
    # 这里直接给定同一颗果实的五个观测，不考察检测器能否发现它。
    track = dict(id="example", state="whole", owner=2, x=215, y=82, obs=obs, map="registration.npz")
    doc = dict(
        version=1,
        sharpen=False,
        panorama=dict(rgb="base.png", depth="mm.png", source="origin.png"),
        frames=frames,
        tracks=[track],
    )
    file = folder / "input.json"
    file.write_text(json.dumps(doc, indent=2))
    return file
