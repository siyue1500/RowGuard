"""Single-view OpenCV baseline, independent of frame seeds and counts."""

import numpy as np
from ..fruit_association import core_depth
from ..fruit_vision import COLORS, detect_frame
from ..io_utils import read

FIELDS = "id status reason color x y r x0 y0 x1 y1 depth_mm depth_basis quality".split()


def load_scene(manifest, doc, final):
    """优先使用最终长图及配套掩码。基础示例只提供清单中的全景图。"""
    if final is not None:
        rgb, z, src, mask = [
            read(final / (n + ".png")) for n in ("preview", "depth", "source", "mask")
        ]
    else:
        p = doc["panorama"]
        rgb, z, src = [read(manifest.parent / p[k]) for k in ("rgb", "depth", "source")]
        mask = read(manifest.parent / p["mask"]) if p.get("mask") else None
    if z.ndim != 2 or z.dtype != np.uint16 or src.shape != z.shape or rgb.shape != (*z.shape, 3):
        raise ValueError("RGB, depth (uint16 mm) and source must share a pixel grid")
    if mask is not None:
        if mask.shape != z.shape:
            raise ValueError("Mask dimensions differ from depth")
        z[mask == 0] = 0
    return rgb, z, src


def detect(rgb, z, source, scale, near, far):
    # 整张 RGB 上找峰，不输入逐帧果心；只有深度取样使用严格掩码。
    for n, c in enumerate(detect_frame(rgb, scale=scale, seeds=(), boxes=None), 1):
        box = list(map(int, c["bbox"]))
        depth, direct = core_depth(c["mask"], box, z, source)
        votes = c["color_votes"]
        first, second = sorted(COLORS, key=lambda k: -votes[k])[:2]
        color = (
            first if votes[first] >= 0.55 and votes[first] - votes[second] >= 0.13 else "unknown"
        )
        status, reason = "counted", "single_view"
        if depth is None:
            status, reason = "review", "missing_depth"
        elif not near <= depth <= far:
            status, reason = "excluded", "outside_band"
        elif color == "unknown" or c["quality"] < 0.46:
            status, reason = "review", "uncertain_color_or_shape"
        yield dict(
            id=f"P{n:05d}",
            status=status,
            reason=reason,
            color=color,
            x=round(c["x"], 2),
            y=round(c["y"], 2),
            r=round(c["r"], 2),
            **dict(zip(("x0", "y0", "x1", "y1"), box)),
            depth_mm=depth,
            depth_basis=("sensor" if direct else "filled") if depth else "missing",
            quality=round(c["quality"], 4),
        )
