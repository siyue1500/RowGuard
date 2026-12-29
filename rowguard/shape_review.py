"""Local recovery of horizontal compression, using registered camera chips.

The grid maps output coordinates back to the previous panorama. Refer to
source, event and displacement rasters together for pixel provenance.
"""

import cv2 as cv
import numpy as np
from .geometry import smooth


def recover_grid(radius, ratio, guards=()):
    """Bound horizontal sampling to six pixels, with identity at all edges."""
    r = max(10, radius)
    side = 4 * r + 4
    yy, xx = np.indices((2 * side + 1, 2 * side + 1), np.float32)
    x, y = xx - side, yy - side
    # 保持果心位置和纵向尺度，邻近区域缓慢退回原坐标，不重复插值。
    distance = np.hypot(x / r, y / (r * 1.24))
    fade = smooth((3.20 - distance) / 2.00)
    delta = np.clip((np.clip(ratio, 0.70, 1.23) - 1) * x, -6, 6) * fade
    # 若侧边果实的对照分数下降，在它的中心附近固定原坐标。
    for u, v, size in guards:
        delta *= smooth((np.hypot(x - u, y - v) / size - 0.53) / 1.10)
    delta *= min(1.0, 0.31 / max(0.001, float(np.abs(np.diff(delta, axis=0)).max())))
    delta *= min(1.0, 0.31 / max(0.001, float(np.abs(np.diff(delta, axis=1)).max())))
    grid = np.dstack((xx + delta, yy)).astype("f")
    slope = np.diff(grid[..., 0], axis=1)
    if slope.min() < 0.68 or slope.max() > 1.39:
        raise ValueError("Unsafe shape correction")
    return grid


def remap_rgb(rgb, visible, grid):
    """Interpolate colour only within the foreground. Preserve a binary mask."""
    alpha = visible.astype("f")
    warped = cv.remap(rgb.astype("f") * alpha[..., None], grid, None, cv.INTER_LANCZOS4)
    den = cv.remap(alpha, grid, None, cv.INTER_LANCZOS4)
    support = cv.remap(alpha, grid, None, cv.INTER_NEAREST) > 0
    out = warped / np.maximum(den[..., None], 0.25)
    out[~support] = 0
    return np.rint(out.clip(0, 255)).astype(np.uint8)


def similarity(raw, rendered, radius):
    """Search a 5-pixel translation but no scale change."""
    r = max(11, round(radius * 1.28))
    y, x = np.array(raw.shape[:2]) // 2
    tmpl = raw[y - r : y + r + 1, x - r : x + r + 1]
    h, w = np.array(rendered.shape[:2]) // 2
    patch = rendered[h - r - 5 : h + r + 6, w - r - 5 : w + r + 6]
    return float(cv.matchTemplate(patch, tmpl, cv.TM_CCOEFF_NORMED).max())
