"""Group-local spatial comparisons. A geometric match is not an identity label."""

from math import dist
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


def unflip(boxes, width):
    """把镜像预测还原为原图的 xyxy 坐标，置信度保持不变。"""
    return [[width - u, t, width - l, v, score] for l, t, u, v, score in boxes]


def box_iou(left, right):
    """空集合保留矩阵形状，支持无果实的验证图。"""
    a, b = [
        np.asarray([row[:4] for row in rows], dtype=float).reshape(-1, 4) for rows in (left, right)
    ]
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    common = np.maximum(
        0, np.minimum(a[:, None, 2:], b[:, 2:]) - np.maximum(a[:, None, :2], b[:, :2])
    ).prod(-1)
    return common / (area_a[:, None] + area_b - common)


def aligned(left, right, threshold=0.44):
    """先最大化达标对数，再最大化总 IoU，避免一个框同时支持两颗果实。"""
    iou = box_iou(left, right)
    i, j = linear_sum_assignment(-iou - (min(iou.shape) + 1) * (iou >= threshold))
    return {int(r): int(c) for r, c in zip(i, j) if iou[r, c] >= threshold}


def xy(p):
    return float(p["x"]), float(p["y"])


def match(left, right, limit):
    """先最大化半径内的配对数，再最小化总距离。一个中心不能配给两颗果实。"""
    if not left or not right:
        return {}
    a = np.asarray(list(map(xy, left)))
    b = np.asarray(list(map(xy, right)))
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    penalty = (min(d.shape) + 1) * (limit + 1)
    ii, jj = linear_sum_assignment(np.where(d <= limit, d, penalty))
    return {left[i]["id"]: right[j]["id"] for i, j in zip(ii, jj) if d[i, j] <= limit}


def nearby(items, scale):
    """仅生成邻近复核清单，保留可能同时存在的相邻果实。"""
    if not items:
        return
    tree = cKDTree(list(map(xy, items)))
    for i, j in sorted(tree.query_pairs(42 * scale)):
        a, b = items[i], items[j]
        gap = dist(xy(a), xy(b))
        if gap <= max(13 * scale, 0.75 * (a["r"] + b["r"])):
            yield dict(
                first=a["id"],
                second=b["id"],
                gap_px=round(gap, 2),
                depth_gap_mm=abs(int(a["depth_mm"]) - int(b["depth_mm"])),
            )


def supported(p, z, source, scale, near, far):
    """用于独立抽查。只允许中心附近有效的直接深度投票。"""
    x, y = map(round, xy(p))
    if not (0 <= y < z.shape[0] and 0 <= x < z.shape[1]):
        raise ValueError("Reference centre outside image")
    w = 4 * scale
    sl = np.s_[max(0, y - w) : y + w + 1, max(0, x - w) : x + w + 1]
    d = z[sl]
    v = d[(source[sl] == 1) & (d > 0)]
    if v.size < max(5, 0.2 * d.size):
        return False
    mid = np.median(v)
    return bool(near <= mid <= far and np.mean(abs(v.astype(float) - mid) <= 50) >= 0.7)


def reference_rows(points, methods, scale):
    """Report per-reference hits at three radii without replacing missing matches by zero IDs."""
    for radius in (10, 12, 14):
        maps = {name: match(points, items, radius * scale) for name, items in methods.items()}
        for p in points:
            yield dict(
                ref=p["id"],
                x=p["x"],
                y=p["y"],
                radius_px=radius * scale,
                **{k: m.get(p["id"], "") for k, m in maps.items()},
            )
