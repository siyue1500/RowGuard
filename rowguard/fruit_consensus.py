"""Optional multi-scale YOLO voting and calibrated geometry for difficult views."""

import numpy as np
from math import hypot

from .comparison.matching import aligned, unflip


def fuse(main, mirror, prior, width):
    """强框沿用原分辨率坐标，补框要求另外两个预测均支持。"""
    rev = unflip(mirror, width)
    flip, old = aligned(main, rev), aligned(main, prior)
    keep = []
    for i, box in enumerate(main):
        s = box[4]
        a = rev[flip[i]][4] if i in flip else 0.0
        b = prior[old[i]][4] if i in old else 0.0
        if s >= 0.45 or (s >= 0.25 and (max(a, b) >= 0.25 or min(a, b) >= 0.15)):
            keep.append(box)
        elif min(a, b) >= 0.34 and max(a, b) >= 0.53:
            keep.append([*box[:4], float(np.median([s, a, b]))])
    # 处理主视图完全漏检。与任何主框显著重叠时保守跳过。
    for i, j in aligned(rev, prior).items():
        x, y, u, v, s = prior[j]
        if min(s, rev[i][4]) < 0.55 or i in flip.values() or j in old.values():
            continue
        if any(
            hypot(x + u - l - r, y + v - t - b) < 1.28 * max(u - x, v - y, r - l, b - t)
            for l, t, r, b, _ in main
        ):
            continue
        keep.append(prior[j])
    return keep


def line(obs, scale):
    """在不同相机位置拟合位置变化，用长基线斜率交叉检查。"""
    if len(obs) < 2:
        return
    u = np.array([-p["origin"] / scale for p in obs])
    span = np.ptp(u)
    if span < 85:
        return
    xy = np.array([[p["x"], p["y"]] for p in obs]) / scale
    d = u - u.mean()
    k, h = d @ xy / (d @ d)
    if not 0.4 < k < 2 or abs(h) > 0.07:
        return
    residual = xy - xy.mean(0) - d[:, None] * np.array([k, h])
    err = np.max(np.abs(residual))
    if err > 7.5 or np.ptp(xy[:, 1]) > 22:
        return
    i, j = np.where((u[:, None] - u) >= 0.57 * span)
    slopes = (xy[i, 0] - xy[j, 0]) / (u[i] - u[j])
    change = max(abs(slopes / k - 1))
    if change > 0.075:
        return
    return dict(slope=float(k), span=float(span), residual=float(err), slope_change=float(change))


def support(row, nearby, depth, scale):
    """同一果串须在共同帧内有稳定相对位置，且果心确实可分离。"""
    by = {p["frame"]: p for p in row["obs"]}
    n = 0
    for r in nearby:
        if (
            abs(depth - r["depth_mm"]) > 65
            or hypot(row["x"] - r["x"], row["y"] - r["y"]) > 110 * scale
        ):
            continue
        delta = (
            np.array(
                [
                    [p["x"] - by[p["frame"]]["x"], p["y"] - by[p["frame"]]["y"]]
                    for p in r["obs"]
                    if p["frame"] in by
                ]
            )
            / scale
        )
        if (
            len(delta) >= 2
            and max(np.ptp(delta, axis=0)) <= 10
            and min(np.linalg.norm(delta, axis=1)) >= 16
        ):
            n += 1
    return n


def recover_cluster(rows, accepted, scale, model, near, far, width):
    """只补未计轨迹，不读取长图候选、人工检查编号或颜色类别。"""
    from .fruit_recovery import nearby_conflict

    if not model.get("validated"):
        return
    refs = [r for r in accepted if r["depth_basis"] == "sensor" and r["views"] >= 3]
    for row in sorted(rows, key=lambda r: -r["quality"]):
        if row["status"] != "review" or row["reason"] == "疑似与附近轨迹重复":
            continue
        if any(p["direct"] for p in row["path"]):
            continue
        a = row["obs"]
        if len(a) < 2 or row["quality"] < 0.52:
            continue
        scores = [p.get("detector_score") or 0 for p in a]
        if np.median(scores) < 0.68 or max(scores) < 0.78:
            continue
        fit = line(a, scale)
        if not fit:
            continue
        z = round(model["factor_mm"] / fit["slope"])
        margin = max(75, model["check_p95_mm"] * 2 + fit["slope_change"] * z)
        if (
            not near + margin <= z <= far - margin
            or not model["min_mm"] - 35 <= z <= model["max_mm"] + 35
        ):
            continue
        n = support(row, refs, z, scale)
        weak = sum(bool(p["depth_mm"]) and abs(p["depth_mm"] - z) < 80 for p in a)
        if row["anchor"] == "partial":
            p = min(a, key=lambda p: abs(p["x"] - width / 2))
            if (
                abs(p["x"] - width / 2) > 100 * scale
                or abs(width / 2 + p["origin"] - (width / 2 - p["x"]) / fit["slope"] - row["x"])
                > 12 * scale
            ):
                continue
        if len(a) <= 3 or fit["span"] < 240:
            if n < 2 or fit["residual"] > 3 or min(scores) < 0.62 or row["anchor"] == "partial":
                continue
        elif len(a) == 4 or row["anchor"] != "cross":
            if fit["residual"] > 4 or not (n or weak) or np.median(scores) < 0.8:
                continue
        elif fit["span"] < 340 or (fit["residual"] > 4 and not (n or weak)):
            continue
        if nearby_conflict(dict(row, depth_mm=z), accepted, scale):
            continue
        if any(hypot(r["x"] - row["x"], r["y"] - row["y"]) < 14 * scale for r in accepted):
            continue
        row.update(
            depth_mm=z,
            depth_basis="cluster_motion",
            status="counted",
            recovery="cluster_motion",
            reason="多机位运动拟合复核",
            evidence=dict(**fit, neighbors=n, weak=weak),
        )
        accepted.append(row)


class ConsensusYOLO:
    """Run the same detector on raw frames and independent panorama windows."""

    def __init__(self, weights, prior, device, max_det, vote_cache=None):
        from .fruit_yolo import TomatoYOLO

        self.main = TomatoYOLO(weights, 1920, 0.12, device, max_det=max_det)
        self.old = TomatoYOLO(prior, 1920, 0.15, device, max_det=max_det)
        self.config = dict(
            self.main.config,
            consensus=True,
            mirror_size=1664,
            prior_sha256=self.old.config["sha256"],
            prior_threshold=0.15,
        )
        self.cache = vote_cache

    def __call__(self, im):
        from .fruit_boxes import valid_boxes
        import cv2 as cv

        h, w = im.shape[:2]

        def predict():
            # 原图和镜像共用主模型，避免重复加载同一份权重。
            return (
                self.main(im),
                self.main(cv.flip(im, 1), side=self.config["mirror_size"]),
                self.old(im),
            )

        raw = predict() if self.cache is None else self.cache(im, predict)
        for boxes in raw:
            valid_boxes(boxes, w, h)
            if len(boxes) >= self.config["max_det"]:
                raise ValueError("Increase --max-det")
        return fuse(*raw, w)


def guard_occlusion(rows, scale):
    """同深度的两段轨迹在遮挡处一分为二。只在时间上包围且仅一次同框时复核。"""
    from scipy.spatial import cKDTree

    items = [r for r in rows if r["status"] == "counted" and r["views"] >= 3 and r["depth_mm"]]
    if len(items) < 2:
        return 0
    pairs = cKDTree([(r["x"], r["y"]) for r in items]).query_pairs(10 * scale)
    count = 0
    for i, j in sorted(pairs):
        p, q = sorted([items[i], items[j]], key=lambda r: r["views"])
        if p["status"] != "counted" or q["status"] != "counted" or p["views"] >= q["views"]:
            continue
        if abs(p["depth_mm"] - q["depth_mm"]) > 25 or p["quality"] >= q["quality"]:
            continue
        a, b = [{n["frame"]: n for n in r["path"]} for r in (p, q)]
        common = a.keys() & b.keys()
        if len(common) != 1 or min(a) <= min(b) or max(a) >= max(b):
            continue
        f = next(iter(common))
        u, v = a[f], b[f]
        dist = hypot(u["x"] - v["x"], u["y"] - v["y"])
        if dist > 0.72 * (u["r"] + v["r"]):
            continue
        p.update(status="review", reason="遮挡处短轨迹嵌入同深度长轨迹")
        p.pop("recovery", None)
        count += 1
    return count
