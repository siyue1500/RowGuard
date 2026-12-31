"""Robust depth consensus on source frames only. No panorama coordinates or detections are inputs."""

from math import hypot
import numpy as np


def fit_views(obs, scale):
    """用相机实际位移拟合横向视差，同时检查纵向漂移和逐帧残差。"""
    u = np.asarray([-p["origin"] / scale for p in obs])
    x = np.asarray([p["x"] / scale for p in obs])
    y = np.asarray([p["y"] / scale for p in obs])
    span = float(np.ptp(u))
    if len(obs) < 3 or span < 145 or np.ptp(y) > 26:
        return
    a, b = np.triu_indices(len(u), 1)
    use = np.abs(u[b] - u[a]) >= max(65, span * 0.42)
    a, b = a[use], b[use]
    if not len(a):
        return
    slopes = (x[b] - x[a]) / (u[b] - u[a])
    slope = float(np.median(slopes))
    if not 0.35 < slope < 2.5:
        return
    spread = float(np.max(np.abs(slopes - slope)) / slope)
    residual = x - slope * u
    dy = (
        y
        - y.mean()
        - (u - u.mean()) * np.dot(y - y.mean(), u - u.mean()) / np.sum((u - u.mean()) ** 2)
    )
    err = float(np.max(abs(residual - np.median(residual))))
    if err > 9 or spread > 0.085 or max(abs(dy)) > 7:
        return
    return dict(
        slope=slope, span=round(span, 2), residual=round(err, 2), slope_change=round(spread, 4)
    )


def joint_candidate(row, scale, model, near, far, accepted, width):
    """异常实测须由多次独立实测和运动同时反证。无实测时保留更大的安全边界。"""
    if not model.get("validated") or row["status"] != "review":
        return
    a = row["obs"]
    if len(a) < 3 or row["quality"] < 0.59 or row["reason"] == "疑似与附近轨迹重复":
        return
    scores = [p.get("detector_score") or 0 for p in a]
    if max(scores) < 0.73 or np.median(scores) < 0.61 or sum(s >= 0.62 for s in scores) < 3:
        return
    if np.median([p["r"] for p in a]) < 8 * scale:
        return
    if np.median([p["y1"] - p["y0"] for p in a]) < 12 * scale:
        return
    fit = fit_views(a, scale)
    if not fit:
        return
    zm = round(model["factor_mm"] / fit["slope"])
    if not model["min_mm"] - 45 <= zm <= model["max_mm"] + 45:
        return
    safety = max(60, 2 * model["check_p95_mm"] + zm * fit["slope_change"])
    if not near + safety <= zm <= far - safety:
        return
    measured = [p["depth_mm"] for p in row["path"] if p["direct"]]
    support = [p["depth_mm"] for p in a if p["direct"] and abs(p["depth_mm"] - zm) <= 45]
    if measured:
        # 停车连拍不增加支持票，且不能跳过与运动相矛盾的整段测深。
        if len(support) < 3 or len(support) < 0.7 * len(measured) or np.ptp(support) > 55:
            return
        depth = round(float(np.median(support)))
        if not near + 25 <= depth <= far - 25:
            return
        method = "sensor_consensus"
    else:
        depth = zm
        method = "joint_motion"
    nearby = [
        t
        for t in accepted
        if t["depth_basis"] == "sensor"
        and t["views"] >= 3
        and hypot(row["x"] - t["x"], row["y"] - t["y"]) < 125 * scale
        and abs(t["depth_mm"] - depth) <= 80
    ]
    weak = sum(bool(p["depth_mm"]) and abs(p["depth_mm"] - depth) <= 75 for p in a)
    if not measured:
        if len(a) == 3 and (fit["span"] < 180 or fit["residual"] > 4 or not weak or not nearby):
            return
        if len(a) == 4 and (fit["span"] < 240 or not (weak or len(nearby) >= 2)):
            return
        if not weak and not nearby and (len(a) < 5 or fit["residual"] > 4):
            return
    if row["anchor"] == "partial":
        # 对没有过中心的残段只允许很短的外推。投影与真实最近视角必须相符。
        p = min(a, key=lambda n: abs(n["x"] - width / 2))
        if abs(p["x"] - width / 2) > 112 * scale or fit["residual"] > 5:
            return
        if not measured and (not weak or not nearby):
            return
        if (
            abs(width / 2 + p["origin"] - (width / 2 - p["x"]) / fit["slope"] - row["x"])
            > 12 * scale
        ):
            return
    return dict(
        **fit,
        depth_mm=depth,
        method=method,
        motion_mm=zm,
        support=len(support),
        weak=weak,
        neighbors=len(nearby),
        direct_views=len(measured),
    )


def recover_joint(rows, accepted, scale, model, near, far, width):
    from .fruit_recovery import nearby_conflict

    for row in sorted(rows, key=lambda t: (-t["views"], -t["quality"])):
        info = joint_candidate(row, scale, model, near, far, accepted, width)
        if not info:
            continue
        if nearby_conflict(dict(row, depth_mm=info["depth_mm"]), accepted, scale):
            continue
        # 阻止几何投影上重叠但被错误深度分开的一对断轨重复计数。
        if any(hypot(t["x"] - row["x"], t["y"] - row["y"]) < 13 * scale for t in accepted):
            continue
        method = info.pop("method")
        row.update(
            reason=(
                "多帧实测共识与视差复核"
                if method == "sensor_consensus"
                else "多帧联合视差与邻域复核"
            ),
            status="counted",
            depth_mm=info["depth_mm"],
            depth_basis=method,
            recovery=method,
            evidence=info,
        )
        accepted.append(row)
