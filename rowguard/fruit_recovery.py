"""Optional, group-local evidence for previously undecided tracks.

No additional YOLO detections or depth pixels are synthesized. A projected
scanline anchor is used only when the real observations pass independent checks.
"""

from collections import Counter, defaultdict
from functools import lru_cache
from math import hypot

import cv2 as cv
import numpy as np

from .fruit_association import decide, poses
from .io_utils import planes, table


def fit_motion(obs, scale):
    """Fit centre coordinates against camera travel, not frame number."""
    if len(obs) < 4:
        return None
    u = np.array([-n["origin"] / scale for n in obs])
    xy = np.array([[n["x"], n["y"]] for n in obs]) / scale
    if np.ptp(u) < 200 or len(np.unique(u)) < 4:
        return None
    # 去掉任意一个视角，斜率仍应稳定。短基线或单帧跳动不能主导距离。
    du = u - u.mean()
    slope = du @ xy / (du @ du)
    residual = xy - xy.mean(axis=0) - du[:, None] * slope
    k = float(slope[0])
    if not 0.25 < k < 3 or abs(slope[1]) > 0.085 or np.max(abs(residual)) > 5.5:
        return None
    leverage = 1 / len(obs) + du**2 / (du @ du)
    if max(leverage) >= 0.94:
        return None
    shift = du * residual[:, 0] / ((du @ du) * (1 - leverage))
    if max(abs(shift)) > 0.055 * k:
        return None
    return dict(
        slope=k,
        span=round(float(np.ptp(u)), 2),
        residual=round(float(np.max(abs(residual))), 3),
        slope_change=round(float(max(abs(shift)) / k), 4),
    )


def calibrate(rows, scale, reference):
    """Validate the inverse-depth model using only stable sensor-backed tracks."""
    samples = []
    for r in rows:
        obs = r["obs"]
        z = [p["depth_mm"] for p in obs if p["direct"]]
        if len(z) < 3 or np.ptp(z) > 50:
            continue
        fit = fit_motion(obs, scale)
        if fit:
            samples.append((r["x"], fit["slope"], float(np.median(z))))
    report = dict(samples=len(samples), enabled=False)
    if len(samples) < 40:
        return report
    # 按长图位置分五段。每次用其余四段估计比例，只在未参与拟合的一段比较实测深度。
    _, k, z = np.array(sorted(samples)).T
    if np.ptp(np.percentile(z, [10, 90])) < 75 or np.ptp(k) < 0.08:
        return report
    pred = np.empty_like(z)
    for part in np.array_split(np.arange(len(k)), 5):
        pred[part] = np.median(np.delete(k * z, part)) / k[part]
    error = abs(pred - z)
    factor = float(np.median(k * z))
    corr = float(np.corrcoef(1 / k, z)[0, 1])
    p95 = float(np.percentile(error, 95))
    report.update(
        factor_mm=round(factor, 3),
        correlation=round(corr, 4),
        median_error_mm=round(float(np.median(error)), 2),
        p95_error_mm=round(p95, 2),
        min_mm=round(float(np.percentile(z, 1))),
        max_mm=round(float(np.percentile(z, 99))),
        enabled=bool(0.85 * reference < factor < 1.15 * reference and corr >= 0.90 and p95 <= 35),
    )
    return report


def strong(r):
    obs = r["obs"]
    scores = [p.get("detector_score") or 0 for p in obs]
    radii = [p["r"] for p in obs]
    return (
        r["status"] == "review"
        and r["quality"] >= 0.68
        and len(obs) >= 2
        and sum(v >= 0.65 for v in scores) >= 2
        and np.median(scores) >= 0.60
        and min(radii) > 0.48 * max(radii)
    )


def calibrated_depth(r, scale, model, near, far):
    if not model["enabled"] or r["anchor"] != "cross" or not strong(r):
        return None
    if any(p["direct"] for p in r["path"]):
        return None
    fit = fit_motion(r["obs"], scale)
    if fit is None:
        return None
    z = round(model["factor_mm"] / fit["slope"])
    margin = max(45, 2 * model["p95_error_mm"], z * fit["slope_change"] + 25)
    if not near + margin <= z <= far - margin or not model["min_mm"] <= z <= model["max_mm"]:
        return None
    return dict(**fit, depth_mm=z)


def separate_centers(p, q):
    """端部同帧两个不同果心，需有各自的实测与低交叠轮廓。"""
    if not (p["direct"] and q["direct"]) or p["frame"] != q["frame"]:
        return False
    if hypot(p["x"] - q["x"], p["y"] - q["y"]) < 0.59 * (p["r"] + q["r"]):
        return False
    inter = max(0, min(p["x1"], q["x1"]) - max(p["x0"], q["x0"])) * max(
        0, min(p["y1"], q["y1"]) - max(p["y0"], q["y0"])
    )
    area = sum((n["x1"] - n["x0"]) * (n["y1"] - n["y0"]) for n in [p, q])
    return inter <= 0.17 * (area - inter)


def nearby_conflict(row, others, scale, *, edge=False):
    """Prevent a recovered segment from displacing a previously accepted fruit."""
    own = {p["frame"]: p for p in row["path"]}
    for other in others:
        r = min(row["best"]["r"], other["best"]["r"])
        if hypot(row["x"] - other["x"], row["y"] - other["y"]) > max(1.6 * r, 16 * scale):
            continue
        if abs(row["depth_mm"] - other["depth_mm"]) > 100:
            continue
        # 同一时刻在多个视角都能分辨的两个相邻果心允许共存。
        distances = [
            hypot(p["x"] - own[p["frame"]]["x"], p["y"] - own[p["frame"]]["y"])
            for p in other["path"]
            if p["frame"] in own
        ]
        if edge and any(separate_centers(row["best"], p) for p in other["path"]):
            continue
        if sum(d > 1.1 * r for d in distances) < 2:
            return True
    return False


def bridge(rows, origins, w, scale, near, far, reference, anchors, model):
    """Join only mutually unambiguous, non-overlapping fragments across the centre."""
    by_start = defaultdict(list)
    for i, r in enumerate(rows):
        if r["anchor"] == "partial" and strong(r):
            by_start[r["path"][0]["frame"]].append(i)
    opts = []
    for i, a in enumerate(rows):
        if a["anchor"] != "partial" or not strong(a):
            continue
        end = a["path"][-1]
        for gap in range(1, 5):
            for j in by_start[end["frame"] + gap]:
                b = rows[j]
                start = b["path"][0]
                if (end["x"] - w / 2) * (start["x"] - w / 2) > 0:
                    continue
                if abs(end["y"] - start["y"]) > 14 * scale:
                    continue
                if any(not any(n["direct"] for n in p["obs"]) for p in [a, b]):
                    continue
                if abs(a["depth_mm"] - b["depth_mm"]) > 35:
                    continue
                if abs(np.log(start["r"] / end["r"])) > 0.33:
                    continue
                if np.mean(abs(np.array(end["tone"]) - start["tone"])) > 35:
                    continue
                path = a["path"] + b["path"]
                fit = fit_motion(poses(path, scale), scale)
                if not fit:
                    continue
                merged = decide(path, origins, w, scale, near, far, reference, anchors)
                if merged["status"] != "counted" or merged["anchor"] != "cross":
                    continue
                if abs(model["factor_mm"] / fit["slope"] - merged["depth_mm"]) > 40:
                    continue
                opts.append((i, j, merged, fit))
    degrees = Counter(k for i, j, _, _ in opts for k in (i, j))
    return [(i, j, m, fit) for i, j, m, fit in opts if degrees[i] == degrees[j] == 1]


def flow_check(read_frame, from_node, to_frame, shift, scale):
    """Check one unseen viewpoint with forward/backward local optical flow."""
    a = read_frame(from_node["frame"])[0]
    b, z, source = read_frame(to_frame)
    x, y = from_node["x"], from_node["y"]
    r = max(5, round(0.43 * from_node["r"] / scale))
    p = np.array([[x / scale + u, y / scale + v] for u in (-r, 0, r) for v in (-r, 0, r)], "f")
    cfg = dict(winSize=(21, 21), maxLevel=1, flags=cv.OPTFLOW_USE_INITIAL_FLOW)
    q, ok, _ = cv.calcOpticalFlowPyrLK(a, b, p, p + np.float32([shift, 0]), **cfg)
    back, check, _ = cv.calcOpticalFlowPyrLK(b, a, q, p.copy(), **cfg)
    delta = q - p
    valid = (
        (ok.ravel() > 0)
        & (check.ravel() > 0)
        & (np.linalg.norm(back - p, axis=1) < 1.2)
        & (abs(delta[:, 0] - shift) < 8)
        & (abs(delta[:, 1]) < 7)
    )
    if not valid[4] or valid.sum() < 6:
        return None
    dx, dy = np.median(delta[valid], axis=0)
    if np.sum(valid & (np.linalg.norm(delta - [dx, dy], axis=1) < 2.6)) < 6:
        return None
    u, v = x / scale + dx, y / scale + dy
    if not 14 <= u < b.shape[1] - 14 or not 14 <= v < b.shape[0] - 14:
        return None
    p1 = cv.getRectSubPix(a, (27, 27), (float(x / scale), float(y / scale)))
    p2 = cv.getRectSubPix(b, (27, 27), (float(u), float(v)))
    if min(p1.std(), p2.std()) < 10:
        return None
    corr = float(cv.matchTemplate(p1, p2, cv.TM_CCOEFF_NORMED)[0, 0])
    if corr < 0.74:
        return None
    xx, yy = round(float(u * scale)), round(float(v * scale))
    rad = 4 * scale
    sl = np.s_[yy - rad : yy + rad + 1, xx - rad : xx + rad + 1]
    measured = z[sl][(source[sl] == 1) & (z[sl] > 0)]
    if (
        len(measured) < 0.55 * z[sl].size
        or np.percentile(abs(measured.astype(float) - np.median(measured)), 80) > 25
    ):
        return None
    return dict(
        check_frame=to_frame,
        check_x=xx,
        check_y=yy,
        correlation=round(corr, 3),
        check_mm=round(float(np.median(measured))),
    )


def partial_evidence(r, origins, w, scale, near, far, model, read_frame):
    if r["anchor"] != "partial" or not strong(r):
        return None
    obs = r["obs"]
    measured = [n["depth_mm"] for n in obs if n["direct"]]
    if len(measured) < 2 or np.ptp(measured) > 40:
        return None
    z = r["depth_mm"]
    if not near + 35 <= z <= far - 35:
        return None
    slope = model["factor_mm"] / z
    u = np.array([-n["origin"] / scale for n in obs])
    x = np.array([n["x"] / scale for n in obs])
    y = np.array([n["y"] / scale for n in obs])
    if np.ptp(u) < 75 or np.ptp(x - u * slope) > 9 or np.ptp(y) > 10:
        return None
    if any(abs(a["frame"] - b["frame"]) > 2 for a, b in zip(obs, obs[1:])):
        return None
    center = w / scale / 2
    direction = 1 if abs(x[-1] - center) < abs(x[0] - center) else -1
    last = obs[-1] if direction > 0 else obs[0]
    if not last["direct"]:
        return None
    f = last["frame"] + direction
    if not 0 <= f < len(origins):
        return None
    delta = (last["origin"] - origins[f]) / scale * slope
    offset = center - last["x"] / scale
    if (
        delta * offset <= 0
        or abs(delta) < 15
        or abs(offset) > min(0.29 * w / scale, 1.65 * abs(delta))
    ):
        return None
    check = flow_check(read_frame, last, f, delta, scale)
    if not check or abs(check["check_mm"] - z) > 30:
        return None
    if abs(check["check_x"] / scale - center) > 0.11 * w / scale:
        return None
    # 投影只用于给长图定位，不伪造一条 YOLO 观测，也不把光流位置用于判色或量尺。
    cx = round(w / 2 + last["origin"] - offset * scale / slope)
    cy = round(float(last["y"] + (check["check_y"] - last["y"]) * offset / delta))
    if not min(origins) <= cx - w / 2 <= max(origins):
        return None
    return dict(**check, project_x=cx, project_y=cy)


def edge_evidence(row, origins, width, scale, near, far, model):
    """单视角只在扫描端部例外。用实测深度反推另一机位的果心必须已出画。"""
    if (
        not model.get("validated")
        or row["anchor"] != "end"
        or row["views"] != 1
        or row["depth_basis"] != "sensor"
        or row["quality"] < 0.65
        or (row["detector_score"] or 0) < 0.70
    ):
        return
    p = row["best"]
    z = row["depth_mm"]
    if not p["direct"] or not near + 25 <= z <= far - 25 or p["r"] < 9 * scale:
        return
    if min(p["x"], width - p["x"]) < 0.8 * p["r"]:
        return
    positions = sorted(set(origins))
    if len(positions) < 3 or p["origin"] not in (positions[0], positions[-1]):
        return
    left = p["origin"] == positions[0]
    other = positions[1] if left else positions[-2]
    shift = (p["origin"] - other) * model["factor_mm"] / z
    projected = p["x"] + shift
    margin = max(2 * scale, 0.03 * abs(shift))
    if (projected if left else width - projected) > -margin:
        return
    return dict(
        check_frame=list(origins).index(other),
        project_x=round(projected, 2),
        project_y=round(p["y"], 2),
        span=abs(other - p["origin"]) / scale,
    )


def recover(rows, origins, w, scale, near, far, reference, anchors, file, doc, consensus=False):
    from .fruit_evidence import validate_motion, motion_candidate, flag_tracks

    model = calibrate(rows, scale, reference)
    validate_motion(rows, scale, model)
    if not model["enabled"]:
        return model

    @lru_cache(maxsize=6)
    def frame(i):
        a, z, src = planes(file.parent, doc["frames"][i])
        gray = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
        if scale > 1:
            gray = cv.resize(gray, None, fx=1 / scale, fy=1 / scale, interpolation=cv.INTER_AREA)
        return gray, z, src

    accepted = [r for r in rows if r["status"] == "counted"]
    remove = set()
    for i, j, m, fit in bridge(rows, origins, w, scale, near, far, reference, anchors, model):
        if nearby_conflict(m, accepted, scale):
            continue
        m.update(reason="跨遮挡重连", recovery="bridge", evidence=fit)
        accepted.append(m)
        rows[i] = m
        remove.add(j)
    rows[:] = [r for i, r in enumerate(rows) if i not in remove]
    for r in sorted(rows, key=lambda t: (-t["views"], -t["quality"])):
        if r["status"] != "review" or r["reason"] == "疑似与附近轨迹重复":
            continue
        fit = calibrated_depth(r, scale, model, near, far)
        if fit:
            change = dict(
                depth_mm=fit["depth_mm"],
                depth_basis="calibrated_motion",
                reason="多视角视差估深",
                recovery="motion",
                evidence=fit,
            )
        else:
            fit = partial_evidence(r, origins, w, scale, near, far, model, frame)
            if not fit:
                continue
            change = dict(
                x=fit["project_x"],
                y=fit["project_y"],
                anchor="projected",
                reason="实测深度与邻帧光流支持",
                recovery="projected",
                evidence=fit,
            )
        if nearby_conflict(dict(r, **change), accepted, scale):
            continue
        r.update(status="counted", **change)
        accepted.append(r)
    # 保留原算法的判定优先级。新增路径只处理仍未确认且无直接测深的轨迹。
    for r in sorted(rows, key=lambda t: (-t["views"], -t["quality"])):
        if r["status"] != "review" or r["reason"] == "疑似与附近轨迹重复":
            continue
        fit = motion_candidate(r, scale, model, near, far, accepted)
        if not fit or nearby_conflict(dict(r, depth_mm=fit["depth_mm"]), accepted, scale):
            continue
        r.update(
            status="counted",
            reason="多视角运动与局部深度复核",
            depth_mm=fit["depth_mm"],
            depth_basis="calibrated_motion",
            recovery="robust_motion",
            evidence=fit,
        )
        accepted.append(r)
    # 只补录原图中已经独立检测到的果实。优先保留多帧证据和高分端点。
    for r in sorted(rows, key=lambda t: -(t["detector_score"] or 0)):
        if r["status"] != "review" or r["reason"] != "仅一个独立视角":
            continue
        fit = edge_evidence(r, origins, w, scale, near, far, model)
        if not fit or nearby_conflict(r, accepted, scale, edge=True):
            continue
        r.update(
            status="counted",
            reason="端部实测且相邻机位已出画",
            recovery="sensor_edge",
            evidence=fit,
        )
        accepted.append(r)
    from .fruit_joint import recover_joint

    recover_joint(rows, accepted, scale, model, near, far, w)
    if consensus:
        from .fruit_consensus import recover_cluster

        recover_cluster(rows, accepted, scale, model, near, far, w)
    model["appearance_review"] = flag_tracks(rows, scale)
    if consensus:
        from .fruit_consensus import guard_occlusion

        model["appearance_review"]["occlusion"] = guard_occlusion(rows, scale)
    frame.cache_clear()
    return model


def export_recovery(folder, rows, model):
    records = [
        dict(
            id=r["id"],
            method=r["recovery"],
            frame=r["frame"],
            depth_mm=r["depth_mm"],
            views=r["views"],
            **{k: v for k, v in r["evidence"].items() if k != "depth_mm"},
        )
        for r in rows
        if r.get("recovery")
    ]
    fields = "id method frame depth_mm views slope span residual slope_change support neighbors omit check_frame check_x check_y correlation check_mm project_x project_y motion_mm weak direct_views".split()
    table(folder / "recovery.csv", fields, records)
    return dict(calibration=model, added=dict(Counter(p["method"] for p in records)))
