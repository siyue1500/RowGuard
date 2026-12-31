"""Additional evidence for the calibrated, side-on tomato sweep.

Decisions here see only the images of the current counting path. No panorama
prediction is used to accept a frame track, or vice versa.
"""

from math import hypot
import numpy as np


def appearance(score, diameter, tone, isolated):
    """Weak colour/size evidence on cut stalks and dark planter rims.

    These are review flags for this illumination regime, not new ground truth.
    Diameter is measured on a 720-wide reference image. BGR is the median.
    """
    high = max(tone)
    saturation = 255 * (high - min(tone)) / max(high, 1)
    blue, green, red = map(float, tone)
    if red > 1.25 * green and red > blue and high < 95 and score < 0.8 and isolated:
        return "dark_red"
    if green >= 0.72 * red and green > blue and score < 0.7:
        if diameter < 21 and saturation < 120 and high > 135 and isolated:
            return "pale_cut"
        if isolated and diameter < 23 and score < 0.6 and saturation < 150:
            return "isolated_small"
    return ""


def suspect_ribbon(chip):
    """此温室使用并排蓝橙标记带。单一橙色或蓝色均不足以排除果实。"""
    if chip is None or not chip.size:
        return False
    import cv2 as cv

    h, s, v = cv.split(cv.cvtColor(chip, cv.COLOR_BGR2HSV))
    blue = (h >= 97) & (h <= 130) & (s > 100) & (v > 90)
    orange = (h >= 5) & (h <= 22) & (s > 155) & (v > 115)
    # 两条色带须纵向并行，且蓝色在一侧，避免把果实上的高光或细绳作为证据。
    if blue.mean() < 0.13 or orange.mean() < 0.12:
        return False
    rows = (blue.mean(1) > 0.10) & (orange.mean(1) > 0.10)
    return (
        rows.mean() > 0.45
        and abs(np.where(blue)[1].mean() - np.where(orange)[1].mean()) > 0.20 * h.shape[1]
    )


def isolated_tiny(points, radii, scale):
    """仅用于已标定的串生番茄流程。保留单独小目标的记录，转入待核查。"""
    from scipy.spatial import cKDTree

    if len(points) < 3:
        return set()
    dist, _ = cKDTree(points).query(points, k=2)
    return {i for i, r in enumerate(radii) if dist[i, 1] > 105 * scale and r < 11 * scale}


def flag_tracks(rows, scale):
    """Require repeated suspicious appearance across distinct poses."""
    from collections import Counter

    active = [r for r in rows if r["status"] == "counted"]
    if not active:
        return {}
    flags = Counter()
    suspicious = isolated_tiny(
        [(t["x"], t["y"]) for t in active],
        [np.median([p.get("r", float("inf")) for p in t["obs"]]) for t in active],
        scale,
    )
    for i, t in enumerate(active):
        if i in suspicious:
            flags["isolated_tiny"] += 1
            t.update(status="review", reason="孤立小目标缺少同串支持")
            t.pop("recovery", None)
            continue
        if (t["detector_score"] or 0) >= 0.8:
            continue
        isolated = all(
            active_point is t
            or (active_point["detector_score"] or 0) < 0.65
            or hypot(t["x"] - active_point["x"], t["y"] - active_point["y"]) > 55 * scale
            for active_point in active
        )
        obs = t["obs"]
        if len(obs) <= 3 and t.get("best", {}).get("chip"):
            import cv2 as cv

            if suspect_ribbon(cv.imdecode(np.frombuffer(t["best"]["chip"], dtype="u1"), 1)):
                flags["ribbon"] += 1
                t.update(status="review", reason="短轨迹与双色标记带重合")
                t.pop("recovery", None)
                continue
        # 两三次几乎贴着检测下限的响应不足以区分切口和小果。
        if len(obs) <= 3 and all(
            p.get("detector_score") is not None
            and p["detector_score"] < (0.42 if len(obs) == 2 else 0.35)
            for p in obs
        ):
            flags["weak_short"] += 1
            t.update(status="review", reason="短轨迹全部为低分检测")
            t.pop("recovery", None)
            continue
        tags = Counter(
            appearance(p.get("detector_score") or 0, 2 * p["r"] / scale, p["tone"], isolated)
            for p in obs
        )
        tags.pop("", None)
        if (
            not tags
            or sum(tags.values()) < 0.67 * len(obs)
            or max(p.get("detector_score") or 0 for p in obs) >= 0.8
        ):
            continue
        kind = tags.most_common(1)[0][0]
        flags[kind] += 1
        t.update(status="review", reason="疑似暗色非果物" if kind == "dark_red" else "疑似茎秆切口")
        t.pop("recovery", None)
    return dict(flags)


def _estimate(obs, scale, factor, at_end=False):
    """Distance from median long-baseline slopes with a robust consistency check."""
    if len(obs) < (2 if at_end else 3):
        return
    u = np.array([-p["origin"] / scale for p in obs])
    x = np.array([p["x"] / scale for p in obs])
    y = np.array([p["y"] / scale for p in obs])
    span = float(np.ptp(u))
    if span < 95 or np.ptp(y) > 26:
        return
    if np.ptp(y) > 15 and max(abs(y - np.polyval(np.polyfit(u, y, 1), u))) > 8:
        return
    i, j = np.triu_indices(len(u), 1)
    use = (u[j] - u[i]) >= max(0.42 * span, 70)
    if not np.any(use):
        return
    a, b = i[use], j[use]
    slopes = (x[b] - x[a]) / (u[b] - u[a])
    k = float(np.median(slopes))
    if not 0.35 < k < 2.5:
        return
    spread = float(np.percentile(abs(slopes - k), 90)) / k
    dx = x - u * k
    residual = float(np.max(abs(dx - np.median(dx))))
    if spread > 0.105 or residual > 13 or np.ptp(dx) > 19:
        return
    z = round(factor / k)
    # 短行程及端部没有充分的过线证据，须与至少两个视角的有效深度吻合。
    weak = [p["depth_mm"] for p in obs if p["depth_mm"] and abs(p["depth_mm"] - z) <= 100]
    if (
        (at_end or len(obs) < 4 or span < 200)
        and len(weak) < 2
        and not (at_end and len(obs) >= 5 and span >= 125)
    ):
        return
    return dict(
        depth_mm=z,
        slope=k,
        span=round(span, 2),
        residual=round(residual, 3),
        slope_change=round(spread, 4),
        support=len(weak),
    )


def motion_evidence(obs, scale, factor, at_end=False):
    base = _estimate(obs, scale, factor, at_end)
    if base or len(obs) < 5 or at_end:
        return base
    # 仅允许丢弃一个离群位置，剔除后仍要有足够行程。多种解释冲突则不补计。
    fits = []
    for i, p in enumerate(obs):
        keep = obs[:i] + obs[i + 1 :]
        fit = _estimate(keep, scale, factor)
        if not fit or fit["span"] < 260:
            continue
        offset = np.median([q["x"] + fit["slope"] * q["origin"] for q in keep])
        error = abs(p["x"] + fit["slope"] * p["origin"] - offset) / scale
        if 13 <= error <= 36:
            fits.append(dict(fit, omit=p.get("frame")))
    if fits and np.ptp([p["depth_mm"] for p in fits]) <= 35:
        return min(fits, key=lambda f: f["residual"])


def motion_candidate(r, scale, model, near, far, neighbors=()):
    """Supplement only reliable crossings or visible endcaps with no direct depth."""
    if not model.get("validated") or r["anchor"] not in ("end", "cross"):
        return
    if r["quality"] < 0.62 or any(o["direct"] for o in r["path"]):
        return
    obs = r["obs"]
    scores = [p["detector_score"] or 0 for p in obs]
    radii = [p["r"] for p in obs]
    if (
        len(obs) < 2
        or np.median(scores) < 0.53
        or max(scores) < 0.62
        or min(radii) < 0.4 * max(radii)
    ):
        return
    end = r["anchor"] == "end"
    fit = motion_evidence(obs, scale, model["factor_mm"], end)
    if not fit:
        return
    if len(obs) == 2 and (min(scores) < 0.75 or r["quality"] < 0.78):
        return
    z = fit["depth_mm"]
    if end and fit["support"] < 2:
        # 端部短基线仅有运动估深时，再要求附近至少两个有实测依据的独立轨迹支持。
        nearby = [
            p
            for p in neighbors
            if p["depth_basis"] == "sensor"
            and p["views"] >= 3
            and hypot(p["x"] - r["x"], p["y"] - r["y"]) < 120 * scale
            and abs(p["depth_mm"] - z) <= 50
        ]
        if len(nearby) < 2:
            return
        fit["neighbors"] = len(nearby)
    margin = max(65, model["check_p95_mm"] * 2, fit["slope_change"] * z + 30)
    if (
        not near + margin <= z <= far - margin
        or not model["min_mm"] - 35 <= z <= model["max_mm"] + 35
    ):
        return
    return fit


def validate_motion(rows, scale, model):
    """Spatial five-fold calibration. Test on stable measurements, withholding depth in slope calculation."""
    if not model["enabled"]:
        return
    points = []
    for r in rows:
        z = [o["depth_mm"] for o in r["obs"] if o["direct"]]
        if len(z) < 3 or np.ptp(z) > 50:
            continue
        # 使用长基线样本验证。短轨另需同一果实的多个深度提示。
        hidden = [dict(p, depth_mm=None) for p in r["obs"]]
        fit = motion_evidence(hidden, scale, model["factor_mm"])
        if fit:
            points.append((r["x"], fit["slope"], float(np.median(z))))
    if len(points) < 40:
        return
    _, k, z = np.array(sorted(points)).T
    error = np.zeros_like(z)
    for idx in np.array_split(np.arange(len(k)), 5):
        error[idx] = abs(np.median(np.delete(k * z, idx)) / k[idx] - z[idx])
    p95 = float(np.percentile(error, 95))
    model.update(check_p95_mm=round(p95, 2), check_samples=len(points), validated=p95 <= 35)


def flag_panorama(fruits, audit, rgb, scale):
    """Keep detections traceable, including those moved to review."""
    flagged = {}
    for t in fruits:
        if t["score"] >= 0.8:
            continue
        x, y, u, v = (int(t[k]) for k in ("x1", "y1", "x2", "y2"))
        if u <= x or v <= y:
            continue
        tone = np.median(rgb[y:v, x:u], axis=(0, 1))
        # 先判断自身是否可疑。两个相邻的花盆边缘不能互相作为有效果串的证据。
        reason = appearance(t["score"], ((u - x) * (v - y)) ** 0.5 / scale, tone, True)
        if reason:
            flagged[t["id"]] = reason
    reliable = [o for o in fruits if o["id"] not in flagged and o["score"] >= 0.65]
    for t in fruits:
        if t["id"] in flagged and any(
            hypot(o["x"] - t["x"], o["y"] - t["y"]) <= 55 * scale for o in reliable
        ):
            del flagged[t["id"]]
    for t in fruits:
        if t["score"] >= 0.8:
            continue
        x, y = round(t["x"]), round(t["y"])
        r = round(max(t["x2"] - t["x1"], t["y2"] - t["y1"]))
        if suspect_ribbon(rgb[max(0, y - r) : y + r, max(0, x - r) : x + r]):
            flagged[t["id"]] = "ribbon"
    # 近同心且两个框都很弱时，常规 NMS 仍可能把一颗果实切成两个。
    from scipy.spatial import cKDTree

    if fruits:
        centers = cKDTree([(p["x"], p["y"]) for p in fruits])
        for i, j in sorted(centers.query_pairs(15 * scale)):
            a, b = sorted((fruits[i], fruits[j]), key=lambda o: -o["score"])
            if a["id"] in flagged or b["id"] in flagged:
                continue
            w, h = [
                max(0, min(a[k2], b[k2]) - max(a[k1], b[k1]))
                for k1, k2 in [("x1", "x2"), ("y1", "y2")]
            ]
            areas = [(o["x2"] - o["x1"]) * (o["y2"] - o["y1"]) for o in (a, b)]
            # 茎秆把同一果实分成两个响应时，半框往往与整框共用一侧边界。
            # 一般相邻果心只部分相交，不能只凭中心距将它们合并。
            small, big = sorted((a, b), key=lambda o: (o["x2"] - o["x1"]) * (o["y2"] - o["y1"]))
            side = min(abs(a["x1"] - b["x1"]), abs(a["x2"] - b["x2"]))
            if (
                a["score"] >= 0.55
                and b["score"] < 0.50
                and w * h >= 0.95 * min(areas)
                and 0.33 <= min(areas) / max(areas) <= 0.60
                and h >= 0.85 * max(a["y2"] - a["y1"], b["y2"] - b["y1"])
                and small["x2"] - small["x1"] < 0.65 * (big["x2"] - big["x1"])
                and side <= 2 * scale
            ):
                flagged[b["id"]] = "nested_partial"
                continue
            # 顶部或底部只露出一小截时，两框 IoU 偏低，不能套用完整圆形的判据。
            # 同一边缘、果心重合且两框都弱，保留高分框，另一个留在审计表。
            cropped = (
                max(a["y1"], b["y1"]) <= scale or min(a["y2"], b["y2"]) >= rgb.shape[0] - scale
            )
            if (
                cropped
                and a["score"] < 0.65
                and b["score"] < 0.5
                and max(o["y2"] - o["y1"] for o in (a, b)) < 10 * scale
                and hypot(a["x"] - b["x"], a["y"] - b["y"]) < 7 * scale
                and w * h >= 0.40 * min(areas)
            ):
                flagged[b["id"]] = "border_duplicate"
                continue
            if (
                a["score"] < 0.5
                and w * h >= 0.30 * (sum(areas) - w * h)
                and hypot(a["x"] - b["x"], a["y"] - b["y"]) < 0.45 * min(areas) ** 0.5
            ):
                flagged[b["id"]] = "weak_duplicate"
    keep = [o for o in fruits if o["id"] not in flagged]
    tiny = isolated_tiny(
        [(o["x"], o["y"]) for o in keep],
        [((o["x2"] - o["x1"]) * (o["y2"] - o["y1"])) ** 0.5 / 2 for o in keep],
        scale,
    )
    for idx in tiny:
        flagged[keep[idx]["id"]] = "isolated_tiny"
    for row in audit:
        if row["id"] in flagged:
            row["status"] = flagged[row["id"]]
    return [t for t in fruits if t["id"] not in flagged]
