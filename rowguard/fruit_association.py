"""Group-local trajectories and a single colour vote per physical candidate."""

from collections import Counter, defaultdict
from math import hypot, log
import numpy as np

from .fruit_vision import observation_weight
from .tracks import solve

COLORS = ("red", "orange", "yellow", "green")
BINS = (*COLORS, "unknown")


def maturity(votes):
    """判色只生成属性，颜色没有共识的果实仍有自己的轨迹及计数。"""
    top, second = sorted(COLORS, key=lambda c: -votes[c])[:2]
    total = sum(votes.values())
    confidence = votes[top] / total if total else 0
    label = top if confidence >= 0.55 and votes[top] - votes[second] >= 0.13 * total else "unknown"
    return label, round(confidence, 4)


def core_depth(mask, box, z, source):
    """Prefer direct readings in the fruit centre. Retain weak depth only as a hint."""
    x, y, u, v = box
    yy, xx = np.ogrid[: v - y, : u - x]
    core = mask & (((xx + 0.5) / (u - x) - 0.5) ** 2 + ((yy + 0.5) / (v - y) - 0.5) ** 2 <= 0.26**2)
    depth = z[y:v, x:u]
    tag = source[y:v, x:u]
    n = int(core.sum())
    for direct in (True, False):
        use = core & (depth > 0)
        if direct:
            use &= tag == 1
        values = depth[use]
        if values.size < max(5, n * 0.2):
            continue
        mid = float(np.median(values))
        if np.mean(abs(values.astype(float) - mid) < max(40, 0.065 * mid)) < 0.65:
            continue
        return round(mid), bool(direct)
    return None, False


def link_cost(a, b, scale, reference):
    """Image motion, source appearance and location must agree even with a prior ID."""
    step = b["frame"] - a["frame"]
    dy = abs(a["y"] - b["y"]) / scale
    if dy > 10 + 3 * step:
        return
    ratio = abs(log(a["r"] / b["r"]))
    if ratio > 0.64:
        return
    prior = a["seed"] is not None and a["seed"] == b["seed"]
    depths = [d["depth_mm"] for d in (a, b) if d["depth_mm"]]
    dz = abs(depths[0] - depths[-1]) if len(depths) == 2 else 0
    if dz > 120 and a["direct"] and b["direct"]:
        return
    movement = (a["origin"] - b["origin"]) / scale
    shift = (b["x"] - a["x"]) / scale
    # 有些输入是正射条带，另一些是透视横移。前者共享同一位移，后者近处移动更快。
    err = abs(shift - movement)
    if depths:
        prediction = movement * reference / (sum(depths) / len(depths))
        err = min(abs(shift - prediction), err + 0.03 * abs(movement))
    if err > min(60, 13 + 0.25 * abs(movement)) and not (prior and err < 75):
        return
    gap = sum(abs(a["votes"][c] - b["votes"][c]) for c in COLORS) * 0.5
    # 红橙交界可能随光照变化，跨越红青的关联要以较强的外观证据为前提。
    tone = sum(abs(p - q) for p, q in zip(a["tone"], b["tone"])) / 3
    if tone > 63 and not prior:
        return
    if gap > 0.80 and tone > 39 and not prior:
        return
    cost = (
        0.67 * err
        + 1.13 * dy
        + 16 * ratio
        + 0.053 * min(180, dz)
        + 7 * gap
        + 0.18 * tone
        + 5.8 * (step - 1)
    )
    if prior:
        cost -= 10
    if a["seed"] and b["seed"] and not prior:
        cost += 5
    if cost < 41:
        return max(0.05, cost)


def associate(nodes, scale, reference, max_gap=5, *, far_mm=None):
    """Solve a one-to-one temporal graph. Never join detections from the same frame."""
    edges = []
    index = defaultdict(list)
    for j, b in enumerate(nodes):
        row = int(b["y"] / (32 * scale))
        for f in range(max(0, b["frame"] - max_gap), b["frame"]):
            for key in range(row - 1, row + 2):
                for i in index.get((f, key), ()):
                    if far_mm:
                        # 缺测区的背景深度可能达数米。限制最小视差，避免横移时把几乎
                        # 停在同一像素位置的两串果实误连。保留正射模型及定位余量。
                        a = nodes[i]
                        travel = (a["origin"] - b["origin"]) / scale
                        observed = (b["x"] - a["x"]) / scale
                        if (
                            abs(travel) > 55
                            and np.sign(travel) * observed
                            < 0.78 * min(1, reference / far_mm) * abs(travel) - 6
                        ):
                            continue
                    cost = link_cost(nodes[i], b, scale, reference)
                    if cost is not None:
                        edges.append((i, j, cost))
        index[b["frame"], row].append(j)
    return [[nodes[i] for i in path] for path in solve(len(nodes), edges)]


def poses(path, scale):
    # 停车连拍只保留质量最好的观测，避免同一角度反复投票。
    keep = []
    for n in sorted(path, key=observation_weight, reverse=True):
        if all(abs(n["origin"] - q["origin"]) >= 3 * scale for q in keep):
            keep.append(n)
    return sorted(keep, key=lambda a: a["frame"])


def disparity(obs, scale, reference):
    """Only infer missing distance if several widely separated positions agree."""
    if len(obs) < 3:
        return None
    u = np.array([-q["origin"] for q in obs], float) / scale
    x = np.array([q["x"] for q in obs], float) / scale
    if np.ptp(u) < 100:
        return None
    u -= u.mean()
    x -= x.mean()
    k = float((u @ x) / (u @ u))
    if not 0.25 < k < 3 or np.max(abs(x - k * u)) > 4.0:
        return None
    return round(reference / k)


def locate(path, origins, width, scale):
    """Calculate a panorama coordinate by interpolating the central crossing."""
    center = width / 2
    cross = []
    for a, b in zip(path, path[1:]):
        dx = b["x"] - a["x"]
        if a["origin"] == b["origin"] or not dx:
            continue
        t = (center - a["x"]) / dx
        if 0 <= t <= 1 and dx * (a["origin"] - b["origin"]) > 0:
            cross.append(
                (
                    observation_weight(a) + observation_weight(b),
                    center + (1 - t) * a["origin"] + t * b["origin"],
                    (1 - t) * a["y"] + t * b["y"],
                )
            )
    if cross:
        _, x, y = max(cross)
        return x, y, "cross"
    # 首尾可见但始终未过线的果实属于端部。中间消失或被遮挡的残段单独保留。
    a = max(path, key=lambda n: observation_weight(n) - 0.4 * abs(n["x"] - center) / width)
    x = a["x"] + a["origin"]
    ends = [
        q
        for q in path
        if (q["origin"] == max(origins) and q["x"] >= center)
        or (q["origin"] == min(origins) and q["x"] <= center)
    ]
    if ends:
        q = max(ends, key=observation_weight)
        return q["x"] + q["origin"], q["y"], "end"
    return x, a["y"], "partial"


def decide(path, origins, width, scale, near, far, reference, anchors):
    obs = poses(path, scale)
    best = max(obs, key=observation_weight)
    x, y, mode = locate(path, origins, width, scale)
    seeds = Counter(n["seed"] for n in obs if n["seed"])
    if seeds:
        seed, n = seeds.most_common(1)[0]
        if n > len(obs) / 2 and seed in anchors:
            u, v = anchors[seed]
            if hypot(u - x, v - y) < max(best["r"] * 1.5, 20 * scale):
                x, y = u, v
    votes = {c: sum(observation_weight(n) * n["votes"][c] for n in obs) for c in COLORS}
    color, confidence = maturity(votes)
    measured = [n["depth_mm"] for n in obs if n["direct"]]
    estimated = [n["depth_mm"] for n in obs if n["depth_mm"] is not None]
    pred = disparity(obs, scale, reference)
    depth = int(np.median(measured)) if measured else pred
    kind = "sensor" if measured else "motion" if pred else "missing"
    quality = round(float(np.median([a["quality"] for a in obs])), 4)
    status, reason = "counted", "组内确认"
    if measured and all(z < max(1, near) or z > far for z in measured):
        status, reason = "excluded", "果心实测超出前景范围"
    elif len(obs) < 2:
        status, reason = "review", "仅一个独立视角"
    elif depth is None:
        status, reason = "review", "没有可信的深度依据"
    elif not measured and (
        not estimated
        or abs(float(np.median(estimated)) - depth) > 75
        or not near + 30 <= depth <= far - 30
    ):
        status, reason = "review", "视差估深缺少一致的近景支持"
    elif measured and (not max(near, 1) <= depth <= far or np.ptp(measured) > 130):
        status, reason = "review", "果心深度冲突"
    elif mode == "partial":
        status, reason = "review", "遮挡或断轨，未穿过中心线"
    elif quality < 0.46:
        status, reason = "review", "轮廓不稳定"
    return dict(
        x=round(x),
        y=round(y),
        status=status,
        reason=reason,
        color=color,
        confidence=round(confidence, 4),
        quality=quality,
        detector_score=best.get("detector_score"),
        frame=best["frame"],
        views=len(obs),
        depth_mm=depth,
        depth_basis=kind,
        anchor=mode,
        path=path,
        best=best,
        obs=obs,
    )


def guard_fragments(records):
    """Keep uncertain collisions visible, without merging two neighbours seen together."""
    accepted = []
    for obj in sorted(records, key=lambda q: (-q["views"], -q["quality"], q["x"])):
        if obj["status"] != "counted":
            continue
        for other in accepted:
            r = min(obj["best"]["r"], other["best"]["r"])
            if hypot(obj["x"] - other["x"], obj["y"] - other["y"]) > 1.15 * r:
                continue
            if abs(obj["depth_mm"] - other["depth_mm"]) > 95:
                continue
            overlap = {n["frame"]: n for n in other["path"]}
            simultaneous = [(overlap[n["frame"]], n) for n in obj["path"] if n["frame"] in overlap]
            if any(hypot(a["x"] - b["x"], a["y"] - b["y"]) > 1.1 * r for a, b in simultaneous):
                continue
            obj.update(status="review", reason="疑似与附近轨迹重复")
            break
        else:
            accepted.append(obj)
