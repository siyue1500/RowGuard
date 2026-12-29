"""Evaluate the two projected silhouettes before accepting a new cut."""

import numpy as np
from .protect import status
from .warp import min_path


def project(d, n, o):
    # Invert the actual subpixel warp used for this overlap, not just dx.
    # 把观测中心从原帧坐标送回接缝所在的小条带。记录的位移以 1/64 像素为单位。
    h, w = d["cost"].shape
    target = np.float32([o["x"] - 360 + n * w, o["y"]])
    p = target.copy()
    for _ in range(5):
        x, y = np.rint(np.clip(p, [0, 0], [w - 1, h - 1])).astype(int)
        p = target - d["offsets"][n, y, x] / 64.0
    x, y = map(int, np.rint(p))
    if not 0 <= y < h or not 0 <= x < w or abs(x - target[0]) > w * 0.39:
        return None
    if np.linalg.norm(p + d["offsets"][n, y, x] / 64.0 - target) > 2.5:
        return None
    return x, y, o["r"]


def assess(p, a, b):
    # Quantify the portions of the same two silhouettes wholly owned by one
    # view. A path between separated projections may show both or neither.
    # 用逐行圆弦近似果实。第一个圆统计缝左保留比例，第二个圆统计缝右保留比例。
    # 同一颗果子的两次投影若都留下，比例接近 (1,1)，都被切掉则接近 (0,0)。
    fractions = []
    for n, (x, y, r) in enumerate([a, b]):
        dy = np.arange(-r, r + 1)
        hw = np.sqrt(np.maximum(0, r * r - dy * dy))
        left = np.clip(p[y + dy] - x + hw, 0, 2 * hw).sum() / (2 * hw.sum())
        fractions.append(float(1 - left if n else left))
    return fractions


def objective(p, items):
    count = 0
    mix = 0
    for a, b, *_ in items:
        l, r = assess(p, a, b)
        # 完整保留要求一侧超过 97.5%，另一侧低于 2.5%。mix 越小，两侧取舍越明确。
        count += int(max(l, r) > 0.975 and min(l, r) < 0.025)
        mix += 1 - abs(l - r)
    return count, mix


def reroute(d, p, items, prior, locked):
    if not items:
        return p
    h, w = d["cost"].shape
    xs = np.arange(w)[None, :] + 0.5
    drift = abs(xs - p[:, None])
    exclusion = np.zeros_like(d["cost"])
    quality = np.zeros_like(exclusion)
    taper = np.zeros(h)
    for a, b, qa, qb, _ in items:
        x, y, r = a
        u, v, s = b
        low = min(y - r, v - s) - 2
        high = max(y + r, v + s) + 3
        yy = np.arange(low, high)
        # 两份投影加上中间空隙一起保护。即便缝穿过空隙时没有碰到果肉，也可能造成重复或漏果。
        l = np.minimum(
            x - np.sqrt(np.maximum(0, (r + 2) ** 2 - (yy - y) ** 2)),
            u - np.sqrt(np.maximum(0, (s + 2) ** 2 - (yy - v) ** 2)),
        )
        right = np.maximum(
            x + np.sqrt(np.maximum(0, (r + 2) ** 2 - (yy - y) ** 2)),
            u + np.sqrt(np.maximum(0, (s + 2) ** 2 - (yy - v) ** 2)),
        )
        exclusion[low:high] += (xs >= l[:, None]) & (xs <= right[:, None])
        # Penalise choosing the lower-quality source, not just crossing a core.
        quality[low:high] += np.clip((qa - qb) * 95, -15, 15) * np.where(xs < (x + u) / 2, 1, -1)
        if status(p, a, b) != "whole":
            taper = np.maximum(taper, np.clip((105 - np.abs(np.arange(h) - y)) / 50.0, 0, 1))
    if not taper.any():
        return p
    # 偏离旧缝越远代价越大。重新选缝还要尊重之前锁定的吊绳等结构。
    base = d["cost"] + 0.64 * drift + 4 * (drift > 3)

    # Lock metal. A shear guard may move farther away from the distorted
    # object, but must never transfer pixels back to the rejected side.
    def forbidden(kind, lo, hi, left, right):
        old = p[lo:hi, None]
        if kind == "hanger":
            return drift[lo:hi] > 1.5
        return np.where(
            old < left,
            xs > np.maximum(old + 1.5, left - 4),
            np.where(old > right, xs < np.minimum(old - 1.5, right + 4), drift[lo:hi] > 1.5),
        )

    for note in prior:
        _, lo, hi, *_ = note
        base[lo:hi] += 20000 * forbidden(*note)

    def energy(path):
        return d["cost"][np.arange(h), np.clip(path.astype(int), 0, w - 1)].mean()

    baseline = energy(p)
    now = objective(p, items)
    best = p
    bestscore = -1e9
    # 分别尝试不同避让强度和左右倾向，每次仍由动态规划找一条连续的缝。
    for strength, preference, bias in [
        (155, 1, 0),
        (350, 0, 0),
        (500, 1, 0),
        (220, 1, -0.28),
        (220, 1, 0.28),
    ]:
        candidate = min_path(
            base + exclusion * strength + quality * preference + bias * xs * taper[:, None]
        )[:, 0]
        candidate = (p + taper * (candidate - p)).astype(np.float32)
        if np.max(abs(np.diff(candidate))) > 2.25:
            continue
        if any(
            forbidden(*note)[
                np.arange(note[2] - note[1]),
                np.clip(candidate[note[1] : note[2]].astype(int), 0, w - 1),
            ].any()
            for note in prior
        ):
            continue
        gain = energy(candidate) - baseline
        if gain > 1.65:
            continue
        # Retain pre-existing local guarantees, even on a competing ID.
        if any(status(candidate, v["a"], v["b"]) not in ("whole", v["after"]) for v in locked):
            continue
        if any(status(candidate, a, b) not in ("whole", status(p, a, b)) for a, b, *_ in items):
            continue
        count, mix = objective(candidate, items)
        # 同时要求完整果实数增加、混合指标下降。若候选不合格就沿用原接缝。
        if count <= now[0] or mix >= now[1]:
            continue
        q = sum((qa - qb) * (1 if candidate[a[1]] >= a[0] else -1) for a, b, qa, qb, _ in items)
        score = 100 * count - 10 * mix - 3 * gain + q
        if score > bestscore:
            bestscore = score
            best = candidate
    return best


class Controller:
    def __init__(self, tracks, pos, s):
        self.tracks = tracks
        sel = [0]
        for i in range(1, len(pos) - 1):
            if pos[i] - pos[sel[-1]] >= 24 and pos[-1] - pos[i] >= 24:
                sel.append(i)
        sel.append(len(pos) - 1)
        self.centers = [(i, int(pos[-1] - pos[i] + 360)) for i in reversed(sel)]
        self.index = 0
        self.audit = []
        self.s = s

    def choose(self, d, path, prior, locked):
        # 按锚点确定这颗果实属于哪段重叠区，再在这对照片中分别投影。
        (i, x), (j, end) = self.centers[self.index : self.index + 2]
        self.index += 1
        assert end - x == d["cost"].shape[1]
        items = []
        for t in self.tracks:
            # 每个锚点仅分配一次。归属确认后横坐标会变成原生像素，4K 下
            # 不能再拿这个三倍坐标匹配后续 720 参考尺度条带，否则会覆盖来源帧。
            if t["mode"] != "cross" or "frames" in t or not x <= t["x"] < end:
                continue
            obs = {a["i"]: a for a in t["obs"]}
            t["frames"] = [i, j]
            # 只有稳定轨迹且两张照片都观测到该果实，才允许它影响接缝。
            if not t["stable"] or i not in obs or j not in obs:
                continue
            a, b = project(d, 0, obs[i]), project(d, 1, obs[j])
            if not a or not b:
                continue
            if abs(a[0] - b[0]) > 27 or abs(a[1] - b[1]) > 12:
                continue
            if abs(t["x"] - x - (a[0] + b[0]) * 0.5) > 18:
                continue
            # Do not let an unmatched foreground/background transition move the cut.
            if min(a[1] - a[2], b[1] - b[2]) < 3 or max(a[1] + a[2], b[1] + b[2]) + 3 > len(path):
                continue
            items.append((a, b, obs[i]["q"], obs[j]["q"], t))
        new = reroute(d, path, items, prior, locked)
        for a, b, qa, qb, t in items:
            before = status(path, a, b)
            after = status(new, a, b)
            f = assess(new, a, b)
            # whole 时才给出主帧。记录的是近似圆的保留比例，无法直接当作真实果实分割精度。
            t.update(
                before=before,
                after=after,
                owner=([i, j][np.argmax(f)] if after == "whole" else None),
                fractions=[round(n, 4) for n in f],
                a=a,
                b=b,
            )
        for v in locked:
            v["scan"] = status(new, v["a"], v["b"])
        self.audit.append(
            dict(
                i=i,
                j=j,
                origin=x,
                changed=int(np.count_nonzero(abs(path - new) > 0.5)),
                candidates=len(items),
            )
        )
        return new
