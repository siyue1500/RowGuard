"""Associate detections across a sequence, then anchor each track at its central crossing."""

import cv2 as cv
import numpy as np

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from .protect import cores


def solve(n, edges):
    """Minimum-cost path cover of a time-ordered DAG, including a stop at every node."""
    # 这里沿用温室实拍实验中的全局匹配。一个节点代表“一帧里的一次检测”，一串节点才是一条轨迹。
    if not n:
        return []
    # Unit matching on separate predecessor/successor copies permits long
    # tracks but forbids branching and reusing a detection in several IDs.
    # 矩阵有 n 行、2n 列。第 i 行选后继，前 n 列是真检测，后 n 列是每行私有的停止选项，成本 45。
    r = list(range(n))
    c = list(range(n, 2 * n))
    w = [45.0] * n
    for a, b, cost in edges:
        # 只允许从早到晚，禁止成环。0.01 让零成本的真实连接在稀疏矩阵中仍有非零权重。
        if a >= b:
            raise ValueError("edges must advance in time")
        if cost < 45:
            r.append(a)
            c.append(b)
            w.append(0.01 + cost)
    mat = coo_matrix((w, (r, c)), shape=(n, n * 2)).tocsr()
    # 每行选一次，每列至多被选一次。例子里 A→C 最便宜，但会抢走 B 唯一的好选择，
    # 同时比较所有边后有可能选择 A→D 和 B→C，总成本更低。
    rows, cols = min_weight_full_bipartite_matching(mat)
    nxt = {int(i): int(j) for i, j in zip(rows, cols) if j < n}
    # 无人指向的节点是轨迹起点。依次跟随 nxt，得到互不复用检测的路径。
    starts = sorted(set(range(n)) - set(nxt.values()))
    paths = []
    for i in starts:
        track = [i]
        while i in nxt:
            i = nxt[i]
            track.append(i)
        paths.append(track)
    # 这里能保证所有检测都分配出去。漏检的果实没有节点，一颗真果也可能断成两条路径。
    assert sum(map(len, paths)) == n
    return paths


def anchor(obs, pos):
    # One crossing per track, even if the camera stalls around the centre.
    # 先有轨迹，才有过线。360 是本项目 720 宽工作图的中心列，单位是像素。
    hits = []
    for a, b in zip(obs, obs[1:]):
        left, right = pos[a["i"]], pos[b["i"]]
        if left >= right or not a["x"] < 360 <= b["x"]:
            continue
        # 实测 left-0643 从 283 到 414。过线比例 f=(360-283)/(414-283)，约 0.588。
        f = (360 - a["x"]) / (b["x"] - a["x"])
        # pos 是累计行程，图像起点则是总行程减当前行程。插值时两者方向相反。
        hits.append(
            (
                a["q"] + b["q"],
                360 + pos[-1] - left - (right - left) * f,
                (1 - f) * a["y"] + f * b["y"],
            )
        )
    if hits:
        # 同一条轨迹若多次过线，保留两次观测质量之和最高的一次作为长图锚点。
        _, x, y = max(hits)
        return "cross", x, y
    # Endcaps come from the first/last actual photograph. These fruit
    # never cross the line, so assign their native coordinates directly.
    # 首尾没有机会过线的果实可使用首末照片。中段漏过线的候选不会凭空生成坐标。
    if obs[0]["i"] == 0 and obs[0]["x"] >= 360:
        return "end", pos[-1] + obs[0]["x"], obs[0]["y"]
    if obs[-1]["i"] == len(pos) - 1 and obs[-1]["x"] < 360:
        return "end", obs[-1]["x"], obs[-1]["y"]
    return None


def consistent(a, b, x, y, u, v):
    """Reject nearby lookalikes by searching beyond the candidate's own core."""
    # 双向检查附近有没有更像的另一颗果实，避免连续一串相似果子错配一个位置。
    for src, dst, sx, sy, tx, ty in [(a, b, x, y, u, v), (b, a, u, v, x, y)]:
        r = 18
        x0 = max(r, tx - 31)
        y0 = max(r, ty - 13)
        target = dst[y0 - r : ty + 14 + r, x0 - r : tx + 32 + r]
        score = cv.matchTemplate(
            target, src[sy - r : sy + r + 1, sx - r : sx + r + 1], cv.TM_CCOEFF_NORMED
        )
        x1, y1 = tx - x0, ty - y0
        _, peak, _, (a1, b1) = cv.minMaxLoc(score)
        near = score[max(y1 - 6, 0) : y1 + 7, max(x1 - 6, 0) : x1 + 7].max()
        if max(abs(a1 - x1), abs(b1 - y1)) > 8 and peak > near + 0.025:
            return False
    return True


def warm_centres(im, z, band):
    """Supplement the combined foliage/fruit mask using colour-specific peaks."""
    # 叶片、绿茎与黄果在原来的前景掩码里可能连成一片，距离峰值偏向枝条。
    # 在黄色区域再求一次距离变换，允许反光区存在。只补充有深度支持的果心。
    b, g, r = cv.split(im)
    flesh = (r > 122) & (g > 0.61 * r) & (g < 0.97 * r) & (b < 0.8 * g)
    flesh |= (r > 170) & (g > 0.68 * r) & (g < 0.97 * r) & (b < 0.96 * g)
    body = cv.morphologyEx(
        np.uint8(flesh), cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    )
    dt = cv.distanceTransform(body, cv.DIST_L2, 5)
    ys, xs = np.nonzero((dt == cv.dilate(dt, np.ones((15, 15), np.uint8))) & (dt >= 9))
    out = []
    for i in np.argsort(-dt[ys, xs]):
        x, y = int(xs[i]), int(ys[i])
        r = min(18, int(round(dt[y, x])))
        if min(x, y, im.shape[1] - 1 - x, len(im) - 1 - y) < 23:
            continue
        if any(np.hypot(x - u, y - v) < max(r, rad) for u, v, rad, *_ in out):
            continue
        roi = np.s_[y - r : y + r + 1, x - r : x + r + 1]
        valid = band.mask(z[roi], 30) & (body[roi] > 0)
        if valid.mean() < 0.5:
            continue
        dep = float(np.median(z[roi][valid]))
        if np.mean(abs(z[roi][valid].astype("f") - dep) < 65) < 0.75:
            continue
        out.append((x, y, r, dep, np.median(im[roi].reshape(-1, 3), axis=0)))
    return out


def centres(im, z, band):
    main = cores(im, z, band)
    for x, y, r, d, col in warm_centres(im, z, band):
        if not any(np.hypot(u - x, v - y) < 0.9 * max(r, other) for u, v, other, *_ in main):
            main.append((x, y, r, d, col))
    return main


def detect(seq, pos, band, s, reference_mm=800):
    nodes = []
    edges = []
    last = []
    for i, (im, z, src) in enumerate(seq):
        if s > 1:
            im = cv.resize(im, (720, len(im) // s), interpolation=cv.INTER_AREA)
            z = z[s // 2 :: s, s // 2 :: s]
            src = src[s // 2 :: s, s // 2 :: s]
        now = []
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        for x, y, r, dep, col in centres(im, z, band):
            if not 23 <= x < 697 or y < 23:
                continue
            roi = np.s_[y - 22 : y + 23, x - 22 : x + 23]
            patch = im[roi].copy()
            inner = np.s_[y - r : y + r + 1, x - r : x + r + 1]
            visibility = float(band.mask(z[inner]).mean())
            support = float((((src[inner] > 0) & (src[inner] <= 2)) & band.mask(z[inner])).mean())
            gradient = cv.Laplacian(cv.cvtColor(patch, cv.COLOR_BGR2GRAY), cv.CV_32F)
            sharp = float(np.clip(np.sqrt(gradient.var()) / 20, 0, 1))
            # q 综合清晰度、可见性、深度来源和离画面中心的远近，用于后续挑选过线位置和取图。
            q = 0.32 * sharp + 0.28 * visibility + 0.18 * support + 0.22 * (1 - abs(x - 360) / 360)
            number = len(nodes)
            nodes.append(dict(i=i, x=x, y=y, r=r, z=round(dep), q=round(q, 4)))
            now.append((number, patch, col))
            for j, prev, prevgray in last:
                movement = pos[i] - pos[j]
                if movement < 5 and i - j > 1:
                    continue
                for prev_id, ref, tone in prev:
                    a = nodes[prev_id]
                    dy = abs(y - a["y"])
                    if dy > 11 + 3 * (i - j) or abs(dep - a["z"]) > 115:
                        continue
                    if min(r, a["r"]) < 0.58 * max(r, a["r"]):
                        continue
                    # 参考平面的像素位移折算到两次观测的平均深度。
                    expected = movement * reference_mm / ((a["z"] + dep) * 0.5)
                    dx = abs(x - a["x"] - expected)
                    if dx > min(53, 11 + 0.28 * movement) or x < a["x"] - 6:
                        continue
                    color = np.mean(abs(col - tone))
                    if color > 43:
                        continue
                    sim = float(cv.matchTemplate(patch, ref[5:-5, 5:-5], cv.TM_CCOEFF_NORMED).max())
                    if sim < (0.67 if i - j == 1 else 0.77):
                        continue
                    # 代价越低越像同一颗。跨帧能接回短时漏检，但每多跳过一帧要多付 9。
                    cost = (
                        0.48 * dx
                        + 0.95 * dy
                        + 0.065 * abs(a["z"] - dep)
                        + 0.23 * color
                        + 1.12 * abs(r - a["r"])
                        + 38 * (1 - sim)
                        + 9 * (i - j - 1)
                    )
                    if cost < 40 and consistent(prevgray, gray, a["x"], a["y"], x, y):
                        edges.append((prev_id, number, cost))
        # 只构造回看三帧以内的候选边。全局指统一求解这些边，不会穷举任意两帧。
        last = (last + [(i, now, gray)])[-3:]
    return nodes, edges


def build(seq, pos, band, s, reference_mm=800):
    nodes, edges = detect(seq, pos, band, s, reference_mm)
    key = "fruit"
    tracks = []
    # 先全局连线，再为每条路径确定一个长图位置。单次检测在此被过滤。
    for path in solve(len(nodes), edges):
        if len(path) < 2:
            continue
        obs = [nodes[j] for j in path]
        hit = anchor(obs, pos)
        if not hit:
            continue
        mode, x, y = hit
        track = dict(mode=mode, x=round(float(x), 2), y=round(float(y), 2), obs=obs)
        tracks.append(track)
    tracks.sort(key=lambda a: a["x"])
    for i, t in enumerate(tracks):
        t["id"] = key + "-" + str(i + 1).zfill(4)
        # 近邻轨迹可能是断轨，也可能真有两颗果。此处取消稳定标记，交给后续保守处理。
        t["stable"] = len(t["obs"]) >= 3 and np.ptp([o["z"] for o in t["obs"]]) <= 150
        # Colliding tracks at nearly the same anchor may be fragments.
        # Never force either identity if there is ambiguity.
        for u in reversed(tracks[:i]):
            if t["x"] - u["x"] > 14:
                break
            if np.hypot(t["x"] - u["x"], t["y"] - u["y"]) < 0.86 * min(
                t["obs"][0]["r"], u["obs"][0]["r"]
            ):
                t["stable"] = u["stable"] = False

    return tracks
