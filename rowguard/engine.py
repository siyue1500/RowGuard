"""Conservative automatic review of registered RGB-D fruit tracks."""

import numpy as np
import cv2 as cv
from .geometry import sample, smooth, invert, ratio, cluster, sharpen
from .io_utils import inside


def chip(scene, a, c):
    # 以观测的果心为中心取边长 2c+1 的正方形。可读取预裁的 npz，也可从完整照片裁。
    if "chip" in a:
        with np.load(scene.root / a["chip"], allow_pickle=False) as data:
            arrays = [data[k] for k in ("rgb", "depth", "source")]
            center = len(arrays[0]) // 2
            if c > center:
                raise ValueError("Insufficient chip support")
            return tuple(
                v[center - c : center + c + 1, center - c : center + c + 1] for v in arrays
            )
    x, y = a["x"], a["y"]
    result = []
    for im in scene.frame(a["i"]):
        if not 0 <= x < im.shape[1] or not 0 <= y < len(im):
            raise ValueError("Centre outside source")
        # 超出边界用常数补齐，使果心始终在 [c,c]。补出的 0 深度不会算作有效测量。
        result.append(
            cv.copyMakeBorder(
                im[max(0, y - c) : y + c + 1, max(0, x - c) : x + c + 1],
                max(0, c - y),
                max(0, y + c + 1 - len(im)),
                max(0, c - x),
                max(0, x + c + 1 - im.shape[1]),
                cv.BORDER_CONSTANT,
            )
        )
    return tuple(result)


def window(im, x, y, c):
    return im[y - c : y + c + 1, x - c : x + c + 1]


def similarity(a, b):
    if a.shape != b.shape or not a.size:
        return 0.0
    return float(cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED)[0, 0])


def locate(scene, t, sources):
    """Find a single locally supported correspondence without accepting distant lookalikes."""
    s = scene.s
    x, y = round(t["x"]), round(t["y"])
    # 轨迹只给大致位置，在附近搜索，避免全图中另一颗长得很像的果实抢走匹配。
    left, top = max(0, x - 40 * s), max(0, y - 25 * s)
    search = scene.rgb[top : y + 25 * s + 1, left : x + 40 * s + 1]
    hits = []
    for a, (rgb, _, _) in sources:
        b = min(a["r"] + 3 * s, 16 * s)
        patch = window(rgb, len(rgb) // 2, len(rgb) // 2, b)
        if min(search.shape[:2]) < 2 * b + 1:
            continue
        # 模板匹配的坐标是模板左上角。加半径 b 才到果心，再加 left、top 回到长图坐标。
        scores = cv.matchTemplate(search, patch, cv.TM_CCOEFF_NORMED)
        v, u = np.indices(scores.shape)
        distance = np.hypot(u + left + b - x, v + top + b - y)
        _, _, _, (j, i) = cv.minMaxLoc(scores - 0.003 * distance / s)
        # 另外保存远处最好分数。若它和目标得分太接近，就有认错果实的风险。
        others = scores[np.hypot(u - j, v - i) > max(15 * s, 1.6 * a["r"])]
        hits.append(
            (float(scores[i, j]), float(others.max(initial=-1)), left + j + b, top + i + b, a["i"])
        )
    if not hits:
        return None
    quality = {a["i"]: a.get("q", 0) for a, _ in sources}
    # A small patch on the edge of the camera image often wins by chance.
    best = max(
        hits, key=lambda h: h[0] - 0.003 * np.hypot(h[2] - x, h[3] - y) / s + 0.24 * quality[h[4]]
    )
    # support 统计各视角是否把果心定位到相近位置。这和每个缺口像素收到的票数是两层判断。
    support = sum(np.hypot(h[2] - best[2], h[3] - best[3]) <= 7 * s and h[0] >= 0.65 for h in hits)
    return (*best, support)


def votes(scene, views, obs, offset, raw, missing, rad):
    """Require colour, depth agreement and two additional frames; prefer sensor pixels."""
    # 以下变量都是局部窗口大小。count 记支持帧数，dep 记可用深度，donor 记实测帧号。
    dep = np.zeros_like(rad, "uint16")
    donor = np.full(rad.shape, -1, "int32")
    count = np.zeros_like(rad, "uint16")
    summed = np.zeros_like(rad, "f")
    # 按离主帧的时间距离由近到远处理。跳过主帧，避免让出错的那张照片给自己投票。
    for b, (im, z, src) in sorted(views, key=lambda pair: abs(pair[0]["i"] - obs["i"])):
        if b["i"] == obs["i"] or abs(b["z"] - obs["z"]) > 80:
            continue
        # 以果心为原点对齐小块。例如 X=204 相对果心 215 向左 11 像素，
        # 其他视角也在各自果心左侧采样。这里没有用相机内外参做完整三维重投影。
        xy = offset + len(im) // 2
        other = sample(im, xy)
        # 深度和来源用最近邻。若在果边把 672 和 1610 平均，会制造一个并不存在的距离。
        zz = sample(z, xy, cv.INTER_NEAREST)
        ss = sample(src, xy, cv.INTER_NEAREST)
        # 先筛整帧果心深度差（上面 80 mm），再筛当前像素与主帧果心的差（65 mm）。
        # 颜色也要足够亮且接近。颜色差阈值 65 的单位是灰度级，与毫米无关。
        ok = (np.abs(zz.astype("i") - obs["z"]) <= 65) & inside(zz, scene.near, scene.far)
        ok &= (np.max(other[:, :, 1:], axis=2) > 83) & (
            np.max(cv.absdiff(other, raw), axis=2) <= 65
        )
        count += ok.astype("uint16")
        summed += ok * zz
        # 通过筛选就贡献支持票，但只有来源码 1 才能提供实测值。dep==0 让首个合格实测值优先。
        measured = ok & (ss == 1) & (dep == 0)
        dep[measured] = zz[measured]
        donor[measured] = b["i"]
    b, g, r = cv.split(raw)
    lit = ((g > 69) & (g > b * 1.22) & (g > r)) | ((r > 80) & (r > 1.23 * g) & (r > 1.45 * b))
    # 同时满足缺口、颜色、离果心够近、至少两个其他视角支持。仅有一票时即使实测也不补。
    region = missing & lit & (rad < 1.44) & (count >= 2)
    projected = region & (dep > 0)
    # 无实测票的像素，只有靠近已确认投影区才允许取多帧均值。孤立估计不会自行蔓延。
    dist = cv.distanceTransform(np.uint8(~projected), cv.DIST_L2, 5)
    estimate = region & ~projected & (dist <= 4.2 * scene.s)
    dep[estimate] = np.rint(summed[estimate] / count[estimate]).astype("uint16")
    return projected, estimate, dep, donor, count


def calibration(scene, t, grid, c):
    # 缺少映射时先返回同位置采样，process 仍会按不可信路径检查，不能据此声称几何无失真。
    if "map" not in t:
        return grid.copy(), np.ones(grid.shape[:2], bool)
    with np.load(scene.root / t["map"], allow_pickle=False) as f:
        center = f["center"]
        cam = f["cam"]
        base = f["base"]
        conf = f["confidence"].astype("uint8")
    if cam.shape != base.shape or cam.shape[:2] != conf.shape or cam.shape[-1] != 2:
        raise ValueError("Map dimensions")
    # 用局部网格依次查 base 和 cam，再减掉中心偏移，得到相对当前果心的取样坐标。
    xy = grid - c + np.float32(center)
    m = sample(base, xy)
    sensor = sample(cam, m)
    good = sample(conf, m, cv.INTER_NEAREST) > 0
    good &= (
        (xy[:, :, 0] >= 1)
        & (xy[:, :, 0] < cam.shape[1] - 2)
        & (xy[:, :, 1] >= 1)
        & (xy[:, :, 1] < len(cam) - 2)
    )
    sensor = sensor - sensor[c, c] + c
    return np.where(good[:, :, None], sensor, grid), good


def coherent_neighbour(scene, obs, t, other):
    """Only sample both centres together if their relative position is supported."""
    x, y, _ = other
    candidates = [n for n in scene.tracks if (round(n["x"]), round(n["y"])) == (x, y)]
    if len(candidates) != 1:
        return False
    n = candidates[0]
    if n.get("owner") != obs["i"] or n.get("state") != "whole" or "map" not in n:
        return False
    poses = {a["i"]: a for a in n["obs"]}
    anchor = poses.get(obs["i"])
    if not anchor or not (max(1, scene.near) <= anchor["z"] <= scene.far):
        return False
    offset = np.array([anchor["x"] - obs["x"], anchor["y"] - obs["y"]])
    limit = 0.65 * min(obs["r"], anchor["r"])
    if (
        np.linalg.norm(offset - [x - t["x"], y - t["y"]]) > limit
        or abs(anchor["z"] - obs["z"]) > 55
    ):
        return False
    aligned = 0
    for a in t["obs"]:
        b = poses.get(a["i"])
        if (
            b
            and max(1, scene.near) <= min(a["z"], b["z"])
            and max(a["z"], b["z"]) <= scene.far
            and abs(a["z"] - b["z"]) <= 55
        ):
            d = [b["x"] - a["x"], b["y"] - a["y"]]
            aligned += int(np.linalg.norm(offset - d) <= limit)
    return aligned >= 3


def stem_transition(raw, mosaic, rad, r, scale):
    """Avoid dragging the neighbouring stalk into a shared native crop."""

    def stalk(image):
        b, g, red = cv.split(image)
        return (g > 97) & (g > 1.03 * red) & (g > 1.15 * b)

    # 取两幅图均能看到的亮茎。只在果心之外限制位移，保留果肉本身的形状。
    shared = stalk(raw) & stalk(mosaic) & (rad > 1.2)
    if shared.sum() <= 0.2 * r * r:
        return None
    dist = cv.distanceTransform(np.uint8(~shared), cv.DIST_L2, 5)
    return np.maximum(smooth((1.3 - rad) / 0.46), smooth((dist - 6 * scale) / (6 * scale)))


def process(scene, t, locked, events, threshold):
    s = scene.s
    # 一次只审查一条轨迹。先写审查记录、计算候选图，直到最后通过所有保护条件才改长图。
    record = dict(
        id=t["id"],
        state=t.get("state", "unresolved"),
        frame="",
        x=t["x"],
        y=t["y"],
        r=0,
        views=len(t["obs"]),
        matched=0,
        similarity="",
        alternate="",
        coverage="",
        ratio_in=t.get("ratio", ""),
        ratio_out=t.get("ratio", ""),
        method="keep",
        decision="unverified",
        projected=0,
        estimated=0,
        trimmed=0,
        native=0,
        changed=0,
        patch_before="",
        patch_after="",
    )

    # 每个提前返回都会留下原因，audit.csv 的 decision 可以直接定位到这里的分支。
    def stop(reason):
        record["decision"] = reason
        return record

    if not any(scene.near <= a["z"] <= scene.far and a["z"] > 0 for a in t["obs"]):
        return stop("depth_range")
    # 最多取 5 个观测，优先保留已指定的主帧 owner，其余按质量 q 排序。帧号从 0 开始。
    selected = sorted(t["obs"], key=lambda a: (a["i"] != t.get("owner"), -a.get("q", 0)))[:5]
    views = [(a, chip(scene, a, 60 * s)) for a in selected]
    hit = locate(scene, t, views)
    if hit is None:
        return stop("border")
    sim, alt, x, y, owner, support = hit
    # 有映射且已知来源时，优先采用上游记录的位置。模板匹配仍用于核对外观与支持数。
    trusted = "map" in t and t.get("owner") is not None
    if trusted or (t.get("state") == "end" and t.get("owner") is not None):
        x, y, owner = round(t["x"]), round(t["y"]), t["owner"]
    item = next((pair for pair in views if pair[0]["i"] == owner), None)
    if item is None:
        return stop("owner_unavailable")
    obs, (rgb, dz, ds) = item
    r = int(obs["r"])
    # c 是长图裁块半径，r 是果实半径。c 还受四周边界约束，空间不足时跳过。
    c = min(59 * s, max(3 * r, 34 * s), x, y, scene.w - 1 - x, scene.h - 1 - y)
    record.update(
        frame=owner,
        x=x,
        y=y,
        r=r,
        similarity=round(sim, 4),
        alternate=round(alt, 4),
        matched=support,
    )
    if c < 1.6 * r or c < 12 * s:
        return stop("border")
    # 这些切片共享原图内存。下方用重采样得到独立候选数组，不能在审查中途直接改 im。
    sl = np.s_[y - c : y + c + 1, x - c : x + c + 1]
    mask = scene.mask[sl]
    overlay = scene.overlay[sl]
    im = scene.rgb[sl]
    depth = scene.z[sl]
    source = scene.src[sl]
    # 数组按 [行 y, 列 x] 访问，坐标图通道按 (x,y) 排列。rad 以果实半径为单位，1 表示约到果边。
    v, u = np.indices(mask.shape, "f")
    grid = np.stack([u, v], axis=-1)
    rad = np.hypot(u - c, v - c) / r
    core = rad <= 0.65
    record["coverage"] = round(float(mask[core].mean()), 4)
    # 先回答“找对果子了吗”。新增候选只报告。匹配弱、视角少或附近有相似竞争者都先保留。
    if record["state"] == "additional":
        return stop("additional_review")
    if sim < 0.64 or record["coverage"] < 0.52:
        return stop("weak_match")
    if not t.get("stable", len(t["obs"]) >= 3) or support < 2:
        return stop("limited_views")
    if alt > sim - 0.025 and alt > 0.80:
        return stop("competing_match")
    # 无可信映射时门槛更高，需要至少 3 个定位支持，还要检查相似度和相对位移。
    if not trusted and (support < 3 or sim < 0.76 or np.hypot(t["x"] - x, t["y"] - y) > 1.12 * r):
        return stop("uncertain_origin")
    if np.ptp([a["z"] for a, _ in views]) > 150:
        return stop("depth_scatter")
    if not (0 < obs["z"] <= scene.far and obs["z"] >= scene.near):
        return stop("depth_range")
    if not trusted and record["state"] == "end":
        return stop("native_end")
    sensor, valid = calibration(scene, t, grid, c)
    if trusted and not valid[core].all():
        return stop("insufficient_map")
    # 优先读上游的比值，否则有可信映射时现场算。无映射时默认值 1 仅用于流程控制。
    measured = float(t.get("ratio") or 1.0)
    if trusted and not t.get("ratio"):
        measured = ratio(sensor, core)
        if measured is None:
            return stop("insufficient_map")
        record.update(ratio_in=measured, ratio_out=measured)
    # split 表示接缝疑点。displaced 表示可信映射的方向伸缩比超过阈值，两者可独立发生。
    split = record["state"] == "split"
    displaced = trusted and measured > threshold
    baseline = grid.copy()
    raw0 = window(rgb, 60 * s, 60 * s, c)
    z0 = window(dz, 60 * s, 60 * s, c)
    src0 = window(ds, 60 * s, 60 * s, c)
    own_band = inside(z0, scene.near, scene.far)
    # Detect paired lobes and a competing seam before moving the source.
    # 若只换回其中一瓣会伤到另一颗，尝试把两瓣作为一组处理，还需通过下方的空间限制。
    group = cluster(raw0, z0, r, own_band, s) if split or displaced else None
    paired = False
    if group is not None:
        region, w = group
        paired = bool(
            (split or (~valid & region).sum() > 0.04 * region.sum()) and np.max(rad[region]) < 3.1
        )
    # native 表示尝试从主帧重取果心区域。否则走 edge 分支，主要处理边缘缺口。
    native = paired or displaced or split
    if (
        not trusted
        and not split
        and sim < 0.91
        and support >= 3
        and sim > 0.79
        and record["state"] == "unresolved"
    ):
        native = True
    if native and own_band[core].mean() < 0.74:
        return stop("poor_donor_depth")
    if not native and not ((rad <= 1.44) & ~mask).any():
        return stop("no_defect")
    # 先估计如何抵消形变，再让修正远离邻果。若新网格会翻折，减弱修正或保留原网格。
    # 只有可靠的同帧轨迹才允许共享取样窗口。绝不跨锁区重复写入。
    severe = (
        displaced and measured > 1.2 and record["state"] == "whole" and support >= 3 and not paired
    )
    near_lock = severe and locked[sl].any()
    partners = []
    if severe:
        for other in scene.neighbours:
            ox, oy, orr = other
            d = np.hypot(x - ox, y - oy)
            if 0.55 * r <= d < 0.65 * r + 1.67 * orr and coherent_neighbour(scene, obs, t, other):
                partners.append(other)
    stem_gate = None
    if partners:
        stem_gate = stem_transition(raw0, im, rad, r, s)
    if displaced and not near_lock:
        proposal = invert(sensor, grid, grid, rad)
        free = smooth((1.96 - rad) / 0.93)
        for ox, oy, orr in scene.neighbours:
            if (
                abs(ox - x) > c + 2 * orr
                or abs(oy - y) > c + 2 * orr
                or np.hypot(x - ox, y - oy) < 0.55 * r
            ):
                continue
            free *= smooth((np.hypot(u - c + x - ox, v - c + y - oy) / orr - 1.28) / 0.8)
        if stem_gate is not None:
            free *= stem_gate
        from .geometry import safe_grid

        for strength in (1.0, 0.7, 0.4):
            trial = grid + (proposal - grid) * (strength * free[:, :, None])
            if safe_grid(trial):
                baseline = trial
                break
    # 颜色可以精细插值，深度、来源编号和布尔掩码只取最近邻，避免把两种标签混成第三种。
    colored = sample(im, baseline, cv.INTER_LANCZOS4)
    z = sample(depth, baseline, cv.INTER_NEAREST)
    src = sample(source, baseline, cv.INTER_NEAREST)
    strict = sample(mask.astype("uint8"), baseline, cv.INTER_NEAREST) > 0
    extra = sample(overlay.astype("uint8"), baseline, cv.INTER_NEAREST) > 0
    coord = sample(sensor, baseline)
    gate = smooth(np.minimum.reduce([u, v, u[:, ::-1], v[::-1]]) / (3 * s))
    weight = np.zeros_like(rad)
    # 权重为 1 时使用主帧，0 时沿用原长图候选。越接近邻果，给主帧的权重越低。
    if native:
        weight = (w if paired else smooth((1.65 - rad) / 0.60)) * gate
        if partners:
            weight = smooth((2.48 - rad) / 0.8) * gate
            if stem_gate is not None:
                weight *= stem_gate
        # Keep neighbouring validated centres anchored, except within a verified pair.
        for other in scene.neighbours:
            ox, oy, orr = other
            if other in partners:
                continue
            dist = np.hypot(x - ox, y - oy)
            if ox == t["x"] and oy == t["y"]:
                continue
            if dist < 0.55 * r or dist > 3.3 * r + orr:
                continue
            if paired and abs(ox - x) < c and abs(oy - y) < c and region[c + oy - y, c + ox - x]:
                continue
            proximity = np.hypot(u - c + x - ox, v - c + y - oy) / orr
            # Fit the transition inside the gap between the two cores.
            if split:
                gap = np.clip((dist - 0.72 * r) / orr - 0.70, 0.24, 0.75)
                weight *= smooth((proximity - 0.70) / gap)
            else:
                weight *= smooth((proximity - 0.92) / 0.75)
        if near_lock:
            # 收窄过渡带，不改动已经通过审查的邻果。若锁区侵入果心，仍会拒绝本次调整。
            distance = cv.distanceTransform(np.uint8(~locked[sl]), cv.DIST_L2, 5)
            free = smooth((distance - 1) / (5 * s))
            weight *= free
            if np.any(locked[sl] & (rad <= 1.0)):
                return stop("overlap_review")
        # 邻果保护若迫使当前果心也被混合，放弃这次替换，尽量避免双轮廓。
        if weight[core].min() < 0.98:
            return stop("competing_core")
        coord = coord * (1 - weight[:, :, None]) + grid * weight[:, :, None]
    raw = sample(rgb, coord + (60 * s - c), cv.INTER_LANCZOS4)
    donor_mask = (weight >= 0.5) | (
        (weight >= 0.2) & ~strict & own_band & (np.max(raw0[:, :, 1:], axis=2) >= 45)
    )
    # Retain vetted foreground samples where the chosen camera has a depth
    # dropout. Throwing those away can cut a second notch along a fruit.
    # 单果模式下，主帧没有合格深度的位置先留住长图已有的证据，防止越修越缺。
    if not paired:
        donor_mask &= own_band
    if native:
        z[donor_mask] = z0[donor_mask]
        src[donor_mask] = src0[donor_mask]
        strict[donor_mask] = own_band[donor_mask]
        extra[donor_mask] = False
    # Use one consistent projection across the entire silhouette. Blended
    # coordinates near its rim can otherwise leave a second faint outline.
    # 单果重取时，统一用原始主帧坐标对齐投票，避免过渡带的坐标混合产生第二条轮廓。
    vote_coord = grid if native and not paired else coord
    vote_rgb = raw0 if native and not paired else raw
    projected, estimated, ref, donor, count = votes(
        scene, views, obs, vote_coord - c, vote_rgb, ~strict, rad
    )
    # projected 有实测来源，estimated 是受限估计。若要补的区域太大，可能整颗都没对齐。
    edge = projected | estimated
    aligned = trusted or (support >= 3 and sim >= 0.91 and alt < sim - 0.1)
    if not native and (edge.sum() < max(4 * s * s, 0.018 * r * r) or not aligned):
        return stop("no_supported_change")
    if edge.sum() > 0.24 * (rad < 1.44).sum() or (edge & core).sum() > 0.26 * core.sum():
        return stop("excessive_fill")
    # 在候选上补深度。来源码 2 代表跨帧实测，7 代表估计。它们与 events 的事件码不同。
    z[edge] = ref[edge]
    src[projected] = 2
    src[estimated] = 7
    strict |= edge
    extra &= ~strict
    trim = np.zeros_like(strict)
    # 只在确认缺口附近清理暗边，优先针对低置信来源。全图形态学开运算容易吃掉细梗。
    if edge.any():
        dist = cv.distanceTransform(np.uint8(~edge), cv.DIST_L2, 5)
        # Test the *unwarped* boundary as well. The inherited inverse warp
        # may drag a sliver of foreground colour out into a dark background.
        dark = np.max(raw[:, :, 1:], axis=2) < 72
        if native and not paired:
            dark = np.max(raw0[:, :, 1:], axis=2) < 72
        trim = (dist < 10 * s) & (rad > 1.04) & (rad < 2.1) & (src >= 3) & strict & ~edge & dark
        if native and not paired:
            # An inherited display-only conflict may disagree with the new
            # outline even when the metric mask is correct.
            margin = (dist < 15 * s) & (rad > 1.04) & (rad < 2.45) & ~edge
            # Restrict cleanup to radial extensions of the confirmed defect,
            # not dark leaves or stems on a different arc of the fruit.
            # 从待检查的外围点向果心走，沿途是否经过刚确认的缺口？借此限制要清理的角度范围。
            inward = grid - c
            arc = cv.dilate(np.uint8(edge), np.ones((5 * s, 5 * s), np.uint8))
            aligned = np.zeros_like(edge)
            for fraction in (0.45, 0.6, 0.75, 0.9, 1.0):
                aligned |= sample(arc, c + fraction * inward, cv.INTER_NEAREST) > 0
            trim |= margin & dark & (extra | ((src >= 3) & strict & ~own_band))
            # Taper the decision at the arc boundary as well. A hard cutoff
            # through a low-confidence fringe otherwise leaves a thin spur.
            softness = cv.GaussianBlur(aligned.astype("f"), (0, 0), 2 * s)
            level = 35 + 37 * softness
            weak = (np.max(raw0[:, :, 1:], axis=2) < level) & (
                np.max(raw[:, :, 1:], axis=2) < level + 32
            )
            trim &= aligned | ((rad < 2.1) & weak)
            trim |= margin & weak & ((src >= 3) & strict & ~own_band) & (softness > 0.015)
            disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (4 * s + 1, 4 * s + 1))
            opened = cv.morphologyEx(np.uint8(strict & ~trim), cv.MORPH_OPEN, disk)
            trim |= margin & (src >= 3) & strict & (opened == 0) & dark
            extra[trim] = False
        strict[trim] = False
    if native and not paired:
        raw[edge] = raw0[edge]
    # 边缘取主帧颜色，其他视角主要提供深度。此处可选锐化，之后按权重和长图候选混合。
    weight[edge] = 1
    donor_rgb = sharpen(raw, s) if scene.doc.get("sharpen", True) else raw
    out = np.rint(colored * (1 - weight[:, :, None]) + donor_rgb * weight[:, :, None]).astype(
        "uint8"
    )
    out[~(strict | extra)] = 0
    # delta 表示本次拟写入的位置。changed 是写入数，不等于 RGB 数值实际不同的像素数。
    delta = (np.abs(baseline - grid).max(2) > 0.001) | (weight > 0) | trim
    # No later candidate can silently overwrite an earlier accepted one.
    if (locked[sl] & delta & ((rad < 1.2) | donor_mask | edge)).any():
        return stop("overlap_review")
    delta &= ~locked[sl]
    out[~delta] = im[~delta]
    if not delta.any():
        return stop("no_change")
    # 第一道外观检查用主帧作参考。相似度升高只说明更像这一帧，还需检查其他视角。
    b = min(c, r + 4 * s)
    ref_patch = window(raw0, c, c, b)
    before = similarity(window(im, c, c, b), ref_patch)
    after = similarity(window(out, c, c, b), ref_patch)
    record.update(patch_before=round(before, 4), patch_after=round(after, 4))
    if before < 0.54 or after < before - 0.005 or (native and after < before + 0.006):
        return stop("appearance_guard")
    if native:
        # The donor alone is not a validation set. Reject a deterioration
        # across the other viewpoints at a common spatial scale.
        b = min(c - 3 * s, 17 * s)

        # 对其余视角分别允许小范围平移，取各自最高相似度的中位数，防止只迎合主帧。
        def pooled(img):
            search = window(img, c, c, b + 3 * s)
            values = [
                cv.matchTemplate(search, window(ref, 60 * s, 60 * s, b), cv.TM_CCOEFF_NORMED).max()
                for a, (ref, _, _) in views
                if a["i"] != owner
            ]
            return float(np.median(values))

        if pooled(out) < pooled(im) - 0.025:
            return stop("cross_view_guard")
    # 最后检查果心覆盖、轮廓损失、深度合法性以及邻果的外观。任一不通过都不写回候选。
    if strict[core].mean() < mask[core].mean() - 0.02:
        return stop("coverage_guard")
    if (mask & ~strict & (rad < 1.1)).sum() > 0.14 * r * r:
        return stop("contour_guard")
    if np.any(strict & ~inside(z, scene.near, scene.far)):
        raise ValueError("Mask outside depth band")
    if not scene.accept(t, sl, delta, im, out):
        return stop("neighbour_guard")
    # 通过后才一起写回颜色、深度、来源和掩码。锁定已写区域，防止别的轨迹悄悄覆盖。
    for dest, val in [(im, out), (depth, z), (source, src), (mask, strict), (overlay, extra)]:
        dest[delta] = val[delta]
    locked[sl][delta] = True
    # 事件码按后写覆盖前写。1 常规写入，2 实测投影，3 估计，4 清边，0 未写入。
    events[sl][delta] = 1
    events[sl][edge & delta] = 2
    events[sl][estimated & delta] = 3
    events[sl][trim & delta] = 4
    # donor.png 用帧号加 1 编码，0 留给没有记录供体的像素。估计值没有唯一实测供体。
    scene.provenance[sl][donor_mask & delta] = owner + 1
    scene.provenance[sl][projected & delta] = donor[projected & delta] + 1
    scene.provenance[sl][estimated & delta] = 0
    record.update(
        decision="accepted",
        method="cluster" if paired else "native" if native else "edge",
        changed=int(delta.sum()),
        native=int((donor_mask & delta).sum()),
        projected=int((projected & delta).sum()),
        estimated=int((estimated & delta).sum()),
        trimmed=int((trim & delta).sum()),
    )
    # 这里评估的是实际选用的坐标图。比值接近 1 不代表果实必须是圆形，也不证明没有漏果。
    if native:
        record["ratio_out"] = ratio(coord, core)
    return record
