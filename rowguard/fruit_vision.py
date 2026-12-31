"""Single-view proposals and four-colour evidence from unmodified BGR8 images.

The built-in detector is a shape/colour heuristic for lamp-lit rows. External
detectors can supply rectangles or instance masks via the same public function.
Distances, boxes, seed positions and returned masks use native camera pixels.
"""

import math

import cv2 as cv
import numpy as np


COLORS = ("red", "orange", "yellow", "green")
_ANGLES = np.arange(32) * (2 * np.pi / 32)
_RAYS = np.array([[0.64], [1.0], [1.40]]) * np.stack((np.cos(_ANGLES), np.sin(_ANGLES)))[:, None, :]


def _ridge(distance, x, y, radius):
    """Reject plateaus along a stem *before* neighbouring centres cut it into round pieces."""
    # 斜茎的距离图会因像素取整形成周期性峰值。真实果心离开中心后会越靠近轮廓，
    # 茎的中轴却能沿同一方向走过一个半径仍保持原厚度。单向检查也覆盖茎的末端。
    dx, dy = np.rint(radius * _RAYS).astype(np.int32)
    u, v = x + dx, y + dy
    h, w = distance.shape
    valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    profile = distance[v.clip(0, h - 1), u.clip(0, w - 1)]
    return np.any(np.all(valid & (profile >= 0.72 * radius), axis=0))


def _pigment(hsv, threshold):
    h, s, v = cv.split(hsv)
    # OpenCV 色相范围 0..179，红色跨越首尾。白色反光可以在果实内，但不负责投票。
    return (v >= threshold) & (s >= 46) & ((h <= 84) | (h >= 170))


def _body(pixels, hsv, scale):
    """只把被果肉包围的反光纳入轮廓，防止白色支架连接两串果实。"""
    size = 2 * int(scale) + 1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    body = cv.morphologyEx(
        pixels.astype("u1"), cv.MORPH_CLOSE, kernel, borderType=cv.BORDER_CONSTANT, borderValue=0
    )
    # 常量边界的闭运算会蚀掉最外一列，必须保留原始色块，令截断标记可追溯。
    body[pixels] = 1
    exterior, _ = cv.findContours(body, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    enclosed = np.zeros_like(body)
    cv.drawContours(enclosed, exterior, -1, 1, cv.FILLED)
    body[(enclosed > 0) & (hsv[..., 2] > 130) & (hsv[..., 1] < 65)] = 1
    return body


def _votes(hsv, mask):
    # 中央果肉权重大于轮廓交界像素。高光、阴影和黑背景均不参加颜色投票。
    use = mask & _pigment(hsv, 48)
    if not use.any():
        return dict.fromkeys(COLORS, 0.0)
    dt = cv.distanceTransform(np.pad(mask.astype("u1"), 1), cv.DIST_L2, 3)[1:-1, 1:-1]
    hue, sat, val = hsv[use].astype("f").T
    weights = (0.25 + dt[use] / max(float(dt.max()), 1)) * sat * np.sqrt(val)
    # 约 0..16° 红，18..40° 橙，42..62° 黄，64..168° 青。
    labels = np.searchsorted([9, 21, 32], np.where(hue >= 170, 0, hue), side="right")
    votes = np.bincount(labels, weights=weights, minlength=4)
    return dict(zip(COLORS, (votes / votes.sum()).tolist()))


def _peaks(bgr, scale):
    """Find separate centres in touching foreground using distance maxima."""
    height, width = bgr.shape[:2]
    if scale > 1:
        bgr = cv.resize(
            bgr,
            (max(1, round(width / scale)), max(1, round(height / scale))),
            interpolation=cv.INTER_AREA,
        )
    hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
    pigment = _pigment(hsv, 74)
    green = (hsv[..., 0] >= 32) & (hsv[..., 0] <= 84)
    out = []
    for lime, band in [(False, pigment & ~green), (True, pigment & green)]:
        body = _body(band, hsv, 1)
        # 全色背景或触边叶片需要显式的零边界，避免距离变换返回无穷大的半径。
        d = cv.distanceTransform(np.pad(body, 1), cv.DIST_L2, 5)[1:-1, 1:-1]
        maxima = (d >= 5) & (d >= cv.dilate(d, np.ones((11, 11), "u1")))
        n, _, stats, coords = cv.connectedComponentsWithStats(maxima.astype("u1"))
        for j in range(1, n):
            x, y = np.rint(coords[j]).astype(int)
            r = float(d[y, x])
            if r < 5 or max(stats[j, 2:4]) > 1.3 * r:
                continue
            if _ridge(d, x, y, r):
                continue
            out.append(
                dict(
                    x=(x + 0.5) * scale - 0.5,
                    y=(y + 0.5) * scale - 0.5,
                    r=r * scale,
                    track_id=None,
                    lime=lime,
                )
            )
    return sorted(out, key=lambda a: -a["r"])


def _centres(bgr, scale, seeds):
    """Match a seed to at most one peak, without imposing its old radius cap."""
    peaks = _peaks(bgr, scale)
    h, w = bgr.shape[:2]
    for seed in seeds:
        x, y, r = (float(seed[f]) for f in ("x", "y", "r"))
        if not (0 <= x < w and 0 <= y < h and math.isfinite(r) and r > 0):
            continue
        nearest = min(peaks, key=lambda p: math.hypot(x - p["x"], y - p["y"]), default=None)
        if nearest and math.hypot(x - nearest["x"], y - nearest["y"]) < 0.88 * max(r, nearest["r"]):
            if nearest["track_id"] is None:
                nearest["track_id"] = seed.get("track_id")
        else:
            hue = cv.cvtColor(bgr[int(y) : int(y) + 1, int(x) : int(x) + 1], cv.COLOR_BGR2HSV)[
                0, 0, 0
            ]
            peaks.append(
                dict(
                    x=x,
                    y=y,
                    r=r,
                    track_id=seed.get("track_id"),
                    lime=32 <= hue <= 84,
                    fallback=True,
                )
            )
    return peaks


def _rect(rect, shape):
    x0, y0, x1, y1 = [float(rect[k]) for k in ("x1", "y1", "x2", "y2")]
    if not all(map(math.isfinite, (x0, y0, x1, y1))):
        raise ValueError("Non-finite fruit box")
    h, w = shape[:2]
    return (
        max(0, math.floor(x0)),
        max(0, math.floor(y0)),
        min(w, math.ceil(x1)),
        min(h, math.ceil(y1)),
    )


def _finish(hsv, mask, left, top, shape, method, identity, score=1.0):
    # 外接框严格采用半开区间，写入整幅图时可直接使用 image[y0:y1, x0:x1]。
    mask = mask.astype("u1")
    area = int(cv.countNonZero(mask))
    if area < 9:
        return
    u, v, w, h = cv.boundingRect(mask)
    x0, y0 = left + u, top + v
    x1, y1 = x0 + w, y0 + h
    clipped = x0 == 0 or y0 == 0 or x1 == shape[1] or y1 == shape[0]
    mask = mask[v : v + h, u : u + w]
    hsv = hsv[v : v + h, u : u + w]
    moments = cv.moments(mask, binaryImage=True)
    x, y = moments["m10"] / area, moments["m01"] / area
    cov = np.array([[moments["mu20"], moments["mu11"]], [moments["mu11"], moments["mu02"]]])
    eigen = np.maximum(0, np.linalg.eigvalsh(cov))
    aspect = math.sqrt(eigen[0] / max(1, eigen[1]))
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv.arcLength(c, True) for c in contours)
    roundness = min(1.0, 4 * math.pi * area / max(1, perimeter**2))
    shape_score = 0.5 * (aspect + roundness)
    votes = _votes(hsv, mask > 0)
    if method in ("vision", "seed"):
        # 细茎、狭长叶片和大块连片叶子常有很高的绿色投票，需另验轮廓。
        leafy = votes["green"] > 0.5
        if not any(votes.values()) or min(w, h) < 5:
            return
        if aspect < (0.62 if leafy else 0.48) or roundness < (0.54 if leafy else 0.40):
            return
        if not clipped and (area / (w * h) < 0.48 or area / (w * h) > 0.93):
            return
        glint = (hsv[..., 2] > 148) & (hsv[..., 1] < 55) & (mask > 0)
        if (
            leafy
            and glint.sum() < max(2, 0.0015 * area)
            and shape_score < 0.86
            and identity is None
        ):
            return
    # 检测器的置信度和轮廓质量分开记录。模型已筛过检测分数，不能在轨迹
    # 判断时把低于 0.46 的合格检测一律误判成轮廓不稳定。
    quality = (0.5 + 0.5 * shape_score) * (0.72 if clipped else 1.0)
    return dict(
        x=float(x0 + x),
        y=float(y0 + y),
        r=math.sqrt(area / math.pi),
        bbox=[x0, y0, x1, y1],
        mask=mask.astype(bool),
        quality=float(quality),
        detector_score=score if method in ("box", "instance") else None,
        shape_score=float(shape_score),
        color_votes=votes,
        track_id=identity,
        clipped=clipped,
        method=method,
    )


def _refine(bgr, scale, centre, others, box=None):
    x, y, r = (centre[k] for k in ("x", "y", "r"))
    if box is None:
        d = math.ceil(1.85 * r) + 2
        left, top = max(0, round(x) - d), max(0, round(y) - d)
        right, bottom = min(bgr.shape[1], round(x) + d + 1), min(bgr.shape[0], round(y) + d + 1)
    else:
        left, top, right, bottom = box["rect"]
    hsv = cv.cvtColor(bgr[top:bottom, left:right], cv.COLOR_BGR2HSV)
    identity = centre.get("track_id")
    if box is not None and box.get("mask") is not None:
        full = np.asarray(box["mask"])
        if full.shape != bgr.shape[:2]:
            raise ValueError("Expected full-resolution instance mask")
        return _finish(
            hsv,
            full[top:bottom, left:right] > 0,
            left,
            top,
            bgr.shape,
            "instance",
            identity,
            box["score"],
        )

    yy, xx = np.ogrid[top:bottom, left:right]
    d2 = (xx - x) ** 2 + (yy - y) ** 2
    core = d2 <= (0.60 * r) ** 2
    pigment = _pigment(hsv, 48)
    green = (hsv[..., 0] >= 32) & (hsv[..., 0] <= 84)
    center_pixels = core & pigment
    if not center_pixels.any() or center_pixels.sum() < 0.16 * core.sum():
        return
    lime = green[center_pixels].mean() > 0.5
    body = _body(pigment & (green if lime else ~green), hsv, scale)
    if box is None:
        if lime or centre.get("fallback"):
            dt = cv.distanceTransform(np.pad(body, 1), cv.DIST_L2, 5)[1:-1, 1:-1]
        if centre.get("fallback"):
            u, v = int(x) - left, int(y) - top
            if dt[v, u] >= 3 * scale and _ridge(dt, u, v, float(dt[v, u])):
                return
        if lime:
            # 用距离变换实现圆盘开运算，避免高分辨率下使用超大卷积核。
            # 去掉比青果细的同色果梗，边缘保留一工作像素余量并与原始轮廓取交集。
            half = max(2, 0.55 * r)
            thick = dt > half
            if thick.any():
                reach = cv.distanceTransform((~thick).astype("u1"), cv.DIST_L2, 5)
                body[reach > half + scale] = 0
        # 按相邻果心划分同色粘连区，不把所有候选画成固定半径的圆。
        for other in others:
            if other is centre or other["lime"] != lime:
                continue
            u, v, q = (other[k] for k in ("x", "y", "r"))
            if math.hypot(u - x, v - y) > 1.55 * (r + q):
                continue
            other_d2 = (xx - u) ** 2 + (yy - v) ** 2
            # 优先给更近的同色果心，平局交给排序靠前的一侧。
            if (u, v) < (x, y):
                body[other_d2 <= d2] = 0
            else:
                body[other_d2 < d2] = 0
    _, labels = cv.connectedComponents(body)
    ids = labels[center_pixels & (labels > 0)]
    if not ids.size:
        return
    mask = labels == np.bincount(ids).argmax()
    if box is None:
        # 若在搜索窗边缘仍有大片同色组织，可能是长茎或叶片。
        # 接触原图边界的截断果保留标记，不能误判为贯穿搜索窗的长条。
        internal = (top > 0, bottom < bgr.shape[0], left > 0, right < bgr.shape[1])
        edges = (mask[0], mask[-1], mask[:, 0], mask[:, -1])
        if sum(edge.sum() for edge, check in zip(edges, internal) if check) > 1.3 * r:
            return
        if mask.mean() > 0.93:
            return
        method = "vision" if identity is None else "seed"
        return _finish(hsv, mask, left, top, bgr.shape, method, identity)
    return _finish(hsv, mask, left, top, bgr.shape, "box", identity, box["score"])


def _overlap(a, b):
    x, y, w, h = a["bbox"]
    u, v, r, s = b["bbox"]
    l, t = max(x, u), max(y, v)
    m, n = min(w, r), min(h, s)
    if l >= m or t >= n:
        return False
    same = a["mask"][t - y : n - y, l - x : m - x] & b["mask"][t - v : n - v, l - u : m - u]
    return same.sum() > 0.65 * min(a["mask"].sum(), b["mask"].sum())


def observation_weight(item):
    """Weight a view by both contour quality and optional detector evidence."""
    score = item.get("detector_score")
    return item["quality"] if score is None else item["quality"] * score


def detect_frame(bgr, scale=1, seeds=(), boxes=None):
    """Detect one frame. An explicit box list, even empty, replaces proposals.

    Each optional box uses x1, y1, x2, y2, score and a full-frame mask if
    available. Output masks are cropped to their own exclusive bbox. Quality
    is a relative ranking weight, not a calibrated detection probability.
    """
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size:
        raise ValueError("Expected non-empty BGR8 frame")
    if not isinstance(scale, (int, np.integer)) or scale < 1:
        raise ValueError("Expected integer pixel scale >= 1")
    accepted = []
    if boxes is None:
        candidates = _centres(bgr, scale, seeds)
        for centre in candidates:
            result = _refine(bgr, scale, centre, candidates)
            if result:
                accepted.append(result)
    else:
        for box in boxes:
            left, top, right, bottom = _rect(box, bgr.shape)
            score = float(box.get("score", 1.0))
            if not 0 <= score <= 1:
                raise ValueError("Box score must be within 0..1")
            if right <= left or bottom <= top or score == 0:
                continue
            p = dict(
                x=(left + right - 1) / 2,
                y=(top + bottom - 1) / 2,
                r=min(right - left, bottom - top) / 2,
                track_id=box.get("track_id"),
            )
            result = _refine(
                bgr, scale, p, (), dict(box, rect=(left, top, right, bottom), score=score)
            )
            if result:
                if "box_index" in box:
                    result["box_index"] = box["box_index"]
                accepted.append(result)
    kept = []
    for a in sorted(accepted, key=observation_weight, reverse=True):
        if not any(_overlap(a, b) for b in kept):
            kept.append(a)
    return sorted(kept, key=lambda a: (a["x"], a["y"]))
