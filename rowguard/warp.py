"""Bidirectional DIS, residual flow refinement and optical-centre strip blending."""

import cv2 as cv
import numpy as np


def min_path(cost):
    """Find a connected top-to-bottom seam at half resolution."""
    h, w = cost.shape
    small = cv.resize(cost, (w // 2, h // 2), interpolation=cv.INTER_AREA)
    prev = small[0].copy()
    back = np.zeros(small.shape, np.int8)
    for y in range(1, len(small)):
        left = prev[:-1] + 1.2
        right = prev[1:] + 1.2
        best = prev.copy()
        back[y, 1:] = -(left < best[1:]).astype(np.int8)
        np.minimum(best[1:], left, out=best[1:])
        back[y, :-1][right < best[:-1]] = 1
        np.minimum(best[:-1], right, out=best[:-1])
        prev = small[y] + best
    path = np.empty(len(small), np.float32)
    x = int(prev.argmin())
    for y in reversed(range(len(small))):
        path[y] = x
        x += int(back[y, x])
    return cv.resize(path[:, None] + 0.5, (1, h)) * (w / small.shape[1])


def local_warp(a, b, width, scale, *, refine=False, return_maps=False):
    # Estimate residual parallax after placing both optical centers. Keeping
    # the centers fixed prevents accumulated height drift along a long row.
    # 本地实验先将两帧的光心放好，再估计剩余视差。基础 stitch 从已校正的帧起步。
    margin = 108
    h = a[0].shape[0] // scale
    mid = a[0].shape[1] // 2
    span = width + 2 * margin

    def roi(frame, start):
        strip = frame[0][:, start : start + span * scale]
        mask = frame[1][:, start : start + span * scale]
        gray = cv.cvtColor(strip, cv.COLOR_BGR2GRAY)
        weight = cv.blur(mask, (13 * scale, 13 * scale))
        gray = cv.multiply(gray, cv.addWeighted(weight, 0.80, weight, 0, 51), scale=1 / 255)
        return cv.resize(gray, (span // 2, h // 2), interpolation=cv.INTER_AREA)

    ga = roi(a, mid - margin * scale)
    gb = roi(b, mid - (margin + width) * scale)
    # 光流描述同一点在两幅图里的像素位移。半分辨率估计，放回工作尺度时位移也要乘 2。
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)

    def flow(g1, g2):
        f = dis.calc(g1, g2, None)
        f = cv.GaussianBlur(f, (0, 0), 3.5)
        f = cv.resize(f, (span, h)) * 2
        bound = np.interp(np.arange(h), [640, 810], [0.22, 0.35])[:, None] * width
        f[..., 0] = np.clip(f[..., 0], -bound, bound)
        f[..., 1] = np.clip(f[..., 1], -14, 14)
        return f

    # 两个方向分别估计。遮挡时反向光流不一定等于正向光流取负。
    ab = flow(ga, gb)
    ba = flow(gb, ga)
    y, x = np.indices((h, width), np.float32)
    t = (x + 0.5) / width

    def warp(img, offset, f, ratio):
        # Two inverse-map iterations allow disparity to vary across a strip.
        delta = f[:, margin : margin + width]
        for _ in range(2):
            delta = cv.remap(
                f,
                x + margin - ratio * delta[..., 0],
                y - ratio * delta[..., 1],
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            )
        # Regularize the inverse map. At an occlusion a raw flow jump can
        # fold a leaf or stretch a tomato into a streak. Bound local shear
        # before applying the center weights, keeping the endpoints exact.
        # 相邻位置的位移相差太大就加强平滑，减小将圆果拉长的风险。检查的是位移梯度。
        delta = cv.GaussianBlur(delta, (0, 0), 6)
        for _ in range(6):
            slope = np.maximum(
                abs(cv.Sobel(delta[..., 0], cv.CV_32F, 1, 0, scale=0.125)),
                abs(cv.Sobel(delta[..., 0], cv.CV_32F, 0, 1, scale=0.125)),
            )
            factor = cv.blur(np.clip((slope - 0.25) * 2.5, 0, 1), (13, 13))
            delta += (cv.blur(delta, (23, 23)) - delta) * factor[..., None]
        delta *= ratio[..., None]
        if len(img) > 4:
            # Limit perspective deformation in the truss band. Branches and
            # rails below it still need the full parallax correction.
            strength = 0.90 if refine else 0.52
            delta[..., 0] *= np.interp(np.arange(h), [0, 500, 760], [strength, strength, 1.0])[
                :, None
            ]
        if scale != 1:
            delta = cv.resize(delta, (width * scale, h * scale)) * scale
        yy, xx = np.indices(delta.shape[:2], np.float32)
        mx = xx + mid - offset - delta[..., 0]
        my = np.clip(yy - delta[..., 1], 0, len(img[0]) - 1)
        if mx.min() < 0 or mx.max() >= img[0].shape[1]:
            raise ValueError("Displacement outside source image")
        return mx, my

    def sample(img, mx, my):
        # 颜色可以插值，深度和离散标签用最近邻。两者共用同一对坐标表。
        color = cv.remap(img[0], mx, my, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
        remapped = [color] + [cv.remap(layer, mx, my, cv.INTER_NEAREST) for layer in img[1:4]]
        if len(img) > 4:
            remapped.append(
                cv.remap(img[4], mx, my, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
            )
            remapped.append(cv.remap(img[5], mx, my, cv.INTER_NEAREST))
        return remapped

    # 从左向右，左图修正权重逐渐变大，右图相反。靠近各自光心的位置尽量不动。
    left_map = warp(a, 0, ab, t)
    right_map = warp(b, width * scale, ba, 1 - t)
    if refine:
        # 细化时先组合两次坐标变换，最后再取原照片的颜色，减少反复重采样带来的模糊。
        # Estimate the residual on the warped views, but compose the maps
        # before sampling the original color. This avoids double resampling.
        def patch(frame, maps):
            img = cv.remap(frame[0], *maps, cv.INTER_LINEAR)
            img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            return cv.resize(img, (width, h), interpolation=cv.INTER_AREA)

        p, q = patch(a, left_map), patch(b, right_map)

        def residual(p, q):
            f = cv.calcOpticalFlowFarneback(p, q, None, 0.5, 3, 19, 3, 5, 1.1, 0)
            return cv.GaussianBlur(f, (0, 0), 3.5)

        # A symmetric displacement is more stable at occlusions. Discard
        # inconsistent estimates and pin the border of each interval.
        fwd, backward = residual(p, q), residual(q, p)
        conf = np.clip(1.15 - np.linalg.norm(fwd + backward, axis=2) / 9, 0, 1)
        corr = np.clip((fwd - backward) * 0.5, -8, 8)
        corr *= (conf * np.clip(np.minimum(x, width - 1 - x) / 13, 0, 1))[..., None]
        corr = cv.GaussianBlur(corr, (0, 0), 3.0)
        for maps, sign in [(left_map, -1), (right_map, 1)]:
            yy, xx = np.indices(maps[0].shape, np.float32)
            shift = cv.resize(corr, (width * scale, h * scale)) * (0.46 * scale * sign)
            for coord in maps:
                coord[:] = cv.remap(
                    coord,
                    xx + shift[..., 0],
                    yy + shift[..., 1],
                    cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE,
                )
    views = sample(a, *left_map), sample(b, *right_map)
    if return_maps:
        return views, (left_map, right_map)
    return views


def seam_cost(p, q, va, vb, width, scale):
    def low(img):
        return (
            cv.resize(img, (width, len(img) // scale), interpolation=cv.INTER_AREA)
            if scale > 1
            else img
        )

    # Penalize disagreement locally, including around the cut, rather than
    # penalizing all well-aligned stems merely because they have strong edges.
    u, v = low(p), low(q)
    diff = cv.absdiff(u, v).mean(2, dtype=np.float32)
    ma, mb = low(va[..., 3]), low(vb[..., 3])
    mismatch = cv.absdiff(ma, mb)
    diff_soft = cv.GaussianBlur(diff, (9, 9), 1.85)

    # A protected area is wide enough to also cover the rim of the truss.
    def truss(c):
        blue, g, r = cv.split(c)
        return ((r > 84) & (r > g * 1.25) & (r > blue * 1.35)) | (
            (g > 95) & (r > 0.7 * g) & (blue < 0.54 * g)
        )

    fruit = (truss(u) | truss(v)).astype(np.float32)
    fruit = cv.blur(cv.dilate(fruit, np.ones((9, 9), np.uint8)), (11, 11))
    cost = 0.30 * diff + 1.05 * diff_soft + 0.60 * cv.blur(diff, (13, 13))
    cost += 28 * fruit + 0.19 * cv.blur(mismatch, (7, 7)) + 2.0 * (np.maximum(ma, mb) > 0)
    cost += 10 * np.linspace(-1, 1, width, dtype=np.float32) ** 6
    return cost, diff, diff_soft, fruit


def join(a, b, width, scale, path_selector=None):
    pair = local_warp(a, b, width, scale, refine=True, return_maps=path_selector is not None)
    if path_selector is not None:
        pair, maps = pair
    (p, _, _, za, va, sa), (q, _, _, zb, vb, sb) = pair

    def low(img):
        return (
            cv.resize(img, (width, len(img) // scale), interpolation=cv.INTER_AREA)
            if scale > 1
            else img
        )

    cost, diff, diff_soft, fruit = seam_cost(p, q, va, vb, width, scale)
    path = min_path(cost)
    if path_selector is not None:
        path = path_selector(pair, maps, path, cost)
    path_hr = cv.resize(path, (1, len(p))) * scale
    dx = np.arange(p.shape[1], dtype=np.float32)[None, :] + 0.5 - path_hr
    side = dx >= 0
    # Interpolate only where the frames agree. Keep the same source on
    # saturated trusses and use a short smooth transition on thin stems.
    confidence = np.exp(-diff_soft / 26) * (1 - 0.93 * fruit)
    feather = 0.3 + cv.resize(confidence, (p.shape[1], len(p))) * (8 * scale)
    alpha = np.clip(0.5 + 0.5 * dx / feather, 0, 1)
    alpha = alpha * alpha * (3 - 2 * alpha)
    color = cv.blendLinear(p, q, 1 - alpha, alpha)
    layer = cv.blendLinear(va, vb, 1 - alpha, alpha)
    # When the cut crosses a foreground boundary, retain the silhouette
    # if the two views have nearly identical color at that pixel.
    same = cv.absdiff(p, q).max(2) < 20
    edge = same & (abs(dx) < 5 * scale)
    best = cv.max(va[..., 3], vb[..., 3])
    layer[..., 3][edge] = best[edge]
    depth = np.where(side, zb, za)
    source = np.where(side, sb, sa)
    m = a[0].shape[1] // 2
    raw = cv.absdiff(low(a[0][:, m : m + width * scale]), low(b[0][:, m - width * scale : m]))
    band = abs(np.arange(width) - path) <= 3
    stats = [
        round(float(z), 3) for z in (raw.mean(), diff.mean(), raw[band].mean(), diff[band].mean())
    ]
    return (layer, depth, source, color), stats
