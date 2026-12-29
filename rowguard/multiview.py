"""Review a visible colour rim using raw camera depth and known horizontal motion.

All coordinates and origin offsets are native pixels. A display-only pixel
can become part of the completed depth band only after this separate check.
The input depth and conflict mask remain available in the baseline.
"""

import numpy as np
import cv2 as cv


def motion(obs, scale, near=0, far=1200, reference_mm=800):
    """Fit one feature across real camera positions. Reject ambiguous matches."""
    candidates = [i for i, a in enumerate(obs) if a["sim"] >= 0.74 and a["sim"] - a["alt"] > 0.05]
    if len(candidates) < 3:
        return None
    poses = np.array([[-a["origin"], a["x"], a["y"]] for a in obs], float) / scale
    p, u, v = poses.T
    # 用两个相距足够远的视角提出轨迹，选择内点最多的解。重复曝光不能充作不同视角。
    ok = np.zeros(len(obs), bool)
    ok[candidates] = True
    best = None
    for i in candidates:
        for j in candidates:
            if p[j] - p[i] < 103:
                continue
            slope = (u[j] - u[i]) / (p[j] - p[i])
            if slope <= 0 or not max(1, near) <= reference_mm / slope <= far:
                continue
            err = np.abs((u - u[i]) - slope * (p - p[i]))
            verr = np.abs((v - v[i]) - (v[j] - v[i]) * (p - p[i]) / (p[j] - p[i]))
            hits = np.flatnonzero(ok & (err < 7) & (verr < 6))
            sel = []
            for n in sorted(hits, key=lambda q: -obs[q]["sim"]):
                if all(abs(p[n] - p[m]) >= 32 for m in sel):
                    sel.append(int(n))
            if len(sel) < 3:
                continue
            score = (len(sel), -float(np.mean(err[sel])))
            if best is None or score > best[0]:
                best = score, sel
    if best is None:
        return None
    sel = best[1]
    p0 = p[sel] - p[sel].mean()
    slope = float(p0 @ u[sel] / (p0 @ p0))
    if slope <= 0:
        return None
    pred = reference_mm / slope
    residual = np.abs(u[sel] - u[sel].mean() - p0 * slope)
    if not max(1, near) <= pred <= far - 24 or residual.max() > 5.5:
        return None
    return sel, pred


def colour(a):
    b, g, r = cv.split(a)
    # 两种果肉颜色分开测试。亮斑只在接近颜色区域时进入。
    red = (r > 81) & (r > g * 1.22) & (r > b * 1.62)
    lime = (g > 90) & (r > 0.65 * g) & (r < 1.40 * g) & (g > b * 1.47)
    bright = np.minimum(g, r) > 155
    return red, lime, bright


def evaluate(mosaic, mask, conflict, obs, chips, measured, radius, scale, near=0, far=1200):
    """Return changes supported by measured views, plus separate motion estimates.

    No RGB is painted. In particular there is no filling of an invisible
    region based solely on a circular profile or a neighbouring green leaf.
    """
    fit = motion(obs, scale, near, far)
    if fit is None:
        return
    sel, pred = fit
    half = len(mask) // 2
    v, u = np.ogrid[-half : half + 1, -half : half + 1]
    rad = np.hypot(v, u) / radius
    core = rad < 0.65
    red, lime, white = colour(mosaic)
    warm = red[core].sum() > lime[core].sum()
    target = red if warm else lime
    if target[core].mean() < 0.49 or mask[core].mean() < 0.64:
        return
    body = target | (white & (cv.dilate(np.uint8(target), np.ones((3, 3), np.uint8)) > 0))
    # 最多走到邻近同色外缘，不越过遮挡。圆只作搜索边界。
    _, labels = cv.connectedComponents(np.uint8(body & (rad < 1.45)))
    connected = (labels != 0) & np.isin(labels, np.unique(labels[core]))
    pending = conflict & connected & (rad <= 1.35)
    if not pending.any():
        return
    # 多个视角的果心实测与运动估深须吻合。剔除测在背景上的边缘深度。
    depths = []
    anchor = []
    for n in sel:
        z = measured[n]
        valid = core & (z >= max(1, near)) & (z <= far) & (np.abs(z.astype("i") - pred) < 100)
        if valid.sum() >= max(9 * scale**2, 0.1 * core.sum()):
            depths.append(float(np.median(z[valid])))
            anchor.append(n)
    if len(depths) < 2 or np.ptp(depths) > 72:
        return
    ref = float(np.median(depths))
    if abs(ref - pred) > max(55, 0.095 * ref):
        return
    color_count = np.zeros_like(mask, "u1")
    sensor_count = color_count.copy()
    val = np.zeros_like(mask, np.uint16)
    donor = np.zeros_like(val)
    # 实测只采自原相机的有效读数。每个新像素至少需要两个不同位置的相机同时支持。
    for n in sel:
        rgb = chips[n]
        z = measured[n]
        r, g, glint = colour(rgb)
        similar = np.max(cv.absdiff(rgb, mosaic), axis=-1) < 56
        match = ((r if warm else g) | glint) & similar
        valid = match & (z >= max(1, near)) & (z <= far) & (np.abs(z.astype("i") - ref) <= 54)
        color_count += match
        sensor_count += valid
        first = valid & (val == 0)
        val[first] = z[first]
        donor[first] = obs[n]["i"] + 1
    measured_ok = pending & (sensor_count >= 2) & (color_count >= 3)
    # 没有逐像素双实测时，可标成独立估计层。必须有近处真实果心、运动和颜色三重支持。
    distance = cv.distanceTransform(np.uint8(~(mask | measured_ok)), cv.DIST_L2, 5)
    estimated = (
        pending & ~measured_ok & (color_count >= 4) & (rad <= 1.16) & (distance <= 7 * scale)
    )
    estimated &= (len(anchor) >= 3) and (abs(ref - pred) < 42)
    if not (measured_ok | estimated).any():
        return
    val[estimated] = round(pred)
    donor[estimated] = 0
    return (
        measured_ok,
        estimated,
        val,
        donor,
        dict(
            views=len(sel),
            observed=len(anchor),
            motion_mm=round(pred),
            core_mm=round(ref),
            frames=[obs[n]["i"] for n in sel],
        ),
    )
