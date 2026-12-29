"""Independent disparity check for holes in regions with missing camera depth."""

import cv2 as cv
import numpy as np

from .multiview import colour, motion


def parallax_interior(
    mosaic,
    mask,
    conflict,
    depth,
    obs,
    chips,
    sensor,
    radius,
    scale,
    near=0,
    far=1200,
    reference_mm=800,
):
    """Infer depth only where the original display already showed the object.

    This function never returns a sensor label. The two uses of disparity
    (the registration and this refit) can share images. Agreement is a
    consistency check, not an independent ground-truth observation.
    """
    fit = motion(obs, scale, near, far, reference_mm)
    if fit is None:
        return
    indices, pred = fit
    if pred < near + 60 or pred > far - 120:
        return
    # 各视角的像素位移必须接近同一条直线。同一曝光和近乎静止的相机不能重复投票。
    shots = [obs[i] for i in indices]
    origin = np.asarray([t["origin"] for t in shots], float) / scale
    u = np.asarray([t["x"] for t in shots], float) / scale
    err = u + origin * reference_mm / pred
    resid = float(abs(err - err.mean()).max())
    if np.ptp(origin) < 180 or resid > 2.55 or np.median([t["sim"] for t in shots]) < 0.80:
        return
    half = len(mask) // 2
    yy, xx = np.ogrid[-half : half + 1, -half : half + 1]
    dist = np.hypot(xx, yy) / radius
    inside = dist < 0.78
    supported = mask & (np.abs(depth.astype("i") - pred) <= 44)
    if supported[inside].mean() < 0.64:
        return
    core = depth[inside & supported]
    median = float(np.median(core))
    if abs(median - pred) > 32 or np.ptp(np.percentile(core, [10, 90])) > 38:
        return
    observed = 0
    for i in indices:
        vals = sensor[i][inside]
        observed += int((np.abs(vals.astype("i") - pred) < 48).mean() > 0.30)
    # 上方常无果心实测。此时要求更长的相机移动、更多独立视角以及更低的回归残差。
    if observed < 2 and (
        len(indices) < 4
        or np.ptp(origin) < 290
        or resid > 2.0
        or np.median([t["sim"] for t in shots]) < 0.85
    ):
        return
    red, lime, glint = colour(mosaic)
    warm = red[inside].sum() > lime[inside].sum()
    color = red if warm else lime
    if color[inside].mean() < 0.64:
        return
    same = np.zeros_like(mask, np.uint8)
    for i in indices:
        rgb = chips[i]
        a, b, g = colour(rgb)
        valid = ((a if warm else b) | g) & (cv.absdiff(rgb, mosaic).max(axis=-1) < 51)
        same += valid
    # 不跨过果梗，不把圆形搜索框本身当成果实。只保留与果心相连的同色区域。
    solid = color | (glint & (cv.dilate(color.astype("u1"), None) > 0))
    _, labels = cv.connectedComponents(np.uint8(solid & (dist < 1.22)))
    local = (labels != 0) & np.isin(labels, np.unique(labels[inside & supported]))
    gap = cv.distanceTransform(np.uint8(~supported), cv.DIST_L2, 5)
    take = (
        conflict
        & local
        & (same >= max(3 if observed >= 2 else 4, int(np.ceil(0.72 * len(indices)))))
        & (dist <= 1.16)
        & (gap <= 6 * scale)
    )
    if not take.any():
        return
    return (
        take,
        round(pred),
        dict(
            frames=[o["i"] for o in shots],
            observed=observed,
            span=round(float(np.ptp(origin)), 1),
            error=round(resid, 2),
            local_mm=median,
        ),
    )
