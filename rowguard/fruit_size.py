"""从原始 RGB-D 单果轮廓估计体积，按同一果实的多个视角汇总。

输入须为已对齐、已校正畸变的原帧，深度为沿光轴的毫米值。假设果实
正面朝向相机，旋转轴近似竖直，前后直径约等于横径。轮廓受遮挡、姿态
倾斜或深度偏移会带来系统误差。多视角离散度只能表示重复测量的一致性。
"""

import math
from collections import Counter

import cv2 as cv
import numpy as np

# 每隔 15 度检查轮廓是否达到预期边界，包括斜切的遮挡。
_ANGLE = np.arange(24) * math.pi / 12
_DIRECTIONS = np.array([np.cos(_ANGLE), np.sin(_ANGLE)])


def _positive(value):
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and math.isfinite(value)
        and value > 0
    )


def _empty(reason):
    return dict(width_mm=None, height_mm=None, volume_cm3=None, size_reason=reason)


def measure(mask, bbox, z, src, calibration, near_mm=0, far_mm=1200):
    """测一个视角。bbox 右下开区间。mask 在框内，z 和 src 是全帧。

    fx、fy 是旋转和缩放到当前原帧后的像素焦距，width、height 用于防止
    误套另一种分辨率的标定。只有 src == 1 的相机实测值参与量尺。
    """
    cal = calibration or {}
    if not all(_positive(cal.get(k)) for k in ("fx", "fy", "width", "height")):
        return _empty("missing_calibration")
    if z.ndim != 2 or src.shape != z.shape or z.dtype != np.uint16 or src.dtype != np.uint8:
        raise ValueError("Expected aligned uint16 depth and uint8 source planes")
    if not 0 <= near_mm < far_mm <= 65535:
        raise ValueError("Invalid depth band")
    h, w = z.shape
    if (w, h) != (cal["width"], cal["height"]):
        return _empty("resolution_mismatch")
    x0, y0, x1, y1 = bbox
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h and mask.shape == (y1 - y0, x1 - x0)):
        raise ValueError("Mask must match its half-open bounding box in the source frame")
    mask = mask.astype(bool, copy=False)
    y, x = np.nonzero(mask)
    if len(x) < 90 or min(np.ptp(x), np.ptp(y)) < 10:
        return _empty("small_mask")
    if x.min() + x0 == 0 or y.min() + y0 == 0 or x.max() + x0 == w - 1 or y.max() + y0 == h - 1:
        return _empty("frame_edge")
    if cv.connectedComponents(mask.astype(np.uint8))[0] != 2:
        return _empty("fragmented_mask")

    # 均匀填充椭圆的横向方差为半轴平方的 1/4。每个像素自身的方差为 1/12。
    # 直接用原帧轮廓求两轴，避开检测框留白、轨迹半径上限和长图的局部拉伸。
    ax, ay = 2 * np.sqrt([x.var() + 1 / 12, y.var() + 1 / 12])
    rho2 = ((x - x.mean()) / ax) ** 2 + ((y - y.mean()) / ay) ** 2
    inside = int((rho2 <= 1).sum())
    union = len(x) + math.pi * ax * ay - inside
    if inside / union < 0.88 or np.quantile(rho2, 0.99) > 1.21:
        return _empty("irregular_mask")
    # 短直边有时能通过整体面积检验，但会压小果径。把椭圆归一到单位圆，
    # 比较各方向上的最远点。小果给 0.3 像素的量化余量。
    hull = cv.convexHull(np.column_stack((x, y)).astype(np.int32)).reshape(-1, 2)
    unit = (hull - [x.mean(), y.mean()]) / [ax, ay]
    if (unit @ _DIRECTIONS).max(axis=0).min() + 0.3 / min(ax, ay) < 0.88:
        return _empty("irregular_mask")
    rx, ry = ax / cal["fx"], ay / cal["fy"]
    if not 0.58 <= rx / ry <= 1.72 or max(rx, ry) >= 0.25:
        return _empty("unsupported_shape")

    # 检查果心的深度支持率。相邻帧投影和插补深度可用于分割，不能冒充量尺。
    core = rho2 <= 0.55**2
    iy, ix = y[core] + y0, x[core] + x0
    depths = z[iy, ix]
    direct = (src[iy, ix] == 1) & (depths > 0)
    if direct.sum() < max(15, 0.55 * len(depths)):
        return _empty("insufficient_sensor_depth")
    good = direct & (depths >= near_mm) & (depths <= far_mm)
    if good.sum() < 0.85 * direct.sum():
        return _empty("depth_out_of_band")

    # 相机读到前表面，若直接当成果心距离会低估直径。设果心距离 D，
    # 椭球横向半径约为 D * rx，在归一化半径 rho 处深度约为
    # D - D * rx * sqrt(1-rho²)。逐点反推 D，再取中位数抵抗少量飞点。
    centers = depths[good] / (1 - rx * np.sqrt(1 - rho2[core][good]))
    distance = float(np.median(centers))
    spread = float(np.ptp(np.percentile(centers, [10, 90])))
    if spread > max(12, 0.03 * distance):
        return _empty("inconsistent_depth")
    width, height = 2 * distance * rx, 2 * distance * ry
    volume = math.pi / 6 * width**2 * height / 1000
    return dict(
        width_mm=round(float(width), 3),
        height_mm=round(float(height), 3),
        volume_cm3=round(float(volume), 5),
        size_reason="ok",
        center_depth_mm=round(distance, 2),
        sensor_pixels=int(good.sum()),
        depth_spread_mm=round(spread, 2),
    )


def _coefficient(cal):
    """仅使用调用方提供的依据。样本拟合过原点的比例，以中位数抵抗极端值。"""
    density = cal.get("density_g_cm3")
    samples = cal.get("samples")
    if density is not None and samples is not None:
        return None, "multiple_weight_bases"
    if density is not None:
        if not _positive(density):
            return None, "invalid_density"
        return float(density), "density_g_cm3"
    if samples is None:
        return None, "missing_weight_calibration"
    if not isinstance(samples, list) or len(samples) < 3:
        return None, "insufficient_samples"
    if any(
        not isinstance(s, dict) or not _positive(s.get(key))
        for s in samples
        for key in ("weight_g", "volume_cm3")
    ):
        return None, "invalid_samples"
    factors = [s["weight_g"] / s["volume_cm3"] for s in samples]
    return float(np.median(factors)), "sample_median_ratio"


def summarize_size(measurements, calibration):
    """汇总同一颗番茄。重复观察取中位数，绝不累加成多个果实。"""
    measurements = list(measurements)
    valid = [m for m in measurements if m["size_reason"] == "ok" and _positive(m["volume_cm3"])]
    result = dict(
        views_measured=len(valid),
        views_total=len(measurements),
        weight_g=None,
        volume_spread_cm3=None,
        weight_basis=None,
        weight_reason="no_volume",
    )
    if not valid:
        reasons = Counter(m["size_reason"] for m in measurements)
        reason = reasons.most_common(1)[0][0] if reasons else "no_observation"
        return {**result, **_empty(reason)}
    volumes = [m["volume_cm3"] for m in valid]
    volume = float(np.median(volumes))
    if len(valid) >= 2:
        # 分歧过大可能意味着遮挡、尺度变化或同一轨迹混进了邻果。
        spread = float(np.ptp(np.percentile(volumes, [10, 90])))
        result["volume_spread_cm3"] = round(spread, 5)
        if spread > 0.4 * volume:
            return {**result, **_empty("inconsistent_views")}
    result.update(
        size_reason="single_view" if len(valid) == 1 else "ok",
        width_mm=round(float(np.median([m["width_mm"] for m in valid])), 3),
        height_mm=round(float(np.median([m["height_mm"] for m in valid])), 3),
        volume_cm3=round(volume, 5),
    )
    coefficient, basis = _coefficient(calibration or {})
    if coefficient is None:
        result["weight_reason"] = basis
    else:
        result.update(
            weight_g=round(volume * coefficient, 5), weight_reason="ok", weight_basis=basis
        )
    return result
