"""Projection and camera-coordinate corrections for a single region."""

import numpy as np
import cv2 as cv


def sample(image, xy, mode=cv.INTER_LINEAR):
    # 逆向采样。xy[y,x] 存输出像素 (x,y) 要去输入图的哪个 (u,v) 取值，形状 H×W×2。
    return cv.remap(image, xy, None, mode, borderMode=cv.BORDER_REPLICATE)


def smooth(t):
    # 平滑过渡函数把权重限制在 0 到 1，两端斜率为 0，减少硬边。
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def jacobian(cam):
    # 每个像素得到 2×2 的局部导数矩阵，描述向右或向下走一步时采样点如何移动。
    return np.stack([cv.Sobel(cam, cv.CV_32F, a, b, scale=0.125) for a, b in ((1, 0), (0, 1))], -1)


def ratio(cam, mask):
    if mask.sum() < 9:
        return None
    # 两个奇异值近似表示最强、最弱的局部伸缩倍数。各像素先作比，再取果心区域中位数。
    # 例子中横向放大 1.25 倍、纵向不变，比值为 1.25。等比例放大两倍则仍为 1。
    s = np.linalg.svd(jacobian(cam)[mask], compute_uv=False)
    return round(float(np.median(s[:, 0] / np.maximum(0.001, s[:, 1]))), 4)


def safe_grid(xy):
    # 检查相邻采样点围成的网格。行列式为负意味着翻折，过小或过大意味着面积变化过猛。
    a = np.diff(xy, axis=1)
    b = np.diff(xy, axis=0)
    for ax in [a[:-1], a[1:]]:
        for by in [b[:, :-1], b[:, 1:]]:
            det = ax[:, :, 0] * by[:, :, 1] - ax[:, :, 1] * by[:, :, 0]
            if not np.all((det > 0.30) & (det < 2.55)):
                return False
    return True


def invert(sensor, grid, goal, radius):
    """Solve sensor(grid + displacement) = goal on the core; relax the rim."""
    deriv = jacobian(sensor).reshape(*grid.shape[:2], 4)
    xy = grid.copy()
    # 牛顿迭代。知道希望读取的原图位置 goal，反推当前长图里应该去哪里取样。
    for _ in range(9):
        u, v = cv.split(sample(sensor, xy) - goal)
        a, b, c, d = cv.split(sample(deriv, xy))
        det = np.maximum(0.28, a * d - b * c)
        # 解 2×2 线性方程得到修正步长。限制单步位移，避免在噪声附近跳到别的果实。
        step = np.stack([d * u - b * v, a * v - c * u], 2) / det[:, :, None]
        xy -= np.clip(step, -3, 3)
        xy = np.clip(xy, 0, np.float32([grid.shape[1] - 1, len(grid) - 1]))
    # 中心尽量校正，外圈逐渐回到原坐标。若网格不安全，先平滑边缘，再减弱整次修正。
    delta = cv.GaussianBlur(xy - grid, (0, 0), 1.2)
    keep = smooth((2.4 - radius) / 1.35)[:, :, None]
    delta *= keep
    if not safe_grid(grid + delta):
        anchor = smooth((radius - 0.94) / 0.36)[:, :, None]
        for _ in range(36):
            delta += anchor * (cv.GaussianBlur(delta, (5, 5), 1.25) - delta)
        delta *= keep
    for strength in (1.0, 0.85, 0.7, 0.5, 0.35):
        if safe_grid(grid + strength * delta):
            return grid + strength * delta
    # 所有强度都不安全，就返回恒等网格。此处放弃的是坐标校正。
    return grid.copy()


def cluster(rgb, depth, r, band, scale=1):
    """Protect a connected, near-depth cluster only if it spans two distinct lobes."""
    c = len(rgb) // 2
    b, g, red = cv.split(rgb)
    peak = np.maximum(g, red)
    bright = (peak >= 155) & (b < peak * 0.9)
    bright |= np.minimum(g, red) > 155
    # 先取与果心亮度条件相符、深度相近且连通的区域，避免吸入后排的亮叶片。
    good = bright & band & (np.abs(depth.astype("i") - int(depth[c, c])) < 85)
    num, labels = cv.connectedComponents(np.uint8(good))
    if not good[c, c]:
        return None
    region = labels == labels[c, c]
    if region.sum() < 1.5 * np.pi * r * r or region[[0, -1]].any() or region[:, [0, -1]].any():
        return None
    # 在连通块内寻找偏离中心的另一个厚实区域。两瓣一起取原图，可减少相邻果实被切开的风险。
    inside = cv.distanceTransform(region.astype("uint8"), cv.DIST_L2, 5)
    maxima = inside == cv.dilate(inside, np.ones((9 * scale, 9 * scale), "uint8"))
    y, x = np.ogrid[-c : c + 1, -c : c + 1]
    if not (maxima & (inside > 0.51 * r) & (np.hypot(x, y) > 1.1 * r)).any():
        return None
    dist = cv.distanceTransform(np.uint8(~region), cv.DIST_L2, 5)
    return region, smooth((10 * scale - dist) / (7 * scale))


def sharpen(a, s):
    # 锐化只作用于候选颜色，不产生新的深度证据。合成实验默认关闭，便于比较像素。
    if s > 1:
        a = cv.bilateralFilter(a, 7, 34, 2)
    blur = cv.GaussianBlur(a, (0, 0), 1.9 * s, sigmaY=1.05 * s)
    high = cv.addWeighted(a, 1.10, blur, -1.10, 128)
    result = cv.addWeighted(a, 1, np.clip(high, 105, 151), 1, -128)
    if s > 1:
        return result
    # 按水平方向补偿一部分模糊。频率响应和限幅是经验参数，不能恢复所有丢失细节。
    freq = np.fft.rfftfreq(128)
    mtf = np.sinc(5.2 * freq)
    gate = np.exp(-(((5.2 * freq) / 0.91) ** 6))
    response = (np.maximum(mtf, 0) / (mtf**2 + 0.05) * 1.05 - 1) * gate + 0.21 * (
        1 - np.exp(-(((5.2 * freq) / 0.62) ** 2))
    )
    kernel = np.fft.fftshift(np.fft.irfft(response))[44:85].astype("f")
    kernel[20] -= kernel.sum()
    detail = cv.filter2D(result, cv.CV_32F, kernel[None, :])
    gray = cv.cvtColor(result, cv.COLOR_BGR2GRAY)
    gain = np.clip((cv.GaussianBlur(gray, (7, 7), 1.2).astype("f") - 12) / 28, 0.0, 1.0)
    span = cv.morphologyEx(gray, cv.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
    gain *= cv.blur(np.clip((span.astype("f") - 12) / 44, 0, 1), (9, 9))
    return np.clip(
        np.rint(result + gain[..., None] * np.clip(detail * 0.48, -31, 31)), 0, 255
    ).astype("uint8")
