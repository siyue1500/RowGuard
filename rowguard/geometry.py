"""Projection and camera-coordinate corrections for a single region."""

import numpy as np
import cv2 as cv


def sample(image, xy, mode=cv.INTER_LINEAR):
    return cv.remap(image, xy, None, mode, borderMode=cv.BORDER_REPLICATE)


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def jacobian(cam):
    return np.stack([cv.Sobel(cam, cv.CV_32F, a, b, scale=0.125) for a, b in ((1, 0), (0, 1))], -1)


def ratio(cam, mask):
    if mask.sum() < 9:
        return None
    s = np.linalg.svd(jacobian(cam)[mask], compute_uv=False)
    return round(float(np.median(s[:, 0] / np.maximum(0.001, s[:, 1]))), 4)


def safe_grid(xy):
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
    for _ in range(9):
        u, v = cv.split(sample(sensor, xy) - goal)
        a, b, c, d = cv.split(sample(deriv, xy))
        det = np.maximum(0.28, a * d - b * c)
        step = np.stack([d * u - b * v, a * v - c * u], 2) / det[:, :, None]
        xy -= np.clip(step, -3, 3)
        xy = np.clip(xy, 0, np.float32([grid.shape[1] - 1, len(grid) - 1]))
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
    return grid.copy()


def cluster(rgb, depth, r, band, scale=1):
    """Protect a connected, near-depth cluster only if it spans two distinct lobes."""
    c = len(rgb) // 2
    b, g, red = cv.split(rgb)
    peak = np.maximum(g, red)
    bright = (peak >= 155) & (b < peak * 0.9)
    bright |= np.minimum(g, red) > 155
    good = bright & band & (np.abs(depth.astype("i") - int(depth[c, c])) < 85)
    num, labels = cv.connectedComponents(np.uint8(good))
    if not good[c, c]:
        return None
    region = labels == labels[c, c]
    if region.sum() < 1.5 * np.pi * r * r or region[[0, -1]].any() or region[:, [0, -1]].any():
        return None
    inside = cv.distanceTransform(region.astype("uint8"), cv.DIST_L2, 5)
    maxima = inside == cv.dilate(inside, np.ones((9 * scale, 9 * scale), "uint8"))
    y, x = np.ogrid[-c : c + 1, -c : c + 1]
    if not (maxima & (inside > 0.51 * r) & (np.hypot(x, y) > 1.1 * r)).any():
        return None
    dist = cv.distanceTransform(np.uint8(~region), cv.DIST_L2, 5)
    return region, smooth((10 * scale - dist) / (7 * scale))


def sharpen(a, s):
    if s > 1:
        a = cv.bilateralFilter(a, 7, 34, 2)
    blur = cv.GaussianBlur(a, (0, 0), 1.9 * s, sigmaY=1.05 * s)
    high = cv.addWeighted(a, 1.10, blur, -1.10, 128)
    result = cv.addWeighted(a, 1, np.clip(high, 105, 151), 1, -128)
    if s > 1:
        return result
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
