"""Additional small, compact red/green candidates near the scan line."""

import cv2 as cv
import numpy as np
from .io_utils import inside


def peaks(rgb, z, near, far):
    # 这里的颜色、反光和尺寸条件针对番茄。换品种或照明后需要用样本重新检查。
    b, g, r = cv.split(rgb)
    red = (r > 95) & (r > g * 1.25) & (b < r * 0.58)
    lime = (g > 110) & (r > g * 0.72) & (b < g * 0.65)
    fg = np.uint8((red | lime | (np.minimum(np.minimum(b, g), r) > 140)) & inside(z, near, far))
    # 距离变换计算前景像素到最近背景的距离。圆形内部的局部峰可近似提供果心和半径。
    dist = cv.distanceTransform(
        cv.morphologyEx(fg, cv.MORPH_CLOSE, np.ones((3, 3), "uint8")), cv.DIST_L2, 5
    )
    yy, xx = np.where((dist >= 5) & (dist == cv.dilate(dist, np.ones((9, 9), "uint8"))))
    out = []
    # 先处理较大的峰，后面跳过距离太近的峰，避免高光把一个果实拆成多个候选。
    for i in np.argsort(-dist[yy, xx]):
        x, y = int(xx[i]), int(yy[i])
        if min(x, y, len(fg) - 1 - y, fg.shape[1] - 1 - x) < 16 or dist[y, x] > 25:
            continue
        r0 = min(20, round(float(dist[y, x])))
        if any((x - u) ** 2 + (y - v) ** 2 < max(r0, k) ** 2 for u, v, k, *_ in out):
            continue
        sl = np.s_[y - 15 : y + 16, x - 15 : x + 16]
        tone = rgb[sl]
        if not red[y, x] and not (np.min(tone[8:23, 8:23], axis=2) > 125).any():
            continue
        if not 0.06 < fg[sl].mean() < 0.97:
            continue
        # 用中心 9×9 内的有效深度中位数，样本太少或离散太大就放弃。
        dep = z[y - 4 : y + 5, x - 4 : x + 5]
        vals = dep[inside(dep, near, far)]
        if len(vals) < 42 or np.std(vals) > 75:
            continue
        out.append((x, y, r0, int(np.median(vals)), tone.copy()))
    return out


def supplement(scene, reference_mm=800):
    s = scene.s
    # 可选补查只找已有轨迹没覆盖的位置。先在统一尺度比较，输出时再乘回 s。
    anchors = [
        (a["x"] / s, a["y"] / s, np.median([o["r"] for o in a["obs"]]) / s) for a in scene.tracks
    ]
    extra = []
    prev = []
    last = None
    for i, frame in enumerate(scene.frames):
        rgb, z, _ = scene.frame(i)
        if s > 1:
            rgb = cv.resize(rgb, None, fx=1 / s, fy=1 / s, interpolation=cv.INTER_AREA)
            z = z[s // 2 :: s, s // 2 :: s]
        width = rgb.shape[1]
        mid = width / 2
        origin = frame["origin"] / s
        current = [
            o for o in peaks(rgb, z, scene.near, scene.far) if abs(o[0] - mid) < width * 0.35
        ]
        if last is not None:
            dx = last - origin
            for a in prev:
                x, y, r, d, patch = a
                # 例子里原点从 80 变 40，dx=40。要求果心上一帧在中线左侧，下一帧到达右侧。
                if (x - mid) * dx >= 0 or abs(dx) < 3:
                    continue
                matches = []
                for b in current:
                    u, v, q, e, target = b
                    if (
                        (u - mid) * dx < 0
                        or abs(y - v) > 8
                        or abs(d - e) > 80
                        or min(q, r) < 0.64 * max(q, r)
                    ):
                        continue
                    # 参考深度（默认 800 mm）用来粗估像素移动量，越近预计移动越大。这条启发式不是前景上限。
                    if abs(u - x - dx * reference_mm / ((d + e) * 0.5)) > 12 + 0.2 * abs(dx):
                        continue
                    score = float(
                        cv.matchTemplate(target, patch[3:-3, 3:-3], cv.TM_CCOEFF_NORMED).max()
                    )
                    if score > 0.84:
                        matches.append((score, b))
                # 有两个都像的候选时不猜。只有唯一匹配才计算过线位置。
                if len(matches) != 1:
                    continue
                score, b = matches[0]
                u, v, q, e, _ = b
                # 过线比例 f=(mid-x)/(u-x)。线性插值得相机起点 last-dx*f，再加中线坐标 mid。
                gx = mid + last - dx * (mid - x) / (u - x)
                gy = (y + v) / 2
                if any(
                    (gx - j) ** 2 + (gy - k) ** 2 < max(15, 1.18 * max(l, r)) ** 2
                    for j, k, l in anchors
                ):
                    continue
                if not 0 <= gx * s < scene.w or not 0 <= gy * s < scene.h:
                    continue
                anchors.append((gx, gy, r))
                obs = [
                    dict(x=p[0] * s, y=p[1] * s, r=p[2] * s, z=p[3], i=n, q=round(score, 4))
                    for p, n in [(a, i - 1), (b, i)]
                ]
                # 这类双帧过线记录标为 additional。engine.process 会报告并跳过，不能直接改图。
                extra.append(
                    dict(
                        id=f"proposal-{i}-{x}-{y}",
                        x=round(gx * s),
                        y=round(gy * s),
                        state="additional",
                        obs=obs,
                        stable=False,
                    )
                )
        prev = current
        last = origin
    return extra


def compact(chip, r, s):
    """Reject stems, wires and broad bright planar areas in a proposed track."""
    c = len(chip) // 2
    y, x = np.ogrid[-c : c + 1, -c : c + 1]
    d = np.hypot(x, y) / r
    b, g, red = cv.split(chip)
    color = (red > 100) & (red > g * 1.3) & (b < red * 0.6)
    lime = (g > 110) & (red > 0.73 * g) & (b < 0.6 * g)
    flesh = color | lime | (np.minimum(np.minimum(g, b), red) > 145)
    # 内圆要像果肉，外圈不能处处也像果肉。这样能排除一部分连续的亮平面。
    if flesh[d < 0.85].mean() < 0.78 or flesh[(d > 1.3) & (d < 1.65)].mean() > 0.51:
        return False
    if color[d < 0.7].mean() > 0.55:
        return True
    # A green fruit needs a small off-axis glint, not a long white wire.
    # 青果和叶片都偏绿，再找小而紧凑的高光。没有高光的真果也可能在这一步漏检。
    glint = np.uint8((np.min(chip, axis=2) > 136) & (d < 0.85))
    _, _, boxes, centres = cv.connectedComponentsWithStats(glint)
    return lime[d < 0.8].mean() > 0.52 and any(
        2 * s * s <= area <= 0.4 * r * r
        and max(w, h) < r
        and max(w, h) < 2.3 * min(w, h)
        and np.linalg.norm(center - c) < 0.62 * r
        for (_, _, w, h, area), center in zip(boxes[1:], centres[1:])
    )
