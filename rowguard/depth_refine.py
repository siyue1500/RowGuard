"""Depth continuity, colour-guided propagation and fruit-boundary support."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import cv2 as cv
from numba import njit

HEIGHT = 862


@dataclass(frozen=True)
class Band:
    near: int
    far: int

    def mask(self, z, margin=0):
        # Safety distances for tomato colour/disparity votes, shrink for narrow bands.
        gap = min(margin, (self.far - self.near) // 4)
        return (z >= max(1, self.near + (gap if self.near else 0))) & (z <= self.far - gap)


@njit(cache=True, nogil=True)
def propagate(z, image):
    # Multi-direction chamfer sweeps, paying extra to cross a color edge.
    h, w = z.shape
    cost = np.where(z > 0, np.float32(0), np.float32(1e9))
    for step in (1, -1, 1, -1):
        for row in range(h):
            y = row if step == 1 else h - 1 - row
            for col in range(w):
                x = col if step == 1 else w - 1 - col
                if cost[y, x] == 0:
                    continue
                for k in range(2):
                    j = x - step if k == 0 else x
                    i = y if k == 0 else y - step
                    if i < 0 or j < 0 or i >= h or j >= w or cost[i, j] + 1 >= cost[y, x]:
                        continue
                    penalty = 0.0
                    for c in range(3):
                        diff = float(image[i, j, c]) - float(image[y, x, c])
                        penalty += abs(diff)
                    new = cost[i, j] + 1 + min(200.0, penalty * penalty * 0.006)
                    if new < cost[y, x]:
                        z[y, x] = z[i, j]
                        cost[y, x] = new
    return z


@njit(cache=True)
def depth_components(z, step, lo=1, hi=1200):
    """8-connected components with adjacent depth continuity, in millimeters."""
    h, w = z.shape
    lab = np.zeros((h, w), np.int32)
    stack = np.empty(h * w, np.int32)
    n = 0
    for row in range(h):
        for col in range(w):
            if not lo <= z[row, col] <= hi or lab[row, col] != 0:
                continue
            n += 1
            lab[row, col] = n
            top = 1
            stack[0] = row * w + col
            while top:
                top -= 1
                q = stack[top]
                y = q // w
                x = q - y * w
                depth = np.int32(z[y, x])
                for r in range(max(0, y - 1), min(y + 2, h)):
                    for c in range(max(0, x - 1), min(x + 2, w)):
                        if lab[r, c] != 0:
                            continue
                        d = np.int32(z[r, c])
                        if lo <= d <= hi and abs(d - depth) <= step:
                            lab[r, c] = n
                            stack[top] = r * w + c
                            top += 1
    return lab, n


def isolate(s, a, z, band):
    valid = band.mask(z)
    # First preserve all large, connected foreground, irrespective of color.
    n, flat, stats, _ = cv.connectedComponentsWithStats(valid.astype(np.uint8), 8)
    major = stats[:, 4] >= 6000 * s * s
    major[0] = False
    attached = major[flat]
    del flat
    lab, count = depth_components(z, 85, max(1, band.near), band.far)
    area = np.zeros(count + 1, np.int64)
    bright = np.zeros_like(area)
    near = np.zeros_like(area)
    fruit = np.zeros_like(area)
    marks = np.zeros_like(area)
    for i in range(0, len(a), 120):
        sl = slice(i, i + 120)
        b, g, r = cv.split(a[sl])
        lab0 = lab[sl]
        red = (r > 78) & (r > g * 1.35) & (b < r * 0.72)
        lime = (g > 84) & (r > 0.69 * g) & (r < 1.36 * g) & (b < g * 0.64)
        tag = ((b > 74) & (b > g * 1.40)) | (cv.min(cv.min(r, g), b) > 115)
        area += np.bincount(lab0.ravel(), minlength=count + 1)
        bright += np.bincount(lab0[cv.max(g, r) > 96], minlength=count + 1)
        near += np.bincount(
            lab0[z[sl] < band.far - min(215, (band.far - band.near) // 3)], minlength=count + 1
        )
        fruit += np.bincount(lab0[red | lime | tag], minlength=count + 1)
        marks += np.bincount(lab0[red | tag], minlength=count + 1)
    # Protect isolated trusses, tags, bright contours and substantial plants.
    protect = ((marks >= 5 * s * s) & (marks * 25 > area)) | (
        (fruit >= 9 * s * s) & (fruit * 5 > area)
    )
    protect |= (bright * 3 > area) & (area > 85 * s * s)
    protect |= (near * 2 > area) & (area > 135 * s * s)
    # At image boundaries a connection can lie outside the camera FOV.
    protect[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = True
    islands = (area < 6000 * s * s) & ~protect
    islands[0] = False
    # A region touching a stem only in the image can still be separated in Z.
    # Avoid removing small interior depth outliers (holes) in the main plant.
    separate = (near * 20 < area) & (area > 110 * s * s) & (bright * 3 < area)
    bound = valid & (cv.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
    border = np.bincount(lab[bound], minlength=count + 1)
    separate &= border > np.sqrt(area) * 1.4
    remove = islands[lab] & ((~attached) | separate[lab])
    # Preserve high-chroma marker and fruit islands, even small detached
    # highlights. This does not grow the mask outside its existing support.
    for y in range(0, len(a), 144):
        chunk = slice(y, y + 144)
        b, g, r = cv.split(a[chunk])
        bright_color = ((r > 100) & (r > 1.6 * g) & (b < r * 0.56)) | (
            (b > 100) & (b > 1.5 * r) & (b > 1.6 * g)
        )
        protect[lab[chunk][bright_color]] = True
    remove &= ~protect[lab]
    assert not (remove & ~valid).any()
    print(
        "isolated",
        int((remove & ~attached).sum()),
        "separated in depth",
        int((remove & attached).sum()),
        flush=True,
    )
    return remove


def ellipse(r):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def fillable(z, src):
    """Allow a real hole or an estimate, protecting unknown nonzero depth as well."""
    # 来源 0 且深度 0 是相机空洞。来源 0 但非零的旧读数没有足够依据改写。
    return (src >= 3) | ((src == 0) & (z == 0))


def colors(im):
    b, g, r = cv.split(cv.GaussianBlur(im, (3, 3), 0.75))
    warm = (r >= 60) & (r >= g * 1.15) & (r >= b * 1.65)
    green = (g >= 85) & (r >= g * 0.62) & (r < g * 1.22) & (b < g * 0.67)
    return warm, green


def targets(rgb, z, band):
    warm, lime = colors(rgb)
    candidate = warm | lime
    # Prefer thick components with a colored interior over isolated twigs.
    core = cv.erode(candidate.astype(np.uint8), ellipse(4))
    core = cv.dilate(core, ellipse(7))
    inside = cv.dilate(band.mask(z, 10).astype(np.uint8), np.ones((37, 37), np.uint8))
    outside = cv.dilate((~band.mask(z)).astype(np.uint8), np.ones((43, 43), np.uint8))
    band = core.astype(bool) & candidate & (outside > 0) & (inside > 0)
    band[:165] |= candidate[:165] & (core[:165] > 0)
    return band


def support(v, band, *, strict=False):
    # Pool only estimates clearly inside the selected boundaries. Require
    # consistent disparity and reject neighborhoods with competing surfaces.
    good = band.mask(v, 60)

    def window(a):
        return cv.boxFilter(
            a.astype(np.float32), -1, (33, 33), normalize=False, borderType=cv.BORDER_CONSTANT
        )

    n = window(good)
    total = window(v > 0)
    near = np.where(good, v, 0).astype(np.float32)
    avg = window(near) / np.maximum(1, n)
    var = np.maximum(0, window(near * near) / np.maximum(1, n) - avg * avg)
    # Overlapping foreground stems may be at a different distance from
    # the fruit. Accept these neighborhoods if every vote is close.
    close = window(band.mask(v, 170))
    unanimous = (close == total) & (close >= 3)
    trusted = (n >= 3) & (n >= 0.70 * total) & ((var < 80**2) | unanimous) & band.mask(avg, 90)
    if strict:
        # 无深度区域没有已有表面可供参照。要求邻域视差票没有远景冲突且离散度小。
        trusted &= (n == total) & (var < 45**2)
    return np.where(trusted, np.rint(avg), 0).astype(np.uint16)


def hole_support(rgb, votes, band):
    """Extend consistent disparity only a short distance through matching plant colours."""
    # 上方可能整片没有相机深度。先在果肉/叶片内寻找多个一致的双向视差点，
    # 再沿同类颜色连通传播。孤立票和仅靠颜色猜测的区域都保持未测状态。
    result = np.zeros_like(votes)
    for tone in colors(rgb):
        z = np.where(tone, votes, 0).astype(np.uint16)
        ref = support(z, band, strict=True)
        valid = tone & (ref > 0)
        seeds = valid & band.mask(z, 60)
        if not seeds.any():
            continue
        connected = seeds.astype(np.uint8)
        for _ in range(8):
            connected = cv.dilate(connected, None) & valid.astype(np.uint8)
        take = connected > 0
        result[take] = ref[take]
    return result


def edge_tile(rgb, z, s, confidence, band):
    warm, green = colors(rgb)
    b, g, r = cv.split(rgb)
    near = band.mask(z)
    # Retain the outer red transition, yellow and pale green rims, and
    # white specular centers inside a supported fruit. Work at sensor scale.
    region = np.zeros(z.shape, np.uint8)
    for core, outer in [
        (warm, (r > 51) & (r > g * 1.11) & (r > b * 1.35)),
        (green, (g > 63) & (r >= g * 0.54) & (b < g * 0.76) & (r < g * 1.36)),
    ]:
        lit = core & (near | ((confidence > 0) & (cv.max(g, r) > 80)))
        inner = cv.erode(lit.astype(np.uint8), ellipse(3 * s))
        d = cv.distanceTransform(1 - inner, cv.DIST_L2, 5)
        region[(d < 12 * s) & outer] = 1
    cleaned = cv.morphologyEx(region, cv.MORPH_CLOSE, ellipse(2 * s))
    white = (b > 80) & (g > 100) & (r > 100)
    cleaned |= (white & (cv.dilate(cleaned, ellipse(3 * s)) > 0)).astype(np.uint8)
    # Reject further objects next to a bright plant unless the target
    # already has nearby depth support or strong repeated matches.
    near_dist = cv.distanceTransform((~near).astype(np.uint8), cv.DIST_L2, 5)
    peak = cv.max(g, r)
    # Avoid bringing back dark distant fruit directly behind a bright truss.
    allowed = (
        (near_dist < 7 * s)
        | ((near_dist < 13 * s) & (peak > 78))
        | ((near_dist < 18 * s) & (peak > 120))
    )
    added = (cleaned > 0) & ~near & (confidence > 0) & allowed
    return np.where(added, confidence, 0).astype(np.uint16)


def search(patch, target, x, y, rx, ry):
    r = patch.shape[0] // 2
    l, t = max(x - r - rx, 0), max(y - r - ry, 0)
    win = target[t : y + r + ry + 1, l : x + r + rx + 1]
    if min(win.shape) < 2 * r + 1:
        return 0, 0, 0
    _, cc, _, (xx, yy) = cv.minMaxLoc(cv.matchTemplate(win, patch, cv.TM_CCOEFF_NORMED))
    return l + xx + r, t + yy + r, cc


def disparity(load, spans, distance, top, s, targets=None, reference_mm=800):
    # 使用相同条带的两个视角，双向模板匹配通过后用标定参考平面换算距离。
    @lru_cache(maxsize=4)
    def frame(i):
        height = max(340, len(top) + 35)
        a = cv.cvtColor(load(i)[0][: height * s], cv.COLOR_BGR2GRAY)
        return cv.resize(a, (720, height), interpolation=cv.INTER_AREA)

    gray = cv.cvtColor(top, cv.COLOR_BGR2GRAY)
    votes = np.zeros_like(gray, dtype=np.uint16)
    r = 12
    for n, (a, b, origin, stride, *_) in enumerate(spans):
        left = origin if n else r
        right = origin + stride if n < len(spans) - 1 else gray.shape[1] - r
        base = distance[a] - distance[b]
        step = 7 if targets is not None else 10
        for x in range(left + 4, right, step):
            if x + r >= gray.shape[1]:
                continue
            ys = (
                range(13, 234, 10)
                if targets is None
                else (np.flatnonzero(targets[13:-r:step, x]) * step + 13)
            )
            for y in ys:
                y = int(y)
                if gray[y, x] < 19:
                    continue
                patch = gray[y - r : y + r + 1, x - r : x + r + 1]
                if patch.std() < 6:
                    continue
                # The nearest optical center has less deformation.
                first = x < origin + stride / 2
                i, j, offset, sgn = (a, b, origin, -1) if first else (b, a, origin + stride, 1)
                p, q, cc = search(patch, frame(i), 360 + x - offset, y, 26, 9)
                if cc < 0.76:
                    continue
                p0 = frame(i)[q - r : q + r + 1, p - r : p + r + 1]
                if abs(int(p0[r, r]) - int(gray[y, x])) > 45:
                    continue
                u, v, score = search(
                    p0, frame(j), p + sgn * int(1.22 * base), q, int(0.98 * base), 14
                )
                delta = sgn * (u - p)
                if score < 0.78 or delta < max(9, 0.27 * base):
                    continue
                p1 = frame(j)[v - r : v + r + 1, u - r : u + r + 1]
                if abs(int(p1[r, r]) - int(p0[r, r])) > 50:
                    continue
                tx, ty, reverse = search(
                    p1, frame(i), u - sgn * int(1.22 * base), v, int(0.98 * base), 14
                )
                if abs(tx - p) > 3 or abs(ty - q) > 3 or reverse < 0.78:
                    continue
                estimate = round(reference_mm * base / delta)
                if 0 < estimate <= 65535:
                    votes[y, x] = estimate
    frame.cache_clear()
    return votes


def refine_depth(load, spans, distance, img, z, src, s, band, reference_mm=800):
    # 先用稀疏视差检查上方丢失的深度。传感器实测点不参与替换。
    h, w = 300, img.shape[1] // s
    rgb = cv.resize(img[: h * s], (w, h), interpolation=cv.INTER_AREA)
    v = disparity(load, spans, distance, rgb, s, reference_mm=reference_mm)
    prior = v.copy()
    depth = z[: h * s : s, ::s]
    origin = src[: h * s : s, ::s]
    # Keep all original camera samples. Source 4 indicates propagated
    # parallax estimates, with the actual sparse matches saved separately.
    guidance = cv.GaussianBlur(rgb, (5, 5), 1)
    propagated = propagate(v.copy(), guidance)
    dist = cv.distanceTransform((v == 0).astype(np.uint8), cv.DIST_L2, 3)
    gray = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY)
    peak = rgb.max(2)
    supported = (dist < 22) & (gray >= 24) & (origin == 3)
    # Transfer across photometrically similar surface pixels only.
    new = np.where(supported, propagated, np.where(origin != 3, depth, 0)).astype(np.uint16)
    new = propagate(new, guidance)
    use = (origin == 3) & (dist < 38) & (peak >= 29)
    # Keep a lit rim connected to a truss with strong nearby parallax
    # evidence, without extending to the next plant or changing measured Z.
    b, g, r = cv.split(rgb)
    warm = (r > 58) & (r > g * 1.32) & (r > b * 1.5)
    lime = (g > 78) & (r > g * 0.66) & (b < g * 0.65)
    anchors = band.mask(v, 100)
    near = cv.dilate(anchors.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    margin = near & (warm | lime) & (origin == 3) & (~band.mask(new)) & (v == 0)
    local = cv.dilate(np.where(anchors, v, 0).astype(np.uint16), np.ones((25, 25), np.uint8))
    new[margin] = local[margin]
    use |= margin
    if s != 1:
        use = cv.resize(use.astype(np.uint8), (w * s, h * s), interpolation=cv.INTER_NEAREST) > 0
        new = cv.resize(new, (w * s, h * s), interpolation=cv.INTER_NEAREST)
    use &= (src[: h * s] == 3) & (new > 0)
    z[: h * s][use] = new[use]
    src[: h * s][use] = 4

    rgb = img
    ref = cv.resize(rgb[: HEIGHT * s], (rgb.shape[1] // s, HEIGHT), interpolation=cv.INTER_AREA)
    pick = targets(ref, z[: HEIGHT * s : s, ::s], band)
    v = disparity(load, spans, distance, ref, s, pick, reference_mm)
    top = v[: len(prior)]
    top[top == 0] = prior[top == 0]

    for i in range(0, v.shape[1], 1300):
        j = min(i + 1300, v.shape[1])
        a, b = max(0, i - 55), min(v.shape[1], j + 55)
        conf = support(v[:, a:b], band)
        sl = np.s_[: HEIGHT * s, a * s : b * s]
        tile = np.s_[: HEIGHT * s, i * s : j * s]
        keep = np.s_[:, (i - a) * s : (j - a) * s]
        missing = (src[tile] == 0) & (z[tile] == 0)
        if missing.any():
            # 原始空洞只走多票复核路径，不走上方针对已有空间估计值的单票传播。
            raw = hole_support(ref[:, a:b], v[:, a:b], band)
            if s != 1:
                raw = cv.resize(raw, ((b - a) * s, HEIGHT * s), interpolation=cv.INTER_NEAREST)
            if s > 1:
                warm, green = colors(rgb[tile])
                missing &= warm | green
            take = missing & (raw[keep] > 0)
            z[tile][take] = raw[keep][take]
            src[tile][take] = 4
        if s != 1:
            conf = cv.resize(conf, ((b - a) * s, HEIGHT * s), interpolation=cv.INTER_NEAREST)
        patch = edge_tile(rgb[sl], z[sl], s, conf, band)[keep]
        add = (patch > 0) & (src[tile] >= 3) & band.mask(patch)
        z[tile][add] = patch[add]
        src[tile][add] = 5

    return v
