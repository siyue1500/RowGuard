"""Native-scale contour refinement. Sensor conflicts only enter the visual layer."""

import cv2 as cv
import numpy as np
from numba import njit
from .depth_refine import ellipse, fillable


@njit(cache=True)
def bridges(lit, anchor, candidates, scale):
    # Opposing directions must reach depth-consistent stem ends without
    # crossing a break in the photograph. No synthetic colour is created.
    h, w = lit.shape
    result = np.zeros((h, w), np.uint16)
    dirs = (
        (1, 0),
        (0, 1),
        (1, 1),
        (1, -1),
        (2, 1),
        (2, -1),
        (1, 2),
        (1, -2),
        (3, 2),
        (3, -2),
        (2, 3),
        (2, -3),
        (4, 3),
        (4, -3),
        (3, 4),
        (3, -4),
    )
    for y, x in zip(*np.nonzero(candidates)):
        best = 88 * scale
        for dx, dy in dirs:
            step = max(abs(dx), abs(dy))
            left = 0
            for side in (1, -1):
                d = 1
                while d <= min(72 * scale, best):
                    i = y + side * ((abs(dy) * d + step // 2) // step) * (1 if dy >= 0 else -1)
                    j = x + side * ((dx * d + step // 2) // step)
                    if i < 0 or i >= h or j < 0 or j >= w or not lit[i, j]:
                        break
                    v = int(anchor[i, j])
                    if v:
                        if side == 1:
                            left = v
                            first = d
                        elif abs(float(left) - v) < 85 and d + first < best:
                            result[y, x] = (left * d + v * first) // (d + first)
                            best = d + first
                        break
                    d += 1
                if not left:
                    break
            if best < 5 * scale:
                break
    return result


def nearest(seed, z):
    # Distances and depth labels correspond to the very same seed.
    dist, ids = cv.distanceTransformWithLabels(
        np.uint8(~seed), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    lookup = np.zeros(int(ids.max()) + 1, np.uint16)
    lookup[ids[seed]] = z[seed]
    return dist, lookup[ids]


def tile(rgb, z, src, mask, s, band):
    b, g, r = cv.split(cv.GaussianBlur(rgb, (3, 3), 0.72))
    peak = cv.max(g, r)
    good = mask & band.mask(z, 45)
    inside = cv.erode(np.uint8(good), np.ones((3, 3), np.uint8)) > 0
    stem = (g > 89) & (g > r * 0.95) & (b < g * 1.24) & ((r > 0.43 * g) | (b > 0.9 * g))
    lit = (g > 60) & (g > r * 0.86) & (b < g * 1.37)
    anchors = np.where(inside & stem, z, 0).astype(np.uint16)
    eligible = fillable(z, src)
    bridge = bridges(lit, anchors, ~mask & stem & eligible, s)
    # Morphological reconstruction gated by native colour and distance to a
    # thick, bright fruit core. Distinguish flesh from thin leaf highlights.
    add = bridge.copy()
    work = mask | (bridge > 0)
    depth = np.where(work & ~mask, bridge, z)
    supported = work & band.mask(depth, 38)
    warm = (r > 82) & (r > 1.22 * g) & (b < 0.65 * r)
    lime = (g > 95) & (r > 0.70 * g) & (b < 0.62 * g)
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (8 * s + 1, 8 * s + 1))
    for color, outer in [
        (warm, (r > 46) & (r > g * 1.18) & (b < 0.72 * r)),
        (lime, (g > 58) & (r > 0.62 * g) & (r < 1.34 * g) & (b < 0.71 * g)),
    ]:
        core = cv.erode(np.uint8(color & supported), disk) > 0
        if not core.any():
            continue
        dist, _ = nearest(core, depth)
        seed = supported & color & (dist < 9 * s)
        gap, reference = nearest(seed, depth)
        allowed = outer & (dist <= 14 * s) & (gap <= 8 * s)
        # Require an unbroken colour path back to foreground. More
        # conservative near contradictory observations and dark background.
        allowed &= (eligible | ((gap <= 5 * s) & (peak >= 76))) & (reference > 0)
        front = np.uint8(seed)
        for _ in range(9 * s):
            grow = (cv.dilate(front, None) > 0) & allowed
            if not np.any(grow & (front == 0)):
                break
            front[grow] = 1
        take = (front > 0) & ~work
        add[take] = reference[take]
    # A short native rim at an illuminated stem (including a repaired gap).
    seed = stem & supported
    if seed.any():
        d, ref = nearest(seed, depth)
        take = lit & (d < 3 * s) & ~work & (add == 0) & eligible
        add[take] = ref[take]
    assert np.all(band.mask(add[add > 0]))
    # Only clear weak, very dark margin spill. Preserve sensor samples,
    # temporal matches, coloured ties and unlit interiors.
    edge = cv.distanceTransform(np.uint8(mask), cv.DIST_L2, 5) <= 2.4 * s
    trim = (
        edge
        & (src >= 3)
        & (cv.max(peak, b) < 19)
        & (cv.dilate(peak, np.ones((5, 5), np.uint8)) > 55)
    )
    return add, bridge > 0, trim


def apply_depth(z, src, types, proposal, mask, band):
    """Apply inferred corrections only. Measured conflicts are display-only."""
    conflict = (proposal > 0) & ~fillable(z, src)
    update = (proposal > 0) & ~conflict
    src[update] = types[update]
    z[update] = proposal[update]
    strict = (mask | update) & (types != 8)
    assert np.all(band.mask(z[strict]))
    return strict, conflict


def fruit_rim(rgb, z, mask, s, band):
    """Recover colour-supported rims while keeping conflicting depths separate."""
    # 只在厚实、有果肉颜色的区域中生长。按高亮中心建立连通域，
    # 避免仅因旁边有绿叶就把整个枝叶背景放进前景。
    b, g, r = cv.split(cv.GaussianBlur(rgb, (0, 0), 0.72 * s))
    bright = ((r > 111) & (r > 1.21 * g) & (b < 0.61 * r)) | (
        (g > 115) & (r > 0.68 * g) & (r < 1.42 * g) & (b < 0.68 * g)
    )
    # 仅纳入紧靠有色果肉的高光，避免亮白横杆和反光背景成为种子。
    bright |= (cv.min(cv.min(r, g), b) > 138) & (cv.dilate(np.uint8(bright), ellipse(3 * s)) > 0)
    # 允许果心有局部高光，保留果实下方颜色逐渐变暗的过渡区。
    body = cv.morphologyEx(np.uint8(bright), cv.MORPH_CLOSE, ellipse(2 * s))
    thickness = cv.distanceTransform(body, cv.DIST_L2, 5)
    thick = thickness >= 5.5 * s
    high = cv.min(cv.min(r, g), b) > 118
    answer = np.zeros_like(z)
    # Grow warm and green flesh separately to avoid crossing a bright green
    # stem into shaded red fruit behind it. Both may include a white glint.
    for tone, flesh in [
        (r > 1.29 * g, (r > 46) & (r > 1.22 * g) & (b < 0.71 * r)),
        ((r <= 1.29 * g) & (g > 88), (g > 53) & (r > 0.59 * g) & (r < 1.45 * g) & (b < 0.76 * g)),
    ]:
        seed = thick & mask & band.mask(z, 20) & tone & ~high
        if not seed.any():
            continue
        distance, ref = nearest(seed, z)
        flesh |= high
        connected = seed.copy()
        valid = flesh & (distance <= 24 * s)
        for _ in range(26 * s):
            grown = (cv.dilate(np.uint8(connected), None) > 0) & valid
            if not (grown & ~connected).any():
                break
            connected |= grown
        radius = 35 * s | 1
        local = cv.boxFilter(np.float32(mask & flesh), -1, (radius, radius), normalize=False)
        total = cv.boxFilter(np.float32(flesh), -1, (radius, radius), normalize=False)
        neighbourhood = cv.boxFilter(
            np.float32(seed), -1, (55 * s | 1, 55 * s | 1), normalize=False
        )
        supported = (
            (local >= 0.18 * total)
            | (distance <= 11 * s)
            | ((neighbourhood >= 42 * s * s) & (distance < 20 * s))
        )
        # Long, narrow highlights may receive a short rim only. A broad
        # extension needs a thick illuminated interior of the same colour.
        bulk = cv.distanceTransform(np.uint8(connected), cv.DIST_L2, 5)
        body = cv.dilate(np.uint8(bulk > 4 * s), ellipse(5 * s)) > 0
        wide = (bulk >= 10 * s) & (thickness >= 7 * s) & seed
        reach = cv.distanceTransform(np.uint8(~wide), cv.DIST_L2, 5)
        gap = cv.distanceTransform(np.uint8(~(mask & flesh)), cv.DIST_L2, 5)
        supported &= (gap <= 3 * s) | (reach <= 23 * s)
        # 远处的暗果有时紧贴亮果。只在靠近同色亮前景时允许暗色过渡，
        # 避免仅凭颜色连通就把远处的一整块反光带回来。
        lit = mask & bright & tone
        margin = cv.distanceTransform(np.uint8(~lit), cv.DIST_L2, 5)
        faint = (r > 1.45 * g) & (r < 104) & (margin > 4 * s)
        supported &= ~(faint & (z > band.far + 100))
        take = connected & body & supported & ~mask & (answer == 0)
        answer[take] = ref[take]
    return answer


def finish(rgb, z, src, mask, s, band):
    h, w = z.shape
    types = np.zeros_like(src)
    proposal = np.zeros_like(z)
    for x in range(0, w, 1100):
        end = min(w, x + 1100)
        a, b = max(0, x - 92 * s), min(w, end + 92 * s)
        roi = np.s_[:h, a:b]
        add, bridge, trim = tile(rgb[roi], z[roi], src[roi], mask[roi], s, band)
        # 下部支架也可能反光。延伸果实检查到全高，保留原有茎秆检查高度。
        limit = 862 * s
        add[limit:] = 0
        bridge[limit:] = False
        trim[limit:] = False
        first = (add > 0) & fillable(z[roi], src[roi])
        depth = np.where(first, add, z[roi])
        rim = fruit_rim(rgb[roi], depth, mask[roi] | first, s, band)
        add = np.where(add > 0, add, rim)
        change = np.where(bridge, 6, np.where(add > 0, 7, np.where(trim, 8, 0)))
        types[:h, x:end] = change[:, x - a : end - a]
        proposal[:h, x:end] = add[:, x - a : end - a]
    # Never replace a camera sample or temporal projection. Display-only
    # conflicts have their own overlay, excluded from the strict depth mask.
    strict, conflict = apply_depth(z, src, types, proposal, mask, band)
    visual = strict | conflict
    assert not np.any(visual & ~band.mask(z) & ~conflict)

    return strict, visual, types


def restore(a, length, amount):
    # horizontal line-spread model. Use inverse only in first lobe.
    fr = np.fft.rfftfreq(128)
    mtf = np.sinc(length * fr)
    gate = np.exp(-(((length * fr) / 0.91) ** 6))
    response = (np.maximum(mtf, 0) / (mtf**2 + 0.05) * 1.05 - 1) * gate
    response += 0.21 * (1 - np.exp(-(((length * fr) / 0.62) ** 2)))
    kernel = np.fft.fftshift(np.fft.irfft(response))[44:85].astype(np.float32)
    kernel[20] -= kernel.sum()
    detail = cv.filter2D(a, cv.CV_32F, kernel[None, :])
    gain = np.clip(
        (cv.GaussianBlur(cv.cvtColor(a, cv.COLOR_BGR2GRAY), (7, 7), 1.2).astype(np.float32) - 12)
        / 28,
        0.0,
        1.0,
    )
    result = a.astype(np.float32) + gain[..., None] * np.clip(detail * amount, -31, 31)
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def clarity(image, scale):
    # Limit contrast restoration to photographic edges. No changes to
    # silhouette alpha and no generated high-frequency textures.
    if scale == 3:
        # The high-ISO 4K channel shows visible speckle before sharpening.
        image = cv.bilateralFilter(image, 7, 34, 2)
    blur = cv.GaussianBlur(image, (0, 0), 1.9 * scale, sigmaY=1.05 * scale)
    high = cv.addWeighted(image, 1.10, blur, -1.10, 128)
    result = cv.addWeighted(image, 1, np.clip(high, 105, 151), 1, -128)
    # Suppress low-contrast noise. Recover part of the loss in the direction
    # of travel, using only the central lobe of the camera blur response.

    if scale == 1:
        for start in range(0, len(image), 160):
            tile = result[start : start + 160]
            corr = restore(tile, 5.2, 0.48)
            local = cv.cvtColor(tile, cv.COLOR_BGR2GRAY)
            span = cv.morphologyEx(local, cv.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
            amount = cv.blur(np.clip((span.astype(np.float32) - 12) / 44, 0, 1), (9, 9))
            tile[:] = cv.blendLinear(tile, corr, 1 - amount, amount)
    return result
