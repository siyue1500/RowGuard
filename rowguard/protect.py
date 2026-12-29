"""Protect hangers, locally stretched trusses and compact fruit cores."""

import cv2 as cv
import numpy as np

from .warp import min_path


def metal(img):
    b, g, r = cv.split(img)
    top = cv.max(cv.max(b, g), r)
    low = cv.min(cv.min(b, g), r)
    gray = np.uint8((low > 75) & (top - low < 38))
    bits = cv.morphologyEx(gray, cv.MORPH_OPEN, np.ones((6, 1), np.uint8))
    bits[bits.sum(1) > bits.shape[1] * 0.45] = 0
    return bits


def rods(img):
    bits = metal(img)
    filled = cv.morphologyEx(bits, cv.MORPH_CLOSE, np.ones((14, 7), np.uint8))
    _, lab, boxes, _ = cv.connectedComponentsWithStats(filled)
    found = []
    for idx, (x, y, w, h, a) in enumerate(boxes[1:], 1):
        if h < 70 or h < 3 * w or w > 48:
            continue
        yy, xx = np.nonzero((lab == idx) & (bits != 0))
        if len(yy) < 110:
            continue
        found.append((xx, yy))
    return found


def matches(im, z, path, band):
    a, b = map(rods, im)
    for xa, ya in a:
        for xb, yb in b:
            top = max(ya.min(), yb.min())
            bottom = min(ya.max(), yb.max()) + 1
            if bottom - top < 64:
                continue
            p = (ya >= top) & (ya < bottom)
            q = (yb >= top) & (yb < bottom)
            if min(p.sum(), q.sum()) < 150:
                continue
            l, r = np.median(xa[p]), np.median(xb[q])
            if abs(l - r) < 11:
                continue
            za, zb = np.median(z[0, ya[p], xa[p]]), np.median(z[1, yb[q], xb[q]])
            if not band.mask(za) or not band.mask(zb) or abs(za - zb) > 68:
                continue
            va = np.mean(xa[p] < path[ya[p]])
            vb = np.mean(xb[q] >= path[yb[q]])
            yield (xa, ya, xb, yb), (l, r, za, zb, round(va, 2), round(vb, 2))


def stretch_risks(image, depth, offsets, path, band):
    h, w = image.shape[1:3]
    xx = np.arange(w)[None, :] + 0.5
    risks = []
    for n, im in enumerate(image):
        b, g, r = cv.split(im)
        hue = ((g > 90) & (r > 0.60 * g) & (b < g * 0.67)) | (
            (r > 105) & (g < r * 0.77) & (b < r * 0.66)
        )
        good = band.mask(depth[n])
        slope = cv.Sobel(
            offsets[n, :, :, 0].astype(np.float32), cv.CV_32F, 1, 0, scale=1 / (8 * 64)
        )
        comp = (slope < -0.32) & hue & good & ((xx < path[:, None]) == (n == 0))
        comp[int(0.69 * h) :] = False
        _, lab, stats, _ = cv.connectedComponentsWithStats(
            cv.morphologyEx(comp.astype("uint8"), cv.MORPH_CLOSE, np.ones((5, 5), "uint8"))
        )
        for ii, (x, y, bw, bh, area) in enumerate(stats[1:], 1):
            if area < 90 or bw < 9 or bh < 6:
                continue
            yy, xs = np.nonzero((lab == ii) & comp)
            if len(yy) < 75:
                continue
            risks.append((len(yy), n, x, y, bw, bh, round(float(np.median(slope[yy, xs])), 3)))
    return risks


def plan(d, band, partial=False):
    img, z, path = d["image"], d["depth"], d["path"]
    height, w = path.shape[0], img.shape[2]
    xx = np.arange(w, dtype=np.float32)[None, :] + 0.5
    prior = np.abs(xx - path[:, None])
    base = d["cost"] + 0.38 * prior + 3 * (prior > 4)
    forcing = np.zeros_like(base)
    notes = []
    for (xa, ya, xb, yb), v in matches(img, z, path, band):
        l, r, za, zb, va, vb = v
        duplicate = va > 0.75 and vb > 0.75 and l < r
        # A seam can retain the lower half of one hanger and all of its
        # partner. Require a tight depth and vertical extent match.
        if partial and 12 < abs(r - l) < 54 and abs(za - zb) < 35:
            overlap = min(ya.max(), yb.max()) - max(ya.min(), yb.min())
            if overlap >= 100 and overlap > 0.72 * min(np.ptp(ya), np.ptp(yb)):
                duplicate |= l < r and min(va, vb) > 0.27 and va + vb > 1.32
                duplicate |= l > r and max(va, vb) < 0.73 and va + vb < 0.68
        if not duplicate:
            continue
        # For a duplicated tensioner force a consistent owner throughout its
        # height. Choose which side to bypass by available unoccluded margin.
        lo = max(0, min(ya.min(), yb.min()) - 10)
        hi = min(height, max(ya.max(), yb.max()) + 65)
        lx = max(3, min(np.percentile(xa, 2), np.percentile(xb, 2)) - 7)
        rx = min(w - 3, max(np.percentile(xa, 98), np.percentile(xb, 98)) + 7)
        if max(lx, w - rx) < 7:
            continue
        if lx > w - rx:
            forcing[lo:hi] += 5000 * (xx > lx)
        else:
            forcing[lo:hi] += 5000 * (xx < rx)
        notes.append(("hanger", int(lo), int(hi), int(lx), int(rx)))
    risks = stretch_risks(img, z, d["offsets"], path, band)
    for amount, n, x, y, bw, bh, slope in risks:
        if amount < 90 or bw < 10 or slope > -0.35:
            continue
        # Only transfer protected, saturated fruit or near a point reflection.
        tile = img[n, y : y + bh, x : x + bw]
        blue, green, red = cv.split(tile)
        red_core = (red > 125) & (red > 1.45 * green) & (blue < red * 0.52)
        lime_core = (
            (green > 129) & (red > green * 0.74) & (blue < green * 0.55) & (red > blue * 1.8)
        )
        glint = cv.min(cv.min(red, green), blue) > 141
        if red_core.sum() < 38 and (lime_core.sum() < max(42, 0.18 * bw * bh) or glint.sum() < 2):
            continue
        # A less distorted alternative must actually have near, illuminated
        # coloured pixels, at a similar range. Avoid clipped strip boundaries.
        x0 = max(0, x - 13)
        x1 = min(w, x + bw + 13)
        roi = np.s_[y : y + bh, x0:x1]
        B, G, R = cv.split(img[1 - n][roi])
        alt = z[1 - n][roi]
        good = band.mask(alt) & (np.maximum(R, G) > 78) & (B < np.maximum(R, G) * 0.72)
        if good.sum() < amount * 0.5:
            continue
        source = z[n, y : y + bh, x : x + bw]
        source_core = (red_core | lime_core) & band.mask(source)
        if source_core.sum() < 32:
            continue
        tone = (
            (R > 1.35 * G) & (R > 110)
            if red_core.sum() > lime_core.sum()
            else (G > 98) & (R > G * 0.68) & (B < G * 0.70)
        )
        good &= tone
        if good.sum() < 0.35 * source_core.sum():
            continue
        if abs(float(np.median(alt[good])) - np.median(source[source_core])) > 75:
            continue
        other = cv.Sobel(
            d["offsets"][1 - n, :, :, 0].astype(np.float32), cv.CV_32F, 1, 0, scale=1 / 512
        )[roi]
        if np.median(np.abs(other[good])) > 0.245:
            continue
        if np.median(np.abs(other[:, x - x0 : x - x0 + bw])) > 0.31:
            continue
        lo = max(0, y - 20)
        hi = min(height, y + bh + 18)
        # Extend across adjoining sepals at the same depth when the risk is
        # contiguous with a confirmed fruit. Do not switch only half the truss.
        for pixels, side, x2, y2, bw2, bh2, s2 in risks:
            if side != n or min(x2 + bw2, x + bw) - max(x, x2) < 0.4 * bw:
                continue
            if y2 + bh2 < y - 14 or y2 > y + bh + 14:
                continue
            if (
                abs(np.median(z[n, y2 : y2 + bh2, x2 : x2 + bw2]) - np.median(source[source_core]))
                > 75
            ):
                continue
            lo = max(0, min(lo, y2 - 14))
            hi = min(height, max(hi, y2 + bh2 + 14))
        if n == 0 and x > 17:
            bad = xx > max(5, x - 29)
        elif n == 1 and x + bw < w - 17:
            bad = xx < min(w - 5, x + bw + 29)
        else:
            continue
        forcing[lo:hi] += 160 * bad
        notes.append(("stretch", int(lo), int(hi), int(x), int(x + bw)))
    return (min_path(base + forcing)[:, 0] if notes else path), notes, risks


def cores(im, z, band):
    # In the registered 720-wide coordinate system. Saturated flesh + specular spots.
    b, g, r = cv.split(im[:760])
    red = (r > 81) & (r > 1.29 * g) & (b < 0.61 * r)
    lime = (g > 93) & (r > 0.73 * g) & (b < 0.60 * g)
    flesh = np.uint8(red | lime | (cv.min(cv.min(b, g), r) > 145))
    dt = cv.distanceTransform(
        cv.morphologyEx(flesh, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv.DIST_L2, 5
    )
    yy, xx = np.nonzero((dt >= 7) & (dt >= cv.dilate(dt, np.ones((13, 13), np.uint8))))
    out = []
    for i in np.argsort(-dt[yy, xx]):
        x, y = int(xx[i]), int(yy[i])
        rad = min(18, int(round(dt[y, x])))
        if x < rad or x >= im.shape[1] - rad or y < rad or y + rad >= len(im):
            continue
        if any((x - u) ** 2 + (y - v) ** 2 < max(rad, s) ** 2 for u, v, s, *_ in out):
            continue
        roi = np.s_[y - rad : y + rad + 1, x - rad : x + rad + 1]
        depth = z[roi]
        inside = band.mask(depth, 30)
        if inside.mean() < 0.35:
            continue
        p = im[roi]
        col = np.median(p.reshape(-1, 3), axis=0)
        if max(col[1:]) < 93 or col[0] > 0.68 * max(col[1:]):
            continue
        # Narrow diagonal stems also have large distance-transform maxima.
        # Green tomatoes have a compact specular reflection in the interior
        # under this rig's lamp. Reject blue twine and linear highlights.
        if col[1] > 0.85 * col[2]:
            glint = np.uint8(p.min(2) > 129)
            _, _, boxes, centers = cv.connectedComponentsWithStats(glint)
            if not any(
                2 <= area <= 0.46 * rad**2
                and max(w, h) < rad
                and max(w, h) <= 2.5 * min(w, h)
                and np.linalg.norm(center - rad) < 0.65 * rad
                for (_, _, w, h, area), center in zip(boxes[1:], centers[1:])
            ):
                continue
        out.append((x, y, rad, float(np.median(depth[inside])), col))
    return out


def associate(a, b):
    # Reciprocal one-to-one matches with depth, colour, vertical and size gates.
    cost = np.full((len(a), len(b)), 1e4)
    for i, (x, y, r, z, c) in enumerate(a):
        for j, (u, v, s, d, e) in enumerate(b):
            if abs(y - v) > 9 or abs(x - u) > 29 or abs(z - d) > 82 or min(r, s) < 0.61 * max(r, s):
                continue
            if max(abs(c - e)) > 56:
                continue
            cost[i, j] = (
                abs(y - v) * 1.7
                + abs(x - u) * 0.45
                + abs(r - s)
                + abs(z - d) / 7
                + np.mean(abs(c - e)) * 0.4
            )
    for i, j in zip(*np.where(cost < 30)):
        if cost[i, j] != cost[i].min() or cost[i, j] != cost[:, j].min():
            continue
        if (cost[i] < cost[i, j] + 3).sum() != 1 or (cost[:, j] < cost[i, j] + 3).sum() != 1:
            continue
        yield a[i], b[j]


def status(path, a, b):
    def fraction(pt, left):
        x, y, r = pt[:3]
        ys = np.arange(y - r, y + r + 1)
        span = np.sqrt(np.maximum(0, r * r - (ys - y) ** 2))
        f = np.clip(path[ys] - x + span, 0, 2 * span).sum() / (2 * span.sum())
        return float(f if left else 1 - f)

    l, r = fraction(a, True), fraction(b, False)
    if min(l, r) > 0.75:
        return "double"
    if max(l, r) < 0.25:
        return "missing"
    if max(l, r) > 0.975 and min(l, r) < 0.025:
        return "whole"
    return "split"


def protect(d, path, band, prior):
    tracks = list(associate(*(cores(im, z, band) for im, z in zip(d["image"], d["depth"]))))
    w = d["cost"].shape[1]
    xs = np.arange(w)[None, :] + 0.5
    penalty = np.zeros_like(d["cost"])

    def score(p):
        return [status(p, a, b) for a, b in tracks]

    before = score(path)
    for a, b in tracks:
        x, y, r = a[:3]
        u, v, s = b[:3]
        lo, hi = max(0, min(y - r, v - s) - 3), min(len(path), max(y + r, v + s) + 4)
        l, h = min(x - r, u - s) - 2, max(x + r, u + s) + 2
        if l < 4 and h > w - 4:
            continue
        penalty[lo:hi] += 180 * ((xs > l) & (xs < h))
    best = path
    after = before
    if "split" in before or "double" in before or "missing" in before:
        drift = np.abs(xs - path[:, None])
        # Preserve prior hanger and distortion corrections.
        for _, lo, hi, *_ in prior:
            penalty[lo:hi] += 10000 * (drift[lo:hi] > 1.5)
        trial = min_path(d["cost"] + penalty + 0.75 * drift + 6 * (drift > 4))[:, 0]
        # Reuse the old cut exactly away from local changes.
        change = np.zeros_like(path)
        for (a, b), state in zip(tracks, before):
            if state != "whole":
                change = np.maximum(
                    change, np.clip((105 - np.abs(np.arange(len(path)) - a[1])) / 50, 0, 1)
                )
        trial = (path + (trial - path) * change).astype(np.float32)
        states = score(trial)

        def error(p):
            return np.mean(d["cost"][np.arange(len(p)), np.clip(p.astype(int), 0, w - 1)])

        if (
            states.count("whole") > before.count("whole")
            and all(t == "whole" or t == s for t, s in zip(states, before))
            and error(trial) < error(path) + 2.2
            and np.max(abs(np.diff(trial))) < 2.1
            and all(np.max(abs(trial[lo:hi] - path[lo:hi])) < 2 for _, lo, hi, *_ in prior)
        ):
            best, after = trial, states
    audit = [
        dict(
            a=a[:3],
            b=b[:3],
            before=s,
            after=t,
            owner=("left" if a[0] < best[a[1]] else "right") if t == "whole" else None,
        )
        for (a, b), s, t in zip(tracks, before, after)
    ]
    return best, audit
