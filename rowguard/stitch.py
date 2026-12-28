"""Baseline strip stitching for overlapping, rectified horizontal captures."""

import json, os
from pathlib import Path
import numpy as np
import cv2 as cv
from .io_utils import planes, write, inside
from .detect import peaks, compact


def fruit_candidates(rgb, depth, near, far):
    """Check the outer annulus as well as the small colour peak.

    A bright cable can be wide enough to pass a distance-transform
    threshold, but lacks a compact, illuminated interior.
    """
    pad = 36
    padded = cv.copyMakeBorder(rgb, pad, pad, pad, pad, cv.BORDER_CONSTANT)
    for x, y, r, z, patch in peaks(rgb, depth, near, far):
        if r < 6:
            continue
        chip = padded[y : y + 2 * pad + 1, x : x + 2 * pad + 1]
        if compact(chip, r, 1):
            yield x, y, r, z, patch


def seam(cost):
    """8-connected top-to-bottom minimum cost path, O(width) score memory."""
    h, w = cost.shape
    parents = np.zeros((h, w), np.int8)
    energy = cost[0].astype("f")
    for y in range(1, h):
        p = np.pad(energy, (1, 1), constant_values=np.inf)
        choices = np.stack((p[1:-1], p[:-2] + 0.8, p[2:] + 0.8))
        choice = np.argmin(choices, axis=0)
        parents[y] = np.array([0, -1, 1], np.int8)[choice]
        energy = cost[y] + np.min(choices, axis=0)
    path = np.empty(h, np.int32)
    path[-1] = energy.argmin()
    for y in range(h - 1, 0, -1):
        path[y - 1] = path[y] + parents[y, path[y]]
    return path


def route(left, right, z1, z2, near, far):
    h, w = z1.shape
    diff = cv.absdiff(left, right).mean(axis=2).astype("f")
    valid = inside(z1, near, far) & inside(z2, near, far)
    cost = diff + 20 * np.logical_xor(inside(z1, near, far), inside(z2, near, far))
    cost += np.minimum(50, np.abs(z1.astype("i") - z2) / 4) * valid
    # Favours a central seam and discourages cuts through saturated foreground.
    for im, z in ((left, z1), (right, z2)):
        b, g, r = cv.split(im)
        warm = (r > 1.24 * g) & (r > 85)
        lime = (g > 100) & (r > 0.72 * g) & (b < 0.63 * g)
        cost += 120 * cv.dilate(
            np.uint8((warm | lime) & inside(z, near, far)), np.ones((5, 5), "uint8")
        )
    cost += 18 * np.abs(np.linspace(-1, 1, w, dtype="f"))
    return seam(cost.astype("f"))


def associate(detections):
    """Link adjacent detections with mutual nearest, unambiguous matches."""
    active = []
    ended = []
    for cur in detections:
        pairs = []
        for i, path in enumerate(active):
            a, p = path[-1]
            for j, (b, q) in enumerate(cur):
                dev = np.hypot(a["gx"] - b["gx"], a["y"] - b["y"])
                if dev > 1.15 * min(a["r"], b["r"]) or abs(a["z"] - b["z"]) > 100:
                    continue
                sim = float(cv.matchTemplate(p, q[3:-3, 3:-3], cv.TM_CCOEFF_NORMED).max())
                if sim > 0.79:
                    pairs.append((dev + 25 * (1 - sim), i, j))
        prev = {}
        nxt = {}
        for cost, i, j in pairs:
            rivals = [v for v, k, l in pairs if (k == i or l == j) and (k, l) != (i, j)]
            if rivals and min(rivals) < cost + 1.5:
                continue
            prev[i] = j
            nxt[j] = i
        ended.extend(path for i, path in enumerate(active) if i not in prev)
        active = [(active[nxt[j]] if j in nxt else []) + [pair] for j, pair in enumerate(cur)]
    return [[a for a, p in path] for path in ended + active if len(path) >= 2]


def stitch(file, out, near=0, far=1200):
    file = Path(file)
    out = Path(out)
    if not 0 <= near < far <= 65535:
        raise ValueError("Invalid depth range")
    doc = json.loads(file.read_text(encoding="utf-8-sig"))
    frames = doc["frames"]
    s = doc.get("scale", 1)
    if not frames or not isinstance(s, int) or s < 1:
        raise ValueError("Need frames and positive integer scale")
    offsets = [a["origin"] for a in frames]
    if not all(isinstance(x, int) for x in offsets):
        raise ValueError("Origins are integer pixels")
    direction = np.diff(offsets)
    if not (np.all(direction > 0) or np.all(direction < 0)):
        raise ValueError("Expected monotone distinct origins")
    start = min(offsets)
    positions = [x - start for x in offsets]
    detections = []
    public = []
    for i, a in sorted(enumerate(frames), key=lambda e: e[1]["origin"]):
        im, z, src = planes(file.parent, a)
        x = positions[i]
        if not detections:
            h, w = z.shape
            if max(h, w) >= 32767 or max(positions) + w > 65500:
                raise ValueError("Split the sequence into shorter, JPEG-compatible strips")
            shape = (h, max(positions) + w)
            rgb = np.zeros((*shape, 3), "uint8")
            depth = np.zeros(shape, "uint16")
            source = np.zeros(shape, "uint8")
            owner = np.zeros(shape, "int32")
            end = 0
        if z.shape != (h, w):
            raise ValueError("Frame size mismatch")
        if detections and x >= end:
            raise ValueError("Frames must overlap")
        # Limit the search to the interval between camera centres. A later
        # seam cannot reverse a previous one on densely sampled sequences.
        if detections:
            left = max(x, end - w // 2)
            right = min(end, x + (w + 1) // 2)
            region = np.s_[:, left:right]
            local = np.s_[:, left - x : right - x]
            path = left + route(rgb[region], im[local], depth[region], z[local], near, far)
        else:
            path = np.zeros(h, int)
        take = np.arange(x, x + w)[None, :] >= path[:, None]
        for dest, value in ((rgb, im), (depth, z), (source, src)):
            dest[:, x : x + w][take] = value[take]
        owner[:, x : x + w][take] = i
        end = x + w
        low = cv.resize(im, (w // s, h // s), interpolation=cv.INTER_AREA) if s > 1 else im
        lz = cv.resize(z, (w // s, h // s), interpolation=cv.INTER_NEAREST) if s > 1 else z
        detections.append(
            [
                (
                    dict(
                        i=i,
                        x=u * s,
                        y=v * s,
                        r=r * s,
                        z=d,
                        gx=x + u * s,
                        q=round(1 - abs(u * s - w / 2) / w, 4),
                    ),
                    patch,
                )
                for u, v, r, d, patch in fruit_candidates(low, lz, near, far)
            ]
        )
    for obs in associate(detections):
        gx = int(np.median([a["gx"] for a in obs]))
        gy = int(np.median([a["y"] for a in obs]))
        radius = int(np.median([a["r"] for a in obs]))
        roi = owner[max(0, gy - radius) : gy + radius + 1, max(0, gx - radius) : gx + radius + 1]
        split = len(np.unique(roi)) > 1
        public.append(
            dict(
                id=f"track-{len(public)+1}",
                x=gx,
                y=gy,
                state="split" if split else "unresolved",
                obs=obs,
                stable=len(obs) >= 3,
            )
        )
    for i, frame in enumerate(frames):
        for k in ("rgb", "depth", "source"):
            if k in frame:
                frame[k] = Path(os.path.relpath(file.parent / frame[k], out)).as_posix()
        frame["origin"] = positions[i]
    out.mkdir(parents=True, exist_ok=True)
    write(out / "panorama.png", rgb)
    write(out / "z.png", depth)
    write(out / "source.png", source)
    mask = inside(depth, near, far)
    preview = rgb.copy()
    preview[~mask] = 0
    write(out / "foreground.jpg", preview)
    manifest = dict(
        version=1,
        sharpen=False,
        scale=s,
        panorama=dict(rgb="panorama.png", depth="z.png", source="source.png"),
        frames=frames,
        tracks=public,
    )
    (out / "input.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest
