"""Track assessment, local safeguards, rendering and audit export."""

from pathlib import Path
from collections import Counter
import csv, json
import numpy as np
import cv2 as cv
from .io_utils import Scene, inside, write
from .engine import process, chip, window
from .detect import supplement, compact


def build_guard(scene):
    s = scene.s
    if len(scene.frames) > 65535:
        raise ValueError("Maximum 65535 source frames per sequence")
    scene.provenance = np.zeros_like(scene.z)
    indices = []
    for t in scene.tracks:
        if t.get("state") == "additional":
            continue
        x, y = round(t["x"]), round(t["y"])
        r = round(np.median([a["r"] for a in t["obs"]]))
        indices.append((x, y, r, t))
    scene.neighbours = [(x, y, r) for x, y, r, t in indices if t.get("stable", True)]

    def accept(track, sl, delta, old, out):
        cy, cx = (a.start + len(delta) // 2 for a in sl)
        for x, y, r, t in indices:
            if t is track or np.hypot(x - cx, y - cy) > len(delta) // 2 + 2 * r:
                continue
            u, v = x - sl[1].start, y - sl[0].start
            if not delta[
                max(0, v - r) : max(0, v + r + 1), max(0, u - r) : max(0, u + r + 1)
            ].any():
                continue
            half = min(r + 10 * s, x, y, scene.w - x - 1, scene.h - y - 1)
            b = min(r + 2 * s, half - 3 * s)
            if b < 5 * s:
                continue
            before = window(scene.rgb, x, y, half)
            after = before.copy()
            left = max(x - half, sl[1].start)
            top = max(y - half, sl[0].start)
            right = min(x + half + 1, sl[1].stop)
            bottom = min(y + half + 1, sl[0].stop)
            after[top - y + half : bottom - y + half, left - x + half : right - x + half] = out[
                top - sl[0].start : bottom - sl[0].start, left - sl[1].start : right - sl[1].start
            ]
            a = max(t["obs"], key=lambda a: a.get("q", 0))
            ref = chip(scene, a, b)[0]

            def score(im):
                return cv.matchTemplate(im, ref, cv.TM_CCOEFF_NORMED).max()

            if score(after) < score(before) - 0.018:
                return False
        return True

    scene.accept = accept


def run(file, out, near=0, far=1200, threshold=1.12, detect=False):
    cv.setNumThreads(2)
    file = Path(file)
    out = Path(out)
    if not np.isfinite(threshold) or threshold <= 1:
        raise ValueError("Threshold must exceed 1")
    scene = Scene(file, near, far)
    if detect:
        candidates = supplement(scene)
        for t in candidates:
            if all(
                a["q"] >= 0.90
                and 6 * scene.s <= a["r"] <= 18 * scene.s
                and compact(chip(scene, a, 60 * scene.s)[0], a["r"], scene.s)
                for a in t["obs"]
            ):
                scene.tracks.append(t)
    if len({t["id"] for t in scene.tracks}) != len(scene.tracks):
        raise ValueError("Duplicate track IDs")
    build_guard(scene)
    locked = np.zeros_like(scene.mask)
    events = np.zeros_like(scene.src)

    def order(t):
        return (-float(t.get("ratio", 1) > 1.2), -int(t.get("state") == "split"), t["x"], t["y"])

    rows = []
    for n, t in enumerate(sorted(scene.tracks, key=order)):
        r = process(scene, t, locked, events, threshold)
        rows.append(r)
        if n < 3 or n % 250 == 249:
            print(n + 1, r["state"], r["decision"], r["method"], flush=True)
    if np.any(scene.mask & ~inside(scene.z, near, far)) or (scene.overlay & scene.mask).any():
        raise ValueError("Mask validation")
    out.mkdir(exist_ok=True, parents=True)
    with (out / "audit.csv").open("w", newline="", encoding="utf8") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(rows[0]) if rows else ["id", "decision"])
        wr.writeheader()
        wr.writerows(rows)
    result = dict(
        tracks=len(rows),
        band_mm=[near, far],
        threshold=threshold,
        decisions=Counter(r["decision"] for r in rows),
        methods=Counter(r["method"] for r in rows),
        source_states=Counter(r["state"] for r in rows),
        pixels={
            k: sum(r[k] for r in rows) for k in ("projected", "estimated", "trimmed", "changed")
        },
    )
    print(result, flush=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    write(out / "preview.png", scene.rgb)
    write(out / "donor.png", scene.provenance)
    write(out / "preview.jpg", scene.rgb)
    scene.rgb[~scene.mask] = 0
    write(out / "strict.png", scene.rgb)
    write(out / "strict.jpg", scene.rgb)
    for name, img in [
        ("depth", scene.z),
        ("mask", np.uint8(scene.mask) * 255),
        ("source", scene.src),
        ("conflict", np.uint8(scene.overlay) * 255),
        ("visual", np.uint8(scene.mask | scene.overlay) * 255),
        ("events", events),
    ]:
        write(out / (name + ".png"), img)
    scene.frame.cache_clear()
    return result
