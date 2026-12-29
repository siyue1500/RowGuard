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
    # provenance 保存供体编号。先建邻果索引，让修复当前果实时也能检查周围的果实。
    scene.provenance = np.zeros_like(scene.z)
    indices = []
    for t in scene.tracks:
        if t.get("state") == "additional":
            continue
        x, y = round(t["x"]), round(t["y"])
        r = round(np.median([a["r"] for a in t["obs"]]))
        indices.append((x, y, r, t))
    scene.neighbours = [(x, y, r) for x, y, r, t in indices if t.get("stable", True)]

    # 这是交给 process 调用的检查函数。只检查附近且被改动范围触及的其他轨迹。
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
            # 以邻果为中心先复制一小块，模拟贴入候选，原长图暂时保持不变。
            before = window(scene.rgb, x, y, half)
            after = before.copy()
            left = max(x - half, sl[1].start)
            top = max(y - half, sl[0].start)
            right = min(x + half + 1, sl[1].stop)
            bottom = min(y + half + 1, sl[0].stop)
            after[top - y + half : bottom - y + half, left - x + half : right - x + half] = out[
                top - sl[0].start : bottom - sl[0].start, left - sl[1].start : right - sl[1].start
            ]
            # 选邻果质量最高的原始观测作参照。若修完让邻果明显更不像自己，就拒绝这次修改。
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
    # run 的起点是已有长图、原帧和轨迹。可以接 stitch 的输出，也可以接外部配准结果。
    scene = Scene(file, near, far)
    # --detect 额外查找过线候选。它们只进入审查表，和允许自动修改的稳定轨迹分开。
    if detect:
        reference = scene.doc.get("reference_mm", 800)
        if type(reference) not in (float, int) or not 0 < reference <= 65535:
            raise ValueError("Invalid reference_mm")
        candidates = supplement(scene, reference)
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
    # locked 是写保护开关，events 记录本次运行做过的操作。两者与长图同高同宽。
    locked = np.zeros_like(scene.mask)
    events = np.zeros_like(scene.src)

    def order(t):
        # 排序先看输入记录的方向伸缩比是否大于 1.2，再看接缝风险。排序值和可调修正阈值分开。
        return (-float(t.get("ratio", 1) > 1.2), -int(t.get("state") == "split"), t["x"], t["y"])

    rows = []
    for n, t in enumerate(sorted(scene.tracks, key=order)):
        # 每行审查记录都来自一次 process，包括被跳过的候选。轨迹总数不能直接当真实果实数。
        r = process(scene, t, locked, events, threshold)
        rows.append(r)
        if n < 3 or n % 250 == 249:
            print(n + 1, r["state"], r["decision"], r["method"], flush=True)
    # 整体复查严格前景的距离范围，以及只供展示的像素是否和严格前景互斥。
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
    # 先保存展示图，再将严格掩码外的区域清零。测量时配套使用 mask.png 和 depth.png。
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
