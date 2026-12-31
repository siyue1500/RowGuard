"""Audit two counting runs on identical imagery, keeping long-image and raw detections independent."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from .io_utils import read, table, write
from .sweep_view import NAMES


def records(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load(file):
    return json.loads(file.read_text(encoding="utf8"))


def xy(t):
    return float(t["x"]), float(t["y"])


def boxes(t):
    return [float(t[k]) for k in ("x1", "y1", "x2", "y2")]


def overlaps(panorama, scale):
    """Flag tight pairs for review, including potential nested boxes."""
    if not panorama:
        return []
    tree = cKDTree([xy(p) for p in panorama])
    result = []
    for a, b in sorted(tree.query_pairs(80 * scale)):
        p, q = panorama[a], panorama[b]
        x, y, u, v = boxes(p)
        l, t, r, d = boxes(q)
        common = max(0, min(u, r) - max(x, l)) * max(0, min(v, d) - max(y, t))
        area1 = (u - x) * (v - y)
        area2 = (r - l) * (d - t)
        iou = common / (area1 + area2 - common)
        coverage = common / min(area1, area2)
        gap = float(np.linalg.norm(np.subtract(xy(p), xy(q))) / scale)
        if gap < 12 or iou >= 0.35 or coverage >= 0.65:
            result.append(
                dict(
                    first=p["id"],
                    second=q["id"],
                    gap=round(gap, 2),
                    iou=round(iou, 3),
                    coverage=round(coverage, 3),
                )
            )
    return result


def trace_raw(root, g, pano, im):
    """Look for the same local image patch in its likely source views.

    This check is diagnostic only. Different positions can have similar colours.
    """
    d = root / "counts" / g
    doc = load(root / "rows" / g / "registered/input.json")
    scale = doc.get("scale", 1)
    origins = np.array([p["origin"] for p in doc["frames"]]) / scale
    raw = defaultdict(list)
    for t in records(d / "boxes.csv"):
        if t["status"] == "suppressed":
            continue
        x, y, u, v = boxes(t)
        raw[int(t["frame"])].append(((x + u) / 2 / scale, (y + v) / 2 / scale, t["track"]))

    def gray(img):
        a = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        return (
            a
            if scale == 1
            else cv.resize(a, None, fx=1 / scale, fy=1 / scale, interpolation=cv.INTER_AREA)
        )

    @lru_cache(maxsize=6)
    def frame(n):
        return gray(read(d / "frames" / f"{n}.jpg"))

    src = gray(im)
    hits = defaultdict(set)
    report = []
    for t in sorted(pano, key=lambda t: xy(t)[0]):
        x, y = [round(v / scale) for v in xy(t)]
        l, r = max(0, x - 19), min(src.shape[1], x + 20)
        a, b = max(0, y - 19), min(src.shape[0], y + 20)
        patch = src[a:b, l:r]
        result = dict(pano=t["id"], track="", frame="", similarity="", gap="")
        best = None
        # 在相机中心附近的几个视角独立找模板，再看对应原图上是否有已知框。
        for n in np.argsort(abs(origins + 360 - x))[:4]:
            left = int(round(x - origins[n]))
            if not 0 <= left < 720:
                continue
            xl, xr = max(0, left - 56), min(720, left + 57)
            yt = max(0, y - 34)
            tile = frame(int(n))[yt : y + 35, xl:xr]
            if np.any(np.array(tile.shape) < patch.shape) or patch.std() < 12:
                continue
            _, score, _, (u, v) = cv.minMaxLoc(cv.matchTemplate(tile, patch, cv.TM_CCOEFF_NORMED))
            if score < 0.78:
                continue
            xx, yy = xl + u + x - l, yt + v + y - a
            gap, k = min(
                ((float(np.hypot(xx - c, yy - e)), j) for c, e, j in raw[int(n)] if j),
                default=(999, ""),
            )
            if gap > 9:
                continue
            if best is None or score > best[0]:
                best = (score, int(n), gap, k)
        if best:
            score, n, gap, k = best
            result.update(track=k, frame=n, similarity=round(score, 3), gap=round(gap, 2))
            hits[k].add(t["id"])
        report.append(result)
    for p in report:
        p["shared"] = int(len(hits[p["track"]]) > 1)
    return report


def compare(before, after, g, dest):
    d0 = before / "counts" / g
    d1 = after / "counts" / g
    old, new = [load(d / "summary.json") for d in [d0, d1]]
    if (
        old["detector_config"]["sha256"] != new["detector_config"]["sha256"]
        or old["band_mm"] != new["band_mm"]
    ):
        raise ValueError("Weight or depth band changed")
    a, b = [load(d / "detections.json")["frames"] for d in [d0, d1]]
    if a != b:
        raise ValueError("Source frames or raw detections changed")
    im = read(after / "rows" / g / "final/preview.png")
    if (before / "rows" / g / "final/preview.png").read_bytes() != (
        after / "rows" / g / "final/preview.png"
    ).read_bytes():
        raise ValueError("Panorama changed")
    tracks0, tracks1 = [{r["id"]: r for r in records(d / "fruits.csv")} for d in [d0, d1]]
    # 跨版本轨迹编号会变。以相同的原帧框建立对应，优先保留双方已确认的轨迹。
    boxes0, boxes1 = [
        {(r["frame"], r["box_index"]): r["track"] for r in records(d / "boxes.csv") if r["track"]}
        for d in (d0, d1)
    ]
    common = Counter((k, boxes1[b]) for b, k in boxes0.items() if b in boxes1)
    used = set()
    links = {}
    for (k, j), count in sorted(common.items(), key=lambda p: -p[1]):
        if k in used or j in links:
            continue
        if tracks0[k]["status"] == tracks1[j]["status"] == "counted":
            links[j] = k
            used.add(k)
    for (k, j), count in common.most_common():
        if k not in used and j not in links:
            links[j] = k
            used.add(k)
    reverse = {k: j for j, k in links.items()}
    pano0, pano1 = [[r for r in records(d / g / "panorama.csv")] for d in [before, after]]
    ps = {p["id"]: p for p in pano0}
    live = {p["id"] for p in pano1}
    if any(p != ps.get(p["id"]) for p in pano1):
        raise ValueError("Expected unchanged panorama proposals")
    scale = new["width"] // 720
    out = dest / g
    out.mkdir(parents=True, exist_ok=True)
    hints = {p["pano"]: p for p in records(before / g / "differences.csv")}
    raw = trace_raw(before, g, pano0, im)
    table(out / "traces.csv", "pano track frame similarity gap shared".split(), raw)
    traces = {r["pano"]: r for r in raw}
    audit = {
        r["id"]: r["status"] for r in records(after / g / "panorama_candidates.csv") if r["id"]
    }
    pairs0, pairs1 = [records(d / g / "pairs.csv") for d in (before, after)]
    maps = [{p["pano"]: p["track"] for p in pairs if p["pano"]} for pairs in [pairs0, pairs1]]
    info = []
    for kind, here, there, ids in (
        ("add", tracks1, tracks0, links),
        ("remove", tracks0, tracks1, reverse),
    ):
        for k, t in here.items():
            if t["status"] != "counted":
                continue
            other = there.get(ids.get(k), {})
            if other.get("status") == "counted":
                continue
            reasons = [t["reason"], other.get("reason", "关联改变")]
            if kind == "add":
                reasons.reverse()
            info.append(
                dict(
                    kind=kind,
                    id=k,
                    peer=other.get("id"),
                    x=t["x"],
                    y=t["y"],
                    frame=t["frame"],
                    before=reasons[0],
                    after=reasons[1],
                    color=t["color"],
                    views=t["views"],
                    depth=t["depth_mm"],
                )
            )
    for p in pano0:
        k = p["id"]
        if k in live:
            continue
        info.append(
            dict(
                kind="reject",
                id=k,
                x=p["x"],
                y=p["y"],
                frame=traces[k]["frame"],
                before="长图已计",
                after=audit[k],
                color=p["color"],
            )
        )
    table(
        out / "changes.csv", "kind id peer x y frame before after color views depth".split(), info
    )
    near = overlaps(pano0, scale)
    table(out / "close.csv", "first second gap iou coverage".split(), near)
    evidence = []
    for k, h in hints.items():
        tr = traces[k]
        evidence.append(
            dict(
                **h,
                source_track=tr["track"],
                similarity=tr["similarity"],
                shared=tr["shared"],
                new_track=maps[1].get(k),
                new_status=audit.get(k, ""),
                result="移出长图" if k not in live else "已配对" if maps[1].get(k) else "仍待核",
            )
        )
    table(
        out / "disputed.csv",
        "pano nearby_track reason source_frame source_track similarity shared new_track new_status result".split(),
        evidence,
    )
    print(
        g,
        Counter(t["kind"] for t in info),
        Counter(t["result"] for t in evidence),
        "close",
        len(near),
        "raw",
        sum(bool(t["track"]) for t in raw),
        "shared",
        [p["pano"] for p in raw if p["shared"]],
        "raw disputed",
        sum(bool(t["source_track"]) for t in evidence),
    )
    return panels(before, after, g, out, info, scale, im, pano0, pano1)


def panels(before, after, g, out, info, scale, im, pano0, pano1):
    """Four panels from the actual images. The same target stays centred across versions."""
    groups = []
    for root in (before, after):
        frames = defaultdict(list)
        for t in records(root / "counts" / g / "boxes.csv"):
            if t["status"] == "counted":
                frames[int(t["frame"])].append(t)
        groups.append(frames)
    meta = load(after / "rows" / g / "registered/input.json")["frames"]
    origins = np.array([t["origin"] for t in meta])

    @lru_cache(maxsize=5)
    def view(n):
        return read(after / "counts" / g / "frames" / f"{n}.jpg")

    size = 320

    def draw(source, center, all_boxes, ink):
        x, y = map(round, center)
        rad = 77 * scale
        ox, oy = x - rad, y - rad
        l, u = max(0, ox), max(0, oy)
        r, b = min(x + rad, source.shape[1]), min(y + rad, source.shape[0])
        tile = np.zeros((rad * 2, rad * 2, 3), np.uint8)
        tile[u - oy : b - oy, l - ox : r - ox] = source[u:b, l:r]
        tile = cv.resize(tile, (size, size), interpolation=cv.INTER_CUBIC)
        for p in all_boxes:
            if abs(float(p["x1"]) - x) > 2 * rad or abs(float(p["y1"]) - y) > 2 * rad:
                continue
            a, c, e, f = [
                round((q - off) * size / (2 * rad)) for q, off in zip(boxes(p), (ox, oy, ox, oy))
            ]
            cv.rectangle(tile, (a, c), (e, f), ink, 2, cv.LINE_AA)
        # 虚线角标只用于定位。实线框才代表纳入统计的目标。
        for i in [-1, 1]:
            for j in [-1, 1]:
                a, c = size // 2 + 51 * i, size // 2 + 51 * j
                cv.line(tile, (a, c), (a - 12 * i, c), (245, 245, 245), 2)
                cv.line(tile, (a, c), (a, c - 12 * j), (245, 245, 245), 2)
        return tile

    for n, p in enumerate(info):
        x, y = xy(p)
        index = (
            int(p["frame"]) if p["frame"] != "" else int(np.argmin(abs(origins + 360 * scale - x)))
        )
        rawxy = (x - origins[index], y)
        if p["kind"] != "reject":
            owner = groups[int(p["kind"] == "add")][index]
            t = next(t for t in owner if t["track"] == p["id"])
            l, u, r, b = boxes(t)
            rawxy = ((l + r) / 2, (u + b) / 2)
        elif p["frame"] != "":
            # 对被移出的长图误检，使用中心覆盖帧，不能将模版相似当成同一身份。
            index = int(np.argmin(abs(origins + 360 * scale - x)))
            rawxy = (x - origins[index], y)
        p["source"] = index
        p["file"] = f"{g}/{n:04d}.jpg"
        old = (60, 180, 252)
        new = (187, 238, 95)
        tiles = [
            draw(view(index), rawxy, groups[0][index], old),
            draw(view(index), rawxy, groups[1][index], new),
            draw(im, (x, y), pano0, old),
            draw(im, (x, y), pano1, new),
        ]
        write(out / f"{n:04d}.jpg", np.hstack(tiles))
    return info


def report(dest, groups, before, after):
    data = dict(
        groups=groups,
        names=NAMES,
        old=load(before / "summary.json")["groups"],
        new=load(after / "summary.json")["groups"],
    )
    html = Path(__file__).with_name("sweep_compare.html").read_text("utf8")
    (dest / "index.html").write_text(
        html.replace("__JSON__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")),
        encoding="utf8",
    )


def main():
    p = argparse.ArgumentParser()
    for n in ["before", "after", "dest"]:
        p.add_argument(n, type=Path)
    a = p.parse_args()
    groups = {g: compare(a.before, a.after, g, a.dest) for g in NAMES}
    report(a.dest, groups, a.before, a.after)


if __name__ == "__main__":
    main()
