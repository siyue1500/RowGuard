"""Reproducible comparisons on registered rows. All generated files stay under --out."""

import csv
from collections import defaultdict, Counter
from statistics import median
from ..fruit_count import count_all, load_json, table
from ..fruit_vision import COLORS
from ..io_utils import read, planes
from . import panorama, report
from .matching import match, nearby, reference_rows, supported


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_tracks(folder, group):
    """保留所有原帧观测供抽查，但长图定位只使用正式计入的编号。"""
    fruit = read_csv(folder / group / "fruits.csv")
    states = {p["id"]: p["status"] for p in fruit}
    frames = defaultdict(list)
    radii = defaultdict(list)
    for o in read_csv(folder / group / "observations.csv"):
        o["status"] = states[o["id"]]
        frames[int(o["frame"])].append(o)
        radii[o["id"]].append(float(o["r"]))
    accepted = [dict(p, r=median(radii[p["id"]])) for p in fruit if p["status"] == "counted"]
    return accepted, frames


def audit_points(points, methods, z, src, scale, near, far, frame):
    """不把两套算法互相作为真值。传感器子集重新做一对一分配。"""
    good = [p for p in points if supported(p, z, src, scale, near, far)]
    for subset, refs in (("sensor", good), ("visible", points)):
        for row in reference_rows(refs, methods, scale):
            yield dict(frame=frame, subset=subset, **row)


def analyze(args, g, detector_mode):
    out = args.out
    path = args.root / g / "registered" / "input.json"
    if not path.exists():
        path = args.root / g / "input.json"
    doc = load_json(path)
    scale = doc.get("scale", 1)
    A, fa = read_tracks(out / "opencv", g)
    directory = out / g
    directory.mkdir()
    band = args.near_mm, args.far_mm
    refs = defaultdict(list)
    if args.points:
        for n, p in enumerate(read_csv(args.points / (g + ".csv")), 1):
            if p.get("certainty", "clear") != "clear":
                continue
            frame = int(p["frame"]) if detector_mode else -1
            if detector_mode and not 0 <= frame < len(doc["frames"]):
                raise ValueError("Reference frame outside sequence")
            refs[frame].append(dict(id=n, x=float(p["x"]), y=float(p["y"])))
    refrows = []
    if detector_mode:
        B, fb = read_tracks(out / "yolo", g)

        def views():
            for i, f in enumerate(doc["frames"]):
                if refs.get(i):
                    rgb, z, src = planes(path.parent, f)
                    refrows.extend(
                        audit_points(refs[i], {"A": fa[i], "B": fb[i]}, z, src, scale, *band, i)
                    )
                else:
                    rgb = read(path.parent / f["rgb"])
                yield rgb, fa[i], fb[i], match(fa[i], fb[i], 12 * scale)

        report.export(out, g, "frames", views())
    else:
        final = (args.preview_root or args.root) / g / "final"
        rgb, z, src = panorama.load_scene(path, doc, final if final.is_dir() else None)
        raw = list(panorama.detect(rgb, z, src, scale, *band))
        table(directory / "panorama.csv", panorama.FIELDS, raw)
        B = [p for p in raw if p["status"] == "counted"]
        if refs:
            refrows.extend(audit_points(refs[-1], {"A": A, "B": B}, z, src, scale, *band, -1))
    # 统一在长图坐标中核对两路正式计数。两边的编号没有跨方法身份含义。
    pairs = match(A, B, 12 * scale)
    if not detector_mode:
        report.export(out, g, "panorama", [(rgb, A, B, pairs)])
    paired = set(pairs.values())
    table(
        directory / "matching.csv",
        ["A", "B"],
        [dict(A=p["id"], B=pairs.get(p["id"], "")) for p in A]
        + [dict(A="", B=p["id"]) for p in B if p["id"] not in paired],
    )
    table(
        directory / "neighbors.csv",
        "method first second gap_px depth_gap_mm".split(),
        (
            dict(method=k, **row)
            for k, items in [("A", A), ("B", B)]
            for row in nearby(items, scale)
        ),
    )
    if args.points:
        table(directory / "references.csv", "frame subset ref x y radius_px A B".split(), refrows)
    summary = dict(
        group=g,
        method_B="yolo" if detector_mode else "panorama",
        A=len(A),
        B=len(B),
        matched=len(pairs),
        A_only=len(A) - len(pairs),
        B_only=len(B) - len(pairs),
    )
    for k, ts in (("A", A), ("B", B)):
        counts = Counter(t["color"] for t in ts)
        summary.update({k + "_" + c: counts[c] for c in COLORS})
    if args.points:
        sensor = [r for r in refrows if r["subset"] == "sensor" and r["radius_px"] == 12 * scale]
        summary.update(
            sensor_points=len(sensor),
            hit_A=sum(bool(p["A"]) for p in sensor),
            hit_B=sum(bool(p["B"]) for p in sensor),
        )
    return summary


def compare(args, detector=None):
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise ValueError("Choose an empty comparison directory")
    settings = dict(
        groups=args.groups, near_mm=args.near_mm, far_mm=args.far_mm, preview_root=args.preview_root
    )
    count_all(args.root, args.out / "opencv", **settings)
    if detector is not None:
        count_all(args.root, args.out / "yolo", detector=detector, **settings)
    summaries = [analyze(args, g, detector is not None) for g in args.groups]
    table(args.out / "summary.csv", list(summaries[0]), summaries)
    for g in args.groups:
        print("Compare:", args.out / g / "index.html")
    return summaries
