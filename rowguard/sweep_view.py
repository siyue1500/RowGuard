"""Self-contained table and synchronised frame–panorama audit (local files only)."""

from pathlib import Path
import csv
import json

from .io_utils import write, table
from .fruit_association import BINS
from collections import Counter


def details(folder, data):
    """Separate the counted matches from nearby, unconfirmed observations."""
    from .comparison.matching import match

    tracks = data["tracks"]
    summary = data["summary"]
    pending = [dict(id=k, x=v[0], y=v[1]) for k, v in tracks.items() if v[4] != "counted"]
    remainder = [
        dict(id=k, x=(v[0] + v[2]) / 2, y=(v[1] + v[3]) / 2)
        for k, v in data["pano"].items()
        if not v[6]
    ]
    hints = match(remainder, pending, 12 * data["frameWidth"] / 720)
    data["hints"] = hints
    reasons = []
    for p in remainder:
        k = hints.get(p["id"])
        a = tracks.get(k)
        reasons.append(
            dict(
                pano=p["id"],
                nearby_track=k,
                reason=a[5] if a else "附近没有未计轨迹",
                source_frame=data["frames"][a[2]]["index"] if a else None,
            )
        )
    table(
        folder / "differences.csv",
        "pano nearby_track reason source_frame".split(),
        reasons,
    )
    summary["near_pending"] = len(hints)
    summary["near_single"] = sum(r["reason"] == "仅一个独立视角" for r in reasons)
    # 首次出现归属只在全段跟踪完成后计算。每个 ID 只贡献一次。
    rows = []
    seen = set()
    for i, f in enumerate(data["frames"]):
        visible = {b[5] for b in f["boxes"] if b[5] in tracks and tracks[b[5]][4] == "counted"}
        new = visible - seen
        seen.update(new)
        colors = Counter(tracks[t][3] for t in new)
        f.update(visible=len(visible), added=len(new), cumulative=len(seen))
        rows.append(
            dict(
                frame=i,
                source_frame=f["index"],
                candidates=len(f["boxes"]),
                visible=len(visible),
                new_ids=len(new),
                cumulative=len(seen),
                **{"new_" + c: colors[c] for c in BINS},
            )
        )
    if len(seen) != summary["tracks"]:
        raise ValueError("Counted track without a source detection")
    table(folder / "per_frame.csv", list(rows[0]), rows)


NAMES = {"left": "左侧", "right": "右侧", "left_4k": "左侧 4K"}


def render(out, data):
    source = Path(__file__).with_name("sweep.html").read_text("utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (out / "index.html").write_text(
        source.replace("__PAYLOAD__", payload.replace("<", "\\u003c")), encoding="utf-8"
    )


def export(folder, doc, report, fruits, pairs, summary, rgb):
    group = report["group"]
    raw = [[] for _ in doc["frames"]]
    tracks = {
        r["id"]: [
            r["x"],
            r["y"],
            r["frame"],
            r["color"],
            r["status"],
            r["reason"],
            r["depth_mm"],
            r["depth_basis"],
            pairs.get(r["id"]),
        ]
        for r in report["fruits"]
    }
    with (folder.parent / "counts" / group / "boxes.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["status"] == "suppressed":
                continue
            raw[int(r["frame"])].append(
                [
                    *[round(float(r[k]), 2) for k in ("x1", "y1", "x2", "y2", "score")],
                    r["track"],
                ]
            )
    reverse = {v: k for k, v in pairs.items()}
    pano = {
        p["id"]: [
            *[round(p[k], 2) for k in ("x1", "y1", "x2", "y2")],
            p["score"],
            p["color"],
            reverse.get(p["id"]),
        ]
        for p in fruits
    }
    tile = 1024
    for start in range(0, rgb.shape[1], tile):
        write(folder / f"tile_{start//tile}.jpg", rgb[:, start : start + tile])
    frames = [
        dict(x=f["origin"], index=f.get("source_frame", i), boxes=raw[i])
        for i, f in enumerate(doc["frames"])
    ]
    data = dict(
        summary=summary,
        frames=frames,
        tracks=tracks,
        pano=pano,
        tile=tile,
        name=NAMES[group],
        frameWidth=report["width"],
        frameHeight=report["height"],
    )
    details(folder, data)
    render(folder, data)


def dashboard(out, summaries, near, far, config):
    data = dict(groups=summaries, names=NAMES, near=near, far=far, model=config)
    (out / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    render(out, data)
