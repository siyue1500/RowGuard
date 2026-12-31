"""Full-resolution sliding-window tomato inference independent of frame tracks."""

from collections import Counter
from math import ceil, log10

import cv2 as cv
import numpy as np

from .fruit_boxes import nested_pairs, valid_boxes
from .fruit_vision import detect_frame
from .fruit_association import BINS, maturity
from .io_utils import read, write, table, inside


def windows(width, scale):
    """A half-open partition of centres, with context on both sides of each interior cut."""
    tile = min(width, 720 * scale)
    count = 1 + ceil((width - tile) / (480 * scale))
    starts = np.rint(np.linspace(0, width - tile, count)).astype(int).tolist()
    cuts = [0] + [(l + tile + r) // 2 for l, r in zip(starts, starts[1:])] + [width]
    return [(x, x + tile, cuts[i], cuts[i + 1]) for i, x in enumerate(starts)]


def mirror_support(boxes, flipped, width):
    """镜像前后做一对一匹配。强框也参与分配，防止同一个果心支持两个框。"""
    from .comparison.matching import aligned, unflip

    return set(aligned(boxes, unflip(flipped, width), threshold=0.45))


def detect_panorama(rgb, scale, model):
    """Use exactly the frame detector, without frame coordinates, IDs or votes."""
    h, w = rgb.shape[:2]
    boxes = []
    unstable = set()
    passes = windows(w, scale)
    for left, right, start, end in passes:
        candidates = valid_boxes(model(np.ascontiguousarray(rgb[:, left:right])), right - left, h)
        if len(candidates) >= model.config["max_det"]:
            raise ValueError("Panorama tile reached max_det. Increase --max-det and rerun.")
        cutoff = model.config.get("panorama_mirror_below", 0)
        matched = set()
        if any(s < cutoff for *_, s in candidates):
            flipped = valid_boxes(model(cv.flip(rgb[:, left:right], 1)), right - left, h)
            if len(flipped) >= model.config["max_det"]:
                raise ValueError("Mirrored tile reached max_det")
            matched = mirror_support(candidates, flipped, right - left)
        for j, (x, y, u, v, s) in enumerate(candidates):
            if start <= left + (x + u) / 2 < end:
                if s < cutoff and j not in matched:
                    unstable.add(len(boxes))
                boxes.append([left + x, y, left + u, v, s])
    # 两个视窗中的果心可能在分界线两侧抖动。全图再检查一次 IoU 和嵌套小框。
    if not boxes:
        return [], [], len(passes)
    inds = cv.dnn.NMSBoxes(
        [[x, y, u - x, v - y] for x, y, u, v, _ in boxes],
        [b[4] for b in boxes],
        0.0,
        model.config["nms_iou"],
    )
    indices = np.asarray(inds, dtype=int).reshape(-1).tolist()
    nested = nested_pairs([boxes[i] for i in indices])
    selected = {i for j, i in enumerate(indices) if j not in nested}
    proposals = [
        dict(x1=x, y1=y, x2=u, y2=v, score=s, box_index=i)
        for i, (x, y, u, v, s) in enumerate(boxes)
        if i in selected
    ]
    refined = detect_frame(rgb, scale=scale, boxes=proposals)
    accepted = {p["box_index"]: p for p in refined}
    fruits = []
    audit = []
    for i, (x, y, u, v, s) in enumerate(boxes):
        obj = accepted.get(i)
        state = "overlap" if i not in selected else "no_contour"
        if obj:
            votes = obj["color_votes"]
            best, confidence = maturity(votes)
            state = "low_quality"
            if obj["quality"] >= 0.46:
                state = "counted"
                fruits.append(
                    dict(
                        id=f"P{len(fruits)+1:05d}",
                        x=round(obj["x"], 2),
                        y=round(obj["y"], 2),
                        color=best,
                        maturity_share=confidence,
                        score=round(s, 4),
                        x1=x,
                        y1=y,
                        x2=u,
                        y2=v,
                    )
                )
        audit.append(
            dict(
                index=i,
                status=state,
                x1=x,
                y1=y,
                x2=u,
                y2=v,
                score=s,
                id=fruits[-1]["id"] if state == "counted" else "",
            )
        )
    # 保留原始候选和编号，方便逐框对照。互不读取原帧轨迹和长图检测结果。
    from .fruit_evidence import flag_panorama

    fruits = flag_panorama(fruits, audit, rgb, scale)
    removed = set()
    for i in unstable:
        if audit[i]["status"] == "counted":
            audit[i]["status"] = "mirror_review"
            removed.add(audit[i]["id"])
    return [t for t in fruits if t["id"] not in removed], audit, len(passes)


def compare(group, folder, rgb, scale, model, report):
    from .comparison.matching import match

    fruits, audit, tiles = detect_panorama(rgb, scale, model)
    tracks = [p for p in report["fruits"] if p["status"] == "counted"]
    pairs = match(tracks, fruits, 12 * scale)
    other = {b: a for a, b in pairs.items()}
    by_id = {p["id"]: p for p in fruits}
    matches = []
    for t in tracks:
        peer = by_id.get(pairs.get(t["id"]), {})
        matches.append(
            dict(
                track=t["id"],
                frame=t["frame"],
                track_color=t["color"],
                x=t["x"],
                y=t["y"],
                pano=peer.get("id"),
                pano_color=peer.get("color"),
                px=peer.get("x"),
                py=peer.get("y"),
            )
        )
    for p in fruits:
        if p["id"] not in other:
            matches.append(dict(pano=p["id"], pano_color=p["color"], px=p["x"], py=p["y"]))
    table(
        folder / "pairs.csv",
        "track frame track_color x y pano pano_color px py".split(),
        matches,
    )
    table(folder / "panorama.csv", "id color x y score x1 y1 x2 y2 maturity_share".split(), fruits)
    table(
        folder / "panorama_candidates.csv",
        "index status id x1 y1 x2 y2 score".split(),
        audit,
    )
    drawing = rgb.copy()
    for p in fruits:
        a, b, c, d = [round(p[k]) for k in ("x1", "y1", "x2", "y2")]
        ink = (190, 235, 85) if p["id"] in other else (44, 155, 255)
        cv.rectangle(drawing, (a, b), (c, d), ink, scale, cv.LINE_AA)
    for p in tracks:
        if p["id"] not in pairs:
            cv.drawMarker(
                drawing,
                (p["x"], p["y"]),
                (217, 104, 252),
                cv.MARKER_CROSS,
                14 * scale,
                2 * scale,
            )
    write(folder / "comparison.jpg", drawing)
    n = len(tracks)
    m = len(fruits)
    summary = dict(
        group=group,
        frames=report["frames"],
        tracks=n,
        panorama=m,
        difference=m - n,
        difference_pct=round(100 * (m - n) / n, 2) if n else None,
        matched=len(pairs),
        tracks_only=n - len(pairs),
        panorama_only=m - len(pairs),
        color_disagreements=sum(
            1 for t in tracks if t["id"] in pairs and t["color"] != by_id[pairs[t["id"]]]["color"]
        ),
        review=report["review"],
        excluded=report["excluded"],
        tiles=tiles,
        pano_not_counted=len(audit) - m,
        raw=report["boxes"]["raw"],
        suppressed=report["boxes"]["suppressed"],
    )
    counts = Counter(p["color"] for p in fruits)
    summary.update({"tracks_" + k: report["counts"][k] for k in BINS})
    summary.update({"pano_" + k: counts[k] for k in BINS})
    return summary, fruits, pairs


def compression(folder, near, far):
    """Measure the saved viewing copy over actual foreground, not the black padding."""
    png = folder / "preview.png"
    jpg = folder / "preview.jpg"
    a = read(png)
    b = read(jpg)
    if a.shape != b.shape:
        raise ValueError("Compressed panorama changed resolution")
    mask = read(folder / "mask.png") > 0
    z = read(folder / "depth.png")
    if mask.shape != a.shape[:2] or z.shape != mask.shape or np.any(mask & ~inside(z, near, far)):
        raise ValueError("Strict panorama mask is outside the requested depth band")
    vis = read(folder / "visual.png")
    if vis.shape != mask.shape or np.any(mask & (vis == 0)):
        raise ValueError("Invalid panorama visibility map")
    count = cv.countNonZero(vis)
    err = cv.norm(a, b, cv.NORM_L2SQR, mask=vis)
    psnr = round(10 * log10(255**2 * 3 * count / err), 2) if err and count else None
    result = dict(
        width=a.shape[1],
        height=a.shape[0],
        png_bytes=png.stat().st_size,
        jpeg_bytes=jpg.stat().st_size,
        foreground_psnr_db=psnr,
        strict_pixels=int(mask.sum()),
        display_pixels=count,
    )
    return a, result
