"""Select actual input frames, rebuild each strip and compare two YOLO counting paths."""

from argparse import ArgumentParser
from pathlib import Path
import json
import gc

import cv2 as cv
import numpy as np

from .fruit_boxes import BoxSource
from .fruit_count import GROUPS, count_all, load_json
from .fruit_yolo import TomatoYOLO
from .io_utils import inside, planes, table, write
from .panorama_yolo import compare, compression


def selection(root, group, start=0, count=None):
    """Slice before registration. Never crop a completed panorama to simulate fewer frames."""
    if start < 0 or (count is not None and count < 1):
        raise ValueError("Use --start >= 0 and --count >= 1")
    file = root / group / "strip.json"
    if not file.is_file():
        file = root / (group + ".json")
    src = load_json(file)
    end = None if count is None else start + count
    frames = src["frames"][start:end]
    if not frames:
        raise ValueError(f"Start outside {group} ({len(src['frames'])} frames)")
    if count and len(frames) < count:
        print(f"{group}: only {len(frames)} frames available from F{start}")
    for i, f in enumerate(frames, start):
        for k in ("rgb", "source", "depth"):
            f[k] = str((file.parent / f[k]).resolve(strict=True))
        f["source_frame"] = i
    if frames[0]["origin"] < frames[-1]["origin"]:
        frames.reverse()
    if any(a["origin"] < b["origin"] for a, b in zip(frames, frames[1:])):
        raise ValueError("Camera must travel in one direction")
    src["frames"] = frames
    return src


def short_view(strip, folder, near, far):
    """No usable sweep baseline. Keep all frames for tracking, use one view for the panorama."""
    from .contour import finish
    from .depth_refine import Band

    frames = strip["frames"]
    view = len(frames) // 2
    rgb, z, source = planes(folder, frames[view])
    height = strip.get("height", len(rgb))
    rgb, z, source = rgb[:height], z[:height], source[:height]
    scale = strip.get("scale", 1)
    mask, vis, _ = finish(rgb, z, source, inside(z, near, far), scale, Band(near, far))
    preview = rgb.copy()
    preview[~vis.astype(bool)] = 0
    strict = rgb.copy()
    strict[~mask.astype(bool)] = 0
    target = folder / "final"
    target.mkdir()
    for name, data in [
        ("depth", z),
        ("source", source),
        ("mask", mask.astype("u1") * 255),
        ("visual", vis.astype("u1") * 255),
        ("preview", preview),
        ("strict", strict),
    ]:
        write(target / (name + ".png"), data)
    for name, data in [("preview", preview), ("strict", strict)]:
        write(target / (name + ".jpg"), data)
    (target / "summary.json").write_text(json.dumps(dict(band_mm=[near, far], single_view=view)))
    registered = folder / "registered"
    registered.mkdir()
    origin = frames[view]["origin"]
    doc = dict(
        scale=scale,
        reference_mm=strip.get("reference_mm", 800),
        panorama_height=height,
        frames=[dict(f, origin=f["origin"] - origin) for f in frames],
    )
    (registered / "input.json").write_text(json.dumps(doc), encoding="utf8")


def prepare(root, rows, groups, start, count, near, far):
    from .scanline import scanline

    jobs = {g: selection(root, g, start, count) for g in groups}
    for g, strip in jobs.items():
        folder = rows / g
        folder.mkdir(parents=True)
        file = rows / (g + ".json")
        file.write_text(json.dumps(strip, ensure_ascii=False, indent=2), encoding="utf8")
        frames = strip["frames"]
        print(f"[{g}] stitching {len(frames)} frames", flush=True)
        if (frames[0]["origin"] - frames[-1]["origin"]) < 16 * strip.get("scale", 1):
            short_view(strip, folder, near, far)
        else:
            scanline(file, folder, near, far)
        gc.collect()


def pack_frames(file, folder, near, far):
    """Compress native-size RGB foreground for viewing only. Original RGB-D remains untouched."""
    from .depth_refine import Band
    from .contour import fruit_rim

    doc = load_json(file)
    folder.mkdir(parents=True)
    rows = []
    for i, f in enumerate(doc["frames"]):
        im, z, src = planes(file.parent, f)
        # 只为浏览副本恢复有颜色和近景支持的果缘，不更改原始深度。
        visual = inside(z, near, far)
        visual |= fruit_rim(im, z, visual, doc.get("scale", 1), Band(near, far)) > 0
        im[~visual] = 0
        fg = visual.astype("u1")
        pixels = cv.countNonZero(fg)
        for q in (88, 93, 97, 101):
            ok, buf = cv.imencode(".webp", im, [cv.IMWRITE_WEBP_QUALITY, q])
            if not ok:
                raise IOError("WebP encoding failed")
            decoded = cv.imdecode(buf, cv.IMREAD_COLOR)
            if decoded.shape != im.shape:
                raise ValueError("Frame resolution changed")
            err = cv.norm(im, decoded, cv.NORM_L2SQR, mask=fg)
            if err <= 3 * pixels * 255**2 * 10 ** (-3.5):
                break
        buf.tofile(folder / f"{i}.webp")
        if (i + 1) % 20 == 0:
            print(folder.name, "packed", i + 1, flush=True)
        rows.append(
            dict(
                frame=i,
                source_frame=f.get("source_frame", i),
                width=im.shape[1],
                height=im.shape[0],
                original_bytes=(file.parent / f["rgb"]).stat().st_size,
                webp_bytes=len(buf),
                quality=q,
                psnr_db=(
                    round(float(10 * np.log10(3 * pixels * 255**2 / err)), 2) if err else None
                ),
            )
        )
    table(folder / "sizes.csv", list(rows[0]), rows)
    return dict(
        frame_bytes=sum(r["original_bytes"] for r in rows),
        packed_bytes=sum(r["webp_bytes"] for r in rows),
    )


def analyze(
    rows,
    out,
    groups,
    weights,
    device,
    near,
    far,
    pack=False,
    recovery=True,
    max_det=200,
    consensus_weights=None,
    vote_cache=None,
):
    from .sweep_view import export, dashboard

    for group in groups:
        if load_json(rows / group / "final/summary.json")["band_mm"] != [near, far]:
            raise ValueError("Rebuild panoramas using the same foreground band")
    if consensus_weights is not None:
        from .fruit_consensus import ConsensusYOLO

        model = ConsensusYOLO(weights, consensus_weights, device, max_det, vote_cache)
    else:
        model = TomatoYOLO(weights, device=device, max_det=max_det)
    # 双模型已包含镜像复核，只有单模型长图需要额外翻转。
    model.config["panorama_mirror_below"] = 0.40 if consensus_weights is None else 0.0
    reports = count_all(
        rows,
        out / "counts",
        groups=groups,
        near_mm=near,
        far_mm=far,
        detector=BoxSource(model, suppress=True, review=True),
        recover_tracks=recovery,
    )
    summaries = []
    for report in reports:
        group = report["group"]
        folder = out / group
        folder.mkdir()
        file = rows / group / "registered/input.json"
        doc = load_json(file)
        if any(
            len(f["boxes"]) >= max_det
            for f in load_json(out / "counts" / group / "detections.json")["frames"]
        ):
            raise ValueError("A frame reached max_det. Increase --max-det")
        final = rows / group / "final"
        rgb, sizes = compression(final, near, far)
        summary, fruits, pairs = compare(group, folder, rgb, doc.get("scale", 1), model, report)
        summary.update(sizes)
        summary["first_frame"] = doc["frames"][0].get("source_frame", 0)
        summary["last_frame"] = doc["frames"][-1].get("source_frame", len(doc["frames"]) - 1)
        summary["static_view"] = load_json(final / "summary.json").get("single_view") is not None
        summary["independent_views"] = len(set(f["origin"] for f in doc["frames"]))
        if pack:
            summary.update(pack_frames(file, out / "foreground" / group, near, far))
        export(folder, doc, report, fruits, pairs, summary, rgb)
        del rgb
        summaries.append(summary)
        print(group, summary, flush=True)
    table(out / "summary.csv", list(summaries[0]), summaries)
    dashboard(out, summaries, near, far, model.config)
    print("Open", out / "index.html")


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Parent of group/strip.json or group.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    p.add_argument("--start", type=int, default=0, help="First source index, starting from zero")
    p.add_argument(
        "--count",
        type=int,
        help="Maximum number of frames per group, default all remaining",
    )
    p.add_argument("--near-mm", type=int, default=500)
    p.add_argument("--far-mm", type=int, default=1200)
    p.add_argument("--yolo", type=Path, required=True)
    p.add_argument(
        "--consensus-weights",
        type=Path,
        help="Second trusted tomato checkpoint for multiscale voting",
    )
    p.add_argument("--device")
    p.add_argument("--max-det", type=int, default=200)
    p.add_argument("--pack-frames", action="store_true", help="Also save foreground WebP per frame")
    p.add_argument("--no-recovery", action="store_true")
    a = p.parse_args(argv)
    if not 0 <= a.near_mm < a.far_mm <= 65535 or len(set(a.groups)) != len(a.groups):
        p.error("Check depth band and select each group at most once")
    if not a.yolo.is_file() or a.yolo.suffix.lower() != ".pt" or a.max_det < 1:
        p.error("Choose a trusted local .pt file and positive --max-det")
    if a.consensus_weights is not None and (
        not a.consensus_weights.is_file() or a.consensus_weights.suffix.lower() != ".pt"
    ):
        p.error("--consensus-weights requires a second trusted local .pt file")
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        p.error("Choose an empty output folder")
    try:
        prepare(a.root, a.out / "rows", a.groups, a.start, a.count, a.near_mm, a.far_mm)
        analyze(
            a.out / "rows",
            a.out,
            a.groups,
            a.yolo,
            a.device,
            a.near_mm,
            a.far_mm,
            a.pack_frames,
            not a.no_recovery,
            a.max_det,
            a.consensus_weights,
        )
    except (OSError, ValueError, KeyError, cv.error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
