"""Automated RGB-D fruit inventory. A group is a hard boundary for identity and yield."""

from collections import defaultdict
from pathlib import Path
import csv
import json
import warnings
import cv2 as cv
import numpy as np

from .fruit_association import BINS, COLORS, associate, core_depth, decide, guard_fragments
from .fruit_vision import detect_frame
from .fruit_size import measure, summarize_size
from .fruit_report import write_report
from .io_utils import planes, read, table, write
from .fruit_boxes import BoxSource, FrameBoxes

GROUPS = ("left", "right", "left_4k")
BGR = dict(
    unknown=(235, 175, 210),
    red=(40, 40, 245),
    orange=(0, 128, 255),
    yellow=(20, 223, 255),
    green=(55, 213, 75),
)
SIZE_TEXT = {
    "ok": "多视角测量",
    "single_view": "单视角估计",
    "missing_calibration": "缺相机标定",
    "resolution_mismatch": "标定与帧尺寸不符",
    "small_mask": "轮廓太小",
    "frame_edge": "位于画边",
    "fragmented_mask": "轮廓断裂",
    "irregular_mask": "轮廓不规则",
    "unsupported_shape": "不满足椭球近似",
    "insufficient_sensor_depth": "实测支持不足",
    "depth_out_of_band": "测距超出范围",
    "inconsistent_depth": "深度不稳定",
    "inconsistent_views": "多视角分歧过大",
    "no_observation": "无有效测量",
    "missing_weight_calibration": "缺估重参数",
    "invalid_density": "密度无效",
    "invalid_samples": "称重样本无效",
    "insufficient_samples": "称重样本不足",
    "multiple_weight_bases": "估重参数重复",
}
FRUIT_FIELDS = "id status reason color confidence quality detector_score frame x y views depth_mm depth_basis anchor width_mm height_mm volume_cm3 weight_g views_measured volume_spread_cm3 size_reason size_code weight_reason weight_basis thumb".split()
OBS_FIELDS = "id frame x y r x0 y0 x1 y1 seed depth_mm direct quality detector_score red orange yellow green volume_cm3 size_reason".split()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def make_node(candidate, index, origin, rgb, z, src, cal, near, far):
    box = [int(v) for v in candidate["bbox"]]
    x0, y0, x1, y1 = box
    mask = candidate["mask"].astype(bool, copy=False)
    if not mask.any():
        raise ValueError("Empty fruit mask")
    depth, direct = core_depth(mask, box, z, src)
    size = measure(mask, box, z, src, cal, near, far)
    center_x, center_y = float(candidate["x"]), float(candidate["y"])
    radius = float(candidate["r"])
    tone = np.median(rgb[y0:y1, x0:x1][mask], axis=0).tolist()
    # 留一份小的原帧局部，长图上的拉伸和锐化不会反过来影响颜色和果径。
    x, y = round(center_x), round(center_y)
    half = max(14, round(radius * 2.1))
    chip = rgb[max(0, y - half) : y + half, max(0, x - half) : x + half]
    if max(chip.shape[:2]) > 168:
        ratio = 168 / max(chip.shape[:2])
        chip = cv.resize(chip, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA)
    ok, buf = cv.imencode(".jpg", chip, [cv.IMWRITE_JPEG_QUALITY, 91])
    if not ok:
        raise IOError("Thumbnail encoding failed")
    return dict(
        frame=index,
        box_index=candidate.get("box_index"),
        origin=origin,
        x=center_x,
        y=center_y,
        r=radius,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        depth_mm=depth,
        direct=direct,
        votes={c: float(candidate["color_votes"].get(c, 0)) for c in COLORS},
        quality=float(candidate["quality"]),
        detector_score=candidate.get("detector_score"),
        tone=tone,
        seed=candidate.get("track_id"),
        size=size,
        chip=buf.tobytes(),
    )


def gather(file, doc, cal, near, far, detector):
    frames = doc["frames"]
    scale = doc.get("scale", 1)
    if type(scale) != int or scale < 1 or not frames:
        raise ValueError(f"Invalid scale or no frames in {file}")
    seeds = defaultdict(list)
    anchors = {}
    for t in doc.get("tracks", []):
        if t["id"] in anchors:
            raise ValueError("Duplicate track ID")
        anchors[t["id"]] = t["x"], t["y"]
        for o in t["obs"]:
            seeds[o["i"]].append({**o, "track_id": t["id"]})
    origins = []
    nodes = []
    shape = None
    for i, f in enumerate(frames):
        if type(f.get("origin")) != int:
            raise ValueError(f"Missing integer origin in frame {i}")
        origins.append(f["origin"])
        rgb, z, src = planes(file.parent, f)
        if shape is not None and shape != z.shape:
            raise ValueError("Frame resolution changed inside group")
        shape = z.shape
        # 高度裁剪只影响长图的可见范围。保留全帧量尺，防止焦距和分辨率错配。
        visible = doc.get("panorama_height", shape[0])
        if type(visible) is not int or not 0 < visible <= shape[0]:
            raise ValueError("Invalid panorama_height for this group")
        boxes = detector(rgb) if detector is not None else None
        candidates = detect_frame(rgb, scale=scale, seeds=seeds[i], boxes=boxes)
        for c in candidates:
            if c["y"] >= visible:
                continue
            nodes.append(make_node(c, i, f["origin"], rgb, z, src, cal, near, far))
        if i == 0 or (i + 1) % 20 == 0 or i + 1 == len(frames):
            print(f"  {i+1}/{len(frames)} frames, {len(nodes)} observations", flush=True)
    return nodes, origins, shape, anchors


def draw_inventory(path, rows, folder, scale):
    if path is None:
        return False, None
    rgb = read(path)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected colour panorama at {path}")
    # 检查整张底图后再绘制，避免标注只显示部分已计入的果实。
    height, width = rgb.shape[:2]
    selected = [o for o in rows if o["status"] == "counted"]
    outside = sum(not (0 <= o["x"] < width and 0 <= o["y"] < height) for o in selected)
    if outside:
        message = (
            f"{folder.name}: skipped annotated.jpg because {outside}/{len(selected)} counted "
            f"centres fall outside the {width}x{height} panorama. Check preview coordinates."
        )
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        return False, message
    for obj in selected:
        x, y = obj["x"], obj["y"]
        radius = max(4, round(obj["best"]["r"])) + 2 * scale
        ink = BGR[obj["color"]]
        cv.circle(rgb, (x, y), radius, ink, scale, cv.LINE_AA)
        label = obj["color"][0].upper() + str(int(obj["id"].split("-")[-1]))
        point = (max(0, x - radius), max(13 * scale, y - radius - 2 * scale))
        for col, w in [((4, 4, 4), 3 * scale), (ink, scale)]:
            cv.putText(rgb, label, point, cv.FONT_HERSHEY_SIMPLEX, 0.37 * scale, col, w, cv.LINE_AA)
    write(folder / "annotated.jpg", rgb)
    return True, None


def serialize(group, rows, cal, folder):
    fruits = []
    with (folder / "observations.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=OBS_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for j, row in enumerate(rows, 1):
            ident = f"{group}-{j:05d}"
            row["id"] = ident
            for node in row["path"]:
                seed = str(node.get("seed") or "")
                if seed.startswith(("=", "+", "-", "@", "\t", "\r")):
                    seed = "'" + seed
                writer.writerow(
                    {**node, **node["votes"], **node["size"], "id": ident, "seed": seed}
                )
            selected = row["status"] == "counted"
            # 同一物理果实的多个体积只取一个稳健汇总值。存疑项不进入可见产量。
            summary = summarize_size([q["size"] for q in row["obs"]] if selected else [], cal)
            code = summary["size_reason"]
            reason = SIZE_TEXT.get(code, code) if selected else ""
            if summary["volume_cm3"] is not None and summary["weight_g"] is None:
                reason += "，" + SIZE_TEXT.get(summary["weight_reason"], "缺估重依据")
            thumb = folder / "thumbs" / (ident + ".jpg")
            thumb.write_bytes(row["best"]["chip"])
            info = {k: v for k, v in row.items() if k not in ("path", "best", "obs")}
            info.update(summary)
            info.update(size_code=code, size_reason=reason, thumb=f"{group}/thumbs/{thumb.name}")
            fruits.append(info)
    table(folder / "fruits.csv", FRUIT_FIELDS, fruits)
    return fruits


def totals(objects):
    volume = [o["volume_cm3"] for o in objects if o["volume_cm3"] is not None]
    weight = [o["weight_g"] for o in objects if o["weight_g"] is not None]
    return dict(
        measured=len(volume),
        volume_cm3=round(sum(volume), 5) if volume else None,
        weighed=len(weight),
        weight_g=round(sum(weight), 5) if weight else None,
    )


def _motion_reference(value):
    if type(value) not in (float, int) or not 0 < value <= 65535:
        raise ValueError("Expected 0 < reference_mm <= 65535 in millimetres")
    return value


def count_group(
    group,
    file,
    folder,
    cal,
    near,
    far,
    reference=None,
    detector=None,
    preview=None,
    recover_tracks=False,
):
    doc = load_json(file)
    scale = doc.get("scale", 1)
    if doc.get("version", 1) != 1:
        raise ValueError("Unsupported manifest version")
    # 允许不同相机组提供不同的视差参考平面。命令行显式指定时覆盖各组清单。
    reference = _motion_reference(doc.get("reference_mm", 800) if reference is None else reference)
    if isinstance(detector, BoxSource):
        detector = detector.for_group(group, len(doc["frames"]), folder)
    nodes, origins, (h, w), anchors = gather(file, doc, cal, near, far, detector)
    paths = associate(nodes, scale, reference, far_mm=far if recover_tracks else None)
    rows = [decide(path, origins, w, scale, near, far, reference, anchors) for path in paths]
    guard_fragments(rows)
    if recover_tracks:
        from .fruit_recovery import recover, export_recovery

        recovery = recover(
            rows,
            origins,
            w,
            scale,
            near,
            far,
            reference,
            anchors,
            file,
            doc,
            consensus=getattr(detector, "config", {}).get("consensus", False),
        )
    rows.sort(key=lambda a: (a["x"], a["y"], a["frame"]))
    (folder / "thumbs").mkdir(parents=True)
    fruits = serialize(group, rows, cal, folder)
    selected = [row for row in fruits if row["status"] == "counted"]
    counts = {c: sum(row["color"] == c for row in selected) for c in BINS}
    assert sum(counts.values()) == len(selected)
    # 标记图仅供定位。统计和量尺均已在绘图前完成。
    if preview is None:
        base = file.parent.parent / "final/preview.png"
        if file.parent.name == "registered" and base.is_file():
            preview = base
        elif doc.get("panorama", {}).get("rgb"):
            preview = file.parent / doc["panorama"]["rgb"]
    annotated, annotation_warning = draw_inventory(preview, rows, folder, scale)
    result = dict(
        group=group,
        frames=len(origins),
        width=w,
        height=h,
        panorama_height=doc.get("panorama_height", h),
        observations=len(nodes),
        counts=counts,
        total=len(selected),
        review=sum(o["status"] == "review" for o in fruits),
        excluded=sum(o["status"] == "excluded" for o in fruits),
        **totals(selected),
        by_color={c: totals([o for o in selected if o["color"] == c]) for c in BINS},
        annotated=annotated,
        annotation_warning=annotation_warning,
        band_mm=[near, far],
        reference_mm=reference,
        detector=getattr(detector, "kind", "custom") if detector is not None else "opencv",
        detector_config=getattr(detector, "config", {}),
        calibration=cal,
    )
    if recover_tracks:
        result["recovery"] = export_recovery(folder, rows, recovery)
    if isinstance(detector, FrameBoxes):
        result["boxes"] = detector.export(rows)
    (folder / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    return dict(**result, fruits=fruits)


def count_all(
    root,
    out,
    *,
    groups=GROUPS,
    calibration=None,
    near_mm=0,
    far_mm=1200,
    reference_mm=None,
    detector=None,
    preview_root=None,
    recover_tracks=False,
):
    """Run in one process, one camera group at a time. No cross-group merge."""
    if not 0 <= near_mm < far_mm <= 65535:
        raise ValueError("Check foreground band in millimetres")
    if reference_mm is not None:
        _motion_reference(reference_mm)
    groups = list(groups)
    if not groups or len(set(groups)) != len(groups) or not set(groups) <= set(GROUPS):
        raise ValueError("Expected distinct groups from left, right, left_4k")
    root = Path(root)
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"Output directory already in use: {out}")
    config = {} if calibration is None else calibration
    if not isinstance(config, dict) or not set(config) <= set(GROUPS):
        raise ValueError("Calibration JSON must be keyed by camera group")
    jobs = []
    for group in groups:
        file = root / group / "registered" / "input.json"
        if not file.exists():
            file = root / group / "input.json"
        if not file.is_file():
            raise FileNotFoundError(f"Missing registered manifest: {file}")
        if not isinstance(config.get(group, {}), dict):
            raise ValueError(f"Invalid calibration for {group}")
        image = Path(preview_root) / group / "final" / "preview.png" if preview_root else None
        if image and not image.is_file():
            raise FileNotFoundError(image)
        jobs.append((group, file, image))
    out.mkdir(exist_ok=True, parents=True)
    reports = []
    for group, file, image in jobs:
        print(f"[{group}] {file}", flush=True)
        summary = count_group(
            group,
            file,
            out / group,
            config.get(group, {}),
            near_mm,
            far_mm,
            reference_mm,
            detector,
            image,
            recover_tracks=recover_tracks,
        )
        reports.append(summary)
        print(
            group,
            summary["counts"],
            "counted",
            summary["total"],
            "review",
            summary["review"],
            flush=True,
        )
    fields = [
        "group",
        "frames",
        *BINS,
        "total",
        "review",
        "excluded",
        "measured",
        "volume_cm3",
        "weighed",
        "weight_g",
    ]
    table(out / "summary.csv", fields, ({**g, **g["counts"]} for g in reports))
    write_report(out, reports)
    print(f"Report: {(out/'report.html').resolve()}")
    return reports
