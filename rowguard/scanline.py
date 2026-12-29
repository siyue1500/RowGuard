"""Registered row sweeps with global tracks and constrained optical-flow seams."""

from functools import lru_cache
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np

from .depth_refine import Band, isolate, refine_depth
from .contour import finish, clarity
from .shape import restore_geometry
from .io_utils import planes, write
from .ownership import Controller
from .pipeline import run
from .protect import plan, protect
from .tracks import build
from .warp import join


def save_json(path, data):
    path.write_text(json.dumps(data, default=lambda value: value.item(), indent=2), encoding="utf8")


def registration(file, out, near=0, far=1200):
    """Return the run-compatible manifest and save the complete ownership audit."""
    file, out = Path(file).resolve(), Path(out).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Choose an empty output directory")
    if not 0 <= near < far <= 65535:
        raise ValueError("Invalid depth range")
    band = Band(near, far)
    cfg = json.loads(file.read_text(encoding="utf-8-sig"))
    # origin 与 travel 表示相机在这个参考平面上的像素位移，与前景上限独立。
    reference_mm = cfg.get("reference_mm", 800)
    if type(reference_mm) not in (int, float) or not 0 < reference_mm <= 65535:
        raise ValueError("reference_mm must be a positive distance in millimetres up to 65535")
    frames = cfg["frames"]
    s = cfg.get("scale", 1)
    if type(s) is not int or s not in (1, 3) or not 2 <= len(frames) <= 65535:
        raise ValueError("Use 2 or more frames at scale 1 or 3")
    # 和早期实拍脚本使用相同的 720 宽参考坐标。origin 是长图中的左边界。
    if not all(type(a["origin"]) is int and "source" in a for a in frames):
        raise ValueError("Every frame needs an integer origin and depth source map")
    if frames[0]["origin"] < frames[-1]["origin"]:
        frames.reverse()
    distance = np.array([(frames[0]["origin"] - a["origin"]) / s for a in frames])
    pos = np.rint(distance).astype(int)
    # 若有原始亚像素行程，则只用于视差深度估计。条带宽度必须继续使用登记的整数像素。
    if any("travel" in f for f in frames) and not all("travel" in f for f in frames):
        raise ValueError("Provide travel for all frames or none")
    if all("travel" in f for f in frames):
        travel = np.array([float(f["travel"]) for f in frames])
        delta = np.abs(travel - travel[0])
        if (
            not np.isfinite(delta).all()
            or np.max(abs(delta - distance)) > 1.01
            or (np.diff(delta) < 0).any()
        ):
            raise ValueError("Inconsistent subpixel travel")
        distance = delta
    if (np.diff(distance) < 0).any() or (720 + pos[-1]) * s > 65500:
        raise ValueError("Use a monotone strip up to 65500 pixels wide")
    control = Controller([], pos, s)
    spans = [(i, j, x, end - x) for (i, x), (j, end) in zip(control.centers, control.centers[1:])]
    if not all(16 <= w <= 200 for _, _, _, w in spans):
        raise ValueError("Selected camera centre intervals must be 16..200 reference pixels")
    cv.setNumThreads(2)
    first = planes(file.parent, frames[0])
    size = first[1].shape
    height = cfg.get("height", size[0])
    if (
        type(height) is not int
        or height % s
        or not 900 * s <= height <= size[0]
        or size[1] != 720 * s
        or size[0] > 1280 * s
    ):
        raise ValueError("Use 720-wide registered views, 900..1280 rows, multiplied by scale")
    align = cfg.get("alignment_height", height)
    if type(align) is not int or not max(900 * s, height - 128 * s) <= align <= height or align % s:
        raise ValueError("Invalid alignment height or footer exceeds 128 reference lines")
    ink = cfg.get("footer_bgr")
    if ink is not None and (
        align == height
        or not isinstance(ink, list)
        or len(ink) != 3
        or not all(type(v) is int and 0 <= v <= 255 for v in ink)
    ):
        raise ValueError("footer_bgr needs a footer and exactly three 8-bit values")
    del first

    @lru_cache(maxsize=3)
    def load(i):
        data = planes(file.parent, frames[i])
        if data[1].shape != size:
            raise ValueError("Frame size mismatch")
        return tuple(v[:height] for v in data)

    # 所有帧参与关联。近静止帧也能提供观测，但无需多铺一条重复的图像带。
    tracks = build((load(i) for i in range(len(frames))), pos, band, s, reference_mm)
    control.tracks = tracks
    out.mkdir(parents=True, exist_ok=True)
    (out / "maps").mkdir()

    def layers(i):
        im, z, src = (a[:align] for a in load(i))
        mask = np.uint8(band.mask(z)) * 255
        return im, np.where(src == 1, mask, 0).astype("uint8"), mask, z, cv.merge([mask] * 4), src

    shape = (height, int(720 + pos[-1]) * s)
    rgb = np.empty((*shape, 3), "uint8")
    z = np.empty(shape, "uint16")
    src = np.empty(shape, "uint8")
    mid = 360 * s
    # 相机写在像素上的字没有真实颜色。仅在显式指定的行和颜色上标记缺失。
    footer = np.zeros((height - align, shape[1]), np.uint8)

    def missing(im):
        return cv.inRange(im[align:], tuple(ink), tuple(ink))

    def endcap(i, sl):
        if ink is not None:
            footer[:, sl] = missing(load(i)[0])[:, sl]
        for dst, plane in zip((rgb, z, src), load(i)):
            dst[:, sl] = plane[:, sl]

    endcap(len(frames) - 1, slice(0, mid))
    endcap(0, slice(-mid, None))

    spans_cache = []

    def combine(i, j, x, w):
        # 把相机采样坐标变为条带内偏移，用 1/64 像素记录，供轨迹投影与接缝重选。
        def choose(pair, maps, path, cost):
            h, w = cost.shape
            yy, xx = np.indices((h, w), np.float32)

            def low(v):
                return cv.resize(v, (w, h), interpolation=cv.INTER_AREA) if s != 1 else v

            offsets = np.stack(
                [
                    np.stack([low(c) / s - xy for c, xy in zip(mapping, (xx + 360 - n * w, yy))], 2)
                    for n, mapping in enumerate(maps)
                ]
            )
            d = dict(
                image=np.stack([low(p[0]) for p in pair]),
                depth=np.stack([p[3][s // 2 :: s, s // 2 :: s] for p in pair]),
                path=path[:, 0],
                cost=cost,
                offsets=np.rint(offsets * 64).astype("int16"),
            )
            # 依次保护吊绳、局部形变风险、双帧果实，最后用全局轨迹做归属检查。
            proposal, notes, _ = plan(d, band, partial=True)
            if not notes or np.max(np.abs(proposal - d["path"])) <= 4:
                proposal, notes = d["path"], []
            proposal, items = protect(d, proposal, band, notes)
            result = control.choose(d, proposal, notes, items)
            control.audit[-1].update(
                guards=notes,
                local_pairs=items,
                total_changed_rows=int(np.count_nonzero(abs(result - d["path"]) > 0.5)),
            )
            current.update(maps=maps, pair=pair, cut=float(result[-1]))
            for t in tracks:
                if t.get("frames") != [i, j] or t.get("after") != "whole":
                    continue
                side = int(t["owner"] == j)
                u, v, r = [s * int(a) for a in t["b" if side else "a"]]
                # 只保存果心附近的映射；混合带和越界位置不作为可靠标定证据。
                pad = 3 * r + 10 * s
                l, top = max(0, u - pad), max(0, v - pad)
                sl = np.s_[top : v + pad + 1, l : u + pad + 1]
                cam = np.stack([a[sl] for a in maps[side]], -1)
                view = pair[side][0][sl]
                t["x"], t["y"] = x * s + u, v
                patches.append((t, sl, cam, view.copy(), [u - l, v - top], r))
            return result[:, None]

        patches = []
        current = {}
        (_, dep, source, color), stats = join(layers(i), layers(j), w, s, path_selector=choose)
        control.audit[-1]["mean_abs_difference"] = stats
        # 两相邻条带可共用一张相机照片，跨边界的导数也要在同一相机上计算。
        current.update(i=i, j=j, start=x * s, color=color, patches=patches)
        spans_cache.append(current)
        if len(spans_cache) >= 2:
            save_maps(spans_cache[-2])
        if len(spans_cache) > 2:
            spans_cache.pop(0)
        region = np.s_[:, x * s : (x + w) * s]
        core = np.s_[:align, region[1]]
        rgb[core], z[core], src[core] = color, dep, source
        if align < height:
            # 原照片底部叠有相机文字时，避免用文字计算整幅光流和接缝。
            # 延续最后一行的横向映射和视角归属，按原行号采样真实底部，保留所有行。
            bottom = np.s_[align:, region[1]]
            left = np.arange(w * s) + 0.5 < current["cut"] * s
            cols = np.stack([m[0][-1] for m in current["maps"]])
            mx = np.broadcast_to(np.where(left, cols[0], cols[1]), (height - align, w * s)).copy()
            my = np.broadcast_to(np.arange(height - align, dtype="f")[:, None], mx.shape).copy()
            if ink is not None:
                dest = footer[:, region[1]]
                for select, im in ((left, load(i)[0]), (~left, load(j)[0])):
                    if select.any():
                        holes = missing(im)
                        dest[:, select] = cv.remap(
                            holes, mx[:, select], my[:, select], cv.INTER_NEAREST
                        )
            for layer, a, b, method in zip(
                (rgb, z, src),
                load(i),
                load(j),
                (cv.INTER_CUBIC, cv.INTER_NEAREST, cv.INTER_NEAREST),
            ):
                for select, im in ((left, a), (~left, b)):
                    if select.any():
                        layer[bottom][:, select] = cv.remap(
                            im[align:],
                            mx[:, select],
                            my[:, select],
                            method,
                            borderMode=cv.BORDER_REPLICATE,
                        )

    def save_maps(tile):
        for t, sl, cam, view, center, r in tile["patches"]:
            ok = np.all(tile["color"][sl] == view, axis=2)
            u, v = center
            if min(u, cam.shape[1] - 1 - u) <= 0.85 * r + 2:
                for other in spans_cache:
                    if other is tile or t["owner"] not in (other["i"], other["j"]):
                        continue
                    left = other["start"] < tile["start"]
                    if left and sl[1].start != 0:
                        continue
                    if not left and sl[1].stop < tile["color"].shape[1]:
                        continue
                    side = int(t["owner"] == other["j"])
                    rows = sl[0]
                    ext = np.stack([a[rows] for a in other["maps"][side]], -1)
                    alike = np.all(other["color"][rows] == other["pair"][side][0][rows], axis=2)
                    if left:
                        u += ext.shape[1]
                    cam = np.hstack((ext, cam) if left else (cam, ext))
                    ok = np.hstack((alike, ok) if left else (ok, alike))
            t["map"] = "maps/" + t["id"] + ".npz"
            np.savez(
                out / t["map"],
                mx=cam[:, :, 0],
                my=cam[:, :, 1],
                alike=ok,
                xy=[u, v, r, t["x"], t["y"], t["owner"]],
            )

    for span in spans:
        combine(*span)
    save_maps(spans_cache[-1])
    spans_cache.clear()
    save_json(out / "seams.json", control.audit)
    # 原生端部不需要光流，跨缝锚点与实际源图中心分开记录。
    for t in tracks:
        if t["mode"] == "end":
            t["owner"] = 0 if t["obs"][0]["i"] == 0 and t["obs"][0]["x"] >= 360 else len(frames) - 1
        t["state"] = t.get("after", "end" if t["mode"] == "end" else "unresolved")
        if "map" not in t:
            t["x"], t["y"] = round(t["x"] * s), round(t["y"] * s)
        for obs in t["obs"]:
            for key in ("x", "y", "r"):
                obs[key] *= s

    sensor = src == 1
    measured = z[sensor]
    votes = refine_depth(load, spans, distance, rgb, z, src, s, band, reference_mm)
    if not np.array_equal(measured, z[sensor]):
        raise RuntimeError("Disparity stage changed measured samples")
    load.cache_clear()
    write(out / "disparity.png", votes)
    write(out / "panorama.png", rgb)
    if ink is not None:
        holes = footer > 0
        write(out / "footer_overlay.png", footer)
        rgb[align:][holes] = 0
    color = clarity(rgb, s)
    mask = band.mask(z)
    filtered = color.copy()
    filtered[~mask] = 0
    mask &= ~isolate(s, filtered, z, band)
    del filtered
    mask, visual, _ = finish(rgb, z, src, mask, s, band)
    if ink is not None:
        mask[align:][holes] = False
        visual[align:][holes] = False
    color, z, src, mask, visual, rows = restore_geometry(out, tracks, color, z, src, mask, visual)
    save_json(out / "geometry.json", rows)
    color[visual == 0] = 0
    write(out / "visual.png", visual * 255)
    for name, img in [
        ("foreground", color),
        ("depth", z),
        ("source", src),
        ("mask", np.uint8(mask) * 255),
    ]:
        write(out / (name + ".png"), img)
    for frame, offset in zip(frames, pos):
        frame["origin"] = int(pos[-1] - offset) * s
        for k in ("rgb", "depth", "source"):
            path = (file.parent / frame[k]).resolve()
            try:
                frame[k] = Path(os.path.relpath(path, out)).as_posix()
            except ValueError:
                frame[k] = path.as_posix()
    manifest = out / "input.json"
    save_json(
        manifest,
        dict(
            version=1,
            scale=s,
            reference_mm=reference_mm,
            panorama_height=height,
            frames=frames,
            tracks=tracks,
            panorama=dict(
                rgb="foreground.png",
                depth="depth.png",
                source="source.png",
                mask="mask.png",
                visual="visual.png",
            ),
        ),
    )
    return manifest


def scanline(file, out, near=0, far=1200, threshold=1.12):
    out = Path(out)
    if not np.isfinite(threshold) or threshold <= 1:
        raise ValueError("Threshold must exceed 1")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Choose an empty output directory")
    manifest = registration(file, out / "registered", near, far)
    return run(manifest, out / "final", near, far, threshold)
