"""Bounded deformation field with an identity fallback for unreliable camera maps."""

import cv2 as cv
import numpy as np


def gradient(a):
    return np.stack(
        [cv.Sobel(a, cv.CV_32F, dx, dy, scale=0.125) for dx, dy in [(1, 0), (0, 1)]], -1
    )


def scales(j):
    sv = np.linalg.svd(j, compute_uv=False)
    return [
        round(float(np.median(s)), 4)
        for s in (
            1 / np.maximum(sv[:, 0], 0.001),
            1 / np.maximum(sv[:, 1], 0.001),
            sv[:, 0] / np.maximum(0.001, sv[:, 1]),
        )
    ]


def compensate(j):
    # J maps panorama to source. Cancel stretch but retain the polar rotation.
    u, s, vt = np.linalg.svd(np.median(j, axis=0))
    if np.linalg.det(u @ vt) < 0 or min(s) < 0.5 or max(s) > 1.8:
        return np.zeros((2, 2), np.float32)
    return 0.93 * (vt.T * np.clip(1 / s - 1, -0.32, 0.32)) @ vt


def measure(p, field=None, move=0):
    with np.load(p) as data:
        x, y, r, g, h, f = map(int, data["xy"])
        j = np.stack([gradient(data[key]) for key in ("mx", "my")], axis=2)
        v, u = np.ogrid[: len(j), : j.shape[1]]
        b, a = np.where((v - y) ** 2 + (u - x) ** 2 < (0.65 * r) ** 2)
        alike = data["alike"]
        reliable = float(alike[b, a].mean())
        sensor_xy = [float(data[key][y, x]) for key in ("mx", "my")]
        room = min(x, j.shape[1] - 1 - x) - 0.65 * r - 2
    core = j[b, a]
    before = scales(core)
    record = dict(
        id=p.stem,
        frame=f,
        x=g,
        y=h,
        r=r,
        match=reliable,
        min_before=before[0],
        max_before=before[1],
        before=before[2],
    )
    if field is None:
        record.update(sensor_xy=sensor_xy, room=room)
        support = ((a >= 1) & (a < j.shape[1] - 2) & (b >= 1) & (b < len(j) - 2)).mean()
        use = support >= 0.96 and reliable > 0.98 and before[2] >= 1.12
        return record, compensate(core) if use else np.zeros((2, 2), np.float32)
    slab = field[h - y : h - y + len(j), g - x : g - x + j.shape[1]]
    # 改动后在移动过的果心复测；图像和深度使用相同的逆映射。
    a = a + move
    shift = slab[b, a]
    sample = shift + np.stack([a, b], axis=-1).astype("f")
    good = (
        (sample[:, 0] >= 1)
        & (sample[:, 0] < j.shape[1] - 2)
        & (sample[:, 1] >= 1)
        & (sample[:, 1] < len(j) - 2)
    )
    if move:
        good &= cv.remap(np.uint8(alike), sample[:, None, :], None, cv.INTER_NEAREST)[:, 0] > 0
    # Only compare locations with source derivatives available on both passes.
    if not good.any():
        return dict(
            record, after=before[2], valid=0.0, peak=float(np.max(np.linalg.norm(shift, axis=1)))
        )
    if not good.all():
        record["min_before"], record["max_before"], record["before"] = scales(core[good])
    b, a = b[good], a[good]
    js = cv.remap(j.reshape(*j.shape[:2], 4), sample[good, None, :], None, cv.INTER_LINEAR).reshape(
        -1, 2, 2
    )
    dg = np.stack([gradient(slab[:, :, c])[b, a] for c in range(2)], axis=1)
    after = scales(js @ (dg + np.eye(2, dtype="f")))
    record.update(
        min_after=after[0],
        max_after=after[1],
        after=after[2],
        valid=round(float(good.mean()), 4),
        peak=round(float(np.max(np.linalg.norm(shift, axis=1))), 3),
    )
    return record


def pair_offsets(proposals, tracks, partners=None):
    """Share the recovery of lost horizontal separation across two close fruit."""
    # 单独扩大一颗果实会挤压相邻果实。只用同一张相机照片、近似等深且
    # 有多个视角共同支持的果对。目标是还原照片间距，不假设果实一定是圆形。
    lookup = {t["id"]: t for t in tracks}
    choices = []
    for i, (a, ma) in enumerate(proposals):
        if not ma.any() or a["id"] not in lookup:
            continue
        for b, mb in proposals[i + 1 :]:
            if not mb.any() or a["frame"] != b["frame"] or b["id"] not in lookup:
                continue
            dx, dy = b["x"] - a["x"], b["y"] - a["y"]
            r = a["r"] + b["r"]
            if abs(dy) > 0.72 * r or not 0.75 * r < abs(dx) < 1.55 * r:
                continue
            u, v = np.subtract(b["sensor_xy"], a["sensor_xy"])
            if not 1.12 < u / dx < 1.6 or abs(v - dy) > 0.16 * r:
                continue
            left, right = [{o["i"]: o for o in lookup[t["id"]]["obs"]} for t in [a, b]]
            votes = [
                right[k]["x"] - left[k]["x"]
                for k in left.keys() & right.keys()
                if abs(right[k]["z"] - left[k]["z"]) < 70
                and abs(right[k]["y"] - left[k]["y"] - dy) < 0.30 * r
            ]
            if len(votes) < 3 or abs(np.median(votes) - u) > 0.25 * r:
                continue
            shift = round(0.5 * (u - dx))
            if abs(shift) > min(0.46 * min(a["r"], b["r"]), a["room"], b["room"]):
                continue
            choices.append((abs(shift), a, b, shift))
    result = {}
    others = [
        (t["id"], t["x"], t["y"], np.median([o["r"] for o in t["obs"]]))
        for t in tracks
        if t.get("stable", False)
    ]
    for _, a, b, shift in sorted(choices, key=lambda row: -row[0]):
        if a["id"] in result or b["id"] in result:
            continue
        # 以已获准的其他果对的新中心检查冲突，同时检查回退时的原位置。
        if any(
            np.hypot(x + delta - cx, y - cy) < 0.90 * (rad + rr)
            for cx, cy, rad in ((a["x"] - shift, a["y"], a["r"]), (b["x"] + shift, b["y"], b["r"]))
            for key, x, y, rr in others
            if key not in (a["id"], b["id"])
            for delta in ({0, result[key]} if key in result else (0,))
        ):
            continue
        if partners is not None:
            partners[a["id"]] = b["id"]
            partners[b["id"]] = a["id"]
        result[a["id"]] = -shift
        result[b["id"]] = shift
    return result


def displacement(shape, proposals, offsets=None):
    field = np.zeros((*shape, 2), "f")
    weight = np.zeros(shape, "f")
    for row, m in proposals:
        x, y, r = [row[key] for key in ("x", "y", "r")]
        move = (offsets or {}).get(row["id"], 0)
        x += move
        pad = 4 * r if move else 3 * r
        l, t = max(0, x - pad), max(0, y - pad)
        roi = np.s_[t : y + pad + 1, l : x + pad + 1]
        v, u = np.ogrid[t : min(shape[0], y + pad + 1), l : min(shape[1], x + pad + 1)]
        dx, dy = (u - x).astype("f"), (v - y).astype("f")
        d = np.hypot(dx, dy) / r
        # Smooth compact supports. Already good neighbours are zero-motion anchors.
        q = np.clip((d - 1.06) / 2.64, 0, 1) if move else np.clip((d - 0.73) / 1.95, 0, 1)
        alpha = (1 - q * q * (3 - 2 * q)) ** 2
        alpha *= 1 + 3 * np.maximum(1 - d * d, 0) ** 2
        weight[roi] += alpha
        for c in range(2):
            field[roi][:, :, c] += alpha * (m[c, 0] * dx + m[c, 1] * dy - (move if c == 0 else 0))
    field /= np.maximum(1, weight)[:, :, None]
    return field


def check_field(field):
    low = 1.0
    high = 1.0
    norm = 0.0
    for x in range(0, field.shape[1], 512):
        roi = field[:, max(0, x - 2) : x + 514]
        if not np.any(roi):
            continue
        # Adjacent differences on each bilinear cell, all four corner Jacobians.
        a = np.diff(roi, axis=1)
        b = np.diff(roi, axis=0)
        a[:, :, 0] += 1
        b[:, :, 1] += 1
        for ax in [a[:-1], a[1:]]:
            for by in [b[:, :-1], b[:, 1:]]:
                det = ax[:, :, 0] * by[:, :, 1] - ax[:, :, 1] * by[:, :, 0]
                low = min(low, float(det.min()))
                high = max(high, float(det.max()))
        norm = max(norm, float(np.max(np.linalg.norm(roi, axis=2))))
    return [low, high, norm]


def tiles(field):
    # Identity outside small, overlapping fruit neighbourhoods.
    for x in range(0, field.shape[1], 512):
        for y in range(0, field.shape[0], 384):
            roi = np.s_[y : y + 384, x : x + 512]
            d = field[roi]
            if not d.any():
                continue
            xy = d.copy()
            xy[:, :, 0] += np.arange(x, x + d.shape[1], dtype="f")
            xy[:, :, 1] += np.arange(y, y + d.shape[0], dtype="f")[:, None]
            yield roi, xy


def warp(a, maps, method):
    result = a.copy()
    for roi, xy in maps:
        # Remap a local source window to avoid the OpenCV 32767-column limit.
        x = max(0, int(xy[:, :, 0].min()) - 5)
        end = int(xy[:, :, 0].max()) + 6
        result[roi] = cv.remap(
            a[:, x:end], xy - np.float32([x, 0]), None, method, borderMode=cv.BORDER_REPLICATE
        )
    return result


def fit(shape, files, tracks=()):
    # 对位置可信的果心补偿方向拉伸。邻近果实参与加权，避免单独拉伸破坏邻果。
    props = [measure(p) for p in files]
    partners = {}
    offsets = pair_offsets(props, tracks, partners)
    # 每对一起保留或撤销，失败位置不影响远处已通过检查的果对。
    initial = {row["id"]: m.copy() for row, m in props}

    def rollback(keys):
        for key in keys:
            offsets.pop(key, None)
            offsets.pop(partners[key], None)
        for row, m in props:
            m[:] = initial[row["id"]]

    for attempt in range(9):
        field = displacement(shape, props, offsets)
        bounds = check_field(field)
        if offsets and (bounds[0] < 0.4 or bounds[1] > 2.4):
            failed = []
            for row, _ in props:
                key = row["id"]
                if key not in offsets:
                    continue
                cx, cy = row["x"] + offsets[key], row["y"]
                r = row["r"] * 4
                low, high, _ = check_field(
                    field[max(0, cy - r) : cy + r + 1, max(0, cx - r) : cx + r + 1]
                )
                if low < 0.4 or high > 2.4:
                    failed.append(key)
            rollback(failed or list(offsets))
            field = None
            continue
        if bounds[0] < 0.4:
            field *= 0.78
            bounds = check_field(field)
        if bounds[0] <= 0.25:
            return np.zeros_like(field), []
        rows = [measure(p, field, offsets.get(p.stem, 0)) for p in files]
        bad = [
            r
            for r in rows
            if r["after"] > r["before"] + 0.02 or (r["valid"] < 0.96 and r["peak"] > 0.05)
        ]
        # 中心应反投影回原果心，不能只检查局部形状。
        for r in rows:
            key = r["id"]
            if key in offsets:
                dx = offsets[key]
                v = field[r["y"], r["x"] + dx]
                residual = float(np.hypot(dx + v[0], v[1]))
                r["centre_error"] = round(residual, 3)
                if residual > 0.08 * r["r"] and r not in bad:
                    bad.append(r)
        print(
            "geometry",
            attempt,
            len(rows),
            "proposal",
            sum(bool(m.any()) for _, m in props),
            "bounds",
            bounds,
            "bad",
            len(bad),
            flush=True,
        )
        if not bad:
            break
        failed = [
            row["id"]
            for row, _ in props
            if row["id"] in offsets
            and any(
                np.hypot(
                    row["x"] + offsets[row["id"]] - a["x"] - offsets.get(a["id"], 0),
                    row["y"] - a["y"],
                )
                < 3.7 * row["r"] + 0.7 * a["r"]
                for a in bad
            )
        ]
        if failed:
            rollback(failed if attempt < 3 else list(offsets))
            field = None
            continue
        for row, m in props:
            if any(
                np.hypot(row["x"] - a["x"], row["y"] - a["y"]) < 2.7 * row["r"] + 0.7 * a["r"]
                for a in bad
            ):
                m *= 0.5 if attempt < 3 else 0
        field = None
    else:
        # 耗尽重试次数时，保留原始几何。
        return np.zeros((*shape, 2), dtype="f"), []
    for r, (_, m) in zip(rows, props):
        r["target"] = int(m.any())
        if r["id"] in offsets:
            r["shift_x"] = offsets[r["id"]]
            r["partner"] = partners[r["id"]]

    return field, rows


def restore_geometry(out, tracks, color, z, src, mask, visual):
    mapped = [t for t in tracks if "map" in t]
    field, rows = fit(z.shape, [out / t["map"] for t in mapped], tracks)
    metrics = {row["id"]: row for row in rows}
    for t in mapped:
        with np.load(out / t["map"], allow_pickle=False) as data:
            x, y, r, g, h, f = map(int, data["xy"])
            cam = np.stack((data["mx"], data["my"]), axis=2)
            conf = data["alike"]
        yy, xx = np.indices(cam.shape[:2], np.float32)
        base = (
            np.stack((xx, yy), axis=2) + field[h - y : h - y + len(yy), g - x : g - x + xx.shape[1]]
        )
        dx = metrics.get(t["id"], {}).get("shift_x", 0)
        t["x"] += dx
        x += dx
        np.savez(out / t["map"], cam=cam, base=base, confidence=conf, center=[x, y])
        if t["id"] in metrics:
            t["ratio"] = metrics[t["id"]]["after"]
    maps = list(tiles(field))
    labels = [warp(a, maps, cv.INTER_NEAREST) for a in (z, src, np.uint8(mask), np.uint8(visual))]
    return warp(color, maps, cv.INTER_LANCZOS4), *labels, rows
