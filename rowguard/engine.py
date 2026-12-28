"""Conservative automatic review of registered RGB-D fruit tracks."""

import numpy as np
import cv2 as cv
from .geometry import sample, smooth, invert, ratio, cluster, sharpen
from .io_utils import inside


def chip(scene, a, c):
    if "chip" in a:
        with np.load(scene.root / a["chip"], allow_pickle=False) as data:
            arrays = [data[k] for k in ("rgb", "depth", "source")]
            center = len(arrays[0]) // 2
            if c > center:
                raise ValueError("Insufficient chip support")
            return tuple(
                v[center - c : center + c + 1, center - c : center + c + 1] for v in arrays
            )
    x, y = a["x"], a["y"]
    result = []
    for im in scene.frame(a["i"]):
        if not 0 <= x < im.shape[1] or not 0 <= y < len(im):
            raise ValueError("Centre outside source")
        result.append(
            cv.copyMakeBorder(
                im[max(0, y - c) : y + c + 1, max(0, x - c) : x + c + 1],
                max(0, c - y),
                max(0, y + c + 1 - len(im)),
                max(0, c - x),
                max(0, x + c + 1 - im.shape[1]),
                cv.BORDER_CONSTANT,
            )
        )
    return tuple(result)


def window(im, x, y, c):
    return im[y - c : y + c + 1, x - c : x + c + 1]


def similarity(a, b):
    if a.shape != b.shape or not a.size:
        return 0.0
    return float(cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED)[0, 0])


def locate(scene, t, sources):
    """Find a single locally supported correspondence without accepting distant lookalikes."""
    s = scene.s
    x, y = round(t["x"]), round(t["y"])
    left, top = max(0, x - 40 * s), max(0, y - 25 * s)
    search = scene.rgb[top : y + 25 * s + 1, left : x + 40 * s + 1]
    hits = []
    for a, (rgb, _, _) in sources:
        b = min(a["r"] + 3 * s, 16 * s)
        patch = window(rgb, len(rgb) // 2, len(rgb) // 2, b)
        if min(search.shape[:2]) < 2 * b + 1:
            continue
        scores = cv.matchTemplate(search, patch, cv.TM_CCOEFF_NORMED)
        v, u = np.indices(scores.shape)
        distance = np.hypot(u + left + b - x, v + top + b - y)
        _, _, _, (j, i) = cv.minMaxLoc(scores - 0.003 * distance / s)
        others = scores[np.hypot(u - j, v - i) > max(15 * s, 1.6 * a["r"])]
        hits.append(
            (float(scores[i, j]), float(others.max(initial=-1)), left + j + b, top + i + b, a["i"])
        )
    if not hits:
        return None
    quality = {a["i"]: a.get("q", 0) for a, _ in sources}
    # A small patch on the edge of the camera image often wins by chance.
    best = max(
        hits, key=lambda h: h[0] - 0.003 * np.hypot(h[2] - x, h[3] - y) / s + 0.24 * quality[h[4]]
    )
    support = sum(np.hypot(h[2] - best[2], h[3] - best[3]) <= 7 * s and h[0] >= 0.65 for h in hits)
    return (*best, support)


def votes(scene, views, obs, offset, raw, missing, rad):
    """Require colour, depth agreement and two additional frames; prefer sensor pixels."""
    dep = np.zeros_like(rad, "uint16")
    donor = np.full(rad.shape, -1, "int32")
    count = np.zeros_like(rad, "uint16")
    summed = np.zeros_like(rad, "f")
    for b, (im, z, src) in sorted(views, key=lambda pair: abs(pair[0]["i"] - obs["i"])):
        if b["i"] == obs["i"] or abs(b["z"] - obs["z"]) > 80:
            continue
        xy = offset + len(im) // 2
        other = sample(im, xy)
        zz = sample(z, xy, cv.INTER_NEAREST)
        ss = sample(src, xy, cv.INTER_NEAREST)
        ok = (np.abs(zz.astype("i") - obs["z"]) <= 65) & inside(zz, scene.near, scene.far)
        ok &= (np.max(other[:, :, 1:], axis=2) > 83) & (
            np.max(cv.absdiff(other, raw), axis=2) <= 65
        )
        count += ok.astype("uint16")
        summed += ok * zz
        measured = ok & (ss == 1) & (dep == 0)
        dep[measured] = zz[measured]
        donor[measured] = b["i"]
    b, g, r = cv.split(raw)
    lit = ((g > 69) & (g > b * 1.22) & (g > r)) | ((r > 80) & (r > 1.23 * g) & (r > 1.45 * b))
    region = missing & lit & (rad < 1.44) & (count >= 2)
    projected = region & (dep > 0)
    dist = cv.distanceTransform(np.uint8(~projected), cv.DIST_L2, 5)
    estimate = region & ~projected & (dist <= 4.2 * scene.s)
    dep[estimate] = np.rint(summed[estimate] / count[estimate]).astype("uint16")
    return projected, estimate, dep, donor, count


def calibration(scene, t, grid, c):
    if "map" not in t:
        return grid.copy(), np.ones(grid.shape[:2], bool)
    with np.load(scene.root / t["map"], allow_pickle=False) as f:
        center = f["center"]
        cam = f["cam"]
        base = f["base"]
        conf = f["confidence"].astype("uint8")
    if cam.shape != base.shape or cam.shape[:2] != conf.shape or cam.shape[-1] != 2:
        raise ValueError("Map dimensions")
    xy = grid - c + np.float32(center)
    m = sample(base, xy)
    sensor = sample(cam, m)
    good = sample(conf, m, cv.INTER_NEAREST) > 0
    good &= (
        (xy[:, :, 0] >= 1)
        & (xy[:, :, 0] < cam.shape[1] - 2)
        & (xy[:, :, 1] >= 1)
        & (xy[:, :, 1] < len(cam) - 2)
    )
    sensor = sensor - sensor[c, c] + c
    return np.where(good[:, :, None], sensor, grid), good


def process(scene, t, locked, events, threshold):
    s = scene.s
    record = dict(
        id=t["id"],
        state=t.get("state", "unresolved"),
        frame="",
        x=t["x"],
        y=t["y"],
        r=0,
        views=len(t["obs"]),
        matched=0,
        similarity="",
        alternate="",
        coverage="",
        ratio_in=t.get("ratio", ""),
        ratio_out=t.get("ratio", ""),
        method="keep",
        decision="unverified",
        projected=0,
        estimated=0,
        trimmed=0,
        native=0,
        changed=0,
        patch_before="",
        patch_after="",
    )

    def stop(reason):
        record["decision"] = reason
        return record

    if not any(scene.near <= a["z"] <= scene.far and a["z"] > 0 for a in t["obs"]):
        return stop("depth_range")
    selected = sorted(t["obs"], key=lambda a: (a["i"] != t.get("owner"), -a.get("q", 0)))[:5]
    views = [(a, chip(scene, a, 60 * s)) for a in selected]
    hit = locate(scene, t, views)
    if hit is None:
        return stop("border")
    sim, alt, x, y, owner, support = hit
    trusted = "map" in t and t.get("owner") is not None
    if trusted or (t.get("state") == "end" and t.get("owner") is not None):
        x, y, owner = round(t["x"]), round(t["y"]), t["owner"]
    item = next((pair for pair in views if pair[0]["i"] == owner), None)
    if item is None:
        return stop("owner_unavailable")
    obs, (rgb, dz, ds) = item
    r = int(obs["r"])
    c = min(59 * s, max(3 * r, 34 * s), x, y, scene.w - 1 - x, scene.h - 1 - y)
    record.update(
        frame=owner,
        x=x,
        y=y,
        r=r,
        similarity=round(sim, 4),
        alternate=round(alt, 4),
        matched=support,
    )
    if c < 1.6 * r or c < 12 * s:
        return stop("border")
    sl = np.s_[y - c : y + c + 1, x - c : x + c + 1]
    mask = scene.mask[sl]
    overlay = scene.overlay[sl]
    im = scene.rgb[sl]
    depth = scene.z[sl]
    source = scene.src[sl]
    v, u = np.indices(mask.shape, "f")
    grid = np.stack([u, v], axis=-1)
    rad = np.hypot(u - c, v - c) / r
    core = rad <= 0.65
    record["coverage"] = round(float(mask[core].mean()), 4)
    if record["state"] == "additional":
        return stop("additional_review")
    if sim < 0.64 or record["coverage"] < 0.52:
        return stop("weak_match")
    if not t.get("stable", len(t["obs"]) >= 3) or support < 2:
        return stop("limited_views")
    if alt > sim - 0.025 and alt > 0.80:
        return stop("competing_match")
    if not trusted and (support < 3 or sim < 0.76 or np.hypot(t["x"] - x, t["y"] - y) > 1.12 * r):
        return stop("uncertain_origin")
    if np.ptp([a["z"] for a, _ in views]) > 150:
        return stop("depth_scatter")
    if not (0 < obs["z"] <= scene.far and obs["z"] >= scene.near):
        return stop("depth_range")
    if not trusted and record["state"] == "end":
        return stop("native_end")
    sensor, valid = calibration(scene, t, grid, c)
    if trusted and not valid[core].all():
        return stop("insufficient_map")
    measured = float(t.get("ratio") or 1.0)
    if trusted and not t.get("ratio"):
        measured = ratio(sensor, core)
        if measured is None:
            return stop("insufficient_map")
        record.update(ratio_in=measured, ratio_out=measured)
    split = record["state"] == "split"
    displaced = trusted and measured > threshold
    baseline = grid.copy()
    raw0 = window(rgb, 60 * s, 60 * s, c)
    z0 = window(dz, 60 * s, 60 * s, c)
    src0 = window(ds, 60 * s, 60 * s, c)
    own_band = inside(z0, scene.near, scene.far)
    # Detect paired lobes and a competing seam before moving the source.
    group = cluster(raw0, z0, r, own_band, s) if split or displaced else None
    paired = False
    if group is not None:
        region, w = group
        paired = bool(
            (split or (~valid & region).sum() > 0.04 * region.sum()) and np.max(rad[region]) < 3.1
        )
    native = paired or displaced or split
    if (
        not trusted
        and not split
        and sim < 0.91
        and support >= 3
        and sim > 0.79
        and record["state"] == "unresolved"
    ):
        native = True
    if native and own_band[core].mean() < 0.74:
        return stop("poor_donor_depth")
    if not native and not ((rad <= 1.44) & ~mask).any():
        return stop("no_defect")
    if displaced:
        proposal = invert(sensor, grid, grid, rad)
        free = smooth((1.96 - rad) / 0.93)
        for ox, oy, orr in scene.neighbours:
            if (
                abs(ox - x) > c + 2 * orr
                or abs(oy - y) > c + 2 * orr
                or np.hypot(x - ox, y - oy) < 0.55 * r
            ):
                continue
            free *= smooth((np.hypot(u - c + x - ox, v - c + y - oy) / orr - 1.28) / 0.8)
        from .geometry import safe_grid

        for strength in (1.0, 0.7, 0.4):
            trial = grid + (proposal - grid) * (strength * free[:, :, None])
            if safe_grid(trial):
                baseline = trial
                break
    colored = sample(im, baseline, cv.INTER_LANCZOS4)
    z = sample(depth, baseline, cv.INTER_NEAREST)
    src = sample(source, baseline, cv.INTER_NEAREST)
    strict = sample(mask.astype("uint8"), baseline, cv.INTER_NEAREST) > 0
    extra = sample(overlay.astype("uint8"), baseline, cv.INTER_NEAREST) > 0
    coord = sample(sensor, baseline)
    gate = smooth(np.minimum.reduce([u, v, u[:, ::-1], v[::-1]]) / (3 * s))
    weight = np.zeros_like(rad)
    if native:
        weight = (w if paired else smooth((1.65 - rad) / 0.60)) * gate
        # Keep neighbouring validated centres anchored, except within a verified pair.
        for other in scene.neighbours:
            ox, oy, orr = other
            dist = np.hypot(x - ox, y - oy)
            if ox == t["x"] and oy == t["y"]:
                continue
            if dist < 0.55 * r or dist > 3.3 * r + orr:
                continue
            if paired and abs(ox - x) < c and abs(oy - y) < c and region[c + oy - y, c + ox - x]:
                continue
            proximity = np.hypot(u - c + x - ox, v - c + y - oy) / orr
            # Fit the transition inside the gap between the two cores.
            if split:
                gap = np.clip((dist - 0.72 * r) / orr - 0.70, 0.24, 0.75)
                weight *= smooth((proximity - 0.70) / gap)
            else:
                weight *= smooth((proximity - 0.92) / 0.75)
        if weight[core].min() < 0.98:
            return stop("competing_core")
        coord = coord * (1 - weight[:, :, None]) + grid * weight[:, :, None]
    raw = sample(rgb, coord + (60 * s - c), cv.INTER_LANCZOS4)
    donor_mask = (weight >= 0.5) | (
        (weight >= 0.2) & ~strict & own_band & (np.max(raw0[:, :, 1:], axis=2) >= 45)
    )
    # Retain vetted foreground samples where the chosen camera has a depth
    # dropout. Throwing those away can cut a second notch along a fruit.
    if not paired:
        donor_mask &= own_band
    if native:
        z[donor_mask] = z0[donor_mask]
        src[donor_mask] = src0[donor_mask]
        strict[donor_mask] = own_band[donor_mask]
        extra[donor_mask] = False
    # Use one consistent projection across the entire silhouette. Blended
    # coordinates near its rim can otherwise leave a second faint outline.
    vote_coord = grid if native and not paired else coord
    vote_rgb = raw0 if native and not paired else raw
    projected, estimated, ref, donor, count = votes(
        scene, views, obs, vote_coord - c, vote_rgb, ~strict, rad
    )
    edge = projected | estimated
    aligned = trusted or (support >= 3 and sim >= 0.91 and alt < sim - 0.1)
    if not native and (edge.sum() < max(4 * s * s, 0.018 * r * r) or not aligned):
        return stop("no_supported_change")
    if edge.sum() > 0.24 * (rad < 1.44).sum() or (edge & core).sum() > 0.26 * core.sum():
        return stop("excessive_fill")
    z[edge] = ref[edge]
    src[projected] = 2
    src[estimated] = 7
    strict |= edge
    extra &= ~strict
    trim = np.zeros_like(strict)
    if edge.any():
        dist = cv.distanceTransform(np.uint8(~edge), cv.DIST_L2, 5)
        # Test the *unwarped* boundary as well. The inherited inverse warp
        # may drag a sliver of foreground colour out into a dark background.
        dark = np.max(raw[:, :, 1:], axis=2) < 72
        if native and not paired:
            dark = np.max(raw0[:, :, 1:], axis=2) < 72
        trim = (dist < 10 * s) & (rad > 1.04) & (rad < 2.1) & (src >= 3) & strict & ~edge & dark
        if native and not paired:
            # An inherited display-only conflict may disagree with the new
            # outline even when the metric mask is correct.
            margin = (dist < 15 * s) & (rad > 1.04) & (rad < 2.45) & ~edge
            # Restrict cleanup to radial extensions of the confirmed defect,
            # not dark leaves or stems on a different arc of the fruit.
            inward = grid - c
            arc = cv.dilate(np.uint8(edge), np.ones((5 * s, 5 * s), np.uint8))
            aligned = np.zeros_like(edge)
            for fraction in (0.45, 0.6, 0.75, 0.9, 1.0):
                aligned |= sample(arc, c + fraction * inward, cv.INTER_NEAREST) > 0
            trim |= margin & dark & (extra | ((src >= 3) & strict & ~own_band))
            # Taper the decision at the arc boundary as well. A hard cutoff
            # through a low-confidence fringe otherwise leaves a thin spur.
            softness = cv.GaussianBlur(aligned.astype("f"), (0, 0), 2 * s)
            level = 35 + 37 * softness
            weak = (np.max(raw0[:, :, 1:], axis=2) < level) & (
                np.max(raw[:, :, 1:], axis=2) < level + 32
            )
            trim &= aligned | ((rad < 2.1) & weak)
            trim |= margin & weak & ((src >= 3) & strict & ~own_band) & (softness > 0.015)
            disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (4 * s + 1, 4 * s + 1))
            opened = cv.morphologyEx(np.uint8(strict & ~trim), cv.MORPH_OPEN, disk)
            trim |= margin & (src >= 3) & strict & (opened == 0) & dark
            extra[trim] = False
        strict[trim] = False
    if native and not paired:
        raw[edge] = raw0[edge]
    weight[edge] = 1
    donor_rgb = sharpen(raw, s) if scene.doc.get("sharpen", True) else raw
    out = np.rint(colored * (1 - weight[:, :, None]) + donor_rgb * weight[:, :, None]).astype(
        "uint8"
    )
    out[~(strict | extra)] = 0
    delta = (np.abs(baseline - grid).max(2) > 0.001) | (weight > 0) | trim
    # No later candidate can silently overwrite an earlier accepted one.
    if (locked[sl] & delta & ((rad < 1.2) | donor_mask | edge)).any():
        return stop("overlap_review")
    delta &= ~locked[sl]
    out[~delta] = im[~delta]
    if not delta.any():
        return stop("no_change")
    b = min(c, r + 4 * s)
    ref_patch = window(raw0, c, c, b)
    before = similarity(window(im, c, c, b), ref_patch)
    after = similarity(window(out, c, c, b), ref_patch)
    record.update(patch_before=round(before, 4), patch_after=round(after, 4))
    if before < 0.54 or after < before - 0.005 or (native and after < before + 0.006):
        return stop("appearance_guard")
    if native:
        # The donor alone is not a validation set. Reject a deterioration
        # across the other viewpoints at a common spatial scale.
        b = min(c - 3 * s, 17 * s)

        def pooled(img):
            search = window(img, c, c, b + 3 * s)
            values = [
                cv.matchTemplate(search, window(ref, 60 * s, 60 * s, b), cv.TM_CCOEFF_NORMED).max()
                for a, (ref, _, _) in views
                if a["i"] != owner
            ]
            return float(np.median(values))

        if pooled(out) < pooled(im) - 0.025:
            return stop("cross_view_guard")
    if strict[core].mean() < mask[core].mean() - 0.02:
        return stop("coverage_guard")
    if (mask & ~strict & (rad < 1.1)).sum() > 0.14 * r * r:
        return stop("contour_guard")
    if np.any(strict & ~inside(z, scene.near, scene.far)):
        raise ValueError("Mask outside depth band")
    if not scene.accept(t, sl, delta, im, out):
        return stop("neighbour_guard")
    for dest, val in [(im, out), (depth, z), (source, src), (mask, strict), (overlay, extra)]:
        dest[delta] = val[delta]
    locked[sl][delta] = True
    events[sl][delta] = 1
    events[sl][edge & delta] = 2
    events[sl][estimated & delta] = 3
    events[sl][trim & delta] = 4
    scene.provenance[sl][donor_mask & delta] = owner + 1
    scene.provenance[sl][projected & delta] = donor[projected & delta] + 1
    scene.provenance[sl][estimated & delta] = 0
    record.update(
        decision="accepted",
        method="cluster" if paired else "native" if native else "edge",
        changed=int(delta.sum()),
        native=int((donor_mask & delta).sum()),
        projected=int((projected & delta).sum()),
        estimated=int((estimated & delta).sum()),
        trimmed=int((trim & delta).sum()),
    )
    if native:
        record["ratio_out"] = ratio(coord, core)
    return record
