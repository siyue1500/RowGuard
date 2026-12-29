"""Baseline strip stitching for overlapping, rectified horizontal captures."""

import json, os
from pathlib import Path
import numpy as np
import cv2 as cv
from .io_utils import planes, write, inside
from .detect import peaks, compact


def fruit_candidates(rgb, depth, near, far):
    """Check the outer annulus as well as the small colour peak.

    A bright cable can be wide enough to pass a distance-transform
    threshold, but lacks a compact, illuminated interior.
    """
    # 第一关用颜色和深度找峰，第二关看峰的内部和外圈，减少把亮杆件当作果实的机会。
    pad = 36
    padded = cv.copyMakeBorder(rgb, pad, pad, pad, pad, cv.BORDER_CONSTANT)
    for x, y, r, z, patch in peaks(rgb, depth, near, far):
        if r < 6:
            continue
        chip = padded[y : y + 2 * pad + 1, x : x + 2 * pad + 1]
        if compact(chip, r, 1):
            yield x, y, r, z, patch


def seam(cost):
    """8-connected top-to-bottom minimum cost path, O(width) score memory."""
    # 输入是重叠区 H×W 代价表，越小越适合切开。返回 H 个列号，每行恰有一个切点。
    h, w = cost.shape
    # energy 只保存一行累计代价，但回溯要用整张 parents 表，所以总空间仍是 O(H×W)。
    parents = np.zeros((h, w), np.int8)
    energy = cost[0].astype("f")
    for y in range(1, h):
        # 边界外代价设为无穷，防止第一列误接到最后一列。上一行可以从正上、左上、右上到达。
        p = np.pad(energy, (1, 1), constant_values=np.inf)
        # 斜走多付 0.8，抑制锯齿。三项顺序必须和下面的 [0,-1,1] 一致。
        choices = np.stack((p[1:-1], p[:-2] + 0.8, p[2:] + 0.8))
        choice = np.argmin(choices, axis=0)
        parents[y] = np.array([0, -1, 1], np.int8)[choice]
        # 关键在“累计”。到这一格的最低总价 = 本格代价 + 到它的最便宜前驱代价。
        energy = cost[y] + np.min(choices, axis=0)
    path = np.empty(h, np.int32)
    # 在最后一行找总价最低的终点，再倒着查父列。逐行独立选最小值可能造成跳变。
    path[-1] = energy.argmin()
    for y in range(h - 1, 0, -1):
        path[y - 1] = path[y] + parents[y, path[y]]
    return path


def route(left, right, z1, z2, near, far):
    h, w = z1.shape
    # 先比较两张照片的颜色。同一位置若一边是前景、一边是背景，换图时更容易露出断口。
    diff = cv.absdiff(left, right).mean(axis=2).astype("f")
    valid = inside(z1, near, far) & inside(z2, near, far)
    cost = diff + 20 * np.logical_xor(inside(z1, near, far), inside(z2, near, far))
    # 仅两边都在深度带才比较毫米差。先转有符号整数，避免 uint16 做小减大后回绕。
    cost += np.minimum(50, np.abs(z1.astype("i") - z2) / 4) * valid
    # Favours a central seam and discourages cuts through saturated foreground.
    for im, z in ((left, z1), (right, z2)):
        b, g, r = cv.split(im)
        warm = (r > 1.24 * g) & (r > 85)
        lime = (g > 100) & (r > 0.72 * g) & (b < 0.63 * g)
        # 对疑似红果和黄绿果加代价，并向外留一点边。软惩罚不能保证每颗果实只出现一次。
        cost += 120 * cv.dilate(
            np.uint8((warm | lime) & inside(z, near, far)), np.ones((5, 5), "uint8")
        )
    cost += 18 * np.abs(np.linspace(-1, 1, w, dtype="f"))
    return seam(cost.astype("f"))


def associate(detections):
    """Link adjacent detections with mutual nearest, unambiguous matches."""
    # 基础 stitch 按空间顺序连接相邻视图。没有跨过漏检帧的边，也没有全序列最小费用匹配。
    active = []
    ended = []
    for cur in detections:
        pairs = []
        for i, path in enumerate(active):
            a, p = path[-1]
            for j, (b, q) in enumerate(cur):
                # 用长图坐标 gx 比较位置。同一颗果子在不同帧的局部 x 可能相差几十像素。
                dev = np.hypot(a["gx"] - b["gx"], a["y"] - b["y"])
                if dev > 1.15 * min(a["r"], b["r"]) or abs(a["z"] - b["z"]) > 100:
                    continue
                # 让小模板在大模板里稍微滑动，容忍配准误差。相似度越高，候选连接的代价越低。
                sim = float(cv.matchTemplate(p, q[3:-3, 3:-3], cv.TM_CCOEFF_NORMED).max())
                if sim > 0.79:
                    pairs.append((dev + 25 * (1 - sim), i, j))
        prev = {}
        nxt = {}
        for cost, i, j in pairs:
            # 同一个起点或终点都算竞争者。只有两端都明显偏好这条边才连接，否则宁可断开。
            rivals = [v for v, k, l in pairs if (k == i or l == j) and (k, l) != (i, j)]
            if rivals and min(rivals) < cost + 1.5:
                continue
            prev[i] = j
            nxt[j] = i
        # 没接上的旧轨迹在此结束。当前未匹配的检测会开启新轨迹，最终滤掉仅见一次的候选。
        ended.extend(path for i, path in enumerate(active) if i not in prev)
        active = [(active[nxt[j]] if j in nxt else []) + [pair] for j, pair in enumerate(cur)]
    return [[a for a, p in path] for path in ended + active if len(path) >= 2]


def stitch(file, out, near=0, far=1200):
    file = Path(file)
    out = Path(out)
    if not 0 <= near < far <= 65535:
        raise ValueError("Invalid depth range")
    doc = json.loads(file.read_text(encoding="utf-8-sig"))
    frames = doc["frames"]
    s = doc.get("scale", 1)
    if not frames or not isinstance(s, int) or s < 1:
        raise ValueError("Need frames and positive integer scale")
    # 要求调用者提供已校正帧的水平起点。不在这里从任意相机运动中估算位姿。
    offsets = [a["origin"] for a in frames]
    if not all(isinstance(x, int) for x in offsets):
        raise ValueError("Origins are integer pixels")
    direction = np.diff(offsets)
    if not (np.all(direction > 0) or np.all(direction < 0)):
        raise ValueError("Expected monotone distinct origins")
    # 把最左起点归零。例子里 origin=80，帧内 x=135，所以长图 X=80+135=215。
    start = min(offsets)
    positions = [x - start for x in offsets]
    detections = []
    public = []
    # 按左到右拼接，i 仍是原始帧号。相机向左走时，处理顺序会与拍摄顺序相反。
    for i, a in sorted(enumerate(frames), key=lambda e: e[1]["origin"]):
        im, z, src = planes(file.parent, a)
        x = positions[i]
        if not detections:
            h, w = z.shape
            if max(h, w) >= 32767 or max(positions) + w > 65500:
                raise ValueError("Split the sequence into shorter, JPEG-compatible strips")
            shape = (h, max(positions) + w)
            rgb = np.zeros((*shape, 3), "uint8")
            depth = np.zeros(shape, "uint16")
            source = np.zeros(shape, "uint8")
            # owner[y,x] 记录颜色取自哪张照片。source[y,x] 记录深度来源类型，两者不能混用。
            owner = np.zeros(shape, "int32")
            end = 0
        if z.shape != (h, w):
            raise ValueError("Frame size mismatch")
        if detections and x >= end:
            raise ValueError("Frames must overlap")
        # Limit the search to the interval between camera centres. A later
        # seam cannot reverse a previous one on densely sampled sequences.
        if detections:
            left = max(x, end - w // 2)
            right = min(end, x + (w + 1) // 2)
            # region 是长图切片，local 是新照片中同一段。route 给局部列号，加 left 才能写回长图。
            region = np.s_[:, left:right]
            local = np.s_[:, left - x : right - x]
            path = left + route(rgb[region], im[local], depth[region], z[local], near, far)
        else:
            path = np.zeros(h, int)
        # 广播 (1,W) 与 (H,1) 得到 H×W 开关。切点及其右边取新帧，左边保留已有像素。
        take = np.arange(x, x + w)[None, :] >= path[:, None]
        # 颜色、深度、来源同步选边。这里不平均两张照片，能避免错位轮廓叠成重影。
        for dest, value in ((rgb, im), (depth, z), (source, src)):
            dest[:, x : x + w][take] = value[take]
        owner[:, x : x + w][take] = i
        end = x + w
        # 只有检测分支可以缩小。上面写入的长图仍按原始像素取样，深度缩小时也用最近邻。
        low = cv.resize(im, (w // s, h // s), interpolation=cv.INTER_AREA) if s > 1 else im
        lz = cv.resize(z, (w // s, h // s), interpolation=cv.INTER_NEAREST) if s > 1 else z
        detections.append(
            [
                (
                    dict(
                        i=i,
                        x=u * s,
                        y=v * s,
                        r=r * s,
                        z=d,
                        # gx 供跨帧比较，x 供回原照片裁块。q 越高，观测越靠近画面中心。
                        gx=x + u * s,
                        q=round(1 - abs(u * s - w / 2) / w, 4),
                    ),
                    patch,
                )
                for u, v, r, d, patch in fruit_candidates(low, lz, near, far)
            ]
        )
    for obs in associate(detections):
        # 用多帧中位数估计果心，减弱单个异常值影响。这里没有使用过线时刻插值。
        gx = int(np.median([a["gx"] for a in obs]))
        gy = int(np.median([a["y"] for a in obs]))
        radius = int(np.median([a["r"] for a in obs]))
        roi = owner[max(0, gy - radius) : gy + radius + 1, max(0, gx - radius) : gx + radius + 1]
        # 检查果心附近的方形窗口是否横跨多个来源。split 是疑点，窗口内可能只是背景换了帧。
        split = len(np.unique(roi)) > 1
        public.append(
            dict(
                id=f"track-{len(public)+1}",
                x=gx,
                y=gy,
                state="split" if split else "unresolved",
                obs=obs,
                stable=len(obs) >= 3,
            )
        )
    # 下个阶段从输出目录读 input.json，所以要把原始照片路径改写成相对新目录的路径。
    for i, frame in enumerate(frames):
        for k in ("rgb", "depth", "source"):
            if k in frame:
                frame[k] = Path(os.path.relpath(file.parent / frame[k], out)).as_posix()
        frame["origin"] = positions[i]
    out.mkdir(parents=True, exist_ok=True)
    write(out / "panorama.png", rgb)
    write(out / "z.png", depth)
    write(out / "source.png", source)
    # 只把预览的范围外像素涂黑。panorama.png 与 z.png 仍保留完整底图供复核。
    mask = inside(depth, near, far)
    preview = rgb.copy()
    preview[~mask] = 0
    write(out / "foreground.jpg", preview)
    manifest = dict(
        version=1,
        sharpen=False,
        reference_mm=doc.get("reference_mm", 800),
        scale=s,
        panorama=dict(rgb="panorama.png", depth="z.png", source="source.png"),
        frames=frames,
        tracks=public,
    )
    (out / "input.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest
