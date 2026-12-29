"""在仓库根目录直接执行 python learn.py。可在 PyCharm 给标有“断点”的行打断点。"""

import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rowguard.demo import fixture
from rowguard.io_utils import read
from rowguard.pipeline import run
from rowguard.stitch import seam, stitch


def try_seam():
    print("【实验 1】每行最便宜的位置能直接连成缝吗？")
    # 左上角很便宜，但下一行直接去第 4 列违反了相邻行只能偏移一格的限制。
    cost = np.array(
        [[0, 9, 2, 4, 7], [9, 9, 6, 1, 0], [9, 9, 9, 1, 5], [9, 9, 0, 6, 8]], dtype=np.float32
    )
    path = seam(cost)  # 断点 1，单步进入 seam，观察 energy 和 parents。
    print("逐行最低列号", cost.argmin(axis=1).tolist())
    print("连续接缝列号", path.tolist())
    for row, x in zip(cost, path):
        print(" ".join(f"[{v:.0f}]" if j == x else f" {v:.0f} " for j, v in enumerate(row)))
    total = cost[np.arange(len(path)), path].sum() + 0.8 * np.abs(np.diff(path)).sum()
    print(f"含斜走代价的总价为 {total:.1f}。试着把第一行第 2 列改成 20 再运行。\n")


def follow(doc, root):
    print("【实验 2】同一颗果实为什么有五个 x？所有行列号从 0 开始。")
    track = doc["tracks"][0]
    offset = 204 - track["x"]  # 从果心向左 11 个像素
    print("帧号   起点   帧内果心   长图果心   帧内采样列   深度(mm)")
    for a in track["obs"]:
        f = doc["frames"][a["i"]]
        origin, x = f["origin"], a["x"]
        z = read(root / f["depth"])[a["y"], x + offset]  # 断点 2，比较第 2 号帧与邻帧。
        print(f"{a['i']:4} {origin:6} {x:9} {origin+x:10} {x+offset:11} {z:10}")
    print("按 strip.json 实际拼接，核对颜色坐标有没有错位。")
    out = root / "strip-result"
    result = stitch(root / "strip.json", out)
    np.testing.assert_array_equal(read(out / "panorama.png"), read(root / "base.png"))
    print(f"底图颜色逐像素一致。自动关联得到 {len(result['tracks'])} 条候选轨迹。")
    for t in result["tracks"]:
        frames = [a["i"] for a in t["obs"]]
        print(f"  {t['id']}  果心 ({t['x']}, {t['y']})  观测帧 {frames}")
    print("底图有 4 颗果。请找找有没有两条轨迹落在同一个位置。")
    print("下面独立使用已知轨迹和人为缺口，隔离检测及选缝对实验的影响。\n")


def trial(file, label, far=1200, views=5, source=True):
    # 每次从相同的原始输入开始，一次只改变一个条件。
    doc = json.loads(file.read_text(encoding="utf8"))
    if views == 2:
        doc["tracks"][0]["obs"] = doc["tracks"][0]["obs"][1:3]
    if not source:
        for frame in doc["frames"]:
            frame.pop("source")
    cfg = file.with_name("trial.json")
    cfg.write_text(json.dumps(doc), encoding="utf8")
    out = file.parent / label
    with redirect_stdout(io.StringIO()):
        run(cfg, out, far=far)  # 断点 3，进入 pipeline.run → engine.process → votes。
    with (out / "audit.csv").open(encoding="utf8", newline="") as fp:
        row = next(csv.DictReader(fp))

    def pixel(name):
        return int(read(out / (name + ".png"))[82, 204])

    # 深度图可能仍保存背景值，判断是否进入前景要同时看 mask。
    print(f"{label}  {row['decision']}  整块投影 {row['projected']} px")
    print(
        f"  (204,82) 深度 {pixel('depth')} mm，前景 {bool(pixel('mask'))}，"
        f"事件码 {pixel('events')}，供体编码 {pixel('donor')}"
    )
    return row


def main():
    try_seam()
    with TemporaryDirectory() as tmp:
        file = fixture(Path(tmp) / "case")
        follow(json.loads(file.read_text(encoding="utf8")), file.parent)
        print("【实验 3】同一个 7×7 缺口，哪些条件会让程序拒绝修复？")
        trial(file, "五帧齐全")
        trial(file, "只留主帧和另一帧", views=2)
        trial(file, "不提供原帧来源码", source=False)
        trial(file, "上限收紧到650毫米", far=650)
        print("供体编码 0 表示未记录单一供体，非零值减 1 才是帧号。")
        print("练习中把最后一组的 650 改成 672，先猜结果，再运行核对。")


if __name__ == "__main__":
    main()
