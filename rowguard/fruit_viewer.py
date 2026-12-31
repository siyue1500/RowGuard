"""Render an offline per-group viewer. No absolute camera paths in the exported HTML."""

import json
from pathlib import Path


def write_viewer(folder, group, frames, rows, suppress, tracks):
    # frames.html 的序列布局依次为原图 xyxy、分数、上级框号、状态和轨迹编号。
    items = [[] for _ in frames]
    for row in rows:
        items[row["frame"]].append(
            [
                *(round(row[k], 2) for k in ("x1", "y1", "x2", "y2", "score")),
                row["owner"],
                row["status"],
                row["track"],
            ]
        )
    info = {t["id"]: [t["reason"], t["color"], t["depth_mm"], t["depth_basis"]] for t in tracks}
    data = dict(group=group, suppress=suppress, frames=items, tracks=info)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("fruit_viewer.html").read_text("utf8")
    (folder / "frames.html").write_text(
        template.replace("__DATA__", payload.replace("<", "\\u003c")), encoding="utf8"
    )
