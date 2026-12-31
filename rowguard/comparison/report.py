"""Generate offline overlays from counted tracks or per-frame candidate boxes."""

import json
from pathlib import Path
from ..io_utils import write


def marker(p, peer=None):
    box = [int(p[k]) for k in ("x0", "y0", "x1", "y1")] if "x0" in p else None
    return dict(
        id=p["id"].split("-")[-1],
        x=float(p["x"]),
        y=float(p["y"]),
        r=float(p["r"]),
        box=box,
        paired=bool(peer),
        counted=p["status"] == "counted",
    )


def export(folder, group, kind, views):
    """Write lossless viewing tiles *after* detection. Never add these to source control."""
    directory = folder / group
    directory.mkdir(parents=True, exist_ok=True)
    pages = []
    for i, (rgb, left, right, pairs) in enumerate(views):
        others = set(pairs.values())
        h, w = rgb.shape[:2]
        for j, x in enumerate(range(0, w, 1024)):
            write(directory / f"{i}-{j}.png", rgb[:, x : x + 1024])
        pages.append(
            dict(
                w=w,
                h=h,
                A=[marker(p, p["id"] in pairs) for p in left],
                B=[marker(p, p["id"] in others) for p in right],
            )
        )
    payload = json.dumps(dict(group=group, kind=kind, pages=pages), allow_nan=False).replace(
        "</", "<\\/"
    )
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    (directory / "index.html").write_text(template.replace("__REPORT__", payload), encoding="utf8")
