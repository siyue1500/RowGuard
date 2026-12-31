"""Score preserved YOLO detections on independently annotated full frames."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .comparison.matching import aligned, box_iou
from .fruit_count import GROUPS
from .io_utils import read, table


def score(labels, predictions, ignore=()):
    """先匹配明确标注，再处理不确定区域。已匹配果实上的重复框仍然计错。"""
    matched = aligned(labels, predictions, threshold=0.50)
    extra = set(range(len(predictions))) - set(matched.values())
    overlap = box_iou(labels, predictions)
    duplicates = {j for j in extra if any(overlap[i, j] >= 0.50 for i in matched)}
    uncertain = box_iou(ignore, predictions)
    ignored = {j for j in extra - duplicates if (uncertain[:, j] >= 0.25).any()}
    return dict(
        tp=len(matched),
        fn=len(labels) - len(matched),
        fp=len(extra) - len(ignored),
        duplicates=len(duplicates),
        ignored=len(ignored),
    )


def load_labels(path):
    boxes = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        if not (cls == 0 and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"Expected single-class normalized YOLO labels in {path}")
        boxes.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
    return boxes


def evaluate(counts, validation):
    """Match group and local frame index, then verify the decoded image against the cache."""
    caches = {}
    seen = set()
    results = []
    for label in sorted((validation / "labels").glob("*.txt")):
        group, _, index = label.stem.rpartition("_")
        if group not in GROUPS or not index.isdigit() or (group, int(index)) in seen:
            raise ValueError(f"Invalid or duplicate frame name: {label.name}")
        seen.add((group, int(index)))
        if group not in caches:
            cache = json.loads((counts / group / "detections.json").read_text(encoding="utf-8-sig"))
            if cache["format"] != "rowguard.boxes.v1" or cache["group"] != group:
                raise ValueError(f"Unexpected prediction cache for {group}")
            caches[group] = cache
        cache = caches[group]
        frame = cache["frames"][int(index)]
        image = read(validation / "images" / (label.stem + ".png"))
        h, w = image.shape[:2]
        if (
            frame["index"] != int(index)
            or (h, w) != (frame["height"], frame["width"])
            or hashlib.sha256(image.tobytes()).hexdigest() != frame["bgr_sha256"]
        ):
            raise ValueError(f"Validation image does not match prediction: {label.stem}")
        suppressed = (
            {p["small"] for p in frame["pairs"]} if cache["settings"]["suppress_nested"] else set()
        )
        boxes = [
            [x / w, y / h, r / w, b / h]
            for j, (x, y, r, b, _) in enumerate(frame["boxes"])
            if j not in suppressed
        ]
        skip = validation / "ignore" / label.name
        metrics = score(load_labels(label), boxes, load_labels(skip) if skip.exists() else [])
        results.append(dict(name=label.stem, **metrics))
    if not results:
        raise ValueError("No validation labels found")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path, help="Folder with GROUP/detections.json")
    parser.add_argument(
        "validation", type=Path, help="Folder with images/, labels/ and optional ignore/"
    )
    parser.add_argument("--out", type=Path, required=True, help="New per-image CSV")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Choose a new output CSV")
    try:
        rows = evaluate(args.counts, args.validation)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table(args.out, list(rows[0]), rows)
    except (OSError, KeyError, IndexError, ValueError) as exc:
        parser.error(str(exc))
    totals = Counter()
    for row in rows:
        totals.update({k: v for k, v in row.items() if k != "name"})
    print(json.dumps(dict(images=len(rows), **totals)))


if __name__ == "__main__":
    main()
