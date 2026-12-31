"""Audit detections before mask extraction. Never use a box index as a track ID."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from .io_utils import table, write


@dataclass(frozen=True)
class NestedRule:
    """Defaults for the greenhouse run. Compare on the same two-decimal grid as its viewer."""

    coverage: float = 0.86
    area_ratio: float = 0.68
    small_max: float = 0.50
    large_min: float = 0.65
    score_ratio: float = 0.60

    def __post_init__(self):
        if any(type(v) not in (int, float) or not 0 < v <= 1 for v in asdict(self).values()):
            raise ValueError("Nested rule values must be in (0, 1]")
        if self.small_max > self.large_min:
            raise ValueError("Small and large score bands must not overlap")


def nested_pairs(boxes, rule=NestedRule()):
    """Map local small-box index to its most confident enclosing owner and coverage."""
    # 保留原始精度供轮廓和轨迹使用。仅复刻旧复核页的判定精度，避免阈值附近决策漂移。
    grid = [tuple(round(v, 2) for v in box) for box in boxes]
    owners = sorted(
        (i for i, b in enumerate(grid) if b[4] >= rule.large_min), key=lambda i: (-grid[i][4], i)
    )
    pairs = {}
    for j, (x, y, r, b, score) in enumerate(grid):
        if score >= rule.small_max or r <= x or b <= y:
            continue
        area = (r - x) * (b - y)
        for i in owners:
            l, t, u, v, q = grid[i]
            if score > rule.score_ratio * q or area >= rule.area_ratio * (u - l) * (v - t):
                continue
            # IoA 用小框面积作分母，避免常规 IoU 漏掉嵌在果面中的局部框。
            coverage = max(0, min(u, r) - max(x, l)) * max(0, min(v, b) - max(y, t)) / area
            if coverage >= rule.coverage:
                pairs[j] = (i, coverage)
                break
    return pairs


def valid_boxes(rows, width, height):
    if not isinstance(rows, list):
        raise ValueError("Expected a list of fruit boxes")
    for row in rows:
        if (
            not isinstance(row, (list, tuple))
            or len(row) != 5
            or not all(type(n) in (int, float) and isfinite(n) for n in row)
        ):
            raise ValueError("Expected five finite numbers in each detection")
        x, y, r, b, s = row
        if not (0 <= x < r <= width and 0 <= y < b <= height and 0 < s <= 1):
            raise ValueError("Invalid tomato detection geometry or score")
    return rows


class BoxSource:
    """One inference backend or a prior raw cache, with isolated state per camera."""

    kind = "yolo"

    def __init__(self, model=None, *, replay=None, suppress=False, rule=NestedRule(), review=False):
        if (model is None) == (replay is None):
            raise ValueError("Select one box source")
        self.model = model
        self.replay = Path(replay) if replay is not None else None
        self.suppress = suppress
        self.rule = rule
        self.review = review

    def for_group(self, group, n, folder):
        return FrameBoxes(self, group, n, folder)


class FrameBoxes:
    """Raw post-NMS boxes are always saved, including suppressed proposals and empty frames."""

    kind = "yolo"

    def __init__(self, source, group, n, folder):
        self.source = source
        self.folder = folder
        self.group = group
        self.n = n
        self.frames = []
        self.cache = None
        if source.replay is not None:
            p = source.replay / group / "detections.json"
            data = json.loads(p.read_text("utf-8-sig"))
            if (
                not isinstance(data, dict)
                or data.get("format") != "rowguard.boxes.v1"
                or data.get("group") != group
                or not isinstance(data.get("frames"), list)
                or len(data["frames"]) != n
                or not isinstance(data.get("model"), dict)
            ):
                raise ValueError(f"Invalid detection cache or wrong group/frame count: {p}")
            self.cache = data["frames"]
            self.model_config = data["model"]
        else:
            self.model_config = source.model.config
        self.config = dict(self.model_config)
        self.config.update(
            replay=self.cache is not None,
            suppress_nested=source.suppress,
            rule=asdict(source.rule),
            frame_review=source.review,
        )
        folder.mkdir(parents=True, exist_ok=True)
        if source.review:
            (folder / "frames").mkdir()

    def __call__(self, bgr):
        i = len(self.frames)
        h, w = bgr.shape[:2]
        digest = sha256(bgr.tobytes()).hexdigest()
        identity = dict(index=i, width=w, height=h, bgr_sha256=digest)
        if self.cache is None:
            rows = self.source.model(bgr)
        else:
            entry = self.cache[i]
            if not isinstance(entry, dict) or any(entry.get(k) != v for k, v in identity.items()):
                raise ValueError(f"Detection cache does not match {self.group} frame {i}")
            rows = entry.get("boxes")
        rows = valid_boxes(rows, w, h)
        pairs = nested_pairs(rows, self.source.rule)
        self.frames.append(
            dict(
                **identity,
                boxes=rows,
                pairs=[
                    dict(small=j, owner=owner, coverage=round(ioa, 5))
                    for j, (owner, ioa) in pairs.items()
                ],
            )
        )
        if self.source.review:
            write(self.folder / "frames" / f"{i}.jpg", bgr)
        return [
            dict(x1=x, y1=y, x2=r, y2=b, score=s, box_index=j)
            for j, (x, y, r, b, s) in enumerate(rows)
            if not self.source.suppress or j not in pairs
        ]

    def export(self, tracks):
        if len(self.frames) != self.n:
            raise ValueError("Incomplete detection sequence")
        doc = dict(
            format="rowguard.boxes.v1",
            group=self.group,
            model=self.model_config,
            settings=self.config,
            frames=self.frames,
        )
        (self.folder / "detections.json").write_text(
            json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
            encoding="utf8",
        )
        # 通过 (组、帧、局部框号) 串起检测和最终轨迹。无轨迹的原始框也必须可查。
        links = {
            (node["frame"], node["box_index"]): track for track in tracks for node in track["path"]
        }
        rows = []
        nested = 0
        for frame in self.frames:
            i = frame["index"]
            pairs = {pair["small"]: pair for pair in frame["pairs"]}
            nested += len(pairs)
            for j, box in enumerate(frame["boxes"]):
                track = links.get((i, j), {})
                pair = pairs.get(j, {})
                removed = self.source.suppress and j in pairs
                status = track.get("status", "suppressed" if removed else "no_observation")
                rows.append(
                    dict(
                        frame=i,
                        box_index=j,
                        x1=box[0],
                        y1=box[1],
                        x2=box[2],
                        y2=box[3],
                        score=box[4],
                        owner=pair.get("owner"),
                        coverage=pair.get("coverage"),
                        status=status,
                        track=track.get("id"),
                        color=track.get("color"),
                    )
                )
        fields = "frame box_index x1 y1 x2 y2 score owner coverage status track color".split()
        table(self.folder / "boxes.csv", fields, rows)
        if self.source.review:
            from .fruit_viewer import write_viewer

            write_viewer(self.folder, self.group, self.frames, rows, self.source.suppress, tracks)
        return dict(
            raw=len(rows),
            nested=nested,
            suppressed=nested if self.source.suppress else 0,
            retained=len(rows) - (nested if self.source.suppress else 0),
        )
