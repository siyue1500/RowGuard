"""End-to-end inventory tests. All scenes are created inside a temporary folder."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
import cv2 as cv

from importlib.util import find_spec

if find_spec("scipy") is None:
    raise unittest.SkipTest("Install the count extra for these tests")

from rowguard.fruit_association import associate, core_depth, guard_fragments, decide, poses, COLORS
from rowguard.fruit_count import count_all
from rowguard.fruit_onnx import decode
from rowguard.io_utils import write
from count_tomatoes import main


class ScanlineInventoryTest(unittest.TestCase):
    def test_six_trusses_with_three_fruit_each(self):
        # 串联公开的五帧拼接演示和计数，检查分割时细茎是否被切成一排假青果。
        from importlib.util import find_spec

        if find_spec("numba") is None:
            self.skipTest("Install the scanline extra for the end-to-end example")
        from rowguard.scanline_demo import fixture
        from rowguard.scanline import scanline

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            strip = fixture(folder / "frames")
            scanline(strip, folder / "rows" / "left", 0, 1200, 1.12)
            (summary,) = count_all(folder / "rows", folder / "out", groups=["left"])
            self.assertEqual(summary["counts"]["green"], 0)
            self.assertEqual(summary["total"], 6 * 3)
            self.assertTrue(summary["annotated"])


def scene(folder, scale=1, n=4):
    reg = folder / "registered"
    reg.mkdir(parents=True)
    s = scale
    origins = [150, 120, 90, 90, 60, 30, 0]
    frames = []
    colors = [(26, 41, 221), (18, 119, 239), (20, 218, 236), (42, 190, 92)]
    fruit = [(190 + 30 * i, 45 + 64 * i, c, 800) for i, c in enumerate(colors[:n])]
    # 同色的后排果实应被深度门限排除。
    fruit.append((224, 300, colors[0], 1670))
    pano = np.full((340 * s, 470 * s, 3), (12, 16, 12), np.uint8)
    for x, y, c, mm in fruit:
        cv.circle(pano, (x * s, y * s), 15 * s, c, -1)
    write(reg / "pano.png", pano)
    for i, o in enumerate(origins):
        rgb = pano[:, o * s : (o + 320) * s].copy()
        depth = np.full(rgb.shape[:2], 1900, np.uint16)
        for x, y, c, mm in fruit:
            cv.circle(depth, ((x - o) * s, y * s), 15 * s, mm, -1)
            cv.circle(rgb, ((x - o - 4) * s, (y - 4) * s), 3 * s, (240, 241, 247), -1)
        if i == 2:  # one missed detection in a repeated view
            rgb[24 * s : 64 * s, 75 * s : 124 * s] = 0
        entry = {"origin": o * s}
        for k, a in [("rgb", rgb), ("depth", depth), ("source", np.ones_like(depth, dtype="u1"))]:
            entry[k] = f"{k}{i}.png"
            write(reg / entry[k], a)
        frames.append(entry)
    doc = dict(version=1, scale=s, frames=frames, panorama=dict(rgb="pano.png"))
    (reg / "input.json").write_text(json.dumps(doc), encoding="utf8")


def node(i, x, origin, y=40, depth=800, seed=None):
    return dict(
        frame=i,
        x=x,
        y=y,
        origin=origin,
        quality=0.88,
        r=15,
        depth_mm=depth,
        direct=bool(depth),
        seed=seed,
        tone=[29, 50, 218],
        votes={c: float(c == "red") for c in COLORS},
    )


class CountCases(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "合成"
        self.out = Path(tmp.name) / "results"

    def test_three_independent_groups(self):
        scene(self.root / "left")
        scene(self.root / "right", n=2)
        scene(self.root / "left_4k", scale=3, n=3)
        cal = {"left": dict(width=320, height=340, fx=600, fy=600, density_g_cm3=0.98)}
        with redirect_stdout(io.StringIO()):
            reports = count_all(self.root, self.out, calibration=cal)
        self.assertEqual([g["total"] for g in reports], [4, 2, 3])
        self.assertEqual(reports[0]["counts"], dict(dict.fromkeys(COLORS, 1), unknown=0))
        self.assertEqual(reports[0]["weighed"], 4)
        self.assertIsNone(reports[1]["weight_g"])
        self.assertIsNone(reports[2]["volume_cm3"])
        self.assertTrue(all(g["excluded"] == 1 for g in reports))
        self.assertTrue((self.out / "report.html").is_file())
        with (self.out / "summary.csv").open(encoding="utf-8-sig") as inp:
            self.assertEqual(
                [r["group"] for r in csv.DictReader(inp)], ["left", "right", "left_4k"]
            )
        for g in reports:
            p = self.out / g["group"]
            self.assertTrue((p / "annotated.jpg").is_file())
            self.assertTrue(all((self.out / f["thumb"]).is_file() for f in g["fruits"]))
            with (p / "observations.csv").open(encoding="utf-8-sig") as inp:
                keys = [(t["id"], t["frame"]) for t in csv.DictReader(inp)]
                self.assertEqual(len(keys), len(set(keys)))
        with self.assertRaises(ValueError):
            count_all(self.root, self.out)

    def test_registered_crop_excludes_fruit_below_panorama(self):
        scene(self.root / "left")
        manifest = self.root / "left/registered/input.json"
        doc = json.loads(manifest.read_text(encoding="utf8"))
        doc["panorama_height"] = 140
        manifest.write_text(json.dumps(doc), encoding="utf8")
        with redirect_stdout(io.StringIO()):
            (result,) = count_all(self.root, self.out, groups=["left"])
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["height"], 340)
        self.assertEqual(result["panorama_height"], 140)
        self.assertTrue(all(obj["y"] < 140 for obj in result["fruits"]))

    def test_cli_and_band(self):
        scene(self.root / "left")
        with redirect_stdout(io.StringIO()):
            main([str(self.root), "--groups", "left", "--out", str(self.out), "--far-mm", "750"])
        data = json.loads((self.out / "left" / "summary.json").read_text(encoding="utf8"))
        self.assertEqual(data["total"], 0)
        self.assertEqual(data["excluded"], 5)
        self.assertIsNone(data["weight_g"])

    def test_group_reference_and_explicit_override(self):
        scene(self.root / "left")
        scene(self.root / "right")
        manifest = self.root / "right" / "registered" / "input.json"
        doc = json.loads(manifest.read_text(encoding="utf8"))
        doc["reference_mm"] = 940.5
        manifest.write_text(json.dumps(doc), encoding="utf8")
        with redirect_stdout(io.StringIO()):
            reports = count_all(self.root, self.out, groups=["left", "right"])
            self.assertEqual([g["reference_mm"] for g in reports], [800, 940.5])
            override = self.out.parent / "override"
            main(
                [
                    str(self.root),
                    "--groups",
                    "right",
                    "--out",
                    str(override),
                    "--reference-mm",
                    "900",
                ]
            )
            summary = json.loads((override / "right" / "summary.json").read_text(encoding="utf8"))
            self.assertEqual(summary["reference_mm"], 900)
            for i, invalid in enumerate((0, True, "950", -1, 65536, None)):
                with (
                    self.subTest(invalid=invalid),
                    self.assertRaisesRegex(ValueError, "reference_mm"),
                ):
                    doc["reference_mm"] = invalid
                    manifest.write_text(json.dumps(doc), encoding="utf8")
                    count_all(self.root, self.out.parent / f"invalid-{i}", groups=["right"])

    def test_mismatched_preview_never_silently_loses_centres(self):
        scene(self.root / "left")
        # 仅最后一颗在底图范围以外。不能误把只剩三个编号的图片当作完整结果。
        write(self.root / "left" / "registered" / "pano.png", np.zeros((340, 270, 3), "u1"))
        with self.assertWarnsRegex(RuntimeWarning, "1/4 counted"), redirect_stdout(io.StringIO()):
            (result,) = count_all(self.root, self.out, groups=["left"])
        self.assertEqual(result["total"], 4)
        self.assertEqual(result["detector"], "opencv")
        self.assertEqual(result["detector_config"], {})
        self.assertTrue(all(f["detector_score"] is None for f in result["fruits"]))
        folder = self.out / "left"
        summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
        self.assertFalse(summary["annotated"])
        self.assertIn("1/4 counted", summary["annotation_warning"])
        self.assertFalse((folder / "annotated.jpg").exists())
        for path in [folder / "fruits.csv", self.out / "report.html", self.out / "summary.csv"]:
            self.assertTrue(path.is_file())

    def test_external_score_independent_of_contour_quality(self):
        from rowguard.demo import fixture

        manifest = fixture(self.root / "left" / "registered")
        frames = json.loads(manifest.read_text(encoding="utf8"))["frames"]
        qualities = []
        for score in (0.4, 0.9):
            origins = iter(f["origin"] for f in frames)

            def detector(rgb):
                origin = next(origins)
                return [
                    dict(x1=x - origin - 17, y1=y - 17, x2=x - origin + 18, y2=y + 18, score=score)
                    for x, y in [(100, 80), (215, 82), (280, 93), (365, 63)]
                    if 17 <= x - origin < rgb.shape[1] - 17
                ]

            detector.config = {"threshold": 0.25}
            dest = self.out / str(score)
            with redirect_stdout(io.StringIO()):
                (result,) = count_all(self.root, dest, groups=["left"], detector=detector)
            self.assertEqual(result["detector"], "custom")
            self.assertEqual(result["detector_config"], detector.config)
            self.assertEqual((result["total"], result["review"]), (4, 0))
            qualities.append([f["quality"] for f in result["fruits"]])
            for name in ["fruits.csv", "observations.csv"]:
                with (dest / "left" / name).open(encoding="utf-8-sig") as src:
                    self.assertEqual(
                        {float(r["detector_score"]) for r in csv.DictReader(src)}, {score}
                    )
        self.assertEqual(qualities[0], qualities[1])

    def test_detector_score_weights_colour_and_representative_frame(self):
        origins = [120, 60]
        path = [node(i, 220 - o, o) for i, o in enumerate(origins)]
        path[0].update(detector_score=0.3, votes={c: float(c == "orange") for c in COLORS})
        path[1].update(detector_score=0.9)
        result = decide(path, origins, 320, 1, 0, 1200, 800, {})
        self.assertEqual((result["frame"], result["detector_score"]), (1, 0.9))
        self.assertEqual((result["status"], result["color"]), ("counted", "red"))
        self.assertEqual((result["confidence"], result["quality"]), (0.75, 0.88))

    def test_does_not_mix_views(self):
        origins = [90, 60, 60, 30, 0]
        nodes = [node(i, 200 - o, o, y=y) for i, o in enumerate(origins) for y in (35, 69)]
        paths = associate(nodes, 1, 800)
        self.assertEqual(sorted(map(len, paths)), [5, 5])
        self.assertTrue(all(len({q["y"] for q in path}) == 1 for path in paths))
        a = decide(paths[0], origins, 320, 1, 0, 1200, 800, {})
        other = decide(paths[1], origins, 320, 1, 0, 1200, 800, {})
        self.assertEqual(a["views"], 4)
        dup = dict(a)
        guard_fragments([a, other, dup])
        self.assertEqual(
            [a["status"], other["status"], dup["status"]], ["counted", "counted", "review"]
        )

    def test_depth_and_single_pose(self):
        track = [node(i, 160, 0) for i in range(4)]
        self.assertEqual(len(poses(track, 1)), 1)
        self.assertEqual(decide(track, [0] * 4, 320, 1, 0, 1200, 800, {})["status"], "review")
        track = [node(i, 120 + i * 40, 80 - 40 * i, depth=None) for i in range(3)]
        self.assertEqual(decide(track, [80, 40, 0], 320, 1, 0, 1200, 800, {})["status"], "review")
        track[0].update(depth_mm=750, direct=True)
        track[2].update(depth_mm=1500, direct=True)
        self.assertEqual(decide(track, [80, 40, 0], 320, 1, 0, 1200, 800, {})["status"], "review")
        m = np.ones((21, 21), bool)
        z = np.full(m.shape, 780, "u2")
        self.assertEqual(core_depth(m, [0, 0, 21, 21], z, np.full(m.shape, 4, "u1")), (780, False))

    def test_consensus_and_colour_tie(self):
        origins = [120, 60, 0]
        path = [node(i, 220 - o, o) for i, o in enumerate(origins)]
        path[0]["votes"] = {c: float(c == "orange") for c in COLORS}
        result = decide(path, origins, 320, 1, 0, 1200, 800, {})
        self.assertEqual((result["color"], result["status"]), ("red", "counted"))
        ambiguous = decide(path[:2], origins, 320, 1, 0, 1200, 800, {})
        self.assertEqual((ambiguous["color"], ambiguous["status"]), ("unknown", "counted"))
        for n in path:
            n["direct"] = False
        result = decide(path, origins, 320, 1, 0, 1200, 800, {})
        self.assertEqual((result["depth_basis"], result["status"]), ("motion", "counted"))

    def test_onnx_boxes(self):
        # 320 x 160 frame letterboxed to 640 square. Duplicate boxes in different classes.
        a = np.array([[320, 320, 80, 80, 0.97, 0.1], [320, 320, 80, 80, 0.05, 0.82]], "f")
        boxes = decode(a.T[None], 2, 640, (160, 320, 3), 0.25)
        self.assertEqual(len(boxes), 1)
        self.assertEqual([boxes[0][k] for k in ["x1", "y1", "x2", "y2"]], [140, 60, 180, 100])
        with self.assertRaises(ValueError):
            decode(a.T[None], 3, 640, (160, 320, 3), 0.25)
