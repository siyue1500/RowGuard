"""Offline tests for track recovery, subset registration and dual-count reporting."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from rowguard.fruit_recovery import calibrate, fit_motion, nearby_conflict, flow_check
from rowguard.panorama_yolo import detect_panorama, windows, compression
from rowguard.sweep import selection, pack_frames, short_view
from rowguard.sweep_view import details, render
from rowguard.io_utils import write


def motion(z):
    return [
        dict(origin=-u, x=70 + 800 * u / z, y=30, depth_mm=z, direct=True)
        for u in (0, 80, 160, 240)
    ]


class RecoveryTests(unittest.TestCase):
    def test_motion_needs_stable_long_baseline(self):
        obs = motion(800)
        self.assertEqual(fit_motion(obs, 1)["slope"], 1)
        self.assertIsNone(fit_motion(obs, 3))
        self.assertIsNone(fit_motion(obs[:3], 1))
        obs[2]["x"] += 20
        self.assertIsNone(fit_motion(obs, 1))

    def test_calibration_refuses_poor_groups(self):
        rows = [dict(x=i, obs=motion(600 + 6 * i)) for i in range(50)]
        self.assertFalse(calibrate(rows[:39], 1, 800)["enabled"])
        self.assertTrue(calibrate(rows, 1, 800)["enabled"])
        for r in rows:
            for p in r["obs"]:
                p["depth_mm"] = 1600 - p["depth_mm"]
        self.assertFalse(calibrate(rows, 1, 800)["enabled"])

    def test_separate_adjacent_fruits(self):
        def row(x):
            return dict(
                x=x,
                y=5,
                best=dict(r=10),
                depth_mm=720,
                path=[dict(frame=i, x=x, y=5) for i in range(2)],
            )

        self.assertTrue(nearby_conflict(row(2), [row(4)], 1))
        self.assertFalse(nearby_conflict(row(2), [row(16)], 1))

    def test_flow_requires_sensor(self):
        gray = np.random.default_rng(42).integers(0, 255, (124, 180), dtype="u1")
        depth = np.full_like(gray, 700, dtype="u2")
        source = np.ones_like(gray)
        node = dict(frame=0, x=67, y=60, r=14)

        def read(i):
            return np.roll(gray, 22 * i, axis=1), depth, source

        self.assertEqual(flow_check(read, node, 1, 22, 1)["check_x"], 89)
        source.fill(0)
        self.assertIsNone(flow_check(read, node, 1, 22, 1))


class SweepTests(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        frame = dict(rgb="a.png", source="s.png", depth="z.png")
        for n, a in [
            ("a", np.full((180, 180, 3), 120, "u1")),
            ("s", np.ones((180, 180), "u1")),
            ("z", np.full((180, 180), 720, "u2")),
        ]:
            write(self.root / (n + ".png"), a)
        doc = dict(frames=[dict(frame, origin=x) for x in (10, 20, 30, 40)], scale=1)
        (self.root / "left.json").write_text(json.dumps(doc))

    def test_range_precedes_ordering(self):
        a = selection(self.root, "left", 1, 2)
        self.assertEqual([f["source_frame"] for f in a["frames"]], [2, 1])
        self.assertEqual(len(selection(self.root, "left", 3, 10)["frames"]), 1)
        for args in [(-1, 1), (4, 1), (0, 0)]:
            with self.assertRaises(ValueError):
                selection(self.root, "left", *args)

    def test_short_and_compressed(self):
        a = selection(self.root, "left", 1, 1)
        short_view(a, self.root, 500, 1200)
        im, sizes = compression(self.root / "final", 500, 1200)
        self.assertEqual(im.shape, (180, 180, 3))
        self.assertEqual(sizes["strict_pixels"], 180**2)
        with self.assertRaises(ValueError):
            compression(self.root / "final", 800, 1200)
        sizes = pack_frames(
            self.root / "registered/input.json", self.root / "foreground", 500, 1200
        )
        self.assertGreater(sizes["packed_bytes"], 0)

    def test_cut_is_owned_once_even_when_detector_jitters(self):
        class Fake:
            config = dict(nms_iou=0.5, max_det=10)

            def __init__(self):
                self.index = 0

            def __call__(self, image):
                x = (599, 121)[self.index]
                self.index += 1
                return [[x - 15, 60, x + 15, 90, 0.9]]

        _, audit, n = detect_panorama(np.zeros((150, 1200, 3), "u1"), 1, Fake())
        self.assertEqual(n, 2)
        self.assertEqual(sum(r["status"] == "overlap" for r in audit), 1)
        for width, scale in [(720, 1), (2160, 3), (4480, 3), (26911, 1)]:
            coverage = np.zeros(width)
            for x, y, a, b in windows(width, scale):
                self.assertTrue(x <= a < b <= y)
                coverage[a:b] += 1
            self.assertTrue(np.all(coverage == 1))

    def test_frame_totals_and_hints_are_disjoint(self):
        data = dict(
            summary={"tracks": 1},
            frameWidth=720,
            tracks={
                "t": [40, 40, 0, "red", "counted", "ok"],
                "u": [80, 80, 1, "green", "review", "missing"],
            },
            pano={"p": [70, 70, 90, 90, 0.8, "green", None]},
            frames=[
                dict(index=i, boxes=[[0] * 5 + ["t"], [0] * 5 + ["u"]])
                for i in (149, 150)
            ],
        )
        details(self.root, data)
        self.assertEqual(data["hints"], {"p": "u"})
        self.assertEqual([f["added"] for f in data["frames"]], [1, 0])
        self.assertEqual(data["frames"][-1]["cumulative"], 1)
        render(self.root, data)
        self.assertNotIn("__PAYLOAD__", (self.root / "index.html").read_text("utf8"))
