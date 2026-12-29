"""Synthetic BGR8 tests. No crop data or downloaded weights required."""

import json
import tempfile
import unittest

import cv2 as cv
import numpy as np

from rowguard.fruit_vision import detect_frame
from rowguard.io_utils import read
from rowguard.scanline_demo import fixture


RED = (18, 21, 231)
ORANGE = (17, 116, 235)
YELLOW = (20, 211, 233)
GREEN = (44, 175, 85)


def winner(item):
    return max(item["color_votes"], key=item["color_votes"].get)


class TestFruitVision(unittest.TestCase):
    def test_all_colors_and_full_height(self):
        a = np.zeros((1080, 300, 3), "u1")
        for i, c in enumerate([RED, ORANGE, YELLOW, GREEN]):
            x = 35 + i * 70
            cv.circle(a, (x, 922), 22, c, -1)
            cv.circle(a, (x - 5, 917), 6, (255, 255, 255), -1)
        original = a.copy()
        rows = detect_frame(a)
        np.testing.assert_array_equal(original, a)
        self.assertEqual([winner(k) for k in rows], ["red", "orange", "yellow", "green"])
        for k in rows:
            self.assertAlmostEqual(sum(k["color_votes"].values()), 1.0)
            self.assertGreater(k["r"], 20)
            self.assertTrue(0 <= k["quality"] <= 1)
            x, y, w, h = k["bbox"]
            self.assertEqual(k["mask"].shape, (h - y, w - x))
            self.assertEqual(k["mask"].dtype, np.bool_)
            self.assertTrue(k["mask"][917 - y, round(k["x"]) - 5 - x])

    def test_same_colour_pair(self):
        a = np.zeros((100, 140, 3), "u1")
        for x in [45, 81]:
            cv.circle(a, (x, 50), 20, RED, -1)
        rows = detect_frame(a, seeds=[dict(x=45, y=50, r=13, track_id="first")])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["track_id"], "first")
        overlay = np.zeros(a.shape[:2], dtype="u1")
        for k in rows:
            x, y, w, h = k["bbox"]
            overlay[y:h, x:w] += k["mask"]
        self.assertEqual(overlay.max(), 1)
        self.assertGreater(overlay.sum(), 2200)

    def test_green_leaf_and_stems(self):
        a = np.zeros((350, 360, 3), "u1")
        cv.ellipse(a, (85, 85), (68, 23), 42, 0, 360, GREEN, -1)
        cv.line(a, (20, 300), (315, 56), GREEN, 20)
        cv.line(a, (20, 200), (315, 200), (240, 245, 242), 12)
        cv.rectangle(a, (182, 273), (245, 295), GREEN, -1)
        self.assertEqual(detect_frame(a), [])

    def test_sloping_stems_do_not_become_green_fruit(self):
        # 直接检查各帧，防止跨帧剔除把检测阶段的假阳性遮住。
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            frames = json.loads(path.read_text(encoding="utf8"))["frames"]
            for frame in frames:
                with self.subTest(origin=frame["origin"]):
                    rows = detect_frame(read(path.parent / frame["rgb"]))
                    self.assertGreaterEqual(len(rows), 15)
                    self.assertTrue(all(winner(row) in ("red", "orange") for row in rows))
                    if frame["origin"] == 160:
                        self.assertEqual(len(rows), 18)

    def test_keep_small_touching_and_stem_attached_green_fruit(self):
        a = np.zeros((250, 350, 3), "u1")
        cv.line(a, (20, 0), (80, 160), GREEN, 7)
        fruits = [(80, 160, 15), (155, 90, 20), (191, 90, 20), (259, 90, 5)]
        for x, y, r in fruits:
            cv.circle(a, (x, y), r, GREEN, -1)
        for scale in (1, 3):
            with self.subTest(scale=scale):
                img = cv.resize(a, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST)
                # 特意在茎上加入错误轨迹。它们不能把一根茎分成一串近圆形假果。
                seeds = [
                    dict(x=(20 + round(60 * y / 160)) * scale, y=y * scale, r=5 * scale, track_id=y)
                    for y in range(25, 120, 10)
                ]
                rows = detect_frame(img, scale=scale, seeds=seeds)
                self.assertEqual(len(rows), len(fruits))
                for row, (x, y, r) in zip(rows, fruits):
                    self.assertEqual(winner(row), "green")
                    self.assertIsNone(row["track_id"])
                    self.assertAlmostEqual(row["x"] / scale, x, delta=1.5)
                    self.assertAlmostEqual(row["y"] / scale, y, delta=1.5)
                    self.assertAlmostEqual(row["r"] / scale, r, delta=1)

    def test_edge_fruit_marked_truncated(self):
        a = np.zeros((100, 100, 3), "u1")
        cv.circle(a, (12, 40), 20, RED, -1)
        (k,) = detect_frame(a)
        self.assertEqual(k["bbox"][0], 0)
        self.assertTrue(k["clipped"])

    def test_no_fruit_from_empty_seed(self):
        a = np.zeros((100, 100, 3), "u1")
        self.assertEqual(detect_frame(a, seeds=[dict(x=50, y=50, r=20, track_id="missing")]), [])

    def test_4k_reference_scale_with_native_mask(self):
        a = np.zeros((240, 420, 3), "u1")
        cv.circle(a, (180, 120), 60, GREEN, -1)
        (k,) = detect_frame(a, scale=3, seeds=[dict(x=180, y=120, r=36, track_id="a")])
        self.assertAlmostEqual(k["x"], 180, delta=1)
        self.assertAlmostEqual(k["r"], 60, delta=1)
        self.assertEqual(k["mask"].shape, (121, 121))
        self.assertEqual(k["track_id"], "a")
        self.assertEqual(winner(k), "green")

    def test_box_only_and_instance_mask(self):
        a = np.zeros((120, 220, 3), "u1")
        cv.circle(a, (40, 70), 17, RED, -1)
        cv.circle(a, (80, 70), 17, ORANGE, -1)
        self.assertEqual(detect_frame(a, boxes=[]), [])
        box = dict(x1=19, y1=48, x2=61, y2=92, score=0.71)
        (k,) = detect_frame(a, boxes=[box])
        self.assertEqual(winner(k), "red")
        self.assertEqual(k["method"], "box")
        full = np.zeros(a.shape[:2], bool)
        full[60:81, 30:51] = True
        full[60:62, 32:35] = False
        (k,) = detect_frame(a, boxes=[dict(box, mask=full), dict(box, mask=full, score=0.55)])
        self.assertEqual(k["bbox"], [30, 60, 51, 81])
        np.testing.assert_array_equal(k["mask"], full[60:81, 30:51])
        self.assertEqual(k["method"], "instance")
        with self.assertRaises(ValueError):
            detect_frame(a, boxes=[dict(box, mask=full[:-1])])

    def test_no_colour_when_only_glare(self):
        a = np.full((70, 80, 3), 240, "u1")
        self.assertEqual(detect_frame(a), [])
        (k,) = detect_frame(
            a, boxes=[dict(x1=0, y1=0, x2=50, y2=60, score=0.9, mask=np.ones(a.shape[:2], bool))]
        )
        self.assertTrue(k["clipped"])
        self.assertEqual(sum(k["color_votes"].values()), 0)
