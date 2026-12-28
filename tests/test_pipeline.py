import contextlib
import io
import unittest
from pathlib import Path
import json
import tempfile
import numpy as np
import cv2 as cv

from rowguard import run
from rowguard.demo import fixture
from rowguard.geometry import safe_grid, invert, cluster, ratio
from rowguard.io_utils import read, inside
from rowguard.stitch import stitch, seam
from rowguard.__main__ import main
from unittest.mock import patch


class Regression(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = fixture(self.root / "data")
        self.doc = json.loads(self.file.read_text())
        self.out = self.root / "out"

    def process(self, **kwargs):
        self.file.write_text(json.dumps(self.doc))
        with contextlib.redirect_stdout(io.StringIO()):
            return run(self.file, self.out, **kwargs)

    def test_exact_notch_and_provenance(self):
        summary = self.process()
        self.assertEqual(summary["pixels"]["projected"], 49)
        actual = read(self.out / "depth.png")
        expected = read(self.file.parent / "mm.png")
        self.assertTrue(np.all(expected[79:86, 201:208] == 1610))
        expected[79:86, 201:208] = 672
        np.testing.assert_array_equal(actual, expected)
        events = read(self.out / "events.png")
        self.assertEqual((events == 2).sum(), 49)
        self.assertTrue((read(self.out / "donor.png")[events == 2] > 0).all())
        self.assertTrue((read(self.out / "source.png")[events == 2] == 2).all())
        before = read(self.file.parent / "base.png")
        before[~inside(expected, 0, 1200)] = 0
        np.testing.assert_array_equal(read(self.out / "strict.png"), before)

    def test_identity_independent(self):
        self.process()
        ref = read(self.out / "preview.png")
        self.doc["tracks"][0]["id"] = "different-name"
        self.doc["frames"].reverse()
        t = self.doc["tracks"][0]
        for a in t["obs"]:
            a["i"] = len(self.doc["frames"]) - 1 - a["i"]
        t["owner"] = len(self.doc["frames"]) - 1 - t["owner"]
        self.out = self.root / "renamed"
        self.process()
        np.testing.assert_array_equal(ref, read(self.out / "preview.png"))

    def test_uncertain_depth_is_not_measured(self):
        for frame in self.doc["frames"]:
            frame.pop("source")
        self.assertEqual(self.process()["pixels"]["projected"], 0)

    def test_two_views_are_not_enough(self):
        self.doc["tracks"][0]["obs"] = self.doc["tracks"][0]["obs"][1:3]
        self.assertEqual(self.process()["pixels"]["changed"], 0)

    def test_depth_band(self):
        self.process(near=720, far=800)
        z = read(self.out / "depth.png")
        self.assertTrue((read(self.out / "mask.png") > 0).any())
        self.assertFalse((~inside(z, 720, 800) & (read(self.out / "mask.png") > 0)).any())
        self.assertFalse(inside(np.array([0], np.uint16), 0, 1200)[0])
        with self.assertRaises(ValueError):
            self.process(near=801, far=800)

    def test_duplicate_observation_rejected(self):
        t = self.doc["tracks"][0]
        t["obs"].append(t["obs"][0])
        with self.assertRaises(ValueError):
            self.process()

    def test_no_tracks_identity(self):
        self.doc["tracks"] = []
        self.assertEqual(self.process()["tracks"], 0)
        self.assertEqual(read(self.out / "events.png").sum(), 0)

    def test_output_guard(self):
        with (
            patch("sys.argv", ["rowguard", "demo", "--out", str(self.file.parent)]),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit):
                main()

    def test_join_preserves_grid(self):
        result = stitch(self.file.parent / "strip.json", self.out)
        self.assertGreaterEqual(len(result["tracks"]), 2)
        np.testing.assert_array_equal(
            read(self.out / "panorama.png"), read(self.file.parent / "base.png")
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertGreater(run(self.out / "input.json", self.root / "view")["tracks"], 0)

    def test_seam_does_not_jump(self):
        a = np.full((30, 20), 500, "f")
        a[:, 5] = 0
        p = seam(a)
        self.assertTrue((p == 5).all())
        self.assertLessEqual(np.max(abs(np.diff(p))), 1)

    def test_disjoint_frames(self):
        self.doc["frames"][0]["origin"] = 800
        self.file.write_text(json.dumps(self.doc))
        with self.assertRaises(ValueError):
            stitch(self.file, self.out)

    def test_transform(self):
        y, x = np.indices((91, 91), "f")
        g = np.stack((x, y), 2)
        cam = g.copy()
        cam[:, :, 0] = 45 + (x - 45) * 1.27 + (y - 45) * 0.12
        rad = np.hypot(x - 45, y - 45) / 14
        self.assertGreater(ratio(cam, rad < 0.65), 1.2)
        inv = invert(cam, g, g, rad)
        self.assertTrue(safe_grid(inv))
        self.assertLess(ratio(cv.remap(cam, inv, None, cv.INTER_LINEAR), rad < 0.65), 1.04)
        inv[10, 10] += 5
        self.assertFalse(safe_grid(inv))

    def test_pair_requires_connected_foreground(self):
        y, x = np.indices((101, 101))
        a = np.zeros((101, 101, 3), "uint8")
        z = np.full((101, 101), 670, "uint16")
        for c in [50, 25]:
            a[(x - c) ** 2 + (y - 50) ** 2 < 14**2] = (40, 175, 137)
        self.assertIsNotNone(cluster(a, z, 14, z > 0))
        z[:, 37:39] = 1800
        self.assertIsNone(cluster(a, z, 14, z < 1200))

    def test_reflective_rail_is_not_a_fruit(self):
        from rowguard.stitch import fruit_candidates

        image = np.zeros((140, 210, 3), np.uint8)
        image[35:50, :] = 215
        cv.circle(image, (81, 101), 14, (31, 54, 217), -1)
        depth = np.full(image.shape[:2], 790, np.uint16)
        candidates = list(fruit_candidates(image, depth, 0, 1200))
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0][:2], (81, 101))


if __name__ == "__main__":
    unittest.main()
