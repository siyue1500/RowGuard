"""Small, offline examples. No camera files or detector downloads are needed."""

import argparse
from pathlib import Path
import tempfile
import unittest
import numpy as np

from rowguard.comparison.matching import match, nearby, supported
from rowguard.comparison.run import compare, read_csv
from rowguard.demo import fixture


def point(n, x):
    return dict(id=n, x=x, y=15, r=9, depth_mm=820)


class ComparisonTests(unittest.TestCase):
    def test_one_to_one_prefers_more_hits_over_greedy(self):
        a = [point(1, 10), point(2, 12)]
        b = [point(3, 11), point(4, 8)]
        self.assertEqual(match(a, b, 2), {1: 4, 2: 3})
        self.assertEqual(len(match(a, b[:1], 2)), 1)
        self.assertEqual(match([], b, 2), {})
        self.assertEqual(len(list(nearby(a, 1))), 1)
        self.assertEqual(len(a), 2)

    def test_direct_depth_needs_stable_measurements(self):
        z = np.full((32, 32), 800, np.uint16)
        src = np.ones_like(z, np.uint8)
        p = point(1, 12)
        self.assertTrue(supported(p, z, src, 1, 500, 1200))
        self.assertFalse(supported(p, z, src, 1, 900, 1200))
        self.assertFalse(supported(p, z, src * 2, 1, 500, 1200))
        z[:, ::2] = 1050
        self.assertFalse(supported(p, z, src, 1, 500, 1200))

    def test_reports_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root / "left" / "registered")
            args = argparse.Namespace(
                root=root,
                out=root / "first",
                groups=["left"],
                near_mm=500,
                far_mm=1200,
                points=root,
                preview_root=None,
            )
            points = root / "left.csv"
            points.write_text("x,y,certainty\n12,15,clear\n", encoding="utf8")
            rec = compare(args)[0]
            self.assertEqual(rec["A"], 4)
            self.assertEqual(rec["matched"] + rec["B_only"], rec["B"])
            folder = args.out / "left"
            self.assertTrue((folder / "0-0.png").is_file())
            self.assertNotIn("__REPORT__", (folder / "index.html").read_text(encoding="utf8"))
            self.assertTrue(read_csv(folder / "references.csv"))
            with self.assertRaises(ValueError):
                compare(args)

            class EmptyDetector:
                def __call__(self, image):
                    return []

            args.out = root / "second"
            points.write_text("frame,x,y\n0,10,10\n", encoding="utf8")
            rec = compare(args, EmptyDetector())[0]
            self.assertEqual((rec["A"], rec["B"]), (4, 0))
            self.assertTrue((args.out / "left" / "4-0.png").is_file())
