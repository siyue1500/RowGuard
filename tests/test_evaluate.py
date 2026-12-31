import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from rowguard.evaluate import evaluate, score
from rowguard.fruit_boxes import BoxSource
from rowguard.io_utils import write
from rowguard.shape import fit


class EvaluationTests(unittest.TestCase):
    def test_no_targets(self):
        box = [0, 0, 10, 10]
        self.assertEqual(score([], [box])["fp"], 1)
        self.assertEqual(score([box], [])["fn"], 1)
        self.assertEqual(score([], [box], [box])["ignored"], 1)

    def test_ignore_cannot_hide_duplicate(self):
        box = [0, 0, 10, 10]
        result = score([box], [box, box], [box])
        self.assertEqual(result, dict(tp=1, fn=0, fp=1, duplicates=1, ignored=0))

    def test_source_identity(self):
        class Detector:
            config = {}

            def __call__(self, im):
                return [[5, 5, 15, 15, 0.8]]

        with TemporaryDirectory() as d:
            root = Path(d)
            rgb = np.zeros((20, 20, 3), np.uint8)
            boxes = BoxSource(Detector()).for_group("left_4k", 1, root / "left_4k")
            boxes(rgb)
            boxes.export([])
            (root / "labels").mkdir()
            (root / "images").mkdir()
            (root / "labels" / "left_4k_000.txt").write_text("0 .5 .5 .5 .5")
            write(root / "images" / "left_4k_000.png", rgb)
            self.assertEqual(evaluate(root, root)[0]["tp"], 1)
            write(root / "images" / "left_4k_000.png", rgb + 1)
            with self.assertRaisesRegex(ValueError, "does not match"):
                evaluate(root, root)

    def test_exhausted_geometry_attempts_keep_original_pixels(self):
        with (
            patch("rowguard.shape.check_field", return_value=(0.8, 1, 0)),
            patch(
                "rowguard.shape.measure",
                side_effect=[({"id": "a", "x": 1, "y": 1, "r": 1}, np.ones(2))]
                + [dict(id="a", x=1, y=1, r=1, after=2, before=1, valid=1, peak=1)] * 9,
            ),
            patch("rowguard.shape.displacement", return_value=np.ones((4, 4, 2))),
            patch("rowguard.shape.pair_offsets", return_value={}),
        ):
            field, rows = fit((4, 4), [Path("a.npz")])
            self.assertFalse(field.any())
            self.assertEqual(rows, [])
