"""Offline tests. No external weights, images or GPU required."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from rowguard.demo import fixture
from rowguard.fruit_boxes import BoxSource, NestedRule, nested_pairs, valid_boxes
from rowguard.fruit_cli import add_arguments, _detector
from rowguard.fruit_count import count_all
from rowguard.fruit_yolo import TomatoYOLO


def csv_rows(path):
    with path.open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


class NestedTests(unittest.TestCase):
    def test_weak_partial_and_real_neighbors(self):
        parent = [10, 10, 50, 50, 0.8]
        partial = [9, 12, 29, 48, 0.35]
        neighbor = [30, 12, 52, 48, 0.68]
        other = [38, 9, 58, 48, 0.30]
        boxes = [partial, neighbor, other, parent]
        self.assertEqual(nested_pairs(boxes), {0: (3, 0.95)})
        self.assertEqual(nested_pairs(boxes, NestedRule(coverage=0.96)), {})
        self.assertEqual(nested_pairs([parent, [10, 10, 49, 47, 0.3]]), {})
        self.assertEqual(nested_pairs([]), {})
        self.assertEqual(nested_pairs([parent, [10, 10, 30, 30, 0.49]]), {})

    def test_owner_not_first_in_file(self):
        boxes = [
            [1, 1, 9, 9, 0.3],
            [0, 0, 21, 21, 0.70],
            [0, 0, 20, 20, 0.90],
            [10, 10, 19, 19, 0.3],
        ]
        self.assertEqual(nested_pairs(boxes), {0: (2, 1.0), 3: (2, 1.0)})

    def test_invalid_geometry_and_rules(self):
        for bad in [
            [1, 1, 1, 4, 0.9],
            [0, 1, 10, 11, 0.9],
            [0, 1, 7, 8, float("nan")],
            [1, 2],
            None,
        ]:
            with self.assertRaises(ValueError):
                valid_boxes([bad], 10, 10)
        for bad in [
            dict(coverage=0),
            dict(large_min=0.2),
            dict(area_ratio=True),
            dict(small_max=1.3),
        ]:
            with self.assertRaises(ValueError):
                NestedRule(**bad)

    def test_cli_options(self):
        p = ArgumentParser()
        add_arguments(p)
        for opts in [
            [],
            ["--replay", "folder", "--threshold", ".4"],
            ["--device", "cpu"],
            ["--replay", "folder", "--classes", "2"],
        ]:
            with self.assertRaises(ValueError):
                _detector(p.parse_args(["rows", *(opts or ["--suppress-nested"])]))
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "rule.json"
            file.write_text('{"coverage":0.94}')
            source = _detector(p.parse_args(["rows", "--replay", tmp, "--nested-rule", str(file)]))
            self.assertEqual(source.rule.coverage, 0.94)
            self.assertFalse(source.suppress)
            file.write_text('{"cover":0.94}')
            with self.assertRaises(ValueError):
                _detector(p.parse_args(["rows", "--replay", tmp, "--nested-rule", str(file)]))

    def test_local_model_is_optional(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tomato.pt"
            with self.assertRaises(ValueError):
                TomatoYOLO(path)
            path.write_bytes(b"mock")
            model = Mock(task="detect", names={0: "tomato"})
            mock = SimpleNamespace(YOLO=Mock(return_value=model), __version__="mock")
            with patch.dict(sys.modules, ultralytics=mock):
                model.predict.return_value = [Mock()]
                model.predict.return_value[0].boxes.data.cpu.return_value.tolist.return_value = [
                    [1, 2, 7, 8, 0.8, 0]
                ]
                self.assertEqual(TomatoYOLO(path)(None), [[1, 2, 7, 8, 0.8]])
                self.assertEqual(model.predict.call_args.kwargs["imgsz"], 1920)
                model.names = {0: "x", 1: "y"}
                with self.assertRaises(ValueError):
                    TomatoYOLO(path)

    def test_count_replay_and_source_identity(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            fixture(root / "left" / "registered")
            fixture(root / "right" / "registered")
            # One fruit in five frames, each with one weak nested proposal.
            model = Mock()
            model.config = {"name": "tomato.pt"}
            model.side_effect = [
                [[x - 17, 65, x + 17, 99, 0.85], [x - 15, 67, x, 95, 0.3]]
                for _ in range(2)
                for x in (55, 95, 135, 175, 215)
            ]
            raw = root / "raw"
            count_all(root, raw, groups=["left", "right"], detector=BoxSource(model))
            self.assertEqual(model.call_count, 10)
            out = root / "review"
            result = count_all(
                root,
                out,
                groups=["left", "right"],
                detector=BoxSource(replay=raw, suppress=True, review=True),
            )
            for item in result:
                g = item["group"]
                self.assertEqual(item["total"], 1)
                self.assertEqual(item["boxes"], dict(raw=10, nested=5, suppressed=5, retained=5))
                rows = csv_rows(out / g / "boxes.csv")
                self.assertEqual(len(rows), 10)
                self.assertEqual({r["track"] for r in rows[::2]}, {g + "-00001"})
                self.assertTrue(
                    all(r["status"] == "suppressed" and r["owner"] == "0" for r in rows[1::2])
                )
                self.assertEqual(len(list((out / g / "frames").glob("*.jpg"))), 5)
                self.assertNotIn("__DATA__", (out / g / "frames.html").read_text("utf8"))
                self.assertEqual(
                    len(
                        json.loads((out / g / "detections.json").read_text())["frames"][0]["boxes"]
                    ),
                    2,
                )
            file = raw / "left" / "detections.json"
            doc = json.loads(file.read_text())
            for key, value in [
                ("group", "right"),
                ("frames", doc["frames"][1:]),
                ("frames", doc["frames"][::-1]),
            ]:
                file.write_text(json.dumps({**doc, key: value}))
                with self.assertRaisesRegex(ValueError, "cache"):
                    count_all(
                        root,
                        root / ("bad" + key + str(len(value))),
                        groups=["left"],
                        detector=BoxSource(replay=raw),
                    )
            with self.assertRaisesRegex(ValueError, "already in use"):
                count_all(root, out, groups=["left"], detector=BoxSource(replay=raw))

    def test_empty_frames(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            fixture(root / "left" / "registered")
            model = Mock(return_value=[])
            model.config = {}
            result = count_all(
                root, root / "empty", groups=["left"], detector=BoxSource(model, review=True)
            )
            self.assertEqual(result[0]["total"], 0)
            self.assertEqual(result[0]["boxes"]["raw"], 0)
            self.assertEqual(csv_rows(root / "empty" / "left" / "boxes.csv"), [])
