"""Exercise the CSV entry point with synthetic sensor data and source labels."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rowguard.io_utils import planes, write
from rowguard.prepare import prepare


class PrepareTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "新 目录" / "left"
        source = self.root / "原始输入"
        source.mkdir()
        self.table = source / "frames.csv"
        self.rgb = "帧 1,2.png"
        write(source / self.rgb, np.zeros((900, 720, 3), np.uint8))
        self.z = np.full((900, 720), 802, np.uint16)
        self.z[0, :4] = 0
        write(source / "z.png", self.z)
        self.labels = np.ones(self.z.shape, np.uint8)
        self.labels[:2, :4] = [0, 1, 2, 3]
        write(source / "labels.png", self.labels)

    def table_for(self, offsets=(80, 0), labels=True):
        with self.table.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["rgb", "depth", "origin"] + (["source"] if labels else []))
            for offset in offsets:
                writer.writerow([self.rgb, "z.png", offset] + (["labels.png"] if labels else []))
        return self.table

    def test_keeps_existing_sources_and_stopped_views(self):
        path = prepare(self.table_for([0, 80, 80, 160]), self.out, reference_mm=920)
        # Windows runners may expose both an 8.3 short path and its full name.
        self.assertTrue(path.samefile(self.out / "strip.json"))
        manifest = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(manifest["reference_mm"], 920)
        self.assertEqual([x["origin"] for x in manifest["frames"]], [0, 80, 80, 160])
        frame = manifest["frames"][0]
        self.assertFalse(Path(frame["rgb"]).is_absolute())
        _, z, labels = planes(path.parent, frame)
        np.testing.assert_array_equal(z, self.z)
        np.testing.assert_array_equal(labels, self.labels)
        self.assertFalse((self.out / "source").exists())
        with self.assertRaisesRegex(ValueError, "empty"):
            prepare(self.table, self.out)

    def test_sensor_declaration_required_and_exclusive(self):
        with self.assertRaisesRegex(ValueError, "sensor-depth"):
            prepare(self.table_for(), self.out, sensor_depth=True)
        with self.assertRaisesRegex(ValueError, "sensor-depth"):
            prepare(self.table_for(labels=False), self.out)
        path = prepare(self.table, self.out, sensor_depth=True)
        for frame in json.loads(path.read_text(encoding="utf8"))["frames"]:
            _, z, labels = planes(path.parent, frame)
            np.testing.assert_array_equal(labels, self.z > 0)
            np.testing.assert_array_equal(z, self.z)

    def test_invalid_trajectory_and_config(self):
        for offsets in ([0], [50, 100, 49], [10, 10], [0, 270], [0, "50.1"]):
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                prepare(self.table_for(offsets), self.out)
        for kwargs in ({"reference_mm": 0}, {"scale": 2}, {"scale": 3}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                prepare(self.table_for(), self.out, **kwargs)

    def test_rejects_bad_late_frame_without_partial_outputs(self):
        self.table_for(labels=False)
        with self.table.open("a", newline="", encoding="utf8") as stream:
            csv.writer(stream).writerow([self.rgb, "labels.png", -80])
        with self.assertRaisesRegex(ValueError, "uint16"):
            prepare(self.table, self.out, sensor_depth=True)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_missing_and_misaligned_images(self):
        self.table_for()
        write(self.table.parent / "z.png", self.z[1:])
        with self.assertRaisesRegex(ValueError, "aligned"):
            prepare(self.table, self.out)
        self.rgb = "missing.png"
        with self.assertRaises(FileNotFoundError):
            prepare(self.table_for(), self.out)
