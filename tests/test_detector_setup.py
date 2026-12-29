"""No-network checks for optional pretrained detection, provenance and combined CLI."""

import csv
import io
import json
import tempfile
import unittest
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stderr, redirect_stdout

from rowguard import tomato_model as model
from rowguard.fruit_cli import add_arguments, _detector


class ModelTests(unittest.TestCase):
    def test_integrity_check_and_offline_reuse(self):
        blob = b"detector test data"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(model, "MODEL_BYTES", len(blob)),
            patch.object(model, "MODEL_SHA256", sha256(blob).hexdigest()),
            patch.object(model, "urlopen", return_value=BytesIO(blob)) as fetch,
        ):
            file = model.tomato_model(tmp)
            self.assertEqual(file.read_bytes(), blob)
            self.assertEqual(model.tomato_model(tmp), file)
            file.write_bytes(bytes(len(blob)))
            with self.assertRaisesRegex(ValueError, "Invalid cached"):
                model.tomato_model(tmp)
            fetch.assert_called_once()

    def test_download_mismatch_does_not_install(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(model, "urlopen", return_value=BytesIO(b"oops")),
        ):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                model.tomato_model(tmp)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_detector_options_and_offline_default(self):
        parser = ArgumentParser()
        add_arguments(parser)
        with (
            patch.object(model, "tomato_model", return_value=Path("cached.onnx")) as download,
            patch("rowguard.fruit_onnx.TomatoONNX") as create,
            redirect_stdout(io.StringIO()),
        ):
            self.assertIsNone(_detector(parser.parse_args(["frames"])))
            for flag, value in [
                ("--threshold", "0.3"),
                ("--input-size", "960"),
                ("--classes", "1"),
            ]:
                with self.assertRaises(ValueError):
                    _detector(parser.parse_args(["frames", flag, value]))
            download.assert_not_called()
            _detector(parser.parse_args(["frames", "--tomato-acl"]))
            download.assert_called_once()
            create.assert_called_once_with(Path("cached.onnx"), 1, 960, 0.25)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(["frames", "--tomato-acl", "--onnx", "other.onnx"])


@unittest.skipUnless(find_spec("scipy") and find_spec("numba"), "Requires count and scanline")
class FullWorkflowTests(unittest.TestCase):
    def test_csv_to_report_and_overwrite_guard(self):
        from count_tomatoes import main
        from rowguard.scanline_demo import fixture
        from rowguard.prepare import prepare

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            base = Path(tmp)
            strip = fixture(base / "images")
            root = base / "strips"
            prepare(strip.with_name("frames.csv"), root / "left")
            out = base / "results"
            args = [
                str(root),
                "--from-strips",
                "--groups",
                "left",
                "--out",
                str(out),
                "--near-mm",
                "500",
                "--far-mm",
                "1200",
            ]
            counts = main(args)
            self.assertEqual(counts, out / "counts")
            summary = json.loads((counts / "left/summary.json").read_text(encoding="utf8"))
            self.assertEqual(summary["total"], 18)
            self.assertEqual(summary["detector"], "opencv")
            self.assertEqual(summary["band_mm"], [500, 1200])
            self.assertTrue((counts / "report.html").is_file())
            with (counts / "summary.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1)
            for filename in ["strict.png", "preview.jpg", "source.png", "audit.csv"]:
                self.assertTrue((out / "rows/left/final" / filename).is_file(), filename)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args)
            self.assertTrue((counts / "report.html").is_file())
