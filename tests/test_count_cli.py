"""Exercise user-facing commands against temporary synthetic files only."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from rowguard.fruit_onnx import TomatoONNX
from rowguard.demo import fixture


@unittest.skipUnless(importlib.util.find_spec("scipy"), "Install the count extra for these tests")
class LaunchTest(unittest.TestCase):
    def test_zero_argument_workspace_and_no_cross_group_total(self):
        """Exercise the exact no-argument path in an isolated imitation workspace."""
        home = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "test" / "RowGuard"
            project.mkdir(parents=True)
            shutil.copy2(home / "count_tomatoes.py", project)
            outputs = project.parent / "outputs"
            for group in ("left", "right", "left_4k"):
                folder = outputs / "rowguard_joint" / group / "registered"
                fixture(folder)
                preview = outputs / "rowguard_audit" / group / "final"
                preview.mkdir(parents=True)
                shutil.copy2(folder / "base.png", preview / "preview.png")
            shutil.copy2(
                home / "tomato_calibration.example.json", project / "tomato_calibration.json"
            )
            result = subprocess.run(
                [sys.executable, str(project / "count_tomatoes.py")],
                cwd=tmp,
                env={**os.environ, "PYTHONPATH": str(home), "PYTHONUTF8": "1"},
                capture_output=True,
                timeout=90,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            (report,) = outputs.glob("counts_*/report.html")
            self.assertEqual(
                len((report.parent / "summary.csv").read_text(encoding="utf-8-sig").splitlines()), 4
            )
            self.assertTrue((report.parent / "left_4k" / "annotated.jpg").exists())

    def test_standalone_checkout_uses_its_own_registered_data(self):
        home = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "RowGuard"
            outputs = project / "outputs"
            fixture(outputs / "rowguard_joint" / "left" / "registered")
            shutil.copy2(home / "count_tomatoes.py", project)
            result = subprocess.run(
                [sys.executable, str(project / "count_tomatoes.py"), "--groups", "left"],
                cwd=tmp,
                env={**os.environ, "PYTHONPATH": str(home), "PYTHONUTF8": "1"},
                capture_output=True,
                timeout=90,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            (summary,) = outputs.glob("counts_*/left/summary.json")
            self.assertEqual(json.loads(summary.read_text(encoding="utf8"))["total"], 4)

    def test_python_entry_and_windows_launcher(self):
        home = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "输入中文 测试"
            for group in ("left", "right", "left_4k"):
                fixture(root / group / "registered")
            config = root / "test_calibration.json"
            config.write_text(
                json.dumps(
                    {
                        "right": dict(
                            width=320,
                            height=180,
                            fx=570,
                            fy=570,
                            samples=[
                                dict(volume_cm3=11, weight_g=10),
                                dict(volume_cm3=12, weight_g=11),
                                dict(volume_cm3=13, weight_g=12),
                            ],
                        )
                    }
                ),
                encoding="utf8",
            )
            commands = [[sys.executable, str(home / "count_tomatoes.py")]]
            if os.name == "nt":
                commands.append([str(home / "CountTomatoes.cmd")])
            for i, cmd in enumerate(commands):
                out = root.parent / f"output {i}"
                res = subprocess.run(
                    [*cmd, str(root), "--calibration", str(config), "--out", str(out)],
                    cwd=tmp,
                    capture_output=True,
                    timeout=90,
                    env={
                        **os.environ,
                        "PYTHONUTF8": "1",
                        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
                    },
                )
                self.assertEqual(res.returncode, 0, (res.stderr, res.stdout))
                files = [
                    json.loads((out / group / "summary.json").read_text(encoding="utf8"))
                    for group in ("left", "right", "left_4k")
                ]
                self.assertEqual([q["total"] for q in files], [4, 4, 4])
                self.assertIsNone(files[0]["weight_g"])
                self.assertGreater(files[1]["weight_g"], 0)
                self.assertTrue((out / "report.html").is_file())

    @unittest.skipUnless(
        importlib.util.find_spec("onnx"), "optional onnx package needed to build fixture"
    )
    def test_local_onnx_forward(self):
        # A tiny constant head verifies OpenCV input, Chinese path, tensor axes and letterbox inversion.
        from onnx import helper, numpy_helper, TensorProto

        data = np.array([64.0, 64.0, 24.0, 32.0, 0.9], np.float32)
        layers = [
            helper.make_node("GlobalAveragePool", ["image"], ["avg"]),
            helper.make_node("Conv", ["avg", "W", "B"], ["y"], kernel_shape=[1, 1]),
            helper.make_node("Reshape", ["y", "shape"], ["out"]),
        ]
        graph = helper.make_graph(
            layers,
            "test",
            [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 128, 128])],
            [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 5, 1])],
            [
                numpy_helper.from_array(np.zeros((5, 3, 1, 1), "f"), "W"),
                numpy_helper.from_array(data, "B"),
                numpy_helper.from_array(np.array([1, 5, 1], dtype="int64"), "shape"),
            ],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "合成单元测试.onnx"
            file.write_bytes(model.SerializeToString())
            detector = TomatoONNX(file, side=128)
            self.assertEqual(detector.kind, "onnx")
            self.assertEqual(detector.config["name"], file.name)
            self.assertEqual(len(detector.config["sha256"]), 64)
            self.assertEqual(detector.config["input_size"], 128)
            result = detector(np.zeros((128, 64, 3), "u1"))
            self.assertEqual(len(result), 1)
            self.assertEqual([result[0][k] for k in ("x1", "y1", "x2", "y2")], [20, 48, 44, 80])
