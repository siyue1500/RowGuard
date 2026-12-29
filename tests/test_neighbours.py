"""Nearby tracks can share camera texture only with consistent depth and motion."""

import unittest
from types import SimpleNamespace
from copy import deepcopy
import tempfile
import numpy as np
from pathlib import Path
from rowguard.engine import coherent_neighbour, process, stem_transition
from rowguard.demo import fixture
from rowguard.pipeline import build_guard
from rowguard.io_utils import Scene


class NeighbourSupport(unittest.TestCase):
    def setUp(self):
        def track(x, y):
            return dict(
                owner=1,
                state="whole",
                x=x,
                y=y,
                map="local.npz",
                obs=[dict(i=i, x=x + 20 * i, y=y, z=710, r=13) for i in range(3)],
            )

        self.t = track(70, 60)
        self.n = track(75, 82)
        self.scene = SimpleNamespace(near=0, far=1200, tracks=[self.t, self.n])

    def agrees(self):
        return coherent_neighbour(self.scene, self.t["obs"][1], self.t, (75, 82, 13))

    def test_joint_motion(self):
        self.assertTrue(self.agrees())
        self.n["obs"][0]["x"] += 15
        self.assertFalse(self.agrees())

    def test_configured_range_applies_to_both_members(self):
        self.scene.far = 715
        self.n["obs"][1]["z"] = 716
        self.assertFalse(self.agrees())

    def test_stalk_keeps_its_position_but_not_at_expense_of_fruit_core(self):
        y, x = np.indices((81, 81), dtype="f")
        radius = np.hypot(x - 40, y - 40) / 12
        image = np.zeros((81, 81, 3), "uint8")
        stem = (x >= 58) & (x <= 65)
        image[stem] = (40, 185, 75)
        self.assertIsNone(stem_transition(image, np.zeros_like(image), radius, 12, 1))
        weight = stem_transition(image, image, radius, 12, 1)
        self.assertTrue((weight[radius <= 0.65] == 1).all())
        self.assertTrue((weight[stem] == 0).all())

    def test_two_views_and_depth_conflict(self):
        self.n["obs"][2]["z"] = 795
        self.assertFalse(self.agrees())
        self.n["obs"].pop()
        self.assertFalse(self.agrees())

    def test_wrong_frame_or_duplicate(self):
        self.n["owner"] = 2
        self.assertFalse(self.agrees())
        self.n["owner"] = 1
        self.scene.tracks.append(deepcopy(self.n))
        self.assertFalse(self.agrees())

    def test_lock_on_core_keeps_all_planes(self):
        with tempfile.TemporaryDirectory() as directory:
            scene = Scene(fixture(Path(directory) / "data"), 0, 1200)
            t = scene.tracks[0]
            t["ratio"] = 1.30
            build_guard(scene)
            locked = np.zeros_like(scene.mask)
            locked[t["y"], t["x"]] = True
            events = np.zeros_like(scene.src)
            planes = [
                scene.rgb,
                scene.z,
                scene.mask,
                scene.overlay,
                scene.src,
                scene.provenance,
                locked,
                events,
            ]
            original = [v.copy() for v in planes]
            record = process(scene, t, locked, events, 1.12)
            self.assertEqual(record["decision"], "overlap_review")
            for before, after in zip(original, planes):
                np.testing.assert_array_equal(before, after)
