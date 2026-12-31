"""多帧深度和独立长图弱框复核的边界测试。"""

import unittest
import numpy as np
from rowguard.fruit_joint import joint_candidate, fit_views
from rowguard.fruit_evidence import isolated_tiny, suspect_ribbon
from rowguard.panorama_yolo import mirror_support


def track():
    obs = [
        dict(
            x=i * 102 + 5,
            y=150 + i,
            r=14,
            y0=135 + i,
            y1=165 + i,
            origin=-100 * i,
            frame=i,
            detector_score=0.85,
            direct=True,
            depth_mm=z,
        )
        for i, z in enumerate([2537, 785, 789, 796, 798, 800])
    ]
    return dict(
        obs=obs,
        path=obs,
        quality=0.9,
        reason="果心深度冲突",
        status="review",
        x=340,
        y=153,
        anchor="cross",
    )


class JointTests(unittest.TestCase):
    model = dict(validated=True, factor_mm=813, min_mm=615, max_mm=915, check_p95_mm=18)

    def fit(self, t):
        return joint_candidate(t, 1, self.model, 500, 1200, [], 720)

    def test_outlier_and_conflicting_majority(self):
        t = track()
        self.assertEqual(self.fit(t)["depth_mm"], 796)
        t["obs"][1]["depth_mm"] = 1570
        self.assertIsNone(self.fit(t))

    def test_no_depth_stable_motion_and_drift(self):
        t = track()
        for n in t["obs"]:
            n.update(depth_mm=None, direct=False)
        self.assertEqual(self.fit(t)["depth_mm"], 797)
        t["obs"][2]["x"] += 35
        self.assertIsNone(self.fit(t))

    def test_short_and_stopped(self):
        t = track()
        self.assertIsNone(fit_views(t["obs"][:2], 1))
        for n in t["obs"]:
            n["origin"] = 0
        self.assertIsNone(self.fit(t))

    def test_dont_override_out_of_range(self):
        t = track()
        for n in t["obs"]:
            n["depth_mm"] = 1350
        self.assertIsNone(self.fit(t))
        t["status"] = "excluded"
        self.assertIsNone(self.fit(t))

    def test_unreliable_or_clipped(self):
        t = track()
        t["obs"][0]["direct"] = False
        self.assertIsNone(joint_candidate(t, 1, {"validated": False}, 500, 1200, [], 720))
        for n in t["obs"]:
            n["y1"] = n["y0"] + 5
        self.assertIsNone(self.fit(t))

    def test_mirror_is_one_to_one(self):
        self.assertEqual(
            mirror_support(
                [[0, 0, 20, 20, 0.8], [2, 0, 22, 20, 0.3]], [[80, 0, 100, 20, 0.6]], 100
            ),
            {0},
        )
        self.assertFalse(mirror_support([[0, 0, 20, 20, 0.3]], [], 100))

    def test_isolated_small(self):
        self.assertEqual(isolated_tiny([(0, 0), (30, 10), (300, 305)], [8, 8, 9], 1), {2})
        self.assertFalse(isolated_tiny([(0, 0), (30, 10), (300, 305)], [8, 8, 16], 1))

    def test_stem_partial_pair(self):
        from rowguard.fruit_evidence import flag_panorama

        a = dict(id="1", x1=5, y1=4, x2=23, y2=36, x=12, y=21, score=0.72)
        b = dict(id="2", x1=5, y1=4, x2=41, y2=36, x=25, y=21, score=0.38)
        rgb = np.full((50, 80, 3), [35, 100, 155], dtype="u1")
        audit = [dict(id="2", status="counted")]
        self.assertEqual(flag_panorama([a, b], audit, rgb, 1), [a])
        self.assertEqual(audit[0]["status"], "nested_partial")
        b["x1"] = 18
        self.assertEqual(len(flag_panorama([a, b], [], rgb, 1)), 2)

    def test_ribbon(self):
        im = np.full((48, 48, 3), (12, 90, 230), dtype=np.uint8)
        self.assertFalse(suspect_ribbon(im))
        im[:, :18] = (220, 60, 15)
        self.assertTrue(suspect_ribbon(im))
