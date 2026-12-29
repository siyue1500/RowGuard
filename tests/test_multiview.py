"""Regression fixtures use invented numeric samples, never the output photos."""

import unittest
import cv2 as cv
import numpy as np
from rowguard.multiview import motion, evaluate
from rowguard.parallax import parallax_interior
from rowguard.shape_review import recover_grid, remap_rgb


class ViewCheck(unittest.TestCase):
    def setUp(self):
        self.obs = [
            dict(i=i, x=i * 100 + 10, y=30, origin=600 - i * 100, sim=0.92, alt=0.64)
            for i in range(5)
        ]
        self.image = np.full((41, 41, 3), (25, 153, 155), "u1")
        self.views = np.stack([self.image] * 5)
        self.depths = np.full((5, 41, 41), 800, "u2")
        self.z = self.depths[0].copy()
        self.pending = np.zeros((41, 41), bool)
        self.pending[23:25, 24:26] = True
        self.mask = ~self.pending

    def evaluate(self):
        return evaluate(
            self.image, self.mask, self.pending, self.obs, self.views, self.depths, 10, 1
        )

    def estimate(self):
        return parallax_interior(
            self.image, self.mask, self.pending, self.z, self.obs, self.views, self.depths, 10, 1
        )

    def test_different_poses(self):
        self.assertAlmostEqual(motion(self.obs, 1)[1], 800)
        self.assertIsNone(motion(self.obs, 1, far=700))
        self.assertIsNone(motion(self.obs[:2] * 3, 1))
        self.assertIsNone(motion([dict(q, alt=0.91) for q in self.obs], 1))

    def test_unit_scale(self):
        large = [dict(q, x=q["x"] * 3, y=q["y"] * 3, origin=q["origin"] * 3) for q in self.obs]
        self.assertAlmostEqual(motion(large, 3)[1], 800)
        self.assertIsNone(motion(self.obs, 1, near=900))

    def test_projection(self):
        ok, est, value, frame, _ = self.evaluate()
        self.assertTrue(np.array_equal(ok, self.pending))
        self.assertFalse(est.any())
        self.assertTrue((value[ok] == 800).all())
        self.assertTrue((frame[ok] > 0).all())

    def test_hole_and_motion(self):
        self.depths[:, self.pending] = 0
        ok, est, value, frame, _ = self.evaluate()
        self.assertFalse(ok.any())
        self.assertTrue(np.array_equal(est, self.pending))
        self.assertFalse(frame[est].any())
        self.depths[:] = 0
        self.assertIsNone(self.evaluate())
        take, z, info = self.estimate()
        self.assertEqual(info["observed"], 0)
        self.assertEqual(z, 800)
        self.assertTrue(np.array_equal(take, self.pending))
        self.obs = self.obs[:3]
        self.assertIsNone(self.estimate())

    def test_wrong_surface(self):
        self.views[:, self.pending] = (80, 55, 20)
        self.assertIsNone(self.estimate())
        self.assertIsNone(self.evaluate())

    def test_depth_conflict(self):
        self.depths[:] = 1630
        self.z[:] = 1630
        self.assertIsNone(self.evaluate())
        self.assertIsNone(self.estimate())

    def test_no_edge_bleed(self):
        for r in range(8, 20):
            grid = recover_grid(r, 0.61)
            self.assertGreater(np.diff(grid[..., 0], axis=1).min(), 0.68)
            valid = grid[..., 0] < len(grid) // 2
            rgb = np.full((*valid.shape, 3), 170, "u1")
            projected = remap_rgb(rgb, valid, grid)
            kept = cv.remap(np.uint8(valid), grid, None, cv.INTER_NEAREST) > 0
            self.assertTrue(np.all(projected[kept] == 170))
            self.assertFalse(projected[~kept].any())
