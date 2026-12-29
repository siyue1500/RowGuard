"""Synthetic ellipsoids only. No camera data or trained detector is required."""

import math
import unittest

import numpy as np

from rowguard.fruit_size import measure, summarize_size


class SizeTests(unittest.TestCase):
    def setUp(self):
        # D=800 mm，直径 40 × 50 × 40 mm，原帧焦距为 800 × 960 像素。
        self.cal = dict(width=180, height=140, fx=800, fy=960)
        y, x = np.ogrid[-34:35, -24:25]
        r2 = (x / 20) ** 2 + (y / 30) ** 2
        self.mask = r2 <= 1
        self.bbox = [50, 35, 99, 104]
        self.z = np.zeros((140, 180), np.uint16)
        self.src = np.ones_like(self.z, np.uint8)
        front = 800 - 20 * np.sqrt(1 - r2[self.mask])
        self.z[35:104, 50:99][self.mask] = np.rint(front).astype(np.uint16)
        self.expected = math.pi * 40**2 * 50 / 6000

    def sample(self, **kwargs):
        return measure(self.mask, self.bbox, self.z, self.src, self.cal, **kwargs)

    def test_known_ellipsoid(self):
        m = self.sample()
        self.assertEqual(m["size_reason"], "ok")
        self.assertAlmostEqual(m["width_mm"], 40, delta=0.4)
        self.assertAlmostEqual(m["height_mm"], 50, delta=0.4)
        self.assertAlmostEqual(m["center_depth_mm"], 800, delta=1)
        self.assertAlmostEqual(m["volume_cm3"], self.expected, delta=0.5)
        self.assertGreater(m["sensor_pixels"], 300)

    def test_invalid_calibration(self):
        for cal in (None, {}, dict(self.cal, fx=0), dict(self.cal, fy=float("nan"))):
            m = measure(self.mask, self.bbox, self.z, self.src, cal)
            self.assertIsNone(m["volume_cm3"])
        self.cal["width"] *= 3
        self.assertEqual(self.sample()["size_reason"], "resolution_mismatch")

    def test_filtered_depth(self):
        self.assertEqual(self.sample(far_mm=750)["size_reason"], "depth_out_of_band")
        self.assertEqual(self.sample(near_mm=850)["size_reason"], "depth_out_of_band")
        self.z[:, ::2] += 160
        self.assertEqual(self.sample()["size_reason"], "inconsistent_depth")
        self.src[:] = 9
        self.assertEqual(self.sample()["size_reason"], "insufficient_sensor_depth")
        self.src[:] = 1
        self.z[:] = 0
        self.assertIsNone(self.sample()["volume_cm3"])

    def test_geometry_rejections(self):
        self.mask[:2, :2] = True
        self.assertEqual(self.sample()["size_reason"], "fragmented_mask")
        self.mask[:2, :2] = False
        self.mask[:, :24] = False
        self.assertIsNone(self.sample()["volume_cm3"])
        self.mask[:] = True
        self.bbox = [0, 0, 49, 69]
        self.assertEqual(self.sample()["size_reason"], "frame_edge")

    def test_bounds_validation(self):
        with self.assertRaises(ValueError):
            self.sample(near_mm=1200)
        self.mask = self.mask[1:]
        with self.assertRaises(ValueError):
            self.sample()

    def test_partial_occlusion(self):
        # 肉眼仍能认出这颗果，但少了右边约五分之一的宽度，不能用它为整果估重。
        self.mask[:, 37:] = False
        self.assertEqual(self.sample()["size_reason"], "irregular_mask")

    def test_one_fruit_many_views(self):
        good = self.sample()
        bad = self.sample(far_mm=500)
        self.assertIsNone(summarize_size([], self.cal)["volume_cm3"])
        self.assertIsNone(summarize_size([bad], self.cal)["volume_cm3"])
        single = summarize_size([good, bad], self.cal)
        self.assertEqual(single["size_reason"], "single_view")
        self.assertIsNone(single["weight_g"])
        total = summarize_size([good, bad, good], dict(self.cal, density_g_cm3=0.95))
        self.assertEqual(total["views_measured"], 2)
        self.assertEqual(total["views_total"], 3)
        self.assertEqual(total["volume_cm3"], good["volume_cm3"])
        self.assertAlmostEqual(total["weight_g"], good["volume_cm3"] * 0.95, places=4)
        self.assertEqual(total["volume_spread_cm3"], 0)
        mixed = summarize_size([good, dict(good, volume_cm3=100)], self.cal)
        self.assertEqual(mixed["size_reason"], "inconsistent_views")
        self.assertIsNone(mixed["volume_cm3"])

    def test_weight_basis(self):
        samples = [dict(volume_cm3=10, weight_g=w) for w in (8, 9, 80)]
        good = self.sample()
        out = summarize_size([good], dict(samples=samples))
        self.assertAlmostEqual(out["weight_g"], 0.9 * good["volume_cm3"], places=4)
        for cal in [
            dict(samples=samples[:2]),
            dict(samples=samples, density_g_cm3=1.2),
            dict(density_g_cm3=-2),
            dict(samples=[{}] * 3),
        ]:
            m = summarize_size([good], cal)
            self.assertIsNone(m["weight_g"])
            self.assertIsNotNone(m["volume_cm3"])


if __name__ == "__main__":
    unittest.main()
