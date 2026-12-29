import unittest
import numpy as np
from importlib.util import find_spec

if find_spec("scipy") is None or find_spec("numba") is None:
    raise unittest.SkipTest("Install the scanline extra for these tests")
from rowguard.tracks import solve, anchor, consistent
from rowguard.ownership import reroute, assess, project
from rowguard.protect import status

from pathlib import Path
from tempfile import TemporaryDirectory
import json

from rowguard.scanline_demo import fixture
from rowguard.scanline import scanline
from rowguard.io_utils import read


class ResearchPipeline(unittest.TestCase):
    def test_five_frames(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = fixture(root / "sample")
            case = root / "case"
            result = scanline(path, case)
            self.assertGreater(result["tracks"], 0)
            base = case / "registered"
            logs = json.loads((base / "seams.json").read_text())
            self.assertEqual(len(logs), 4)
            self.assertEqual([item["origin"] for item in logs], [360, 440, 520, 600])
            records = json.loads((base / "input.json").read_text())["tracks"]
            self.assertTrue(any(t.get("map") and t["state"] == "whole" for t in records))
            z = read(case / "final/depth.png")
            mask = read(case / "final/mask.png") > 0
            self.assertEqual(z.shape, (900, 1040))
            self.assertTrue(mask[210, 417])
            self.assertTrue(np.all(z[mask] == 800))
            self.assertFalse(mask[-1, -1])
            with self.assertRaises(ValueError):
                scanline(path, case)

    def test_bad_motion(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = fixture(root / "sample")
            doc = json.loads(path.read_text())
            doc["frames"][2]["origin"] = 500
            path.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "monotone"):
                scanline(path, root / "out")


class ScanlineTest(unittest.TestCase):
    def test_similar_neighbours(self):
        # Shift a close pair together. A narrow local search alone may
        # select the partner 22 px away even though both are in view.
        import cv2 as cv

        a = np.zeros((100, 180), np.uint8)
        cv.circle(a, (55, 50), 10, 163, -1)
        cv.circle(a, (77, 50), 10, 157, -1)
        cv.line(a, (80, 20), (85, 40), 130, 5)
        b = np.roll(a, 46, axis=1)
        self.assertFalse(consistent(a, b, 77, 50, 101, 50))
        self.assertTrue(consistent(a, b, 77, 50, 123, 50))

    def test_cover_rejoin(self):
        # Competing local match must yield to the better global assignment.
        paths = solve(6, [(0, 2, 1), (0, 3, 3), (1, 2, 2), (2, 4, 2), (3, 5, 4)])
        self.assertEqual(paths, [[0, 3, 5], [1, 2, 4]])
        self.assertEqual(solve(3, [(0, 2, 10)]), [[0, 2], [1]])
        self.assertRaises(ValueError, solve, 2, [(1, 0, 1)])

    def test_stall(self):
        obs = [dict(x=x, y=64, q=0.8, i=i) for i, x in enumerate([345, 361, 359, 365])]
        self.assertEqual(anchor(obs, [0, 0, 0, 7]), ("cross", 360 + 7 - 7 / 6, 64))
        self.assertEqual(anchor(obs, [0, 0, 0, 0]), None)
        self.assertEqual(anchor(obs[1:3], [0, 12, 24])[0], "end")
        self.assertEqual(anchor(obs[1:3], [0, 12, 24, 36]), None)

    def test_offsets(self):
        d = {"cost": np.zeros((180, 100), np.float32), "offsets": np.full((2, 180, 100, 2), 64)}
        self.assertEqual(project(d, 1, dict(x=311, y=95, r=9)), (50, 94, 9))

    def test_one_owner(self):
        for a, b, state in [(39, 61, "double"), (61, 39, "missing"), (50, 50, "split")]:
            d = {"cost": np.zeros((230, 100), np.float32)}
            path = np.full(230, 50, np.float32)
            u, v = (a, 115, 10), (b, 115, 10)
            self.assertEqual(status(path, u, v), state)
            items = [(u, v, 0.95, 0.32, {})]
            new = reroute(d, path, items, [], [])
            self.assertEqual(status(new, u, v), "whole")
            self.assertGreater(assess(new, u, v)[0], 0.97)
            # Never move a protected hanger to satisfy a conflicting fruit.
            locked = reroute(d, path, items, [("hanger", 75, 135, 31, 98)], [])
            np.testing.assert_array_equal(locked, path)


import cv2 as cv
from rowguard.depth_refine import Band
from rowguard.contour import tile, apply_depth
from rowguard.protect import protect, associate, plan

L3 = Band(0, 1200)


class TestRepair(unittest.TestCase):
    def test_bridge(self):
        im = np.zeros((64, 140, 3), np.uint8)
        im[21:41, 5:135] = (92, 177, 131)
        z = np.full(im.shape[:2], 2600, np.uint16)
        z[21:41, 5:42] = 660
        z[21:41, 91:135] = 684
        src = np.full_like(z, 3)

        def repaired():
            return tile(im, z, src, L3.mask(z), 1, L3)[0]

        self.assertTrue(660 <= repaired()[30, 67] <= 684)
        src[30, 67] = 1
        # An edge proposal can appear in the display-only layer but must
        # never override a conflicting sensor reading or enter strict Z.
        proposal = repaired()
        actual = z.copy()
        strict, conflict = apply_depth(
            actual, src.copy(), np.full_like(src, 7), proposal, L3.mask(z), L3
        )
        self.assertFalse(strict[30, 67])
        self.assertEqual(actual[30, 67], 2600)
        self.assertEqual(conflict[30, 67], proposal[30, 67] > 0)
        src[30, 67] = 3
        im[:, 51:54] = 0
        self.assertEqual(repaired()[30, 67], 0)
        im[21:41, 51:54] = (92, 177, 131)
        z[z == 684] = 905
        self.assertEqual(repaired()[30, 67], 0)

    def test_mask(self):
        im = np.zeros((80, 80, 3), np.uint8)
        cv.circle(im, (40, 40), 17, (15, 44, 185), -1)
        z = np.full(im.shape[:2], 2450, np.uint16)
        cv.circle(z, (40, 40), 13, 855, -1)
        src = np.full_like(z, 3)
        patch = tile(im, z, src, L3.mask(z), 1, L3)[0]
        self.assertEqual(patch[40, 55], 855)
        self.assertEqual(patch[40, 61], 0)
        short = Band(0, 800)
        self.assertFalse(tile(im, z, src, short.mask(z), 1, short)[0].any())

    def test_owner(self):
        for x, u, state in [(42, 58, "double"), (58, 42, "missing"), (50, 50, "split")]:
            pair = np.zeros((2, 180, 100, 3), np.uint8)
            for im, col in zip(pair, [x, u]):
                cv.circle(im, (col, 90), 11, (20, 35, 196), -1)
            depth = np.full(pair.shape[:3], 760, np.uint16)
            path = np.full(180, 50, np.float32)
            d = dict(image=pair, depth=depth, cost=np.zeros((180, 100), np.float32))
            _, a = protect(d, path, L3, [])
            self.assertEqual(len(a), 1)
            self.assertEqual((a[0]["before"], a[0]["after"]), (state, "whole"))
            depth[1] = 985
            self.assertFalse(protect(d, path, L3, [])[1])

    def test_ambiguous(self):
        a = (50, 30, 10, 825, np.array([10, 30, 180]))
        self.assertEqual(list(associate([a, a], [a])), [])

    def test_partial_hanger(self):
        pair = np.zeros((2, 340, 110, 3), np.uint8)
        for im, x in zip(pair, [45, 76]):
            im[75:275, x : x + 6] = 185
        path = np.full(340, 60, np.float32)
        path[72:140] = 35
        d = dict(
            image=pair,
            depth=np.full(pair.shape[:3], 1100, np.uint16),
            offsets=np.zeros((*pair.shape[:3], 2), np.int16),
            cost=np.zeros(pair.shape[1:3], np.float32),
            path=path,
        )
        new, notes, _ = plan(d, L3, partial=True)
        self.assertTrue(notes)
        self.assertTrue((new[75:275] < 45).all() or (new[75:275] > 81).all())


class TestFruitRim(unittest.TestCase):
    def test_lower_yellow_and_measured_conflict(self):
        from rowguard.contour import finish

        im = np.zeros((970, 120, 3), np.uint8)
        cv.circle(im, (60, 918), 18, (12, 145, 175), -1)
        z = np.full(im.shape[:2], 2348, np.uint16)
        z[904:920, 49:72] = 850
        src = np.full_like(z, 4, dtype=np.uint8)
        src[928, 60] = 1
        src[928, 61] = 2
        strict, visual, _ = finish(im, z, src, L3.mask(z), 1, L3)
        self.assertTrue(visual[928, 59:62].all())
        self.assertTrue(strict[928, 59])
        self.assertFalse(strict[928, 60:62].any())
        self.assertEqual(list(z[928, 59:62]), [850, 2348, 2348])
        self.assertEqual(list(src[928, 59:62]), [7, 1, 2])
        self.assertFalse(visual[945, 60])

    def test_background_and_rail(self):
        from rowguard.contour import fruit_rim

        im = np.zeros((120, 140, 3), np.uint8)
        im[35:38, :] = (20, 182, 150)
        im[48:70, :] = 190
        cv.circle(im, (70, 95), 15, (10, 30, 205), -1)
        z = np.full(im.shape[:2], 850, np.uint16)
        z[80:] = 2100
        z[:, 45:56] = 2100
        self.assertFalse(fruit_rim(im, z, L3.mask(z), 1, L3).any())
        self.assertFalse(fruit_rim(im, z, L3.mask(z), 1, Band(900, 1200)).any())

    def test_dim_distant_fruit_touching_lit_rim(self):
        from rowguard.contour import fruit_rim

        im = np.zeros((90, 100, 3), np.uint8)
        cv.circle(im, (40, 45), 17, (8, 18, 205), -1)
        cv.circle(im, (61, 45), 9, (5, 16, 78), -1)
        z = np.full(im.shape[:2], 1495, np.uint16)
        cv.circle(z, (40, 45), 14, 850, -1)
        repair = fruit_rim(im, z, L3.mask(z), 1, L3)
        self.assertEqual(repair[45, 24], 850)
        self.assertEqual(repair[45, 62], 0)
