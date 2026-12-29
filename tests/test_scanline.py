import unittest
import numpy as np
from importlib.util import find_spec

if find_spec("scipy") is None or find_spec("numba") is None:
    raise unittest.SkipTest("Install the scanline extra for these tests")
from rowguard.tracks import solve, anchor, consistent
from rowguard.ownership import Controller, reroute, assess, project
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
            manifest = json.loads((base / "input.json").read_text())
            self.assertEqual(manifest["reference_mm"], 800)
            records = manifest["tracks"]
            self.assertTrue(any(t.get("map") and t["state"] == "whole" for t in records))
            z = read(case / "final/depth.png")
            mask = read(case / "final/mask.png") > 0
            self.assertEqual(z.shape, (900, 1040))
            self.assertTrue(mask[210, 417])
            self.assertTrue(np.all(z[mask] == 800))
            self.assertFalse(mask[-1, -1])
            with self.assertRaises(ValueError):
                scanline(path, case)

    def test_custom_reference_is_shared_by_tracking_and_disparity(self):
        from rowguard.io_utils import write

        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = fixture(root / "sample")
            doc = json.loads(path.read_text())
            for value in [True, -4, 0, 65536, "900", None, float("nan")]:
                doc["reference_mm"] = value
                path.write_text(json.dumps(doc))
                with self.assertRaisesRegex(ValueError, "reference_mm"):
                    scanline(path, root / "invalid")
            # 参考平面与果实同步调整到 1500 mm，帧间位移仍为 80 像素。
            # 如果轨迹误用原来的 800，预测偏差超过门限，无法建立跨帧连接。
            for frame in doc["frames"]:
                depth_file = path.parent / frame["depth"]
                z = read(depth_file)
                z[z == 800] = 1500
                write(depth_file, z)
            doc["reference_mm"] = 1500
            path.write_text(json.dumps(doc))
            case = root / "case"
            scanline(path, case, far=1600)
            base = case / "registered"
            manifest = json.loads((base / "input.json").read_text())
            self.assertEqual(manifest["reference_mm"], 1500)
            self.assertTrue(any(t["mode"] == "cross" for t in manifest["tracks"]))
            votes = read(base / "disparity.png")
            self.assertGreater(np.count_nonzero(votes == 1500), 5)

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
    def test_4k_track_is_not_reassigned_after_native_projection(self):
        t = dict(mode="cross", stable=True, x=380, obs=[
            dict(i=9, x=380, y=40, r=7, q=0.92), dict(i=8, x=280, y=40, r=7, q=0.92)
        ])
        control = Controller([t], np.arange(0, 901, 100), 3)
        d = dict(cost=np.zeros((80, 100), "f"), offsets=np.zeros((2, 80, 100, 2), "i2"))
        for i in range(9):
            control.choose(d, np.full(80, 55.0), [], [])
            if i == 0:
                # scanline 在第一次确定来源后切换回原生像素。1140 落在更晚的参考条带中。
                t["x"] = 3 * (360 + t["a"][0])
        self.assertEqual(t["x"], 1140)
        self.assertEqual(t["frames"], [9, 8])
        self.assertEqual(t["owner"], 9)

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
    def test_colour_rim_accepts_raw_empty_pixel_only(self):
        from rowguard.contour import finish

        im = np.zeros((100, 160, 3), np.uint8)
        cv.circle(im, (40, 50), 20, (15, 44, 200), -1)
        cv.circle(im, (120, 50), 20, (15, 44, 200), -1)
        z = np.zeros(im.shape[:2], np.uint16)
        cv.circle(z, (40, 50), 14, 800, -1)
        src = (z > 0).astype(np.uint8)
        z[48:51, 57] = 1700
        src[48:51, 57] = (0, 1, 2)
        strict, visual, _ = finish(im, z, src, L3.mask(z), 1, L3)
        self.assertTrue(strict[51, 57])
        self.assertEqual((z[51, 57], src[51, 57]), (800, 7))
        self.assertTrue(visual[48:51, 57].all())
        self.assertFalse(strict[48:51, 57].any())
        self.assertEqual(z[48:51, 57].tolist(), [1700] * 3)
        self.assertEqual(src[48:51, 57].tolist(), [0, 1, 2])
        self.assertFalse(strict[:, 80:].any())
        self.assertFalse(src[:, 80:].any())

    def test_raw_holes_require_consistent_disparity_or_nearby_surface(self):
        from unittest.mock import patch
        from rowguard.depth_refine import refine_depth

        im = np.zeros((900, 240, 3), np.uint8)
        for x in (35, 95, 155):
            cv.circle(im, (x, 60), 24, (17, 57, 195), -1)
        z = np.zeros(im.shape[:2], np.uint16)
        src = np.zeros_like(z, dtype=np.uint8)
        z[58:61, 34] = 1600
        src[58:61, 34] = (0, 1, 2)

        def disparity(load, spans, distance, top, *args, **kwargs):
            votes = np.zeros(top.shape[:2], np.uint16)
            votes[60, 28:43:7] = [798, 800, 802]
            votes[60, 95] = 811
            votes[60, 148:163:7] = [800, 1010, 808]
            votes[60, 208:223:7] = 800
            return votes

        with patch("rowguard.depth_refine.disparity", side_effect=disparity):
            refine_depth(None, [], [], im, z, src, 1, L3)
        self.assertEqual((z[60, 35], src[60, 35]), (800, 4))
        self.assertEqual(z[58:61, 34].tolist(), [1600] * 3)
        self.assertEqual(src[58:61, 34].tolist(), [0, 1, 2])
        # 孤立视差、深度不一致和黑背景均不能补齐。
        self.assertFalse(z[:, 65:].any())
        self.assertFalse(src[:, 65:].any())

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


class TestJointGeometry(unittest.TestCase):
    def test_warm_peak_in_greenery(self):
        from rowguard.tracks import warm_centres

        im = np.zeros((120, 130, 3), np.uint8)
        cv.line(im, (88, 0), (20, 116), (79, 194, 134), 18)
        cv.circle(im, (57, 65), 16, (28, 153, 191), -1)
        cv.circle(im, (60, 65), 3, (176, 207, 235), -1)
        depth = np.full(im.shape[:2], 635, np.uint16)
        peaks = warm_centres(im, depth, L3)
        self.assertEqual(len(peaks), 1)
        self.assertLess(np.hypot(peaks[0][0] - 57, peaks[0][1] - 65), 3)
        self.assertFalse(warm_centres(im, depth, Band(750, 1200)))

    @staticmethod
    def obs(label, x, camera_x, z=650, views=4):
        return dict(
            id=label,
            x=x,
            y=70,
            stable=True,
            obs=[dict(x=camera_x + i * 104, y=70, i=i, r=15, z=z) for i in range(views)],
        )

    def test_pair_rejects_weak_evidence(self):
        from rowguard.shape import pair_offsets

        m = np.eye(2, dtype=np.float32) * -0.2
        props = [
            (dict(id=k, x=x, y=70, r=15, frame=0, sensor_xy=[cx, 70], room=25), m)
            for k, x, cx in [("a", 70, 180), ("b", 102, 222)]
        ]
        good = [self.obs("a", 70, 180), self.obs("b", 102, 222)]
        self.assertEqual(pair_offsets(props, good), {"a": -5, "b": 5})
        for b in [
            self.obs("b", 102, 222, z=900),
            self.obs("b", 102, 222, views=2),
            self.obs("b", 102, 200),
        ]:
            self.assertFalse(pair_offsets(props, [good[0], b]))
        self.assertFalse(pair_offsets(props, good + [self.obs("third", 130, 240)]))
        props[1][0]["frame"] = 1
        self.assertFalse(pair_offsets(props, good))

    def test_remeasure_at_new_centres(self):
        from rowguard.shape import fit, check_field

        # Two distorted cores in a known shared camera, with no hand-defined output shape.
        tracks = [self.obs("a", 70, 180), self.obs("b", 102, 222)]
        with TemporaryDirectory() as folder:
            files = []
            yy, xx = np.indices((95, 95), dtype=np.float32)
            for t in tracks:
                p = Path(folder) / (t["id"] + ".npz")
                np.savez(
                    p,
                    mx=t["obs"][0]["x"] + (xx - 47) * 1.3125,
                    my=yy + 23,
                    xy=[47, 47, 15, t["x"], 70, 0],
                    alike=np.ones_like(xx, dtype=bool),
                )
                files.append(p)
            field, rows = fit((155, 190), files, tracks)
            self.assertGreater(check_field(field)[0], 0.4)
            self.assertEqual([r.get("shift_x") for r in rows], [-5, 5])
            for r in rows:
                self.assertLess(r["after"], 1.1)
                self.assertAlmostEqual(r["valid"], 1)
                x = r["x"] + r["shift_x"]
                self.assertLess(abs(x + field[70, x, 0] - r["x"]), 0.6)

    def test_overlay_is_excluded_only_in_footer(self):
        from rowguard.io_utils import write
        from rowguard.scanline import registration

        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = fixture(root / "inputs")
            cfg = json.loads(path.read_text())
            cfg.update(alignment_height=900, height=944, footer_bgr=[150, 0, 0])
            for f in cfg["frames"]:
                for name in ["rgb", "depth", "source"]:
                    dest = path.parent / f[name]
                    img = read(dest)
                    new = cv.copyMakeBorder(img, 0, 44, 0, 0, cv.BORDER_REPLICATE)
                    if name == "rgb":
                        new[900:] = (48, 72, 60)
                        new[919:923] = (150, 0, 0)
                        new[770, 44] = (150, 0, 0)
                    if name == "depth":
                        new[900:] = 804
                        new[770, 44] = 804
                    write(dest, new)
            path.write_text(json.dumps(cfg))
            reg = root / "out"
            registration(path, reg)
            mask = read(reg / "mask.png")
            self.assertEqual(mask.shape, (944, 1040))
            self.assertFalse(mask[919:923].any())
            self.assertTrue(mask[943].all())
            self.assertTrue(mask[770, 44])
            cfg["alignment_height"] = 959
            path.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "height"):
                registration(path, root / "bad")

    def test_moving_pairs_do_not_collide(self):
        from rowguard.shape import pair_offsets

        m = np.eye(2, dtype=np.float32) * -0.2
        # Individually safe at their initial centres. Moving both would put
        # the central two fruit only 24 pixels apart with combined radius 30.
        props = []
        tracks = []
        for i, (x, cx) in enumerate([(70, 180), (102, 222), (136, 260), (168, 302)]):
            label = str(i)
            tracks.append(self.obs(label, x, cx))
            props.append(
                (dict(id=label, x=x, y=70, r=15, frame=i // 2, sensor_xy=[cx, 70], room=25), m)
            )
        partners = {}
        offsets = pair_offsets(props, tracks, partners)
        self.assertEqual(offsets, {"0": -5, "1": 5})
        self.assertEqual(partners, {"0": "1", "1": "0"})

    def test_bad_overlap_keeps_distant_pair(self):
        from rowguard.shape import fit

        tracks = []
        with TemporaryDirectory() as folder:
            files = []
            yy, xx = np.indices((95, 95), dtype=np.float32)
            for i, (x, cx) in enumerate([(70, 180), (102, 222), (276, 180), (308, 222)]):
                label = str(i)
                t = self.obs(label, x, cx)
                tracks.append(t)
                p = Path(folder) / (label + ".npz")
                np.savez(
                    p,
                    mx=cx + (xx - 47) * 1.3125,
                    my=yy + 23,
                    xy=[47, 47, 15, x, 70, i // 2],
                    alike=np.ones_like(xx, dtype=bool),
                )
                files.append(p)
            from unittest.mock import patch
            from rowguard.shape import measure

            def inspect_map(path, field=None, move=0):
                result = measure(path, field, move)
                if path.stem == "0" and move:
                    result.update(valid=0.5)
                return result

            with patch("rowguard.shape.measure", inspect_map):
                _, rows = fit((150, 380), files, tracks)
            self.assertEqual([r.get("shift_x", 0) for r in rows], [0, 0, -5, 5])
