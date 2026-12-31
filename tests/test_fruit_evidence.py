"""Regression checks for volunteer track evidence and panorama review."""

import unittest
import numpy as np
from rowguard.fruit_evidence import appearance, motion_evidence, motion_candidate, flag_panorama
from rowguard.fruit_association import associate
from rowguard.sweep_compare import overlaps


def obs(z=720, n=6):
    return [
        dict(
            origin=-100 * i,
            x=40 + 100 * i * 810 / z,
            y=80,
            depth_mm=z,
            direct=False,
            frame=i,
            detector_score=0.86,
            r=12,
        )
        for i in range(n)
    ]


class Evidence(unittest.TestCase):
    def test_end_requires_sensor_and_out_of_view_projection(self):
        from rowguard.fruit_recovery import edge_evidence, nearby_conflict

        p = dict(x=672, y=420, r=15, frame=0, origin=200, direct=True)
        t = dict(
            anchor="end",
            depth_basis="sensor",
            views=1,
            best=p,
            depth_mm=820,
            quality=0.9,
            detector_score=0.9,
            path=[p],
            x=872,
            y=420,
        )
        model = dict(validated=True, factor_mm=810)

        def test(origins):
            return edge_evidence(t, origins, 720, 1, 500, 1200, model)

        self.assertGreater(test([200, 100, 0])["project_x"], 720)
        self.assertIsNone(test([200, 175, 0]))
        self.assertIsNone(test([200, 200, 200]))
        self.assertTrue(nearby_conflict(t, [dict(t, x=871)], 1))
        p.update(origin=0, x=24)
        self.assertLess(test([200, 100, 0])["project_x"], 0)
        p["direct"] = False
        self.assertIsNone(test([200, 100, 0]))

    def test_weak_track_and_planter_cannot_self_confirm(self):
        from rowguard.fruit_evidence import flag_tracks
        from rowguard.fruit_recovery import separate_centers

        p = dict(frame=0, x=10, y=20, r=10, x0=0, x1=20, y0=10, y1=30, direct=True)
        self.assertTrue(separate_centers(p, dict(p, x=28, x0=18, x1=38)))
        self.assertFalse(separate_centers(p, dict(p, x=12, x0=2, x1=22)))
        row = dict(
            x=100,
            y=50,
            status="counted",
            detector_score=0.3,
            obs=[dict(detector_score=0.3), dict(detector_score=0.28)],
        )
        self.assertEqual(flag_tracks([row], 1), {"weak_short": 1})
        self.assertEqual(row["status"], "review")
        pots = [
            dict(id=str(i), x1=x, y1=5, x2=x + 18, y2=24, x=x + 9, y=15, score=sc)
            for i, (x, sc) in enumerate([(1, 0.68), (26, 0.54)])
        ]
        self.assertEqual(
            flag_panorama(pots, [], np.full((32, 60, 3), [10, 20, 80], dtype="u1"), 1), []
        )

    def test_partial_border_pair(self):
        boxes = [
            dict(id=str(i), x=x, y=3, x1=l, x2=r, y1=0, y2=7, score=sc)
            for i, (x, l, r, sc) in enumerate(
                [(20, 14, 32, 0.53), (14, 0, 23, 0.41), (42, 34, 54, 0.4)]
            )
        ]
        audit = [dict(id=b["id"], status="counted") for b in boxes]
        kept = flag_panorama(boxes, audit, np.full((30, 60, 3), [15, 80, 150], dtype="u1"), 1)
        self.assertEqual([b["id"] for b in kept], ["0", "2"])
        self.assertEqual(audit[1]["status"], "border_duplicate")

    def test_single_outlier(self):
        p = obs()
        p[2]["x"] += 28
        fit = motion_evidence(p, 1, 810)
        self.assertEqual(fit["omit"], 2)
        self.assertEqual(fit["depth_mm"], 720)
        p[4]["x"] -= 31
        self.assertIsNone(motion_evidence(p, 1, 810))

    def test_endpoints_need_independent_support(self):
        p = obs(n=2)
        r = dict(obs=p, path=p, quality=0.9, color="red", anchor="end")
        model = dict(validated=True, factor_mm=810, check_p95_mm=15, min_mm=600, max_mm=850)
        self.assertEqual(motion_candidate(r, 1, model, 500, 1200)["depth_mm"], 720)
        self.assertIsNone(motion_candidate(r, 1, model, 500, 740))
        p[1]["depth_mm"] = None
        self.assertIsNone(motion_candidate(r, 1, model, 500, 1200))
        p[1]["depth_mm"] = 720
        p[0]["direct"] = True
        self.assertIsNone(motion_candidate(r, 1, model, 500, 1200))

    def test_far_background_cannot_link_stationary_object(self):
        p = obs(n=2)
        for q in p:
            q.update(
                depth_mm=8900,
                tone=(20, 80, 90),
                seed=None,
                votes=dict(red=1, green=0, orange=0, yellow=0),
            )
        p[1]["x"] = 51
        self.assertEqual(len(associate(p, 1, 810, far_mm=1200)), 2)
        p[1]["x"] = 140
        self.assertEqual(len(associate(p, 1, 810, far_mm=1200)), 1)

    def test_cluster_support_and_colour(self):
        self.assertEqual(appearance(0.4, 15, (148, 209, 172), True), "pale_cut")
        self.assertEqual(appearance(0.4, 15, (148, 209, 172), False), "")
        self.assertEqual(appearance(0.7, 25, (10, 30, 65), True), "dark_red")
        self.assertEqual(appearance(0.9, 14, (148, 209, 172), True), "")

    def test_weak_pair_and_distinct_fruit(self):
        def make(x, i):
            return dict(
                x1=x - 12,
                x2=x + 12,
                y1=2,
                y2=26,
                x=x,
                y=14,
                color="green",
                score=0.48 - i * 0.05,
                id=str(i),
            )

        p = [make(18, 0), make(27, 1), make(53, 2)]
        self.assertEqual(len(overlaps(p, 1)), 1)
        audit = [dict(id=t["id"], status="counted") for t in p]
        a = flag_panorama(p, audit, np.full((40, 80, 3), [30, 130, 100], dtype="u1"), 1)
        self.assertEqual([t["id"] for t in a], ["0", "2"])
        self.assertEqual(audit[1]["status"], "weak_duplicate")
