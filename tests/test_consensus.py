import unittest
from rowguard.fruit_consensus import fuse, line, guard_occlusion, support


class ConsensusTest(unittest.TestCase):
    def test_new_box_requires_two_views(self):
        box = [10, 5, 30, 25, 0.82]
        rev = [70, 5, 90, 25, 0.73]
        self.assertEqual(fuse([], [rev], [], 100), [])
        self.assertEqual(fuse([], [rev], [box], 100), [box])
        self.assertEqual(fuse([box], [rev], [box], 100), [box])

    def test_weak_one_to_one(self):
        a = [10, 5, 30, 25, 0.26]
        self.assertEqual(fuse([a], [], [], 100), [])
        self.assertEqual(len(fuse([a, [12, 5, 32, 25, 0.26]], [[70, 5, 90, 25, 0.8]], [], 100)), 1)

    def test_linear(self):
        def obs(i):
            return dict(origin=-i, x=2 + i, y=30)

        self.assertIsNone(line([obs(0), obs(35)], 1))
        self.assertAlmostEqual(line([obs(0), obs(110), obs(220)], 1)["slope"], 1)
        self.assertIsNone(line([obs(0), dict(obs(110), y=70), obs(220)], 1))

    def test_occluded(self):
        def track(fs, x, quality, z=720):
            return dict(
                quality=quality,
                status="counted",
                views=len(fs),
                depth_mm=z,
                x=x,
                y=200,
                path=[dict(frame=i, x=x, y=200, r=15) for i in fs],
            )

        a = track([1, 2, 3], 101, 0.6)
        b = track([0, 1, 4, 5, 6], 107, 0.8)
        self.assertEqual(guard_occlusion([a, b], 1), 1)
        self.assertEqual(a["status"], "review")
        self.assertEqual(b["status"], "counted")
        for q in [
            track([1, 2, 3], 101, 0.6, 800),
            track([1, 2, 4], 101, 0.6),
            track([5, 7, 8], 101, 0.6),
        ]:
            self.assertEqual(guard_occlusion([q, b], 1), 0)

    def test_support_distinct(self):
        a = dict(obs=[dict(frame=i, x=20, y=60) for i in range(3)], x=20, y=60)
        b = dict(a, depth_mm=710)
        self.assertEqual(support(a, [b], 700, 1), 0)
        b["obs"] = [dict(frame=i, x=20, y=85) for i in range(3)]
        self.assertEqual(support(a, [b], 700, 1), 1)
