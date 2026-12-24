"""Per-face tracking: one person's data can never leak into another person's verdict.   python -m unittest tests.test_tracking -v"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.tracking import FaceTracker, iou  # noqa: E402


class Assignment(unittest.TestCase):
    def test_every_face_gets_its_own_track(self):
        tr = FaceTracker()
        tk = tr.assign([(0, 0, 100, 100), (300, 0, 400, 100), (600, 0, 700, 100)], 0.0)
        self.assertEqual(len({t.id for t in tk}), 3)
        self.assertEqual(sorted(t.id for t in tk), [1, 2, 3])          # small, stable ids

    def test_assignment_is_one_to_one_even_for_overlapping_neighbours(self):
        """Old code: both faces could grab the same smoothed entry and the entry's box was overwritten in between."""
        tr = FaceTracker()
        a, b = (0, 0, 100, 100), (70, 0, 170, 100)                      # neighbours overlapping by 30 px (IoU ~0.18)
        t1 = tr.assign([a, b], 0.0)
        t2 = tr.assign([(5, 0, 105, 100), (75, 0, 175, 100)], 0.1)       # both moved 5 px
        self.assertEqual([t.id for t in t2], [t.id for t in t1])
        t3 = tr.assign([(75, 0, 175, 100), (5, 0, 105, 100)], 0.2)       # order of detections swapped: ids follow the PERSON
        self.assertEqual([t.id for t in t3], [t2[1].id, t2[0].id])

    def test_each_track_is_used_at_most_once_per_frame(self):
        tr = FaceTracker()
        tr.assign([(0, 0, 100, 100)], 0.0)
        tk = tr.assign([(0, 0, 100, 100), (2, 2, 102, 102)], 0.1)       # two detections on top of one old track
        self.assertEqual(len({t.id for t in tk}), 2)

    def test_expired_tracks_are_forgotten_and_ids_are_reused(self):
        tr = FaceTracker(ttl=1.0)
        first = tr.assign([(0, 0, 100, 100)], 0.0)[0]
        again = tr.assign([(0, 0, 100, 100)], 5.0)[0]                    # 5 s later: a NEW person, no inherited state
        self.assertEqual(again.n_obs, 0)
        self.assertIsNone(again.probs)
        self.assertEqual(again.id, first.id)                             # smallest free id: ids never grow without bound

    def test_far_apart_boxes_do_not_match(self):
        tr = FaceTracker()
        a = tr.assign([(0, 0, 100, 100)], 0.0)[0]
        b = tr.assign([(800, 0, 900, 100)], 0.1)[0]
        self.assertNotEqual(a.id, b.id)


class Smoothing(unittest.TestCase):
    def test_smoothing_is_per_track(self):
        tr = FaceTracker(ema=0.6)
        a, b = tr.assign([(0, 0, 100, 100), (400, 0, 500, 100)], 0.0)
        real, fake = np.array([.95, .03, .02]), np.array([.05, .90, .05])
        for _ in range(8):
            tr.smooth(a, real)
            tr.smooth(b, fake)
        self.assertGreater(a.probs[0], 0.94)                             # untouched by the fake neighbour
        self.assertLess(b.probs[0], 0.06)
        self.assertEqual((a.n_obs, b.n_obs), (8, 8))

    def test_first_observation_is_used_as_is(self):
        tr = FaceTracker()
        t = tr.assign([(0, 0, 10, 10)], 0.0)[0]
        np.testing.assert_allclose(tr.smooth(t, [.2, .3, .5]), [.2, .3, .5])

    def test_iou_basics(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)


if __name__ == "__main__":
    unittest.main()
