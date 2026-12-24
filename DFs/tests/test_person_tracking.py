"""Video person tracking: one person is ONE person.   python -m unittest tests.test_person_tracking -v

Real pixels from the reported failure (tests/fixtures): person_a_thumb / person_a2_thumb are the SAME woman at two poses and zooms
(the old tracker listed her as 'Person 1' and 'Person 2'); blurred_face_user_screenshot is a different person in a different scene."""
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fakes import FakeVideoDet, write_indexed_video  # noqa: E402
from src.person_tracking import BaseTrack, PersonTracker, appearance, appearance_distance, box_contain  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def crop224(name):
    im = cv2.imread(os.path.join(FIX, name))
    h, w = im.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return cv2.cvtColor(cv2.resize(im[y:y + s, x:x + s], (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


A, A2, OTHER = crop224("person_a_thumb.png"), crop224("person_a2_thumb.png"), crop224("blurred_face_user_screenshot.png")
SHARP = np.random.default_rng(1).integers(60, 220, (224, 224, 3), dtype=np.uint8)


def box(x, y=100, w=100):
    return (x, y, x + w, y + int(w * 1.2))


def tracker(step=1, fps=10):
    return PersonTracker(step=step, fps=fps, make_track=lambda tid, obs: BaseTrack(tid, obs))


def det(b, crop, q=0.8, st="ok"):
    return (b, crop, q, st)


class Appearance(unittest.TestCase):
    def test_same_person_is_close_and_different_person_is_far(self):
        same = appearance_distance(appearance(A), appearance(A2))
        diff = min(appearance_distance(appearance(A), appearance(OTHER)), appearance_distance(appearance(A2), appearance(OTHER)))
        self.assertLess(same, 0.35)
        self.assertGreater(diff, 0.70)
        self.assertGreater(diff, 2 * same)

    def test_robust_to_flip_brightness_and_zoom(self):
        rng = np.random.default_rng(0)
        base = appearance(A)
        for _ in range(25):
            x = A[:, ::-1] if rng.random() < .5 else A
            x = np.clip(x.astype(np.float32) * rng.uniform(.8, 1.2) + rng.uniform(-12, 12), 0, 255).astype(np.uint8)
            z = rng.uniform(1.0, 1.3)
            s = int(224 / z)
            o = (224 - s) // 2
            x = cv2.resize(x[o:o + s, o:o + s], (224, 224))
            self.assertLess(appearance_distance(base, appearance(x)), 0.50)

    def test_unknown_appearance_is_neutral(self):
        self.assertEqual(appearance_distance(None, appearance(A)), 0.5)


class OnePersonStaysOnePerson(unittest.TestCase):
    def test_reported_case_head_turn_and_zoom_does_not_create_a_second_person(self):
        """Seconds 0-1.33: face smaller, other pose, blurry (poor). Then it jumps and zooms. Old tracker: two people."""
        t = tracker()
        for fi in range(0, 9):
            t.update(fi, [det(box(40, 90, 70), A2, 0.2, "poor")])
        for fi in range(9, 55):
            t.update(fi, [det(box(240, 60, 150), A, 0.8, "ok")])          # moved 200 px, doubled in size: no overlap at all
        people, ignored = t.finalize(55, 12)
        self.assertEqual(len(people), 1, [(p.tid, len(p.obs)) for p in people])
        self.assertEqual(len(people[0].obs), 55)
        self.assertEqual(ignored, 0)

    def test_old_tracker_would_have_split_this(self):
        """Documents WHY: no overlap and a centre distance of ~2.7 face-widths fails the old 'IoU > 0.10 or dist < 0.6' rule."""
        from src.person_tracking import box_iou, center_dist
        a, b = box(40, 90, 70), box(240, 60, 150)
        self.assertEqual(box_iou(a, b), 0.0)
        self.assertGreater(center_dist(a, b), 0.6)

    def test_gap_in_detections_is_bridged(self):
        t = tracker()
        for fi in list(range(0, 6)) + list(range(14, 30)):                 # 8 samples without a detection
            t.update(fi, [det(box(150), A)])
        people, _ = t.finalize(30, 12)
        self.assertEqual(len(people), 1)

    def test_duplicate_boxes_on_one_face_are_one_face(self):
        t = tracker()
        for fi in range(20):
            t.update(fi, [det(box(150, 100, 100), A, 0.9), det(box(155, 104, 96), A, 0.7), det(box(170, 120, 60), A, 0.5)])
        people, _ = t.finalize(20, 12)
        self.assertEqual(len(people), 1)
        self.assertGreater(t.duplicates_removed, 30)

    def test_box_containment(self):
        self.assertGreater(box_contain((0, 0, 100, 100), (20, 20, 60, 60)), 0.99)


class DifferentPeopleStayDifferent(unittest.TestCase):
    def test_two_people_in_the_same_frames_are_never_merged(self):
        """Cannot-link: two faces in one frame are two people, however alike they look."""
        t = tracker()
        for fi in range(30):
            t.update(fi, [det(box(40), A, 0.8), det(box(400), A2, 0.8)])      # same look on purpose
        people, _ = t.finalize(30, 12)
        self.assertEqual(len(people), 2)

    def test_two_clearly_different_people_one_after_the_other(self):
        t = tracker()
        for fi in range(0, 20):
            t.update(fi, [det(box(150), A)])
        for fi in range(20, 40):
            t.update(fi, [det(box(150), OTHER)])
        people, _ = t.finalize(40, 12)
        self.assertEqual(len(people), 2)

    def test_people_crossing_paths_keep_their_identity(self):
        t = tracker()
        ids = []
        for fi in range(24):
            x1, x2 = 40 + fi * 20, 520 - fi * 20                             # they swap sides, passing each other
            t.update(fi, [det(box(x1), A), det(box(x2), OTHER)])
        people, _ = t.finalize(24, 12)
        self.assertEqual(len(people), 2)
        looks = [{round(appearance_distance(appearance(A), appearance(o.crop)), 2) < 0.4 for o in p.obs} for p in people]
        self.assertTrue(all(len(s) == 1 for s in looks), looks)               # no track mixes the two people

    def test_unreadable_fragment_is_not_a_person(self):
        t = tracker()
        for fi in range(40):
            t.update(fi, [det(box(150), A)] + ([det(box(500, 300, 40), OTHER, 0.1, "poor")] if fi in (7, 8, 9) else []))
        people, ignored = t.finalize(40, 12)
        self.assertEqual(len(people), 1)
        self.assertEqual(ignored, 1)

    def test_a_consistent_second_person_is_kept_even_if_blurry(self):
        t = tracker()
        for fi in range(40):
            t.update(fi, [det(box(40), A), det(box(500, 300, 40), OTHER, 0.1, "poor")])
        people, ignored = t.finalize(40, 12)
        self.assertEqual((len(people), ignored), (2, 0))                      # present throughout: a real (unreadable) person


class EndToEndVideo(unittest.TestCase):
    """A real mp4 file through the real VideoAnalyzer: decode, sample, detect, track, merge, decide."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.path = write_indexed_video(os.path.join(cls.tmp, "v.mp4"), 40)

    def run_video(self, script, probs_of=None, **kw):
        from src.video import VideoAnalyzer
        d = FakeVideoDet(script, probs_of)
        return VideoAnalyzer(d).run(self.path, max_frames=40, normalize=False, **kw), d

    def test_one_woman_who_turns_her_head_is_one_person(self):
        def script(i):
            return [(box(40, 90, 70), A2)] if i < 9 else [(box(200, 60, 120), A)]
        res, d = self.run_video(script)
        self.assertEqual(res.meta["people_tracked"], 1, res.tracks)
        self.assertEqual(len(res.tracks), 1)

    def test_two_real_people_are_two(self):
        res, _ = self.run_video(lambda i: [(box(30), A), (box(180), OTHER)])
        self.assertEqual(res.meta["people_tracked"], 2)

    def test_duplicate_detector_boxes_do_not_create_a_second_person(self):
        res, _ = self.run_video(lambda i: [(box(100, 80, 110), A), (box(104, 84, 104), A)])
        self.assertEqual(res.meta["people_tracked"], 1)
        self.assertGreater(res.meta["duplicate_boxes_removed"], 0)

    def test_blurry_background_face_fragment_is_ignored_not_listed(self):
        def script(i):
            return [(box(60, 60, 110), A)] + ([(box(230, 150, 40), OTHER)] if i in (3, 4) else [])
        res, _ = self.run_video(script)
        self.assertEqual(res.meta["people_tracked"], 1)
        self.assertEqual(res.meta["ignored_unreadable_detections"], 1)


if __name__ == "__main__":
    unittest.main()
