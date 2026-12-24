"""Live scanner with several people in view: every face is judged on its OWN data.   python -m unittest tests.test_live_multiface -v"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fakes import AI, FAKE, REAL, UNDECIDED, FakeGate, FakeLiveDet, frame, make_face, detect  # noqa: E402


def run(det, faces, steps=4, min_obs=2):
    """Feed the same group to the real LiveAnalyzer for a few steps; return (items, state) of the last step."""
    an = detect.LiveAnalyzer(det, cam=False, min_obs=min_obs)
    det.frames = faces
    out = None
    for _ in range(steps):
        out = an.step(frame())
    return out


def by_id(items):
    return {it["id"]: it["text"] for it in items}


class MultiPerson(unittest.TestCase):
    def test_three_real_people_and_one_fake_each_get_their_own_verdict(self):
        """The reported bug: with several people in the frame only one was REAL and the rest UNSURE / FAKE."""
        faces = [make_face(1, 60), make_face(2, 360), make_face(3, 660), make_face(4, 960)]
        det = FakeLiveDet({1: REAL, 2: REAL, 3: REAL, 4: FAKE}, gate=FakeGate())
        items, state = run(det, faces)
        texts = sorted(it["text"].split()[0] for it in items)
        self.assertEqual(texts, ["FAKE", "REAL", "REAL", "REAL"])
        self.assertEqual(state["verdict"], "fake")                       # headline = most severe person, as documented
        self.assertEqual(len(state["faces"]), 4)
        self.assertEqual(sorted(f["label"] for f in state["faces"]), ["fake", "real", "real", "real"])
        self.assertIn("3 REAL", state["reason"])                         # the summary tells the user it is only ONE person

    def test_all_real_group_is_real_for_everybody(self):
        faces = [make_face(i, 40 + 300 * (i - 1)) for i in range(1, 5)]
        items, state = run(FakeLiveDet({i: REAL for i in range(1, 5)}, gate=FakeGate()), faces)
        self.assertTrue(all(it["text"].startswith("REAL") for it in items), items)
        self.assertEqual(state["verdict"], "real")

    def test_verdict_follows_the_person_not_the_position(self):
        """Same people, different order / positions -> same verdict for the same person."""
        probs = {1: REAL, 2: FAKE, 3: AI, 4: REAL}
        a = run(FakeLiveDet(probs, gate=FakeGate()), [make_face(1, 60), make_face(2, 360), make_face(3, 660), make_face(4, 960)])[0]
        b = run(FakeLiveDet(probs, gate=FakeGate()), [make_face(4, 60), make_face(3, 360), make_face(2, 660), make_face(1, 960)])[0]
        self.assertEqual(sorted(i["text"] for i in a), sorted(i["text"] for i in b))

    def test_confidence_of_one_face_does_not_change_another(self):
        solo = run(FakeLiveDet({1: REAL}, gate=FakeGate()), [make_face(1, 300)])[0][0]["text"]
        crowd = run(FakeLiveDet({1: REAL, 2: FAKE, 3: UNDECIDED, 4: AI}, gate=FakeGate()),
                    [make_face(1, 300), make_face(2, 600), make_face(3, 900), make_face(4, 40)])[0]
        mine = [it["text"] for it in crowd if it["text"].startswith("REAL")]
        self.assertEqual(mine, [solo])

    def test_classifier_is_called_once_per_step_with_every_face_separately(self):
        det = FakeLiveDet({1: REAL, 2: FAKE, 3: REAL}, gate=FakeGate())
        run(det, [make_face(1, 60), make_face(2, 400), make_face(3, 800)], steps=1)
        self.assertEqual(sorted(det.infer_calls[0]), [1, 2, 3])


class HumanGateIsPerPerson(unittest.TestCase):
    def test_one_rejected_face_does_not_reject_the_others(self):
        """Old code stored ONE flag from the largest face; if it was 'non-human' every face was skipped until the next check."""
        faces = [make_face(1, 60, w=220), make_face(2, 500), make_face(3, 800)]        # face 1 is the largest
        det = FakeLiveDet({1: REAL, 2: REAL, 3: REAL}, gate=FakeGate(reject={1}))
        items, state = run(det, faces)
        t = by_id(items)
        self.assertEqual(sum(v.startswith("REAL") for v in t.values()), 2)
        self.assertEqual(sum(v.startswith("NON-HUMAN") for v in t.values()), 1)
        self.assertEqual(state["n_faces"], 2)
        self.assertEqual(state["verdict"], "real")                       # the two humans are judged, the creature does not poison them

    def test_cached_gate_result_between_checks_is_still_per_person(self):
        gate = FakeGate(reject={1})
        det = FakeLiveDet({1: REAL, 2: REAL}, gate=gate)
        an = detect.LiveAnalyzer(det, cam=False, clip_every=60.0)        # gate re-checks only when a person is new
        det.frames = [make_face(1, 60, w=220), make_face(2, 500)]
        for _ in range(4):
            items, _ = an.step(frame())
        self.assertEqual(len(gate.calls), 1)                             # cached per person, not re-run every frame
        self.assertEqual(sum(i["text"].startswith("REAL") for i in items), 1)
        self.assertEqual(sum(i["text"].startswith("NON-HUMAN") for i in items), 1)

    def test_a_new_person_is_gated_immediately_without_re_checking_the_others(self):
        gate = FakeGate()
        det = FakeLiveDet({1: REAL, 2: REAL}, gate=gate)
        an = detect.LiveAnalyzer(det, cam=False, clip_every=60.0)
        det.frames = [make_face(1, 100)]
        an.step(frame())
        det.frames = [make_face(1, 100), make_face(2, 600)]
        an.step(frame())
        self.assertEqual(gate.calls, [[1], [2]])


class NoSingleFrameVerdicts(unittest.TestCase):
    def test_new_face_is_analysing_first_then_decided(self):
        det = FakeLiveDet({1: FAKE}, gate=FakeGate())
        an = detect.LiveAnalyzer(det, cam=False, min_obs=2)
        det.frames = [make_face(1, 300)]
        items, state = an.step(frame())
        self.assertEqual(items[0]["text"], "ANALYSING...")
        self.assertEqual(state["verdict"], "scanning")
        items, state = an.step(frame())
        self.assertTrue(items[0]["text"].startswith("FAKE"))
        self.assertEqual(state["verdict"], "fake")

    def test_person_who_leaves_and_returns_starts_fresh(self):
        det = FakeLiveDet({1: FAKE}, gate=FakeGate())
        an = detect.LiveAnalyzer(det, cam=False)
        an.tracker.ttl = 0.0                                             # every frame is a new encounter
        det.frames = [make_face(1, 300)]
        for _ in range(3):
            items, _ = an.step(frame())
        self.assertEqual(items[0]["text"], "ANALYSING...")


class GenuineUnsureOnly(unittest.TestCase):
    def test_clear_faces_are_decided_and_only_a_toss_up_is_unsure(self):
        faces = [make_face(1, 60), make_face(2, 360), make_face(3, 660)]
        items, _ = run(FakeLiveDet({1: [.91, .06, .03], 2: [.30, .55, .15], 3: [.78, .14, .08]}, gate=FakeGate()), faces)
        t = sorted(i["text"].split()[0] for i in items)
        self.assertEqual(t, ["FAKE", "REAL", "UNSURE"])                  # 91 % real, 85 % not-real... and 78 % real is NOT enough

    def test_small_soft_faces_never_get_a_confident_ai_label(self):
        """Group members far from the camera are small; AI-GENERATED on them needs overwhelming evidence."""
        faces = [make_face(1, 100, w=80), make_face(2, 400, w=80)]       # 80 px faces = 'marginal'
        items, _ = run(FakeLiveDet({1: [.20, .05, .75], 2: [.20, .05, .75]}, gate=FakeGate()), faces)
        self.assertTrue(all(i["text"].startswith("UNSURE") for i in items), items)


class Capacity(unittest.TestCase):
    def test_more_than_six_people_are_analysed(self):
        faces = [make_face(i, 30 + 100 * i, w=90) for i in range(1, 9)]
        det = FakeLiveDet({i: REAL for i in range(1, 9)}, gate=FakeGate())
        items, state = run(det, faces)
        self.assertEqual(state["n_faces"], 8)
        self.assertEqual(len(det.infer_calls[-1]), 8)


class EngineBoxEasing(unittest.TestCase):
    def test_boxes_glide_from_their_own_previous_position_only(self):
        from src.live import LiveEngine
        eng = LiveEngine(type("A", (), {"state": {}})(), capture_factory=lambda: None)
        eng._ease([{"id": 1, "box": (0, 0, 100, 100), "text": "a", "color": "#fff"},
                   {"id": 2, "box": (110, 0, 210, 100), "text": "b", "color": "#fff"}])
        out = eng._ease([{"id": 2, "box": (120, 0, 220, 100), "text": "b", "color": "#fff"},      # order flipped, ids stay
                         {"id": 1, "box": (10, 0, 110, 100), "text": "a", "color": "#fff"}])
        b2, b1 = out[0]["box"], out[1]["box"]
        self.assertTrue(110 < b2[0] < 120, b2)                           # id 2 moved from ITS old x=110, not from id 1's x=0
        self.assertTrue(0 < b1[0] < 10, b1)


if __name__ == "__main__":
    unittest.main()
