"""Scenario matrix: every media category through the real image / video pipeline, judged by tools/validate_media.judge.
The CLASSIFIER is a stand-in (no PyTorch in CI); everything else - decoding, sampling, face quality gates, tracking, merging, decision
policy, provenance - is the real code.   python -m unittest tests.test_scenarios -v"""
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fakes import REAL, FakeVideoDet, Face, write_indexed_video  # noqa: E402
from test_person_tracking import A, A2, OTHER, box  # noqa: E402
from test_quality_gate import FakeImageDet, natural, natural_face  # noqa: E402
from test_video_provenance import C2PA_UUID, box as mp4box  # noqa: E402
from tools.validate_media import judge  # noqa: E402

BLUR = cv2.cvtColor(cv2.resize(cv2.imread(os.path.join(os.path.dirname(__file__), "fixtures", "blurred_face_user_screenshot.png")),
                               (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
GEMINI_LIKE = [.761, .184, .055]          # the numbers from the reported screenshot


class Images(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = natural()

    def verdict(self, faces, probs, img=None):
        return FakeImageDet(faces, probs).analyze_image(self.img if img is None else img, run_watermark=False).verdict

    def test_real_image(self):
        self.assertEqual(judge("real_images", self.verdict([natural_face(self.img)], [.95, .03, .02]))[0], "PASS")

    def test_ai_image(self):
        self.assertEqual(judge("ai_images", self.verdict([natural_face(self.img)], [.03, .05, .92]))[0], "PASS")

    def test_ai_image_with_uncertain_model_is_never_real(self):
        for p in (GEMINI_LIKE, [.60, .25, .15], [.55, .20, .25]):
            self.assertNotEqual(judge("ai_images", self.verdict([natural_face(self.img)], p))[0], "FAIL", p)

    def test_blurry_face_even_when_the_model_screams_ai(self):
        canvas = cv2.resize(cv2.imread(os.path.join(os.path.dirname(__file__), "fixtures", "blurred_face_user_screenshot.png")), (700, 656))
        face = Face((180, 150, 520, 560), 0.99, np.zeros((5, 2), np.float32), BLUR)
        for p in ([.03, .05, .92], [.96, .02, .02], [.05, .90, .05]):
            self.assertEqual(judge("blurry_faces", self.verdict([face], p, canvas))[0], "PASS", p)

    def test_blurred_whole_image(self):
        blurry = cv2.GaussianBlur(self.img, (0, 0), 4.5)
        self.assertEqual(judge("blurry_faces", self.verdict([natural_face(blurry)], [.03, .05, .92], blurry))[0], "PASS")

    def test_no_face_image(self):
        self.assertEqual(judge("no_face", self.verdict([], REAL))[0], "PASS")


class Videos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.path = write_indexed_video(os.path.join(cls.tmp, "v.mp4"), 40)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_video(self, script, probs, path=None):
        from src.video import VideoAnalyzer
        res = VideoAnalyzer(FakeVideoDet(script, lambda c: probs)).run(path or self.path, max_frames=40, normalize=False)
        return res.verdict, int(res.meta["people_tracked"]), res

    def test_single_person_real_video_incl_head_turn(self):
        script = lambda i: [(box(40, 90, 70), A2)] if i < 9 else [(box(200, 60, 120), A)]          # the reported split
        v, n, _ = self.run_video(script, [.96, .02, .02])
        self.assertEqual((n, v), (1, "real"))
        self.assertEqual(judge("single_person_video", v, n)[0], "PASS")

    def test_multi_person_video(self):
        v, n, _ = self.run_video(lambda i: [(box(30), A), (box(180), OTHER)], [.96, .02, .02])
        self.assertEqual(judge("multi_person_video", v, n, "scene_2p")[0], "PASS")

    def test_ai_video_is_flagged(self):
        v, n, _ = self.run_video(lambda i: [(box(100, 80, 110), A)], [.03, .05, .92])
        self.assertEqual(judge("ai_video", v, n)[0], "PASS")

    def test_gemini_like_confidence_is_never_real(self):
        """The reported clip: one person, REAL 76 %. Must not come out REAL."""
        v, n, _ = self.run_video(lambda i: [(box(100, 80, 110), A)], GEMINI_LIKE)
        self.assertEqual(n, 1)
        self.assertNotEqual(v, "real")
        self.assertNotEqual(judge("ai_video", v, n)[0], "FAIL")

    def test_ai_video_declaring_itself_in_c2pa_is_caught_even_when_the_model_says_real(self):
        out = os.path.join(self.tmp, "declared.mp4")
        shutil.copy(self.path, out)
        with open(out, "ab") as f:
            f.write(mp4box(b"uuid", C2PA_UUID + b"jumb c2pa digitalSourceType trainedAlgorithmicMedia claim_generator Google"))
        v, n, res = self.run_video(lambda i: [(box(100, 80, 110), A)], [.96, .02, .02], path=out)
        self.assertEqual(judge("ai_video", v, n)[0], "PASS", (v, res.reason))
        self.assertIn("metadata", res.reason.lower())

    def test_camera_c2pa_on_a_real_video_stays_real(self):
        out = os.path.join(self.tmp, "camera.mp4")
        shutil.copy(self.path, out)
        with open(out, "ab") as f:
            f.write(mp4box(b"uuid", C2PA_UUID + b"jumb c2pa claim_generator Leica digitalCapture"))
        v, n, _ = self.run_video(lambda i: [(box(100, 80, 110), A)], [.96, .02, .02], path=out)
        self.assertEqual(v, "real")

    def test_low_quality_video_abstains(self):
        v, n, _ = self.run_video(lambda i: [(box(100, 80, 110), BLUR)], [.03, .05, .92])
        self.assertEqual(judge("low_quality_video", v, n)[0], "PASS", v)

    def test_video_without_faces(self):
        v, n, _ = self.run_video(lambda i: [], REAL)
        self.assertIn(v, ("no_human", "non_human"))


if __name__ == "__main__":
    unittest.main()
