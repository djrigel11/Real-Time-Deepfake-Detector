"""Group-photo / verdict-flow tests for src.detect with the neural parts stubbed (no PyTorch needed):
    python -m unittest tests.test_group -v"""
import os
import sys
import types
import unittest
from dataclasses import dataclass

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


_ADDED = []


def _stub_heavy_modules():
    for name in ("torch", "timm"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
            _ADDED.append(name)
    m = types.ModuleType("src.model")
    for n in ("GradCAM", "load_checkpoint", "quantize_dynamic_cpu", "to_tensor", "tta_views", "warmup"):
        setattr(m, n, lambda *a, **k: None)
    sys.modules["src.model"] = m
    pp = types.ModuleType("src.preprocess")
    pp.FaceExtractor = object
    sys.modules["src.preprocess"] = pp
    sys.modules.pop("src.detect", None)


_stub_heavy_modules()
from src.detect import DeepfakeDetector, IMAGE_STAGES  # noqa: E402
from src.decision import DecisionConfig  # noqa: E402
from watermark.watermark_check import WatermarkChecker  # noqa: E402

for _n in _ADDED + ["src.model", "src.preprocess"]:      # do not leak the fakes into other test modules (scipy probes torch)
    sys.modules.pop(_n, None)


@dataclass
class Face:
    box: tuple
    prob: float
    landmarks: np.ndarray
    crop: np.ndarray
    is_human: bool = True
    reject_reason: str = ""
    reject_kind: str = ""
    clip_human: object = None


def sharp(seed):
    return np.random.default_rng(seed).integers(40, 230, (224, 224, 3), dtype=np.uint8)


class FakeDet(DeepfakeDetector):
    """Real analyze_image / policy code, fake detector + classifier."""

    def __init__(self, faces, probs):
        self.wm, self.cfg, self.ready, self.use_probe = WatermarkChecker(), DecisionConfig(), True, False
        self.probe = self.embedder = None
        self._faces, self._probs = faces, probs

    def detect_faces(self, rgb, **kw):
        return list(self._faces)

    def _model_probs(self, crops, **kw):
        return [np.array([self._probs[int(c[0, 0, 0]) % len(self._probs)] for c in crops])]

    def _cam_batch(self, crops):
        return np.random.rand(len(crops), 224, 224).astype(np.float32)


def photo():
    rng = np.random.default_rng(0)
    return cv2.GaussianBlur(rng.integers(0, 255, (900, 1400, 3), dtype=np.uint8), (0, 0), 1.2)


def face(x, w=150, tag=0, **kw):
    c = sharp(tag)
    c[0, 0, 0] = tag
    return Face((x, 200, x + w, 200 + int(w * 1.2)), 0.99, np.zeros((5, 2), np.float32), c, **kw)


REAL, FAKE, AI = [.96, .02, .02], [.05, .90, .05], [.04, .08, .88]


class GroupImage(unittest.TestCase):
    def test_every_face_gets_its_own_verdict(self):
        faces = [face(100, tag=0), face(400, tag=1), face(700, tag=2), face(1000, tag=3)]
        r = FakeDet(faces, [REAL, FAKE, REAL, AI]).analyze_image(photo(), run_watermark=False)
        self.assertEqual([f.label for f in r.faces], ["real", "fake", "real", "ai_generated"])
        self.assertEqual([f.idx for f in r.faces], [1, 2, 3, 4])
        self.assertIn(r.verdict, ("fake", "ai_generated"))
        self.assertIn("2 of 4", r.reason)
        self.assertEqual(len(r.extras["face_cards"]), 4)
        self.assertEqual(r.extras["annotated"].shape[2], 3)
        self.assertEqual(r.meta["analysed_faces"], 4)

    def test_more_than_six_faces_are_all_analysed(self):
        faces = [face(20 + 120 * i, w=100, tag=i) for i in range(11)]
        r = FakeDet(faces, [REAL] * 10 + [FAKE]).analyze_image(photo(), run_watermark=False)
        self.assertEqual(r.meta["analysed_faces"], 11)
        self.assertEqual(r.verdict, "fake")

    def test_all_real_group(self):
        r = FakeDet([face(100, tag=0), face(500, tag=1)], [REAL]).analyze_image(photo(), run_watermark=False)
        self.assertEqual(r.verdict, "real")
        self.assertIn("All 2", r.reason)

    def test_blurry_or_tiny_face_is_not_guessed(self):
        blurry = face(100, tag=0)
        blurry.crop = cv2.GaussianBlur(blurry.crop, (0, 0), 6)
        tiny = face(500, w=40, tag=1)
        r = FakeDet([blurry, tiny], [AI]).analyze_image(photo(), run_watermark=False)      # model WOULD say AI-generated
        self.assertEqual(r.verdict, "unclear")
        self.assertEqual([f.label for f in r.faces], ["unclear", "unclear"])
        self.assertIn("Unable to recognise the face: insufficient facial data", r.reason)
        self.assertIsNone(r.probs)

    def test_unclear_faces_do_not_block_a_flag(self):
        tiny = face(900, w=40, tag=1)
        r = FakeDet([face(100, tag=0), tiny], [FAKE]).analyze_image(photo(), run_watermark=False)
        self.assertEqual(r.verdict, "fake")
        self.assertEqual(r.meta["too_unclear_faces"], 1)

    def test_weak_evidence_is_inconclusive_not_real(self):
        r = FakeDet([face(100, tag=0)], [[.58, .30, .12]]).analyze_image(photo(), run_watermark=False)
        self.assertEqual(r.verdict, "inconclusive")

    def test_rejected_faces_are_listed_not_silently_dropped(self):
        bad = face(600, tag=1, is_human=False, reject_reason="head turned too far", reject_kind="geometry")
        r = FakeDet([face(100, tag=0), bad], [REAL]).analyze_image(photo(), run_watermark=False)
        self.assertEqual(len(r.faces), 2)
        self.assertEqual(r.faces[1].reject_kind, "geometry")
        self.assertEqual(r.meta["skipped_faces"], 1)

    def test_report_is_json_serialisable(self):
        import json
        r = FakeDet([face(100, tag=0), face(500, tag=1)], [REAL, FAKE]).analyze_image(photo(), run_watermark=False)
        json.dumps(r.to_dict(), default=str)

    def test_stage_labels_match_progress(self):
        seen = []
        FakeDet([face(100)], [REAL]).analyze_image(photo(), run_watermark=False, progress=lambda p, m: seen.append(m))
        self.assertEqual(seen, IMAGE_STAGES)


if __name__ == "__main__":
    unittest.main()
