"""Tests for the verdict policy and the quality gate (NumPy / OpenCV only):  python -m unittest tests.test_decision -v"""
import os
import sys
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.decision import (DecisionConfig, apply_thresholds, auroc, decide_face, decide_track, ensemble, overall_verdict,
                          select_thresholds)

R, F, A = np.array([.95, .03, .02]), np.array([.08, .80, .12]), np.array([.05, .10, .85])


class FaceDecision(unittest.TestCase):
    def test_confident_classes(self):
        self.assertEqual(decide_face([R]).label, "real")
        self.assertEqual(decide_face([F]).label, "fake")
        self.assertEqual(decide_face([A]).label, "ai_generated")

    def test_clear_majority_is_decisive_and_only_a_genuine_toss_up_is_unsure(self):
        # REAL is a claim of authenticity, so it needs 85 %; a flag needs 65 %; UNSURE is the honest band in between
        self.assertEqual(decide_face([np.array([.88, .08, .04])]).label, "real")
        self.assertEqual(decide_face([np.array([.78, .15, .07])]).label, "inconclusive")
        self.assertEqual(decide_face([np.array([.72, .20, .08])]).label, "inconclusive")
        self.assertEqual(decide_face([np.array([.28, .60, .12])]).label, "fake")
        self.assertEqual(decide_face([np.array([.34, .56, .10])]).label, "fake")
        for p in ([.80, .12, .08], [.60, .30, .10], [.50, .30, .20], [.40, .35, .25]):      # genuinely undecided -> UNSURE, and only then
            v = decide_face([np.array(p)])
            self.assertEqual((v.label, v.basis), ("inconclusive", "low_confidence"), p)

    def test_class_confusion_still_flags(self):
        v = decide_face([np.array([.10, .45, .45])])
        self.assertIn(v.label, ("fake", "ai_generated"))
        self.assertAlmostEqual(v.confidence, 0.90, places=2)

    def test_poor_quality_never_gets_a_class(self):
        for p in (R, F, A):
            self.assertEqual(decide_face([p], "poor").label, "unclear")

    def test_marginal_quality_is_stricter(self):
        p = np.array([.12, .72, .16])                         # 88% not-real: fine normally ...
        self.assertEqual(decide_face([p], "ok").label, "fake")
        p2 = np.array([.33, .50, .17])                        # 67%: ok normally, below 0.70 when marginal
        self.assertEqual(decide_face([p2], "ok").label, "fake")
        self.assertEqual(decide_face([p2], "marginal").label, "inconclusive")

    def test_blur_cannot_produce_a_confident_ai_call(self):
        """Blur / compression / low resolution imitate generation artefacts: a MARGINAL face needs much more evidence for AI."""
        p = np.array([.20, .05, .75])                          # 80% not-real, mostly 'AI'
        self.assertEqual(decide_face([p], "ok").label, "ai_generated")
        v = decide_face([p], "marginal")
        self.assertEqual((v.label, v.basis), ("inconclusive", "quality_limited"))
        self.assertEqual(decide_face([np.array([.01, .01, .98])], "marginal").label, "ai_generated")     # near-certainty still counts
        self.assertEqual(decide_face([np.array([.04, .02, .94])], "marginal").label, "inconclusive")
        self.assertEqual(decide_face([np.array([.20, .70, .10])], "marginal").label, "fake")             # face-swap evidence is not blur-like
        self.assertEqual(decide_face([p], "poor").label, "unclear")

    def test_the_reported_gemini_video_numbers_are_not_real(self):
        """Screenshot: one person, 45 frames, 92 % frame agreement, REAL 76.1 %. That must not be a confident REAL."""
        from src.decision import decide_track
        rng = np.random.default_rng(0)
        P = np.clip(np.array([.761, .184, .055]) + rng.normal(0, .03, (45, 3)), .01, 1)
        P /= P.sum(1, keepdims=True)
        v = decide_track(P, np.ones(45), ["ok"] * 45)
        self.assertEqual(v.label, "inconclusive", (v.label, v.basis))
        strong = np.tile([.93, .04, .03], (45, 1))
        self.assertEqual(decide_track(strong, np.ones(45), ["ok"] * 45).label, "real")

    def test_video_frame_vote_obeys_the_same_blur_rule(self):
        from src.decision import decide_track
        P = np.tile([.20, .05, .75], (12, 1))
        self.assertEqual(decide_track(P, np.ones(12), ["marginal"] * 12).label, "inconclusive")
        self.assertEqual(decide_track(P, np.ones(12), ["ok"] * 12).label, "ai_generated")

    def test_models_disagreeing_is_inconclusive(self):
        v = decide_face([np.array([.97, .02, .01]), np.array([.05, .90, .05])])
        self.assertEqual((v.label, v.basis), ("inconclusive", "models_disagree"))
        self.assertEqual(decide_face([R, np.array([.90, .06, .04])]).label, "real")

    def test_forensic_veto_only_when_enabled(self):
        self.assertEqual(decide_face([R], forensic=0.99).label, "real")
        cfg = DecisionConfig(forensic_hi=0.8)
        self.assertEqual(decide_face([R], forensic=0.99, cfg=cfg).label, "inconclusive")
        self.assertEqual(decide_face([R], forensic=0.5, cfg=cfg).label, "real")
        self.assertEqual(decide_face([F], forensic=0.1, cfg=cfg).label, "fake")      # forensics never clear a flagged face

    def test_ensemble_normalises(self):
        self.assertAlmostEqual(float(ensemble([R, F]).sum()), 1.0)


class TrackDecision(unittest.TestCase):
    def frames(self, base, n=20, noise=0.0, seed=0):
        rng = np.random.default_rng(seed)
        P = np.tile(base, (n, 1)) + rng.normal(0, noise, (n, 3))
        P = np.clip(P, 1e-3, None)
        return P / P.sum(1, keepdims=True)

    def test_steady_real_and_fake(self):
        w, st = np.ones(20), ["ok"] * 20
        self.assertEqual(decide_track(self.frames(R), w, st).label, "real")
        self.assertEqual(decide_track(self.frames(F), w, st).label, "fake")

    def test_partial_swap_is_not_called_real(self):
        """Swap visible only in ~35% of frames: the mean says REAL, the temporal rules must not."""
        P = self.frames(R)
        P[:7] = F                                              # 7 of 20 frames clearly fake
        v = decide_track(P, np.ones(20), ["ok"] * 20)
        self.assertNotEqual(v.label, "real")
        self.assertIn(v.basis, ("partial_traces", "frame_vote", "confident", "low_confidence"))

    def test_majority_of_flagged_frames_flags_even_if_mean_is_soft(self):
        P = np.vstack([np.tile(F, (11, 1)), np.tile(np.array([.93, .04, .03]), (9, 1))])
        v = decide_track(P, np.ones(20), ["ok"] * 20)
        self.assertIn(v.label, ("fake", "ai_generated"))

    def test_poor_frames_are_excluded_and_too_few_is_unclear(self):
        P = self.frames(F)
        st = ["poor"] * 18 + ["ok"] * 2
        self.assertEqual(decide_track(P, np.ones(20), st).label, "unclear")
        st = ["poor"] * 10 + ["ok"] * 10
        self.assertEqual(decide_track(P, np.ones(20), st).label, "fake")

    def test_unstable_real_is_not_real(self):
        P = np.array([R, np.array([.2, .4, .4])] * 10)
        v = decide_track(P, np.ones(20), ["ok"] * 20)
        self.assertNotEqual(v.label, "real")


class FileVerdict(unittest.TestCase):
    def test_most_severe_wins(self):
        a, b, c = decide_face([R]), decide_face([F]), decide_face([np.array([.5, .3, .2])])
        self.assertEqual(overall_verdict([a, b, c]).label, "fake")
        self.assertEqual(overall_verdict([a, c]).label, "inconclusive")
        self.assertEqual(overall_verdict([a, a]).label, "real")
        self.assertEqual(overall_verdict([]).label, "unclear")
        self.assertEqual(overall_verdict([b, b, a]).extras["flagged"], 2)


class Thresholds(unittest.TestCase):
    def test_selection_reaches_target_and_beats_argmax_on_hard_data(self):
        rng = np.random.default_rng(1)
        n = 3000
        y = rng.integers(0, 3, n)
        logits = rng.normal(0, 1, (n, 3)) * 1.6
        logits[np.arange(n), y] += rng.normal(1.2, 1.0, n)        # noisy model: ~70% accurate
        P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        argmax_acc = float(((P.argmax(1) != 0) == (y != 0)).mean())
        r = select_thresholds(P, y, target_acc=0.90, max_false_real=0.10)
        self.assertGreater(r["accuracy_accepted"], argmax_acc)
        if r["feasible"]:
            self.assertGreaterEqual(r["accuracy_accepted"], 0.90)
            self.assertLessEqual(r["false_real_rate"], 0.10)
        pred, acc = apply_thresholds(P, r["thr_real"], r["thr_not_real"])
        self.assertAlmostEqual(float(acc.mean()), r["coverage"], places=6)

    def test_auroc(self):
        self.assertAlmostEqual(auroc(np.array([.1, .2, .8, .9]), np.array([0, 0, 1, 1])), 1.0)
        self.assertAlmostEqual(auroc(np.array([.5, .5, .5, .5]), np.array([0, 1, 0, 1])), 0.5)
        self.assertAlmostEqual(auroc(np.array([.9, .8, .2, .1]), np.array([0, 0, 1, 1])), 0.0)

    def test_config_roundtrip_and_bad_file(self):
        import json, tempfile
        d = tempfile.mkdtemp()
        p = os.path.join(d, "c.json")
        with open(p, "w") as fh:
            json.dump({"thr_real": 0.81, "unknown": 1}, fh)
        c = DecisionConfig.load(p)
        self.assertEqual(c.thr_real, 0.81)
        self.assertIn("calibrated", c.source)
        with open(p, "w") as fh:
            fh.write("{broken")
        self.assertEqual(DecisionConfig.load(p).thr_real, DecisionConfig().thr_real)
        self.assertEqual(DecisionConfig.load(os.path.join(d, "missing.json")).source, "built-in defaults")


class CalibrationConfig(unittest.TestCase):
    def test_build_config_uses_forensics_only_when_informative(self):
        from src.calibrate_decision import build_config
        rng = np.random.default_rng(3)
        n = 1500
        y = rng.integers(0, 3, n)
        L = rng.normal(0, 1.2, (n, 3))
        L[np.arange(n), y] += 2.0
        P = np.exp(L) / np.exp(L).sum(1, keepdims=True)
        useless = rng.random(n)
        out = build_config(P, y, useless, 0.9, 0.1)
        self.assertNotIn("forensic_hi", out["config"])
        informative = (y != 0) * 0.5 + rng.random(n) * 0.5
        out = build_config(P, y, informative, 0.9, 0.1)
        self.assertIn("forensic_hi", out["config"])
        self.assertGreater(out["report"]["forensic_auroc"], 0.9)
        json_ok = DecisionConfig()
        for k, v in out["config"].items():
            setattr(json_ok, k, v)
        self.assertGreater(json_ok.thr_real, 0.5)


class QualityGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sklearn.datasets import load_sample_image
        img = load_sample_image("china.jpg")
        cls.rgb = np.ascontiguousarray(img)
        cls.box = (250, 100, 550, 400)
        cls.crop = cv2.resize(cls.rgb[100:400, 250:550], (224, 224), interpolation=cv2.INTER_AREA)

    def q(self, crop=None, box=None, **kw):
        from src.forensics import assess_face
        return assess_face(self.rgb, box or self.box, self.crop if crop is None else crop, **kw)

    def test_sharp_large_face_is_ok(self):
        self.assertEqual(self.q().status, "ok")

    def test_blur_levels(self):
        # recalibrated on natural photos: the old limits let sigma-2 blur through as "ok" and the network then said AI-GENERATED
        self.assertEqual(self.q(cv2.GaussianBlur(self.crop, (0, 0), 1.0)).status, "ok")
        self.assertEqual(self.q(cv2.GaussianBlur(self.crop, (0, 0), 1.4)).status, "marginal")
        self.assertEqual(self.q(cv2.GaussianBlur(self.crop, (0, 0), 2.2)).status, "poor")
        self.assertEqual(self.q(cv2.GaussianBlur(self.crop, (0, 0), 2.6)).status, "poor")
        self.assertEqual(self.q(cv2.GaussianBlur(self.crop, (0, 0), 5.0)).status, "poor")

    def test_small_face_is_poor_and_scaled_by_native_size(self):
        self.assertEqual(self.q(box=(250, 100, 300, 150)).status, "poor")
        self.assertEqual(self.q(box=(250, 100, 340, 190)).status, "marginal")
        self.assertEqual(self.q(box=(250, 100, 275, 125), native_scale=4.0).face_px, 100)

    def test_dark_and_heavy_jpeg(self):
        self.assertEqual(self.q((self.crop * 0.08).astype(np.uint8)).status, "poor")
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(self.rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 8])
        bad = cv2.cvtColor(cv2.imdecode(buf, 1), cv2.COLOR_BGR2RGB)
        from src.forensics import assess_face
        self.assertEqual(assess_face(bad, self.box, cv2.resize(bad[100:400, 250:550], (224, 224))).status, "poor")

    def test_forensics_robust_to_odd_input(self):
        from src.forensics import pixel_forensics
        for c in (np.full((224, 224, 3), 128, np.uint8), np.random.randint(0, 255, (50, 33, 3), np.uint8), self.crop):
            r = pixel_forensics(c)
            self.assertTrue(0 <= r.score <= 1 and np.isfinite(r.heatmap).all() and r.heatmap.shape == (224, 224))


class TestConfigHardening(unittest.TestCase):
    def test_bad_values_keep_defaults(self):
        import json, tempfile, os
        for bad in ({"thr_real": "0.9"}, {"thr_real": None}, {"thr_real": 5}, {"thr_not_real": -1}, {"min_good_obs": "x"}):
            p = os.path.join(tempfile.mkdtemp(), "c.json")
            with open(p, "w") as fh:
                json.dump(bad, fh)
            c = DecisionConfig.load(p)
            self.assertEqual(c.thr_real, DecisionConfig().thr_real)
            decide_face([np.array([.9, .05, .05])], cfg=c)          # must not raise

    def test_calibration_file_cannot_make_the_app_abstain_everywhere(self):
        """calibrate_decision used to write its STRICTEST thresholds when the target was unreachable -> UNSURE almost everywhere."""
        import json, tempfile, os
        p = os.path.join(tempfile.mkdtemp(), "c.json")
        with open(p, "w") as fh:
            json.dump({"thr_real": 0.99, "thr_not_real": 0.97}, fh)
        c = DecisionConfig.load(p)
        self.assertEqual((c.thr_real, c.thr_not_real), (0.90, 0.90))
        self.assertEqual(decide_face([np.array([.93, .04, .03])], cfg=c).label, "real")


if __name__ == "__main__":
    unittest.main()
