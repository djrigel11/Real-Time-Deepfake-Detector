"""Dependency-light tests (no PyTorch / Streamlit needed):   python -m unittest discover -s tests -v

They exercise everything that does not need the neural network: watermark maths, background jobs, the live MJPEG engine,
the video pipeline (sampling, tracking, deferred annotated render, cancel) with a stub detector, and the animation HTML."""
import json
import os
import sys
import tempfile
import time
import types
import unittest
import urllib.error
import urllib.request
from dataclasses import dataclass, field

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.config import CLASSES  # noqa: E402


# ----------------------------------------------------------------------------- stubs
@dataclass
class _Face:
    box: tuple
    prob: float
    landmarks: np.ndarray
    crop: np.ndarray
    is_human: bool = True
    reject_reason: str = ""
    clip_human: object = None


@dataclass
class _Res:                                            # same fields as src.detect.AnalysisResult
    kind: str
    verdict: str
    confidence: float
    reason: str
    probs: dict | None = None
    faces: list = field(default_factory=list)
    watermark: object = None
    timeline: list = field(default_factory=list)
    visuals: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    tracks: list = field(default_factory=list)
    extras: dict = field(default_factory=dict)


class StubDetector:
    """Duck-typed DeepfakeDetector: one fake face per frame, verdict = FAKE."""
    ready = True

    def __init__(self):
        from watermark.watermark_check import WatermarkChecker
        from src.decision import DecisionConfig
        self.wm = WatermarkChecker()
        self.cfg = DecisionConfig()
        self.calls = 0

    def detect_faces(self, rgb, check_clip=True, min_prob=None, max_side=None):
        self.calls += 1
        h, w = rgb.shape[:2]
        b = (w // 4, h // 4, w // 4 + 90, h // 4 + 110)
        crop = np.random.default_rng(1).integers(60, 220, (224, 224, 3), dtype=np.uint8)   # sharp stand-in for an aligned crop
        return [_Face(b, 0.99, np.zeros((5, 2), np.float32), crop, True, "", True if check_clip else None)]

    def _infer(self, crops, tta=None, tta_level=None):
        return np.tile(np.array([[0.05, 0.9, 0.05]], np.float32), (len(crops), 1))

    def _model_probs(self, crops, **kw):
        return [self._infer(crops)]

    def _basis_reason(self, v, q=""):
        return f"basis {v.basis} {q}"

    def _cam_batch(self, crops):
        return np.random.rand(len(crops), 224, 224).astype(np.float32)

    def _provenance(self, wm):
        return None

    def _fuse(self, probs, cam, wm, extra=""):
        if probs is None:
            return "unverified", 0.0, "no weights", None
        p = dict(zip(CLASSES, map(float, probs)))
        lab = max(p, key=p.get)
        return lab, p[lab], f"stub reason {extra}", p

    def _reason(self, label, conf, cam=None, extra=""):
        return f"{label} {conf:.0%} {extra}"


def _install_stub_detect():
    mod = types.ModuleType("src.detect")
    mod.AnalysisResult = _Res
    sys.modules["src.detect"] = mod


def make_video(path, frames=300, size=(320, 240), fps=25):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        f = np.full((size[1], size[0], 3), 60, np.uint8)
        rng = np.random.default_rng(i % 7)
        tex = np.clip(170 + rng.normal(0, 25, (110, 90, 3)), 0, 255).astype(np.uint8)
        tex = cv2.GaussianBlur(tex, (0, 0), 0.7)
        f[size[1] // 4:size[1] // 4 + 110, size[0] // 4:size[0] // 4 + 90] = tex
        cv2.putText(f, str(i), (10, 220), 0, 0.8, (255, 255, 255), 2)
        vw.write(f)
    vw.release()
    return path


# ----------------------------------------------------------------------------- tests
class WatermarkTests(unittest.TestCase):
    def setUp(self):
        from watermark.watermark_check import WatermarkChecker
        self.wc = WatermarkChecker()
        self.dir = os.path.join(ROOT, "data", "sample", "test_images")

    def test_samples(self):
        r = {n: self.wc.check(cv2.imread(f"{self.dir}/{n}_sample.png"), open(f"{self.dir}/{n}_sample.png", "rb").read())
             for n in ("signed", "tampered", "unsigned", "ai_metadata")}
        self.assertTrue(r["signed"].signature_present and r["signed"].tamper_ratio < 0.01)
        self.assertTrue(r["tampered"].signature_present and r["tampered"].tamper_ratio > 0.01)
        self.assertFalse(r["unsigned"].signature_present)
        self.assertTrue(r["ai_metadata"].ai_metadata)

    def test_embed_roundtrip_and_jpeg(self):
        im = cv2.imread(f"{self.dir}/unsigned_sample.png")
        signed = self.wc.embed(im)
        self.assertTrue(self.wc.verify_signature(signed)[0])
        ok, buf = cv2.imencode(".jpg", signed, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.assertTrue(self.wc.verify_signature(cv2.imdecode(buf, 1))[0])
        self.assertFalse(self.wc.verify_signature(im)[0])

    def test_odd_sizes(self):
        for shape in ((7, 9, 3), (64, 63, 3), (300, 17, 3)):
            self.wc.check(np.random.randint(0, 255, shape, np.uint8))     # must not raise


class JobTests(unittest.TestCase):
    def test_result_progress_cancel_error(self):
        from src.jobs import Job

        def ok(x, progress, should_cancel):
            progress(0.5, "half")
            return x * 2

        j = Job(ok, 21)
        j._thread.join(2)
        self.assertEqual((j.result, j.done, j.failed), (42, True, False))

        def slow(progress, should_cancel):
            while not should_cancel():
                time.sleep(0.01)
            raise RuntimeError("Cancelled")
        j = Job(slow)
        time.sleep(0.05)
        j.cancel()
        j._thread.join(2)
        self.assertTrue(j.done and j.cancelled)

        def bad(progress, should_cancel):
            raise ValueError("boom")
        j = Job(bad)
        j._thread.join(2)
        self.assertTrue(j.failed and "boom" in j.trace)


class LiveEngineTests(unittest.TestCase):
    class Cap:
        def __init__(s):
            s.released = False
            s.n = 0

        def read(s):
            time.sleep(0.02)
            s.n += 1
            return True, np.full((240, 320, 3), 40, np.uint8)

        def release(s):
            s.released = True

    class An:
        state = {"verdict": "no_human", "confidence": 0, "probs": None, "reason": "", "gradcam": None, "n_faces": 0, "cam_seq": 0}

        def step(s, bgr):
            time.sleep(0.2)                              # slow "AI" must not slow the video
            st = dict(verdict="fake", confidence=.9, probs={"real": .05, "fake": .9, "ai_generated": .05}, reason="r",
                      gradcam=np.zeros((224, 224, 3), np.uint8), n_faces=1, cam_seq=1, latency_ms=200)
            return [{"box": (50, 50, 150, 150), "text": "FAKE", "color": "#ff2a3d"}], st

    def test_stream_state_token_stop(self):
        from src.live import LiveEngine
        cap = self.Cap()
        e = LiveEngine(self.An(), capture_factory=lambda: cap, idle_timeout=60)
        self.assertTrue(e.start())
        time.sleep(1.2)
        st = json.loads(urllib.request.urlopen(e.url("state.json")).read())
        self.assertGreater(st["fps"], 15)                  # video is smooth ...
        self.assertLess(st["ai_fps"], 8)                   # ... although the AI is slow
        self.assertEqual(st["verdict"], "fake")
        with self.assertRaises(urllib.error.HTTPError):
            urllib.request.urlopen(f"http://127.0.0.1:{e.port}/not-the-token/state.json")
        r = urllib.request.urlopen(e.url("stream.mjpg"))
        buf, t0 = b"", time.time()
        while time.time() - t0 < 0.8:
            buf += r.read(4096)
        r.close()
        self.assertGreater(buf.count(b"--frame"), 10)
        e.stop()
        self.assertTrue(cap.released and not e.running)

    def test_camera_failure_is_reported(self):
        from src.live import LiveEngine
        e = LiveEngine(self.An(), capture_factory=lambda: None)
        self.assertFalse(e.start())
        self.assertIn("camera", e.error.lower())

    def test_idle_watchdog_releases_camera(self):
        from src.live import LiveEngine
        cap = self.Cap()
        e = LiveEngine(self.An(), capture_factory=lambda: cap, idle_timeout=1.0)
        e.start()
        time.sleep(5)
        self.assertFalse(e.running)
        self.assertTrue(cap.released)


class VideoPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _install_stub_detect()
        cls.tmp = tempfile.mkdtemp()
        cls.short = make_video(os.path.join(cls.tmp, "short.mp4"), 120)
        cls.long = make_video(os.path.join(cls.tmp, "long.mp4"), 2400)

    def run_video(self, path, **kw):
        from src.video import VideoAnalyzer
        return VideoAnalyzer(StubDetector()).run(path, **kw)

    def test_sequential_and_seek_sampling(self):
        from src.video import open_samples
        for path, mode in ((self.short, "sequential"), (self.long, "seek")):
            info, gen = open_samples(path, 24)
            idxs = [i for i, _ in gen]
            self.assertEqual(info["mode"], mode)
            self.assertGreaterEqual(len(idxs), 20)
            self.assertEqual(idxs, sorted(idxs))

    def test_analysis_tracks_one_person(self):
        res = self.run_video(self.long, max_frames=24, annotate=False)
        self.assertEqual(res.verdict, "fake")
        self.assertEqual(len(res.tracks), 1)
        self.assertEqual(res.extras["primary_track"], 1)
        self.assertTrue(res.extras["gallery"] and res.extras["track_faces"])
        self.assertEqual(res.meta["decode_mode"], "seek")
        self.assertFalse(res.meta["ffmpeg_repaired"])

    def test_deferred_render_and_cleanup(self):
        from src.video import VideoAnalyzer
        det = StubDetector()
        res = VideoAnalyzer(det).run(self.short, max_frames=12, annotate="defer")
        ctx = res.extras["render_ctx"]
        out = os.path.join(self.tmp, "annot.mp4")
        seen = []
        path, playable = VideoAnalyzer(det).render(ctx, out, progress=seen.append)
        self.assertTrue(os.path.getsize(path) > 1000)
        cap = cv2.VideoCapture(path)
        self.assertGreater(cap.get(cv2.CAP_PROP_FRAME_COUNT), 100)
        cap.release()
        self.assertTrue(seen)

    def test_cancel_during_analysis(self):
        from src.video import Cancelled
        calls = {"n": 0}

        def cancel():
            calls["n"] += 1
            return calls["n"] > 5
        with self.assertRaises(Cancelled):
            self.run_video(self.short, max_frames=60, should_cancel=cancel)

    def test_unreadable_file(self):
        bad = os.path.join(self.tmp, "bad.mp4")
        open(bad, "wb").write(b"not a video" * 100)
        with self.assertRaises(Exception):
            self.run_video(bad, max_frames=10, normalize=False)

    def test_head_tail_reader(self):
        from src.video import read_head_tail
        self.assertLess(len(read_head_tail(self.long)), 5_000_001)


class AnimationTests(unittest.TestCase):
    def test_html_is_markdown_safe(self):
        from ui import anim
        face = (np.random.rand(224, 224, 3) * 255).astype("uint8")
        parts = [anim.hero_html("fake", .97, "Reason text here.", {"real": .01, "fake": .97, "ai_generated": .02}, ["a", "b"]),
                 anim.hero_html("no_human", 0, "none", None, static=True),
                 anim.evidence_html({"face": face, "gradcam": face, "residual": face, "ela": face}),
                 anim.line_chart_html([{"label": "x", "color": "#fff", "x": [0, 1, 2], "y": [.1, .5, .9]}]),
                 anim.stages_card_html(["a", "b"], 1, .5, 9, pic_rgb=face)]
        for p in parts:
            self.assertNotIn("\n", p)                      # Markdown would break the block on blank / indented lines
        self.assertIn("fx-verdict", parts[0])
        self.assertIn("static", parts[1])

    def test_chart_handles_single_point_and_empty(self):
        from ui import anim
        self.assertEqual(anim.line_chart_html([]), "")
        self.assertIn("<svg", anim.line_chart_html([{"label": "x", "color": "#fff", "x": [1.0], "y": [.5]}]))


if __name__ == "__main__":
    unittest.main()
