"""Whole-image quality gate, blur-safe AI rule, metadata scanning and the 'second look' for UNSURE faces.
    python -m unittest tests.test_quality_gate -v"""
import io
import os
import sys
import unittest
import zlib

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fakes import AI, REAL, UNDECIDED, Face, detect  # noqa: E402
from src.decision import DecisionConfig  # noqa: E402
from src.forensics import assess_face, assess_image, estimate_noise, tile_blur  # noqa: E402
from watermark.watermark_check import AI_MARKERS, WatermarkChecker  # noqa: E402


def natural(name="china.jpg"):
    from sklearn.datasets import load_sample_image
    return cv2.cvtColor(np.ascontiguousarray(load_sample_image(name)), cv2.COLOR_RGB2BGR)


class ImageGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = natural()

    def test_sharp_photo_is_ok(self):
        q = assess_image(self.img)
        self.assertEqual(q.status, "ok", q.reasons)

    def test_blur_levels(self):
        self.assertIn(assess_image(cv2.GaussianBlur(self.img, (0, 0), 1.5)).status, ("ok",))
        self.assertEqual(assess_image(cv2.GaussianBlur(self.img, (0, 0), 2.5)).status, "marginal")
        q = assess_image(cv2.GaussianBlur(self.img, (0, 0), 4.0))
        self.assertEqual(q.status, "poor")
        self.assertTrue(any("blurry" in r for r in q.reasons))

    def test_background_blur_does_not_count(self):
        """Portrait with a soft (bokeh) background: the sharp subject keeps the picture usable."""
        out = cv2.GaussianBlur(self.img, (0, 0), 6.0)
        out[100:330, 180:460] = self.img[100:330, 180:460]
        self.assertEqual(assess_image(out).status, "ok")
        self.assertGreater(tile_blur(cv2.cvtColor(cv2.GaussianBlur(self.img, (0, 0), 6.0), cv2.COLOR_BGR2GRAY)), 0.7)

    def test_resolution_noise_compression_exposure(self):
        self.assertEqual(assess_image(cv2.resize(self.img, (60, 40))).status, "poor")
        noisy = np.clip(self.img + np.random.default_rng(0).normal(0, 60, self.img.shape), 0, 255).astype(np.uint8)
        self.assertEqual(assess_image(noisy).status, "poor")
        self.assertEqual(assess_image((self.img * 0.04).astype(np.uint8)).status, "poor")
        flat = natural("flower.jpg")
        ok, buf = cv2.imencode(".jpg", flat, [cv2.IMWRITE_JPEG_QUALITY, 8])
        self.assertEqual(assess_image(cv2.imdecode(buf, 1)).status, "poor")

    def test_noise_estimator_is_accurate_and_robust_to_texture(self):
        g = np.full((256, 256), 128, np.float32)
        rng = np.random.default_rng(1)
        self.assertAlmostEqual(estimate_noise(g + rng.normal(0, 10, g.shape)), 10, delta=1.0)
        self.assertLess(estimate_noise(cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)), 6)      # edges / texture are not 'noise'

    def test_face_inside_a_marginal_picture_is_never_better_than_marginal(self):
        from src.forensics import limit_by_image
        rgb = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
        crop = cv2.resize(rgb[100:400, 250:550], (224, 224), interpolation=cv2.INTER_AREA)
        q = assess_face(rgb, (250, 100, 550, 400), crop)
        self.assertEqual(q.status, "ok")
        iq = assess_image(cv2.GaussianBlur(self.img, (0, 0), 2.5))
        self.assertEqual(limit_by_image(q, iq).status, "marginal")


class FakeImageDet(detect.DeepfakeDetector):
    """Real analyze_image + decision code, fake faces + classifier, with a spy on every neural call."""

    def __init__(self, faces, probs, tta_level=1, refined=None):
        self.wm, self.cfg, self.ready, self.use_probe = WatermarkChecker(), DecisionConfig(), True, False
        self.probe = self.embedder = None
        self._faces, self._probs, self._refined = faces, probs, refined
        self.tta_level = tta_level
        self.calls = {"detect": 0, "model": 0, "infer": []}

    def detect_faces(self, rgb, **kw):
        self.calls["detect"] += 1
        return [Face(f.box, f.prob, f.landmarks, f.crop.copy()) for f in self._faces]

    def _model_probs(self, crops, **kw):
        self.calls["model"] += 1
        return [np.array([self._probs for _ in crops], np.float64)]

    def _infer(self, crops, tta=None, tta_level=None):
        self.calls["infer"].append(tta_level)
        return np.array([self._refined if self._refined is not None else self._probs for _ in crops], np.float64)

    def _cam_batch(self, crops):
        return np.random.rand(len(crops), 224, 224).astype(np.float32)


def natural_face(img_bgr, box=(250, 100, 550, 400)):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    crop = cv2.resize(rgb[box[1]:box[3], box[0]:box[2]], (224, 224), interpolation=cv2.INTER_AREA)
    return Face(box, 0.99, np.zeros((5, 2), np.float32), crop)


class BlurryUploads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sharp = natural()

    def test_blurry_image_is_rejected_before_any_network_runs(self):
        blurry = cv2.GaussianBlur(self.sharp, (0, 0), 4.5)
        det = FakeImageDet([natural_face(blurry)], AI)                       # a classifier that WOULD say 88% AI-generated
        r = det.analyze_image(blurry, run_watermark=False)
        self.assertEqual(r.verdict, "unclear")
        self.assertIn("Image quality too low for reliable analysis.", r.reason)
        self.assertIsNone(r.probs)
        self.assertEqual(det.calls["detect"], 0)                             # no face detection ...
        self.assertEqual(det.calls["model"], 0)                              # ... and no classifier run at all
        self.assertEqual(r.meta["image_quality"], "poor")

    def test_blur_alone_never_produces_ai_generated(self):
        for sigma in (2.5, 3.5, 4.5, 6.0):          # levels the gate classes as degraded (sigma <= 1.5 is a normal photo)
            img = cv2.GaussianBlur(self.sharp, (0, 0), sigma)
            r = FakeImageDet([natural_face(img)], AI).analyze_image(img, run_watermark=False)
            self.assertNotIn(r.verdict, ("ai_generated", "fake"), f"sigma {sigma}: {r.verdict}")

    def test_low_resolution_upscaled_image_is_not_called_ai(self):
        small = cv2.resize(cv2.resize(self.sharp, None, fx=1 / 6, fy=1 / 6, interpolation=cv2.INTER_AREA),
                           (self.sharp.shape[1], self.sharp.shape[0]), interpolation=cv2.INTER_LINEAR)
        r = FakeImageDet([natural_face(small)], AI).analyze_image(small, run_watermark=False)
        self.assertNotIn(r.verdict, ("ai_generated", "fake"))

    def test_heavily_compressed_image_is_not_called_ai(self):
        ok, buf = cv2.imencode(".jpg", natural("flower.jpg"), [cv2.IMWRITE_JPEG_QUALITY, 8])
        img = cv2.imdecode(buf, 1)
        r = FakeImageDet([natural_face(img, (150, 50, 450, 350))], AI).analyze_image(img, raw=buf.tobytes(), run_watermark=False)
        self.assertNotIn(r.verdict, ("ai_generated", "fake"))

    def test_a_sharp_photo_with_strong_evidence_is_still_flagged(self):
        r = FakeImageDet([natural_face(self.sharp)], AI).analyze_image(self.sharp, run_watermark=False)
        self.assertEqual(r.verdict, "ai_generated")                          # the gate must not make the detector blind

    def test_a_sharp_real_photo_is_real(self):
        r = FakeImageDet([natural_face(self.sharp)], REAL).analyze_image(self.sharp, run_watermark=False)
        self.assertEqual(r.verdict, "real")
        self.assertEqual(r.meta["image_quality"], "ok")

    def test_generator_metadata_is_file_level_evidence_and_still_wins(self):
        from PIL import Image, PngImagePlugin
        blurry = cv2.GaussianBlur(self.sharp, (0, 0), 4.5)
        meta = PngImagePlugin.PngInfo()
        meta.add_text("parameters", "portrait, Steps: 30, Sampler: Euler a, CFG scale: 7, Model: stable diffusion xl")
        buf = io.BytesIO()
        Image.fromarray(cv2.cvtColor(blurry, cv2.COLOR_BGR2RGB)).save(buf, "PNG", pnginfo=meta)
        raw = buf.getvalue()
        r = FakeImageDet([natural_face(blurry)], REAL).analyze_image(blurry, raw=raw)
        self.assertEqual(r.verdict, "ai_generated")                           # explicit generator tag is not a blur guess

    def test_tiny_or_empty_inputs_do_not_crash(self):
        det = FakeImageDet([], REAL)
        for shape in ((8, 8, 3), (30, 400, 3), (400, 30, 3)):
            r = det.analyze_image(np.full(shape, 120, np.uint8), run_watermark=False)
            self.assertIn(r.verdict, ("unclear", "no_human"))


class SecondLook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = natural()

    def test_unsure_face_gets_a_stronger_second_opinion(self):
        det = FakeImageDet([natural_face(self.img)], UNDECIDED, tta_level=1, refined=[.88, .07, .05])
        r = det.analyze_image(self.img, run_watermark=False)
        self.assertEqual(det.calls["infer"], [2])                           # mirrored + zoomed views, only for the unsure face
        self.assertEqual(r.verdict, "real")

    def test_second_look_that_stays_undecided_stays_unsure(self):
        det = FakeImageDet([natural_face(self.img)], UNDECIDED, tta_level=1, refined=UNDECIDED)
        self.assertEqual(det.analyze_image(self.img, run_watermark=False).verdict, "inconclusive")

    def test_no_second_look_in_max_mode_or_when_the_models_disagree(self):
        det = FakeImageDet([natural_face(self.img)], UNDECIDED, tta_level=2, refined=REAL)
        det.analyze_image(self.img, run_watermark=False)
        self.assertEqual(det.calls["infer"], [])

    def test_a_malformed_second_look_never_breaks_the_scan(self):
        det = FakeImageDet([natural_face(self.img)], UNDECIDED, tta_level=1)
        det._infer = lambda crops, **k: np.array([np.nan, 1.0, 2.0])          # wrong shape / not finite
        self.assertEqual(det.analyze_image(self.img, run_watermark=False).verdict, "inconclusive")

    def test_a_failing_second_look_never_breaks_the_scan(self):
        det = FakeImageDet([natural_face(self.img)], UNDECIDED, tta_level=1)
        det._infer = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
        self.assertEqual(det.analyze_image(self.img, run_watermark=False).verdict, "inconclusive")


class MetadataScan(unittest.TestCase):
    def jpeg_with(self, app_payload=b"", pixels_tail=b""):
        """A syntactically valid JPEG skeleton: SOI, optional APP1, a fake scan (entropy data), EOI."""
        seg = b"\xff\xe1" + (len(app_payload) + 2).to_bytes(2, "big") + app_payload if app_payload else b""
        return b"\xff\xd8" + seg + b"\xff\xda\x00\x02" + pixels_tail + b"\xff\xd9"

    def test_markers_inside_compressed_pixels_are_ignored(self):
        """Old code searched the first 4 MB of raw bytes: a short marker can appear in pixel data by chance."""
        tail = b"xx sdxl yy dalle zz midjourney ww stable diffusion"
        self.assertEqual(WatermarkChecker.scan_metadata(self.jpeg_with(pixels_tail=tail)), [])

    def test_real_generator_metadata_in_xmp_is_found(self):
        xmp = b"http://ns.adobe.com/xap/1.0/\x00<x:xmpmeta DigitalSourceType='http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia'/>"
        self.assertEqual(WatermarkChecker.scan_metadata(self.jpeg_with(app_payload=xmp)), ["trainedalgorithmicmedia"])

    def test_c2pa_credentials_of_a_real_camera_are_not_ai(self):
        """C2PA / Content Credentials are also how cameras sign AUTHENTIC photos."""
        jumbf = b"JP\x00\x00c2pa manifest by Leica Camera AG, claim_generator=Leica M11-P, openai? no"
        self.assertEqual(WatermarkChecker.scan_metadata(self.jpeg_with(app_payload=jumbf)), [])

    def test_ordinary_words_are_not_markers(self):
        self.assertEqual(WatermarkChecker.scan_metadata(self.jpeg_with(app_payload=b"Exif\x00\x00Descripcion: imagen de mi perro")), [])
        for banned in (b"c2pa", b"openai", b"imagen"):
            self.assertNotIn(banned, AI_MARKERS)

    def test_png_text_and_compressed_text_chunks(self):
        def chunk(t, body):
            return len(body).to_bytes(4, "big") + t + body + (zlib.crc32(t + body) & 0xFFFFFFFF).to_bytes(4, "big")
        sig = b"\x89PNG\r\n\x1a\n"
        plain = sig + chunk(b"tEXt", b"parameters\x00Steps: 20, Sampler: Euler a") + chunk(b"IEND", b"")
        ztxt = sig + chunk(b"zTXt", b"Comment\x00\x00" + zlib.compress(b"made with Midjourney")) + chunk(b"IEND", b"")
        itxt = sig + chunk(b"iTXt", b"XML:com.adobe.xmp\x00\x01\x00\x00\x00" + zlib.compress(b"<x>Adobe Firefly</x>")) + chunk(b"IEND", b"")
        self.assertIn("sampler:", WatermarkChecker.scan_metadata(plain))
        self.assertEqual(WatermarkChecker.scan_metadata(ztxt), ["midjourney"])
        self.assertEqual(WatermarkChecker.scan_metadata(itxt), ["adobe firefly"])

    def test_corrupt_or_unknown_files_never_raise(self):
        rng = np.random.default_rng(0)
        for raw in (None, b"", b"\xff\xd8\xff\xe1\xff\xff garbage", b"\x89PNG\r\n\x1a\n" + b"\xff" * 40, b"RIFF\x00\x00\x00\x00WEBP" + b"x" * 30,
                    rng.integers(0, 256, 5000, dtype=np.uint8).tobytes()):
            self.assertIsInstance(WatermarkChecker.scan_metadata(raw), list)

    def test_random_pixel_data_never_triggers_a_marker(self):
        """3 MB of random 'compressed pixels' inside a valid JPEG skeleton: the old raw-byte search had a small chance per file."""
        rng = np.random.default_rng(3)
        for _ in range(5):
            self.assertEqual(WatermarkChecker.scan_metadata(self.jpeg_with(pixels_tail=rng.integers(0, 256, 3_000_000, dtype=np.uint8).tobytes())), [])


if __name__ == "__main__":
    unittest.main()


FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class UsersBlurredFace(unittest.TestCase):
    """The exact failure reported from a screenshot: a face smudged beyond recognition, hair strands still sharp, the network
    answering 'AI-GENERATED 92 %'. The V5 gate measured the whole crop (0.33 = 'sharp'); the skin window scores 0.83."""

    @classmethod
    def setUpClass(cls):
        cls.shot = cv2.imread(os.path.join(FIX, "blurred_face_user_screenshot.png"))
        cls.crop = cv2.cvtColor(cv2.resize(cls.shot, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    def test_gate_sees_through_the_sharp_hair(self):
        q = assess_face(np.zeros((600, 600, 3), np.uint8), (100, 100, 300, 300), self.crop)
        self.assertEqual(q.status, "poor")
        self.assertLess(q.blur, 0.5)                               # the whole-crop number V5 relied on: looks sharp
        self.assertGreater(q.core_blur, 0.75)                      # the skin window: hopelessly blurred
        self.assertTrue(any("blurred" in r or "smeared" in r for r in q.reasons), q.reasons)

    def test_image_answers_unable_to_recognise_instead_of_ai(self):
        canvas = cv2.resize(self.shot, (700, 656), interpolation=cv2.INTER_CUBIC)
        face = Face((180, 150, 520, 560), 0.99, np.zeros((5, 2), np.float32), self.crop)
        r = FakeImageDet([face], [.05, .03, .92]).analyze_image(canvas, run_watermark=False)
        self.assertEqual(r.verdict, "unclear")
        self.assertIn("Unable to recognise the face: insufficient facial data", r.reason)
        self.assertNotIn("AI", r.reason.split("No AI")[0])           # no AI claim before the explanation
        self.assertEqual(r.faces[0].label, "unclear")

    def test_live_scanner_shows_unclear_face_not_ai(self):
        from _fakes import FakeGate, FakeLiveDet, frame, make_face
        f = make_face(1, 300, w=200)
        f.crop = self.crop.copy()
        f.crop[0, 0, 0] = 1
        det = FakeLiveDet({1: [.05, .03, .92]}, gate=FakeGate())
        det.frames = [f]
        an = detect.LiveAnalyzer(det, cam=False)
        for _ in range(4):
            items, state = an.step(frame())
        self.assertTrue(items[0]["text"].startswith("UNCLEAR FACE"), items)
        self.assertEqual(state["verdict"], "unclear")
        self.assertEqual(det.infer_calls, [])                          # the classifier was never even asked
