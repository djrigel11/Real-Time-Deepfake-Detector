"""Gemini / Google provenance: C2PA in PNG + WebP containers, Google markers, and the visible sparkle logo."""
import os
import struct
import sys
import unittest
import zlib

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from watermark.watermark_check import WatermarkChecker  # noqa: E402

SRC_TYPE = b"http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"


def _png_with_chunk(img, ctype: bytes, body: bytes) -> bytes:
    raw = cv2.imencode(".png", img)[1].tobytes()
    iend = raw.rindex(b"IEND") - 4
    chunk = struct.pack(">I", len(body)) + ctype + body + struct.pack(">I", zlib.crc32(ctype + body) & 0xFFFFFFFF)
    return raw[:iend] + chunk + raw[iend:]


def _stamp(img, size, margin, alpha=0.6):
    t = cv2.GaussianBlur(WatermarkChecker._sparkle_template(size), (3, 3), 0) * alpha
    h, w = img.shape[:2]
    y, x = h - margin - size, w - margin - size
    out = img.astype(np.float32).copy()
    out[y:y + size, x:x + size] = out[y:y + size, x:x + size] * (1 - t[..., None]) + 255 * t[..., None]
    return out.astype(np.uint8)


def _photo(w=1024, h=768, seed=3):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.normal(120, 45, (h, w, 3)).clip(0, 255).astype(np.uint8), (0, 0), 4)
    return img


class GeminiProvenance(unittest.TestCase):
    def setUp(self):
        self.wc, self.img = WatermarkChecker(), _photo()

    def test_png_cabx_c2pa_ai_source_is_read(self):
        raw = _png_with_chunk(self.img, b"caBX", b"jumb c2pa claim " + SRC_TYPE + b" Made with Google AI")
        rep = self.wc.check(self.img, raw, check_signature=False)
        self.assertTrue(rep.ai_metadata, "AI digital-source-type inside a PNG caBX chunk must be found")

    def test_google_ai_marker_in_png_text(self):
        raw = _png_with_chunk(self.img, b"tEXt", b"Software\x00Made with Google AI")
        self.assertIn("made with google ai", self.wc.scan_metadata(raw))

    def test_camera_c2pa_without_ai_source_is_not_ai(self):
        raw = _png_with_chunk(self.img, b"caBX", b"jumb c2pa claim_generator Google Pixel Camera digitalSourceType digitalCapture")
        self.assertEqual(self.wc.scan_metadata(raw), [])

    def test_webp_c2pa_chunk(self):
        body = b"c2pa " + SRC_TYPE
        riff_body = b"WEBP" + b"C2PA" + struct.pack("<I", len(body)) + body + (b"\0" if len(body) & 1 else b"")
        raw = b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body
        self.assertTrue(self.wc.scan_metadata(raw))

    def test_sparkle_found_at_common_sizes(self):
        for m, size, margin in [(1024, 48, 32), (2048, 96, 64)]:
            img = cv2.resize(self.img, (m, int(m * 0.75)))
            rep = self.wc.check(_stamp(img, size, margin), None, check_signature=False)
            self.assertEqual(rep.visible_wm, "Gemini sparkle logo", f"{m}px")

    def test_clean_images_have_no_sparkle(self):
        for seed in range(8):
            rep = self.wc.check(_photo(seed=seed), None, check_signature=False)
            self.assertEqual(rep.visible_wm, "")

    def test_sample_images_have_no_sparkle(self):
        d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
        for sub in ("real", "fake", "ai_generated"):
            folder = os.path.join(d, "sample_faces", "test", sub)
            for f in sorted(os.listdir(folder)):
                self.assertFalse(WatermarkChecker.detect_gemini_sparkle(cv2.imread(os.path.join(folder, f)))[0], f)

    def test_provenance_forces_ai_for_sparkle(self):
        try:
            from src.detect import Detector
        except Exception:                                    # PyTorch not installed in this environment
            self.skipTest("src.detect needs PyTorch")
        rep = self.wc.check(_stamp(self.img, 48, 32), None, check_signature=False)
        label, conf, reason, _ = Detector._provenance(rep)
        self.assertEqual(label, "ai_generated")
        self.assertGreaterEqual(conf, 0.9)


if __name__ == "__main__":
    unittest.main()
