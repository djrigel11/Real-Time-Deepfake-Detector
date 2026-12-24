"""Video provenance: MP4/MOV container metadata (incl. C2PA uuid boxes) is scanned; media data is never searched.
    python -m unittest tests.test_video_provenance -v"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from watermark.watermark_check import WatermarkChecker  # noqa: E402

C2PA_UUID = bytes.fromhex("d8fec3d61b0e483c92975828877ec481")
XMP_UUID = bytes.fromhex("be7acfcb97a942e89c71999491e3afac")


def box(typ: bytes, payload: bytes) -> bytes:
    return (len(payload) + 8).to_bytes(4, "big") + typ + payload


def make_mp4(path, frames=20):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    rng = np.random.default_rng(0)
    for _ in range(frames):
        vw.write(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
    vw.release()
    return path


class Mp4Metadata(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.base = make_mp4(os.path.join(cls.tmp, "base.mp4"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def with_box(self, name, typ, payload):
        out = os.path.join(self.tmp, name)
        shutil.copy(self.base, out)
        with open(out, "ab") as f:
            f.write(box(typ, payload))
        return out

    def test_clean_video_has_no_markers(self):
        self.assertEqual(WatermarkChecker.scan_file_metadata(self.base), [])

    def test_c2pa_manifest_declaring_ai_generation_is_found(self):
        manifest = b"jumb\x00c2pa{claim_generator:'Google C2PA',actions:[{digitalSourceType:'http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia'}]}"
        p = self.with_box("ai.mp4", b"uuid", C2PA_UUID + manifest)
        self.assertEqual(WatermarkChecker.scan_file_metadata(p), ["trainedalgorithmicmedia"])

    def test_camera_c2pa_credentials_are_not_ai(self):
        manifest = b"jumb\x00c2pa{claim_generator:'Leica M11-P', actions:[{action:'c2pa.created', digitalSourceType:'digitalCapture'}]}"
        p = self.with_box("cam.mp4", b"uuid", C2PA_UUID + manifest)
        self.assertEqual(WatermarkChecker.scan_file_metadata(p), [])
        self.assertTrue(WatermarkChecker.video_c2pa_present(p))

    def test_xmp_box_with_generator_name(self):
        p = self.with_box("xmp.mp4", b"uuid", XMP_UUID + b"<x:xmpmeta><dc:description>Generated with Google Veo 3</dc:description></x:xmpmeta>")
        self.assertEqual(WatermarkChecker.scan_file_metadata(p), ["google veo", "veo 3"])

    def test_markers_inside_media_data_are_ignored(self):
        """A stray 'sdxl' / 'dall-e' inside the compressed video stream must never make a video 'AI-generated'."""
        out = os.path.join(self.tmp, "mdat.mp4")
        shutil.copy(self.base, out)
        with open(out, "ab") as f:
            f.write(box(b"mdat", b"junk sdxl dall-e midjourney trainedAlgorithmicMedia veo 3 junk"))
        self.assertEqual(WatermarkChecker.scan_file_metadata(out), [])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_ffmpeg_comment_tag_in_udta(self):
        out = os.path.join(self.tmp, "tag.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", self.base, "-c", "copy", "-metadata", "comment=Generated with Google Veo 3", out],
                       check=True)
        self.assertIn("google veo", WatermarkChecker.scan_file_metadata(out))

    def test_damaged_or_foreign_files_never_raise(self):
        trunc = os.path.join(self.tmp, "trunc.mp4")
        with open(self.base, "rb") as f, open(trunc, "wb") as g:
            g.write(f.read()[:700])
        junk = os.path.join(self.tmp, "junk.bin")
        with open(junk, "wb") as g:
            g.write(os.urandom(5000))
        for p in (trunc, junk, os.path.join(self.tmp, "missing.mp4")):
            self.assertIsInstance(WatermarkChecker.scan_file_metadata(p), list)

    def test_check_uses_the_file_for_videos(self):
        p = self.with_box("chk.mp4", b"uuid", C2PA_UUID + b"jumb c2pa trainedAlgorithmicMedia")
        rep = WatermarkChecker().check(np.zeros((120, 160, 3), np.uint8), raw=b"", check_signature=False, path=p)
        self.assertEqual(rep.ai_metadata, ["trainedalgorithmicmedia"])


if __name__ == "__main__":
    unittest.main()
