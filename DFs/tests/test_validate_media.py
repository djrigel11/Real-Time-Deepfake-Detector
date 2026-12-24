"""The pass / fail rules of tools/validate_media.py.   python -m unittest tests.test_validate_media -v"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.validate_media import collect, expected_people, judge  # noqa: E402


class Rules(unittest.TestCase):
    def test_ai_passed_as_real_is_a_critical_failure(self):
        for cat in ("ai_images", "ai_video"):
            s, why = judge(cat, "real")
            self.assertEqual(s, "FAIL")
            self.assertIn("CRITICAL", why)
            self.assertEqual(judge(cat, "ai_generated")[0], "PASS")
            self.assertEqual(judge(cat, "inconclusive")[0], "SAFE")

    def test_real_photos(self):
        self.assertEqual(judge("real_images", "real")[0], "PASS")
        self.assertEqual(judge("real_images", "inconclusive")[0], "SAFE")
        self.assertEqual(judge("real_images", "ai_generated")[0], "FAIL")

    def test_blurry_faces_must_abstain_never_guess(self):
        self.assertEqual(judge("blurry_faces", "unclear")[0], "PASS")
        for v in ("real", "fake", "ai_generated"):
            self.assertEqual(judge("blurry_faces", v)[0], "FAIL", v)

    def test_no_face(self):
        self.assertEqual(judge("no_face", "no_human")[0], "PASS")
        self.assertEqual(judge("no_face", "real")[0], "FAIL")

    def test_person_counts(self):
        self.assertEqual(judge("single_person_video", "real", 1)[0], "PASS")
        self.assertEqual(judge("single_person_video", "real", 2)[0], "FAIL")
        self.assertEqual(judge("multi_person_video", "real", 3, "party_3p")[0], "PASS")
        self.assertEqual(judge("multi_person_video", "real", 2, "party_3p")[0], "FAIL")
        self.assertEqual(judge("multi_person_video", "real", 1, "x")[0], "FAIL")
        self.assertEqual(expected_people("clip_4p"), 4)
        self.assertIsNone(expected_people("clip"))

    def test_low_quality_video(self):
        self.assertEqual(judge("low_quality_video", "unclear")[0], "PASS")
        self.assertEqual(judge("low_quality_video", "real")[0], "CHECK")

    def test_collect_reads_the_documented_layout(self):
        with tempfile.TemporaryDirectory() as d:
            for rel in ("real_images/a.jpg", "ai_video/b.mp4", "ai_video/readme.txt", "other/c.jpg"):
                p = Path(d) / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"x")
            self.assertEqual([(c, p.name) for c, p in collect(Path(d))], [("real_images", "a.jpg"), ("ai_video", "b.mp4")])


if __name__ == "__main__":
    unittest.main()
