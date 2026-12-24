"""Tests for the HUD sound glue (ui/sounds.py + ui/audio_engine.js) and the report exporter (no Streamlit, no PyTorch needed)."""
import base64, csv, io, shutil, subprocess, sys, unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ui import sounds
from src.report import build_html_report, results_csv


class TestHudSound(unittest.TestCase):
    def test_only_the_users_sound_file_exists(self):
        files = sorted(p.name for p in sounds.SOUND_DIR.rglob("*") if p.is_file())
        self.assertEqual(files, ["hud_sound.mp3"])
        self.assertGreater(sounds.SOUND_FILE.stat().st_size, 100_000)

    def test_embedded_payload_is_the_mp3_itself(self):
        self.assertEqual(base64.b64decode(sounds.sound_b64()), sounds.SOUND_FILE.read_bytes())

    def test_html_carries_sound_only_when_asked(self):
        self.assertIn(sounds.SOUND_ID, sounds.build_html("preload", True, 1.0, with_data=True))
        self.assertLess(len(sounds.build_html("progress", True, 1.0, 0.5)), 60_000)

    def test_engine_version_matches(self):
        self.assertIn(f"var VERSION = {sounds.ENGINE_VERSION};", (ROOT / "ui" / "audio_engine.js").read_text())

    def test_no_synthesised_backup_sounds_remain(self):
        js = (ROOT / "ui" / "audio_engine.js").read_text()
        for banned in ("createOscillator", "synthPlay", "synthLoop", "noiseBuf"):
            self.assertNotIn(banned, js)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_engine_behaviour_in_node(self):
        r = subprocess.run(["node", str(ROOT / "tests" / "audio_engine_node_test.js")], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class TestReport(unittest.TestCase):
    def _res(self):
        im = lambda: np.random.default_rng(0).integers(0, 255, (90, 80, 3), dtype=np.uint8)
        f = NS(idx=1, label="fake", confidence=.9, human=True, reject_reason="", detail="d", basis="confident",
               quality={"face_px": 99, "text": "ok"}, probs={"real": .1, "fake": .8, "ai_generated": .1})
        return NS(kind="image", verdict="fake", confidence=.9, reason="<script>x</script>", probs=f.probs, faces=[f], tracks=[],
                  watermark=None, meta={"k": "<b>"}, visuals={"face": im()}, extras={"annotated": im()}, timeline=[])

    def test_html_escapes_and_embeds(self):
        h = build_html_report(self._res(), "=evil<>.jpg")
        self.assertNotIn("<script>x", h)
        self.assertIn("data:image/jpeg;base64,", h)

    def test_csv_formula_injection_neutralised(self):
        res = self._res()
        res.faces[0].detail = "=HYPERLINK(1)"                       # a cell that spreadsheet software would execute as a formula
        rows = list(csv.reader(io.StringIO(results_csv(res))))
        cells = [c for r in rows for c in r]
        self.assertTrue(any(c.startswith("'=") for c in cells), cells)
        self.assertNotIn("=HYPERLINK(1)", cells)


if __name__ == "__main__":
    unittest.main()
