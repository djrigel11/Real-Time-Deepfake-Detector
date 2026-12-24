"""End-to-end live scanner: real LiveEngine (capture/inference/HTTP threads) + real LiveAnalyzer, fake camera + fake classifier.
    python -m unittest tests.test_live_engine -v"""
import json
import os
import sys
import time
import unittest
import urllib.request

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fakes import FAKE, REAL, FakeGate, FakeLiveDet, make_face, detect  # noqa: E402
from src.live import LiveEngine  # noqa: E402


class FakeCam:
    def __init__(self):
        self.n = 0

    def read(self):
        time.sleep(0.01)
        self.n += 1
        return True, np.full((720, 1280, 3), 90, np.uint8)

    def release(self):
        pass


class LiveEndToEnd(unittest.TestCase):
    def test_four_people_through_the_whole_stack(self):
        det = FakeLiveDet({1: REAL, 2: REAL, 3: REAL, 4: FAKE}, gate=FakeGate())
        det.frames = [make_face(1, 60), make_face(2, 360), make_face(3, 660), make_face(4, 960)]
        eng = LiveEngine(detect.LiveAnalyzer(det, cam=False), capture_factory=FakeCam, idle_timeout=60)
        self.assertTrue(eng.start(), eng.error)
        try:
            state = {}
            deadline = time.time() + 8
            while time.time() < deadline:
                state = json.loads(urllib.request.urlopen(eng.url("state.json"), timeout=2).read())
                if len(state.get("faces", [])) == 4 and all(f["label"] != "ANALYSING" for f in state["faces"]):
                    break
                time.sleep(0.1)
            labels = sorted(f["label"] for f in state["faces"])
            self.assertEqual(labels, ["FAKE", "REAL", "REAL", "REAL"], state)
            self.assertEqual(state["n_faces"], 4)
            self.assertTrue(state["running"])
            jpg = urllib.request.urlopen(eng.url("snap.jpg"), timeout=2).read()          # the annotated frame is really streamed
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), 1)
            self.assertEqual(img.shape, (720, 1280, 3))
            self.assertGreater(int(np.abs(img.astype(int) - 90).sum()), 1000)           # boxes / labels were drawn on it
            with self.assertRaises(Exception):                                          # wrong token -> 404
                urllib.request.urlopen(eng.url("state.json").replace(eng.token, "wrong"), timeout=2)
        finally:
            eng.stop()
        self.assertFalse(eng.running)


if __name__ == "__main__":
    unittest.main()
