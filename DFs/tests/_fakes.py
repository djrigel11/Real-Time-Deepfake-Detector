"""Shared test doubles: import src.detect WITHOUT PyTorch and drive the real analysis / live code with a fake detector + classifier."""
import os
import sys
import types
from dataclasses import dataclass

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def load_detect():
    """Return the src.detect module (neural parts stubbed). Leaves no fake modules behind for other test files."""
    if "src.detect" in sys.modules and hasattr(sys.modules["src.detect"], "LiveAnalyzer"):
        return sys.modules["src.detect"]
    added = []
    for name in ("torch", "timm"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
            added.append(name)
    m = types.ModuleType("src.model")
    for n in ("GradCAM", "load_checkpoint", "quantize_dynamic_cpu", "to_tensor", "tta_views", "warmup"):
        setattr(m, n, lambda *a, **k: None)
    sys.modules["src.model"] = m
    pp = types.ModuleType("src.preprocess")
    pp.FaceExtractor = object
    sys.modules["src.preprocess"] = pp
    sys.modules.pop("src.detect", None)
    import src.detect as det  # noqa: E402
    for n in added + ["src.model", "src.preprocess"]:
        sys.modules.pop(n, None)
    return det


detect = load_detect()
from src.decision import DecisionConfig  # noqa: E402
from watermark.watermark_check import WatermarkChecker  # noqa: E402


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

    @property
    def area(self):
        return (self.box[2] - self.box[0]) * (self.box[3] - self.box[1])


def crop_for(tag: int) -> np.ndarray:
    """A sharp, well-exposed 224 px crop whose [0,0,0] pixel carries the face's identity (so the fake classifier can tell faces apart)."""
    c = np.random.default_rng(1000 + tag).integers(40, 230, (224, 224, 3), dtype=np.uint8)
    c[0, 0, 0] = tag
    return c


def make_face(tag: int, x: int, w: int = 160, y: int = 200) -> Face:
    return Face((x, y, x + w, y + int(w * 1.2)), 0.99, np.zeros((5, 2), np.float32), crop_for(tag))


REAL, FAKE, AI, UNDECIDED = [.96, .02, .02], [.05, .90, .05], [.04, .08, .88], [.55, .30, .15]


class FakeGate:
    """Stand-in for the CLIP human gate: faces whose tag is in `reject` are 'non-human'. Counts what it was asked."""

    def __init__(self, reject=()):
        self.reject, self.calls = set(reject), []

    def is_human_batch(self, crops):
        tags = [int(c[0, 0, 0]) for c in crops]
        self.calls.append(tags)
        return [(t not in self.reject, 0.9 if t not in self.reject else 0.1) for t in tags]


class FakeLiveDet(detect.DeepfakeDetector):
    """Real LiveAnalyzer / decision code; fake face finder + classifier. `script` = list of faces returned for each frame."""

    def __init__(self, probs, gate=None, cfg=None):
        self.wm, self.cfg, self.ready, self.use_probe = WatermarkChecker(), cfg or DecisionConfig(), True, False
        self.probe = self.embedder = None
        self.extractor = types.SimpleNamespace(clip=gate)
        self.tta_level = 0
        self._probs = dict(probs)               # tag -> probability vector
        self.frames, self.infer_calls = [], []

    def detect_faces(self, rgb, **kw):
        return [make_face_copy(f) for f in self.frames]

    def _infer(self, crops, tta=None, tta_level=None):
        tags = [int(c[0, 0, 0]) for c in crops]
        self.infer_calls.append(tags)
        return np.array([self._probs[t] for t in tags], np.float64)

    def _model_probs(self, crops, **kw):
        return [self._infer(crops)]

    def _cam(self, crop):
        return np.random.rand(224, 224).astype(np.float32)

    def _cam_batch(self, crops):
        return np.random.rand(len(crops), 224, 224).astype(np.float32)


def make_face_copy(f: Face) -> Face:
    return Face(tuple(f.box), f.prob, f.landmarks, f.crop.copy(), f.is_human, f.reject_reason, f.reject_kind, f.clip_human)


def frame(h=720, w=1280):
    return np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)


# ----------------------------------------------------------------------------- video doubles
def write_indexed_video(path, n_frames=40, size=(320, 240), fps=10):
    """A REAL mp4 whose frame i carries its own index as a 6-bit binary pattern of white/black blocks along the top row, so a fake
    face detector can tell which frame it was handed (survives lossy mp4v compression)."""
    import cv2
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    rng = np.random.default_rng(5)
    for i in range(n_frames):
        f = rng.integers(70, 130, (size[1], size[0], 3), dtype=np.uint8)
        for b in range(6):
            f[0:16, b * 16:(b + 1) * 16] = 255 if (i >> b) & 1 else 0
        vw.write(f)
    vw.release()
    return path


def frame_index(rgb) -> int:
    return sum((1 << b) for b in range(6) if rgb[0:16, b * 16:(b + 1) * 16].mean() > 128)


class FakeVideoDet(FakeLiveDet):
    """Real VideoAnalyzer + decision code, scripted faces. script(i) -> [(box, crop_rgb_224)] for frame index i.
    probs_of(crop) -> probability vector (default REAL)."""

    def __init__(self, script, probs_of=None, gate=None):
        super().__init__({}, gate=gate)
        self.script, self.probs_of = script, probs_of or (lambda crop: REAL)
        self.detected = []

    def detect_faces(self, rgb, check_clip=True, **kw):
        i = frame_index(rgb)
        self.detected.append(i)
        out = []
        for box, crop in self.script(i):
            out.append(Face(tuple(box), 0.99, np.zeros((5, 2), np.float32), crop.copy(), True, "", "", True if check_clip else None))
        return out

    def _infer(self, crops, tta=None, tta_level=None):
        return np.array([self.probs_of(c) for c in crops], np.float64)

    def _model_probs(self, crops, **kw):
        return [self._infer(crops)]
