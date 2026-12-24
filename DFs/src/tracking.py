"""Per-face tracking for the live scanner (pure NumPy - no PyTorch, unit-tested in tests/test_tracking.py).

Why this exists
---------------
The previous live code had three ways in which one person's data leaked into another person's verdict:

  1. ONE shared "is this a human?" flag, set from the largest face, was applied to every face between two CLIP checks - if the
     biggest face was rejected, all the others were rejected with it.
  2. Faces were matched to the previous frame's smoothed probabilities one after another, a face could claim an entry that
     already belonged to a neighbour, and the entry's box was overwritten - so two people standing close together could swap
     or blend their confidence scores.
  3. Every verdict (REAL / FAKE / UNSURE) was derived from a single frame, so one noisy frame was enough to flag somebody.

Here every person is a `Track` that owns ITS OWN smoothed probabilities, ITS OWN human-gate result and ITS OWN observation
count. Faces are matched to tracks one-to-one (each track and each face is used at most once per frame), by overlap first and
centre distance second.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Track:
    id: int
    box: tuple
    last_t: float
    probs: np.ndarray | None = None      # EMA of THIS person's class probabilities only
    n_obs: int = 0                       # how many times THIS person has been classified
    clip_ok: bool | None = None          # human-gate result for THIS person (None = not checked yet)
    clip_t: float = -1e9                 # when it was last checked
    extra: dict = field(default_factory=dict)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _centre_score(a, b) -> float:
    """1.0 when the centres coincide, 0 when they are further apart than 0.6 x the larger face. Handles fast head motion."""
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    size = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 1.0)
    d = float(np.hypot(ca[0] - cb[0], ca[1] - cb[1])) / (0.6 * size)
    return max(0.0, 1.0 - d)


def _score(a, b) -> float:
    return iou(a, b) + 0.5 * _centre_score(a, b)


class FaceTracker:
    """One-to-one face <-> track assignment with per-track EMA smoothing."""

    def __init__(self, ema: float = 0.6, ttl: float = 1.2, min_score: float = 0.30):
        self.ema, self.ttl, self.min_score = float(ema), float(ttl), float(min_score)
        self.tracks: list[Track] = []

    # ------------------------------------------------------------------ assignment
    def _free_id(self) -> int:
        used = {t.id for t in self.tracks}
        i = 1
        while i in used:
            i += 1
        return i

    def assign(self, boxes: list, now: float) -> list:
        """Match this frame's face boxes to tracks. Returns one Track per box (same order); creates tracks for new faces.
        Every track is matched to AT MOST one face and every face to AT MOST one track."""
        self.tracks = [t for t in self.tracks if now - t.last_t < self.ttl]
        pairs = sorted(((_score(t.box, b), ti, bi) for ti, t in enumerate(self.tracks) for bi, b in enumerate(boxes)),
                       key=lambda p: -p[0])
        used_t, used_b, out = set(), set(), [None] * len(boxes)
        for sc, ti, bi in pairs:
            if sc < self.min_score:
                break
            if ti in used_t or bi in used_b:
                continue
            used_t.add(ti)
            used_b.add(bi)
            t = self.tracks[ti]
            t.box, t.last_t = tuple(float(v) for v in boxes[bi]), now
            out[bi] = t
        for bi, b in enumerate(boxes):
            if out[bi] is None:
                t = Track(self._free_id(), tuple(float(v) for v in b), now)
                self.tracks.append(t)
                out[bi] = t
        return out

    # ------------------------------------------------------------------ smoothing (per track)
    def smooth(self, track: Track, p) -> np.ndarray:
        """Fold ONE new probability vector into THIS track only; returns the track's smoothed probabilities."""
        p = np.asarray(p, np.float64)
        track.probs = p.copy() if track.probs is None else self.ema * track.probs + (1.0 - self.ema) * p
        track.n_obs += 1
        return track.probs

    def reset(self):
        self.tracks = []
