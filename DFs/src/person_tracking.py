"""Person tracking for VIDEO files (pure NumPy / OpenCV / SciPy - no PyTorch; unit-tested in tests/test_person_tracking.py).

Why this module replaces the old `FaceTracker` of src/video.py
--------------------------------------------------------------
Reported: a clip with ONE person showed two people ("Person 1: REAL" and "Person 2: image quality too low", the second one
covering seconds 0.0-1.33 and the first one 1.5-9.29 - the same woman, who had turned her head and moved closer).
Root causes in the old tracker:
  1. A face was linked to the previous sample only if it overlapped (IoU > 0.10) or had moved < 0.6 face-widths. A head turn, a
     zoom or a cut makes the box jump further than that, so the person simply STARTED A NEW TRACK.
  2. There was no memory of what a person looks like, so nothing could ever re-join the two halves.
  3. Nothing said "one person cannot appear twice in the same frame", so duplicate boxes on one face (or a background poster)
     became extra people, and nothing said "two tracks that never co-occur and look alike are one person".
  4. Any track with >= 2 sightings counted as a person, so tiny unreadable fragments became "Person 2".

What it does now
  * per frame: duplicate boxes on the same face are removed (IoU or containment);
  * one-to-one assignment (Hungarian) with a cost made of position, size AND appearance; a large jump is accepted when the
    appearance matches, and a link is refused when the appearance is clearly somebody else (a cut to another person in the same spot);
  * at the end: tracks that never share a frame (cannot-link) and look like the same person are merged, nearest in time first;
  * tracks made only of unreadable frames and far shorter than the main track are not people: they are counted as ignored
    detections instead of producing a "Person 2" card.

Appearance = skin colour, hair colour, background colour and a colour histogram of the face window of the aligned crop. It is
cheap and deterministic and was validated on real pixels (tests/fixtures: the same woman at two poses d = 0.24, worst augmented
case 0.42; a different person / scene d = 0.89). It identifies "the same person in the same clip", not people in general.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

# ---- tunables (see tests for the measured values behind them)
DUP_IOU = 0.45               # two boxes in one frame with IoU above this are the same face
DUP_CONTAIN = 0.70           # ... or when this share of the smaller box lies inside the other
MERGE_NEAR, MERGE_FAR = 0.50, 0.40   # appearance distance allowed for merging (gap <= NEAR_GAP_S seconds / larger gap)
NEAR_GAP_S = 1.5
JUMP_APPEARANCE = 0.30       # a face may jump far between samples if its appearance distance is below this
MAX_LINK_APPEARANCE = 0.65   # ...and NO link at all above this, however well the boxes overlap (a cut to somebody else, same spot)
FRAGMENT_SHARE = 0.25        # unreadable-only tracks shorter than this share of the main track are not people


@dataclass
class Obs:
    """One face observation of one person in one sampled frame."""
    fi: int
    box: tuple
    crop: np.ndarray
    quality: float                     # 0..1 weight (size, sharpness, light, detector confidence)
    qstatus: str = "ok"                # ok | marginal | poor  (poor frames are never classified)
    probs: np.ndarray | None = None    # ensembled class probabilities (None for poor frames)
    models: list | None = None         # per-model probabilities (CNN, CLIP probe)
    app: dict | None = None            # appearance descriptor


@dataclass
class BaseTrack:
    tid: int
    obs: list = field(default_factory=list)


# ============================================================================ geometry
def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def box_contain(a, b) -> float:
    """Share of the SMALLER box that lies inside the other."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


def center_dist(a, b) -> float:
    ca, cb = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    scale = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 1)
    return float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]) / scale)


# ============================================================================ appearance
def appearance(crop_rgb: np.ndarray) -> dict:
    """Descriptor of an aligned face crop (any size; resized to 224). Colour statistics, robust to pose / expression / zoom."""
    rgb = crop_rgb if crop_rgb.shape[:2] == (224, 224) else cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    win = (slice(80, 190), slice(56, 168))
    cr, cb = ycc[win][..., 1].astype(np.float32), ycc[win][..., 2].astype(np.float32)
    skin = (cr > 133) & (cr < 178) & (cb > 77) & (cb < 130)
    sk = lab[win][skin] if int(skin.sum()) > 200 else lab[win].reshape(-1, 3)
    top = lab[:60].reshape(-1, 3)
    dark = top[top[:, 0] <= np.percentile(top[:, 0], 30)]
    ring = np.concatenate([lab[:, :24].reshape(-1, 3), lab[:, -24:].reshape(-1, 3)])
    hist = cv2.calcHist([cv2.cvtColor(rgb[win], cv2.COLOR_RGB2HSV)], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
    return {"skin": np.median(sk[:, 1:], 0), "hair": np.median(dark[:, 1:], 0) if len(dark) else np.zeros(2),
            "ring": np.median(ring[:, 1:], 0), "hist": hist / (hist.sum() + 1e-9)}


def appearance_distance(a: dict | None, b: dict | None) -> float:
    """0 = identical look ... ~1 = different person / scene.  None -> 0.5 (unknown)."""
    if a is None or b is None:
        return 0.5
    d_skin = float(np.abs(a["skin"] - b["skin"]).sum()) / 12.0
    d_hair = float(np.abs(a["hair"] - b["hair"]).sum()) / 20.0
    d_ring = float(np.abs(a["ring"] - b["ring"]).sum()) / 20.0
    d_hist = float(np.sqrt(max(0.0, 1.0 - float(np.sum(np.sqrt(a["hist"] * b["hist"]))))))
    return 0.30 * d_skin + 0.25 * d_hair + 0.15 * d_ring + 0.30 * d_hist


def _track_app(t: BaseTrack) -> dict | None:
    pool = [o.app for o in t.obs if o.app is not None and o.qstatus != "poor"] or [o.app for o in t.obs if o.app is not None]
    if not pool:
        return None
    return {k: np.median(np.stack([p[k] for p in pool]), 0) for k in pool[0]}


# ============================================================================ tracker
class PersonTracker:
    """Online association over the SAMPLED frames of a video + offline merging of broken tracks."""

    def __init__(self, step: int, fps: float, make_track, max_gap_steps: int = 3):
        self.step, self.fps = max(1, int(step)), max(float(fps), 1.0)
        self.make_track, self.max_gap = make_track, max(1, int(max_gap_steps)) * self.step
        self.tracks: list = []
        self.duplicates_removed = 0
        self.merges = 0

    # ------------------------------------------------------------ per frame
    def _dedupe(self, dets: list) -> list:
        """dets: [(box, crop, quality, status)]. Remove boxes that sit on a face already found in this frame (best quality wins)."""
        keep: list = []
        for d in sorted(dets, key=lambda d: -d[2]):
            if any(box_iou(d[0], k[0]) > DUP_IOU or box_contain(d[0], k[0]) > DUP_CONTAIN for k in keep):
                self.duplicates_removed += 1
                continue
            keep.append(d)
        return keep

    def update(self, fi: int, dets: list) -> None:
        dets = self._dedupe(dets)
        apps = [appearance(d[1]) for d in dets]
        live = [t for t in self.tracks if fi - t.obs[-1].fi <= self.max_gap]
        used_t, used_d = set(), set()
        if live and dets:
            BIG = 1e6
            cost = np.full((len(live), len(dets)), BIG)
            for i, t in enumerate(live):
                last = t.obs[-1]
                t_app = last.app
                for j, d in enumerate(dets):
                    iou, dist = box_iou(last.box, d[0]), center_dist(last.box, d[0])
                    da = appearance_distance(t_app, apps[j])
                    near = (iou > 0.10 or dist < 0.6) and da <= MAX_LINK_APPEARANCE
                    jump = da < JUMP_APPEARANCE and dist < 2.5            # head turn / zoom / cut: same look, far away
                    if near or jump:
                        cost[i, j] = (1.0 - iou) + 0.5 * min(dist, 3.0) + 0.8 * da
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if cost[i, j] >= BIG:
                    continue
                d = dets[j]
                live[i].obs.append(Obs(fi, d[0], d[1], d[2], d[3], app=apps[j]))
                used_t.add(i)
                used_d.add(j)
        for j, d in enumerate(dets):
            if j not in used_d:
                self.tracks.append(self.make_track(len(self.tracks) + 1, [Obs(fi, d[0], d[1], d[2], d[3], app=apps[j])]))

    # ------------------------------------------------------------ whole video
    def finalize(self, n_sampled: int, max_people: int, min_share: float = 0.08) -> tuple:
        """-> (people, ignored_fragments). Merges broken tracks, drops unreadable fragments, applies the people cap."""
        tracks = [t for t in self.tracks if t.obs]
        self._merge(tracks)
        tracks = [t for t in tracks if t.obs]
        if not tracks:
            return [], 0
        main = max(tracks, key=lambda t: len(t.obs))
        min_obs = max(2, int(min_share * n_sampled))
        people, ignored = [], 0
        for t in tracks:
            unreadable = all(o.qstatus == "poor" for o in t.obs)
            if t is not main and unreadable and len(t.obs) < max(3, FRAGMENT_SHARE * len(main.obs)):
                ignored += 1                                    # a smudged / tiny / background face fragment, not a person
            elif len(t.obs) >= min_obs or t is main:
                people.append(t)
            else:
                ignored += 1
        people = sorted(people, key=lambda t: -len(t.obs))[:max_people]
        for i, t in enumerate(people, 1):
            t.tid = i
        return people, ignored

    def _merge(self, tracks: list) -> None:
        """Join tracks that never share a frame (cannot-link) and look like the same person, closest first."""
        while True:
            apps = {id(t): _track_app(t) for t in tracks if t.obs}
            frames = {id(t): {o.fi for o in t.obs} for t in tracks if t.obs}
            best = None
            alive = [t for t in tracks if t.obs]
            for i, a in enumerate(alive):
                for b in alive[i + 1:]:
                    if frames[id(a)] & frames[id(b)]:
                        continue                                  # two faces in one frame = two people
                    first, second = (a, b) if a.obs[0].fi <= b.obs[0].fi else (b, a)
                    gap_s = max(0, second.obs[0].fi - first.obs[-1].fi) / self.fps
                    d = appearance_distance(apps[id(a)], apps[id(b)])
                    limit = MERGE_NEAR if gap_s <= NEAR_GAP_S else MERGE_FAR
                    if d <= limit and (best is None or d + 0.05 * gap_s < best[0]):
                        best = (d + 0.05 * gap_s, first, second)
            if best is None:
                return
            _, first, second = best
            first.obs = sorted(first.obs + second.obs, key=lambda o: o.fi)
            second.obs = []
            self.merges += 1
