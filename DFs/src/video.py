"""Video analysis pipeline.

    sample frames -> MTCNN faces -> human-only gate -> track each person across frames
    -> per-frame class probabilities (TTA) -> quality-weighted temporal aggregation per person
    -> overall verdict + Grad-CAM on the most representative frames -> optional annotated output video

Used by the "VIDEO ANALYSIS" tab (app.py) and by ``python -m src.detect --file clip.mp4``.
"""
from __future__ import annotations
import atexit
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.decision import Verdict, decide_track, ensemble, overall_verdict
from src.person_tracking import BaseTrack, PersonTracker
from src.forensics import assess_face, pixel_forensics
from utils import ffmpeg_utils
from utils.config import CLASSES, COLORS, DISPLAY, MAX_PEOPLE_VIDEO, SHORT
from utils.helpers import (draw_corner_box, draw_label, ela_map, fit_max_side, hex_to_bgr, noise_residual,
                           overlay_heatmap)

ANALYSIS_MAX_SIDE = 1600    # frames are shrunk to this before detection (was 960: far-away people vanished in group clips)
MAX_PEOPLE = MAX_PEOPLE_VIDEO   # tracked people per video (was 6)
UNIFORM = np.full(3, 1.0 / 3.0)
GATE_FRAMES = 3             # frames used for the (expensive) CLIP human-only vote
SEEK_MIN_GAP = 40           # sample by seeking when sampled frames are >= this many frames apart (else decode sequentially)
CAM_BATCH = 24              # Grad-CAM crops per backward pass


class Cancelled(Exception):
    """Raised inside the pipeline when the user presses CANCEL."""


_TEMP_DIRS: set = set()


def _make_temp_dir() -> str:
    d = tempfile.mkdtemp(prefix="dfd_")
    _TEMP_DIRS.add(d)
    return d


def _rm_dir(d: str | None):
    if d:
        shutil.rmtree(d, ignore_errors=True)
        _TEMP_DIRS.discard(d)


atexit.register(lambda: [_rm_dir(d) for d in list(_TEMP_DIRS)])


# ============================================================================ data classes
@dataclass
class Track(BaseTrack):
    """One tracked person: the observations (src/person_tracking.py) plus the verdict reached for them."""
    label: str = "unverified"
    confidence: float = 0.0
    probs: np.ndarray | None = None
    agreement: float = 0.0       # weighted share of frames whose own prediction equals the track verdict
    flicker: float = 0.0         # weighted std of P(not real) over time (unstable => suspicious)
    reason: str = ""
    verdict: Verdict | None = None
    model_label: str = ""         # neural model alone (set when file-level evidence overrides the verdict)
    model_confidence: float = 0.0
    overridden: bool = False

    def summary(self, fps: float) -> dict:
        v, ex = self.verdict, (self.verdict.extras if self.verdict else {})
        return {"id": self.tid, "verdict": DISPLAY.get(self.label, self.label), "label": self.label,
                "confidence": round(self.confidence, 4),
                "probabilities": dict(zip(CLASSES, map(float, self.probs))) if self.probs is not None else None,
                "frames_analysed": len(self.obs), "clear_frames": ex.get("n_good", len(self.obs)),
                "agreement": round(self.agreement, 3), "instability": round(self.flicker, 3),
                "flagged_frame_share": round(float(ex.get("frame_vote", 0.0)), 3),
                "basis": v.basis if v else "", "detail": v.detail if v else "",
                "first_seen_s": round(self.obs[0].fi / fps, 2), "last_seen_s": round(self.obs[-1].fi / fps, 2),
                "reason": self.reason,
                "provenance_override": self.overridden,
                "model_verdict": DISPLAY.get(self.model_label or self.label, self.label),
                "model_confidence": round(self.model_confidence or self.confidence, 4)}


# ============================================================================ frame sampling
def needs_normalize(path: str) -> bool:
    """True only when OpenCV cannot decode the file reliably (unknown length / unreadable first frame / bad fps).
    Transcoding a long clip with FFmpeg takes minutes, so healthy files skip it entirely."""
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return True
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        ok, f = cap.read()
        return (not ok) or f is None or total <= 0 or not np.isfinite(fps) or fps <= 0 or fps > 240
    finally:
        cap.release()


def _sequential(cap, wants, start_idx=0):
    idx, wi = start_idx, 0
    while wi < len(wants):
        if not cap.grab():
            break
        if idx == wants[wi]:
            ok, f = cap.retrieve()
            if ok:
                yield idx, fit_max_side(f, ANALYSIS_MAX_SIDE)
            wi += 1
        idx += 1


def open_samples(path: str, max_frames: int):
    """Return (info, generator of (frame_index, BGR frame)). Frames are decoded lazily, never all held in RAM.
    Sparse sampling SEEKS between frames (a 1-hour clip is not decoded end-to-end); dense sampling decodes sequentially.
    If a seek ever fails the generator transparently falls back to sequential decoding."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    if not np.isfinite(fps) or fps <= 0 or fps > 240:
        fps = 25.0
    if total > 0:
        want = sorted(set(np.linspace(0, total - 1, min(max_frames, total)).round().astype(int).tolist()))
    else:
        want = [i * 10 for i in range(max_frames)]
    use_seek = total > 0 and total / max(len(want), 1) >= SEEK_MIN_GAP
    info = {"total": total, "fps": fps, "planned": len(want), "mode": "seek" if use_seek else "sequential",
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            "step": max(1, int(round((total or want[-1] + 1) / max(len(want), 1))))}

    def gen():
        c = cap
        try:
            if not use_seek:
                yield from _sequential(c, want)
                return
            for wi, fidx in enumerate(want):
                c.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
                ok, f = c.read()
                if not ok or f is None:                       # seek unsupported/inaccurate -> sequential for the rest
                    c.release()
                    c = cv2.VideoCapture(path)
                    yield from _sequential(c, want[wi:])      # counts from frame 0, so earlier frames are skipped
                    return
                yield fidx, fit_max_side(f, ANALYSIS_MAX_SIDE)
        finally:
            c.release()
    return info, gen()


def prefetch(gen, depth: int = 3):
    """Run a (decoding) generator in a background thread so video decode overlaps with face detection."""
    q: queue.Queue = queue.Queue(depth)
    stop, END = threading.Event(), object()

    def work():
        try:
            for item in gen:
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    break
        except Exception as e:                    # surfaced in the consumer
            q.put(e)
        finally:
            try:
                gen.close()
            except Exception:
                pass
            q.put(END)

    th = threading.Thread(target=work, daemon=True, name="dfd-decode")
    th.start()
    try:
        while True:
            item = q.get()
            if item is END:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()
        while th.is_alive():
            try:
                q.get(timeout=0.1)
            except queue.Empty:
                pass


def read_frame(path: str, index: int):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, f = cap.read()
    cap.release()
    return fit_max_side(f, ANALYSIS_MAX_SIDE) if ok else None


def read_head_tail(path: str, head: int = 4_000_000, tail: int = 1_000_000) -> bytes:
    """Bytes the metadata scanner looks at (start + end of the file) without reading a whole 1 GB video."""
    with open(path, "rb") as fh:
        h = fh.read(head)
        size = fh.seek(0, os.SEEK_END)
        if size > head + tail:
            fh.seek(size - tail)
            return h + fh.read(tail)
        fh.seek(len(h))
        return h + fh.read()


def apply_override(t: Track, ov):
    """File-level evidence (generator metadata / watermark / signature) decides: make the person's verdict agree with it,
    but remember what the neural model alone said."""
    t.model_label, t.model_confidence, t.overridden = t.label, t.confidence, True
    t.label, t.confidence = ov[0], float(ov[1])
    t.probs = np.array([ov[3][c] for c in CLASSES], np.float64)
    t.reason = ov[2] + f" (Neural model alone: {DISPLAY[t.model_label]} {t.model_confidence:.0%}.)"


# ============================================================================ per-person decision
def decide_person(t: Track, cfg) -> Verdict:
    """Apply the decision policy (src/decision.py) to one tracked person: poor frames are excluded, a REAL verdict needs
    stable agreement, a partially visible swap is never called REAL, two disagreeing detectors give INCONCLUSIVE."""
    P = np.stack([o.probs if o.probs is not None else UNIFORM for o in t.obs])
    w = np.array([o.quality for o in t.obs], np.float64)
    n_models = min((len(o.models) for o in t.obs if o.models), default=0)
    mP = [np.stack([o.models[k] if o.models else UNIFORM for o in t.obs]) for k in range(n_models)] if n_models >= 2 else None
    v = decide_track(P, w, [o.qstatus for o in t.obs], cfg, models_P=mP)
    t.verdict, t.label, t.confidence = v, v.label, v.confidence
    t.probs = np.array([v.probs.get(c, 0.0) for c in CLASSES]) if v.probs else None
    t.agreement, t.flicker = float(v.extras.get("agreement", 0.0)), float(v.extras.get("flicker", 0.0))
    return v


def _severity(t: Track):
    v = t.verdict
    return {"fake": (4, v.confidence), "ai_generated": (4, v.confidence), "inconclusive": (3, 0.0),
            "real": (2, -v.confidence), "unclear": (1, 0.0)}[v.label]


def _focus_class(t: Track) -> int:
    """Class index whose evidence we show for this person (the verdict class, or the leading class when inconclusive)."""
    if t.label in CLASSES:
        return CLASSES.index(t.label)
    return int(t.probs.argmax()) if t.probs is not None else 0


# ============================================================================ annotated video
def _box_at(fis: np.ndarray, bx: np.ndarray, idx: int, hold: int, max_gap: int):
    j = int(np.searchsorted(fis, idx))
    left = j - 1 if j > 0 else None
    right = j if j < len(fis) else None
    if right is not None and fis[right] == idx:
        return bx[right]
    if left is not None and right is not None and fis[right] - fis[left] <= max_gap:
        a = (idx - fis[left]) / (fis[right] - fis[left])
        return bx[left] * (1 - a) + bx[right] * a
    best, bd = None, 1e18
    for k in (left, right):
        if k is not None and abs(fis[k] - idx) <= hold and abs(fis[k] - idx) < bd:
            best, bd = bx[k], abs(fis[k] - idx)
    return best


@dataclass
class RenderContext:
    """Everything needed to draw the annotated video AFTER the verdict has been shown (deferred rendering)."""
    src: str
    tracks: list
    prim: "Track"
    verdict: str
    confidence: float
    fps: float
    total: int
    step: int
    temp_dir: str | None = None

    def release(self):
        _rm_dir(self.temp_dir)
        self.temp_dir = None


def _open_encoder(out_path: str, w: int, h: int, fps: float, prefer_ffmpeg: bool):
    """Frames are piped straight into FFmpeg/H.264 (no temporary mp4v file + second transcode pass)."""
    if prefer_ffmpeg and ffmpeg_utils.available():
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-r", f"{fps:.3f}", "-i", "-", "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path]
        try:
            return "ffmpeg", subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                              stderr=subprocess.DEVNULL)
        except Exception:
            pass
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    return ("cv2", vw) if vw.isOpened() else (None, None)


def render_annotated(src: str, tracks: list, prim: Track, overall: str, overall_conf: float, out_path: str,
                     fps: float, total: int, step: int, max_seconds: float = 120.0, progress=None,
                     should_cancel=None, prefer_ffmpeg: bool = True):
    """Draw tracked boxes + verdict labels + a per-frame verdict strip on the video.
    Returns (path, browser_playable) or (None, False). Raises Cancelled when should_cancel() turns true."""
    cap = cv2.VideoCapture(src)
    hold, max_gap = max(1, int(round(0.5 * fps))), max(2, int(round(1.5 * fps)))
    limit = int(max_seconds * fps)
    tdata = [(t, np.array([o.fi for o in t.obs], float), np.array([o.box for o in t.obs], float)) for t in tracks]
    pf = np.array([o.fi for o in prim.obs], float)
    pcol = [hex_to_bgr(COLORS[prim.label if prim.overridden else
                              ("unclear" if o.probs is None else CLASSES[int(o.probs.argmax())])]) for o in prim.obs]
    kind, enc, strip, idx = None, None, None, 0
    ok, f = cap.read()
    try:
        while ok and idx < limit:
            f = fit_max_side(f, ANALYSIS_MAX_SIDE)
            h, w = f.shape[:2]
            w2, h2 = w - w % 2, h - h % 2
            f = np.ascontiguousarray(f[:h2, :w2])
            if enc is None:
                kind, enc = _open_encoder(out_path, w2, h2, fps, prefer_ffmpeg)
                if enc is None:
                    return None, False
                pos = (np.arange(w2) + 0.5) / w2 * max(total, 1)          # verdict strip: colour of nearest sampled frame
                nearest = np.abs(pf[None, :] - pos[:, None]).argmin(1)
                dist = np.abs(pf[nearest] - pos)
                strip = np.zeros((10, w2, 3), np.uint8)
                for x in range(w2):
                    strip[:, x] = pcol[nearest[x]] if dist[x] <= 1.5 * step else (40, 25, 30)
            for t, fis, bx in tdata:
                b = _box_at(fis, bx, idx, hold, max_gap)
                if b is None:
                    continue
                c = hex_to_bgr(COLORS[t.label])
                draw_corner_box(f, b, c, 2)
                draw_label(f, b, f"ID{t.tid} {SHORT.get(t.label, t.label)}" + (f" {t.confidence:.0%}" if t.label in CLASSES else ""), c)
            cv2.rectangle(f, (0, 0), (w2, 28), (10, 4, 8), -1)
            cv2.putText(f, f"DEEPFAKE SCAN // {DISPLAY.get(overall, overall)} {overall_conf:.0%}   t={idx / fps:5.1f}s",
                        (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hex_to_bgr(COLORS.get(overall, "#8a8a99")), 1, cv2.LINE_AA)
            f[h2 - 10:h2] = strip
            px = min(w2 - 1, int(idx / max(total, 1) * w2))
            cv2.line(f, (px, h2 - 14), (px, h2 - 1), (255, 255, 255), 2)
            if kind == "ffmpeg":
                try:
                    enc.stdin.write(f.tobytes())
                except (BrokenPipeError, OSError):          # encoder died -> redo with OpenCV's writer
                    cap.release()
                    try:
                        enc.kill()
                    except Exception:
                        pass
                    return render_annotated(src, tracks, prim, overall, overall_conf, out_path, fps, total, step,
                                            max_seconds, progress, should_cancel, prefer_ffmpeg=False)
            else:
                enc.write(f)
            if idx % 15 == 0:
                if should_cancel and should_cancel():
                    raise Cancelled()
                if progress:
                    progress(min(idx / max(min(total, limit), 1), 1.0))
            ok, f = cap.read()
            idx += 1
    except BaseException:
        if kind == "ffmpeg":
            try:
                enc.kill()
            except Exception:
                pass
        elif kind == "cv2":
            enc.release()
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass
        raise
    finally:
        cap.release()
    if enc is None:
        return None, False
    if kind == "ffmpeg":
        try:
            enc.stdin.close()
            code = enc.wait(timeout=300)
        except Exception:
            enc.kill()
            code = -1
        if code != 0 or not os.path.exists(out_path):
            return render_annotated(src, tracks, prim, overall, overall_conf, out_path, fps, total, step,
                                    max_seconds, progress, should_cancel, prefer_ffmpeg=False)
        return out_path, True
    enc.release()
    return out_path, False


# ============================================================================ analyzer
class VideoAnalyzer:
    def __init__(self, det):
        self.det = det

    def render(self, ctx: RenderContext, out_video: str, progress=None, should_cancel=None):
        """Deferred annotated-video rendering (runs after the verdict is already on screen)."""
        try:
            return render_annotated(ctx.src, ctx.tracks, ctx.prim, ctx.verdict, ctx.confidence, out_video, ctx.fps,
                                    ctx.total, ctx.step, progress=progress, should_cancel=should_cancel)
        finally:
            ctx.release()

    def run(self, path, max_frames=60, progress=None, normalize=True, annotate=False, track_people=True,
            max_people=MAX_PEOPLE, out_video=None, should_cancel=None):
        """annotate: False | True (render inline, blocking) | "defer" (verdict first; render later via .render()).
        normalize: True = repair with FFmpeg ONLY when OpenCV cannot decode the file."""
        from src.detect import AnalysisResult        # local import: detect.py imports this module lazily
        t_start = time.perf_counter()

        def prog(p, msg=""):
            if should_cancel and should_cancel():
                raise Cancelled()
            if progress:
                try:
                    progress(float(min(max(p, 0.0), 1.0)), msg)
                except TypeError:                     # single-argument callback
                    progress(float(min(max(p, 0.0), 1.0)))

        det = self.det
        cfg = det.cfg
        temp_dir, keep_temp = None, False
        try:
            prog(0.01, "Opening video...")
            src = path
            if normalize and needs_normalize(path) and ffmpeg_utils.available():
                prog(0.02, "Repairing container with FFmpeg...")
                temp_dir = _make_temp_dir()
                src = ffmpeg_utils.normalize_video(path, dst_dir=temp_dir) or path
            raw = read_head_tail(path)
            info, frames = open_samples(src, max_frames)
            fps, total, step = info["fps"], info["total"], info["step"]
            n_plan = max(info["planned"], 1)
            detect_side = 1280 if max_frames <= 60 else ANALYSIS_MAX_SIDE   # small faces in group clips need pixels

            tracker = PersonTracker(step=step, fps=fps, make_track=lambda tid, obs: Track(tid, obs))
            votes, seen, n_sampled, rejected_clip, sample_idx, max_faces = [], 0, 0, False, [], 0
            for n, (fi, f) in enumerate(prefetch(frames)):
                n_sampled += 1
                prog(0.04 + 0.52 * (n + 1) / n_plan, f"Detecting faces - frame {n + 1}/{n_plan}")
                rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                chk = len(votes) < GATE_FRAMES
                faces = det.detect_faces(rgb, check_clip=chk, max_side=detect_side)
                if not faces and detect_side < ANALYSIS_MAX_SIDE:         # nothing at the fast size: retry at full size
                    faces = det.detect_faces(rgb, check_clip=chk, max_side=ANALYSIS_MAX_SIDE)
                seen += bool(faces)
                max_faces = max(max_faces, len(faces))
                if len(votes) < GATE_FRAMES and faces and faces[0].clip_human is not None:
                    votes.append(bool(faces[0].clip_human))
                    if len(votes) == GATE_FRAMES and sum(votes) * 2 < len(votes):
                        rejected_clip = True              # majority of CLIP votes say "not a real human"
                        break
                hum = [d for d in faces if d.is_human]
                if not track_people:
                    hum = hum[:1]
                if hum:
                    sample_idx.append(fi)
                    ns = max(1.0, (info["width"] or f.shape[1]) / f.shape[1])      # frame was shrunk for detection
                    dets = []
                    for d in hum[:max_people]:
                        q = assess_face(rgb, d.box, d.crop, native_scale=ns, check_blocks=False)
                        dets.append((d.box, d.crop, q.score * min(1.0, max(d.prob, 0.5)), q.status))
                    tracker.update(fi, dets)
            if n_sampled == 0:
                raise ValueError("No frames could be decoded from this file (corrupt, DRM-protected or unsupported codec).")

            kept, ignored = tracker.finalize(n_sampled, max_people)

            meta = {"sampled_frames": n_sampled, "frames_with_human": len({o.fi for t in kept for o in t.obs}),
                    "people_tracked": len(kept), "max_faces_in_a_frame": max_faces, "fps": round(fps, 2),
                    "duration_s": round(total / fps, 2) if total > 0 else None,
                    "resolution": f"{info['width']}x{info['height']}", "ffmpeg_repaired": src != path,
                    "decode_mode": info["mode"],
                    "merged_tracks": tracker.merges, "duplicate_boxes_removed": tracker.duplicates_removed,
                    "ignored_unreadable_detections": ignored}
            res = AnalysisResult("video", "no_human", 0.0, "", meta=meta)
            mid = read_frame(src, sample_idx[len(sample_idx) // 2]) if sample_idx else None
            if mid is not None:
                res.watermark = det.wm.check(mid, raw, check_signature=False, path=path)

            if not kept or not det.ready:
                if not kept:
                    if rejected_clip:
                        res.verdict, res.reason = "non_human", "Faces in this video were rejected by the human-only gate (creature/mask/cartoon)."
                    elif seen:
                        res.verdict, res.reason = "non_human", "Detected faces failed human-geometry checks - video not analysed."
                    else:
                        res.reason = "No human face found in the sampled frames - nothing to analyse (humans only)."
                label, conf, reason, p = det._fuse(None, None, res.watermark)
                if label != "unverified" or kept:
                    res.verdict, res.confidence, res.reason, res.probs = label, conf, reason, p
                res.meta["elapsed_s"] = round(time.perf_counter() - t_start, 2)
                return res

            # ---- classify every CLEAR face observation (batched; CNN + optional CLIP probe). Poor frames are never classified.
            flat = [o for t in kept for o in t.obs if o.qstatus != "poor"]
            for i in range(0, len(flat), 32):
                prog(0.58 + 0.22 * i / max(len(flat), 1), "Running neural classifiers...")
                chunk = flat[i:i + 32]
                mp = det._model_probs([o.crop for o in chunk])
                for j, o in enumerate(chunk):
                    o.models = [m[j] for m in mp]
                    o.probs = ensemble(o.models)
            for t in kept:
                decide_person(t, cfg)

            # ---- explanations: ONE batched Grad-CAM pass for every crop we are going to show
            prog(0.82, "Building Grad-CAM + pixel-forensic evidence...")
            prim = max(kept, key=_severity)                              # most severe person decides the headline
            bests = {}
            for t in kept:
                li = _focus_class(t)
                pool = [o for o in t.obs if o.probs is not None]
                bests[t.tid] = (max(pool, key=lambda o: float(o.probs[li])) if pool and t.label != "unclear"
                                else max(t.obs, key=lambda o: o.quality))
            li = _focus_class(prim)
            pool = [o for o in prim.obs if o.probs is not None]
            order = sorted(range(len(prim.obs)), key=lambda i: -(float(prim.obs[i].probs[li]) if prim.obs[i].probs is not None else -1.0))
            order = [i for i in order if prim.obs[i].probs is not None][:4] if prim.label != "unclear" else []
            show = {id(bests[t.tid]): bests[t.tid] for t in kept if t.label != "unclear"}
            for i in order:
                show.setdefault(id(prim.obs[i]), prim.obs[i])
            objs = list(show.values())
            cams = {}
            for i in range(0, len(objs), CAM_BATCH):
                for o, c in zip(objs[i:i + CAM_BATCH], det._cam_batch([o.crop for o in objs[i:i + CAM_BATCH]])):
                    cams[id(o)] = c
            for t in kept:
                v, best = t.verdict, bests[t.tid]
                if v.label in CLASSES:
                    t.reason = det._reason(v.label, v.confidence, cams.get(id(best)),
                                           f"{t.agreement:.0%} of frames agree; instability σ={t.flicker:.2f}.")
                elif v.label == "inconclusive":
                    t.reason = det._basis_reason(v)
                else:
                    t.reason = det._basis_reason(v, v.detail)
            prim_best = bests[prim.tid]
            prim_cam = cams.get(id(prim_best))
            gallery = []
            for i in order:
                o = prim.obs[i]
                gallery.append({"t": round(o.fi / fps, 2), "frame": o.fi, "face": o.crop,
                                "gradcam": overlay_heatmap(o.crop, cams[id(o)]),
                                "probs": dict(zip(CLASSES, map(float, o.probs)))})
            res.timeline = [{"track": t.tid, "frame": o.fi, "t": round(o.fi / fps, 2),
                             **dict(zip(CLASSES, map(float, o.probs)))} for t in kept for o in t.obs if o.probs is not None]

            ex = prim.verdict.extras
            extra = ""
            if prim.label != "unclear":
                extra = (f"{prim.agreement:.0%} of clear frames agree with the per-frame majority; frame-to-frame variation "
                         f"σ={prim.flicker:.2f}" + (" (unstable - suspicious)." if prim.flicker > 0.2 else " (stable)."))
                if ex.get("frame_vote", 0) > 0:
                    extra += f" {ex['frame_vote']:.0%} of frames were individually flagged."
            analysed = [t.verdict for t in kept if t.label != "unclear"]
            n_unclear = len(kept) - len(analysed)
            top = overall_verdict(analysed, n_unclear)
            ov = det._provenance(res.watermark)
            if ov is not None:                                           # file-level evidence decides
                label, conf, reason, p = ov
                for t in kept:
                    apply_override(t, ov)
            else:
                label, conf, p = top.label, top.confidence, (top.probs if top.label != "unclear" else None)
                if label in CLASSES:
                    flagged = [t for t in kept if t.label in ("fake", "ai_generated")]
                    head = (f"{len(flagged)} of {len(kept)} people show manipulation traces. " if len(kept) > 1 and flagged else "")
                    who = f"Person {prim.tid}: " if len(kept) > 1 and flagged else ""
                    reason = head + who + det._reason(label, conf, prim_cam, extra)
                    if label == "real" and len(kept) > 1:
                        reason = f"All {len(analysed)} analysed people look authentic. " + reason
                    if n_unclear and label != "unclear":
                        reason += f" ({n_unclear} other person(s) were too small / blurry to analyse.)"
                    if ignored:
                        reason += f" ({ignored} unreadable face detection(s) were ignored: too blurry / small to count as a person.)"
                elif label == "inconclusive":
                    reason = det._basis_reason(prim.verdict) + (" " + extra if extra else "")
                else:
                    reason = det._basis_reason(Verdict("unclear", 0.0, {}, "poor_quality"), prim.verdict.detail)
            res.verdict, res.confidence, res.reason, res.probs = label, conf, reason, p
            res.tracks = [t.summary(fps) for t in kept]
            res.visuals = {"face": prim_best.crop}
            if prim_cam is not None:
                res.visuals["gradcam"] = overlay_heatmap(prim_best.crop, prim_cam)
            res.visuals["residual"] = noise_residual(prim_best.crop)
            fz = pixel_forensics(prim_best.crop)
            res.visuals["forensic"] = overlay_heatmap(prim_best.crop, fz.heatmap)
            res.meta["forensic_score"] = fz.features()["score"]
            res.meta["models"] = "CNN + CLIP probe" if (prim_best.models and len(prim_best.models) > 1) else "CNN"
            res.meta["policy"] = cfg.source
            full = read_frame(src, prim_best.fi)
            if full is not None:
                res.visuals["ela"] = ela_map(fit_max_side(cv2.cvtColor(full, cv2.COLOR_BGR2RGB), 512))
            res.extras["gallery"] = gallery
            res.extras["primary_track"] = prim.tid
            res.extras["track_faces"] = {t.tid: bests[t.tid].crop for t in kept}
            res.meta["elapsed_s"] = round(time.perf_counter() - t_start, 2)

            # ---- annotated output video
            ctx = RenderContext(src, kept, prim, res.verdict, res.confidence, fps,
                                total or (max(sample_idx) + 1), step, temp_dir)
            if annotate == "defer":
                res.extras["render_ctx"] = ctx
                keep_temp = True                      # the context owns the temp dir until the render finishes
            elif annotate:
                prog(0.86, "Rendering annotated video...")
                out_video = out_video or os.path.join(os.path.dirname(src), "annotated.mp4")
                vid, playable = render_annotated(ctx.src, kept, prim, ctx.verdict, ctx.confidence, out_video, fps,
                                                 ctx.total, step, progress=lambda q: prog(0.86 + 0.13 * q, "Rendering annotated video..."),
                                                 should_cancel=should_cancel)
                if vid:
                    res.extras["annotated_path"], res.extras["annotated_playable"] = vid, playable
            prog(1.0, "Done")
            return res
        finally:
            if not keep_temp:
                _rm_dir(temp_dir)
