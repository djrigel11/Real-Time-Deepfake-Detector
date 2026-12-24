"""Inference engine: images, videos and live webcam.

    python -m src.detect --file photo.jpg
    python -m src.detect --file clip.mp4
    python -m src.detect --webcam            (press q to quit)
"""
from __future__ import annotations
import argparse, json, threading, time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from src.clip_probe import ClipEmbedder, ClipProbe
from src.decision import BASIS_TEXT, DecisionConfig, Verdict, decide_face, overall_verdict
from src.forensics import assess_face, assess_image, limit_by_image, pixel_forensics
from src.tracking import FaceTracker
from src.model import GradCAM, load_checkpoint, quantize_dynamic_cpu, to_tensor, tta_views, warmup
from src.preprocess import FaceExtractor
from utils.config import (CLASSES, CLIP_PROBE, COLORS, DECISION_CONFIG, DEFAULT_WEIGHTS, DISPLAY, MAX_FACES_IMAGE,
                          FACE_UNREADABLE_MSG, MAX_FACES_LIVE, OUTPUT_DIR, QUALITY_TOO_LOW_MSG, SHORT, VIDEO_EXT)
from utils.helpers import (annotate_faces, draw_hud, ela_map, fit_max_side, get_device, noise_residual, overlay_heatmap,
                           _inferno)
from utils.perf import configure_runtime
from watermark.watermark_check import WatermarkChecker, WatermarkReport

IMAGE_STAGES = ["Image quality check & provenance scan", "Finding every face + quality check", "Neural classification (CNN + CLIP)",
                "Grad-CAM & pixel-level forensics", "Fusing evidence"]
CAM_MAX_FACES = 24          # Grad-CAM is computed for at most this many faces of one photo


@dataclass
class FaceResult:
    box: tuple
    human: bool
    idx: int = 0                   # 1-based number shown on the annotated photo (left -> right)
    probs: dict | None = None
    label: str = "unverified"
    confidence: float = 0.0
    reject_reason: str = ""
    reject_kind: str = ""          # confidence | geometry | clip | limit  (why a face was not analysed)
    quality: dict | None = None    # src.forensics.FaceQuality.to_dict()
    forensic: dict | None = None   # src.forensics.ForensicReport.features()
    basis: str = ""                # why the decision policy chose this label (see src.decision.BASIS_TEXT)
    detail: str = ""
    model_label: str = ""          # neural model alone, when file-level evidence overrides the verdict
    model_confidence: float = 0.0
    models_not_real: list = field(default_factory=list)   # P(not real) of each model (CNN, CLIP probe)


@dataclass
class AnalysisResult:
    kind: str
    verdict: str
    confidence: float
    reason: str
    probs: dict | None = None
    faces: list = field(default_factory=list)
    watermark: WatermarkReport | None = None
    timeline: list = field(default_factory=list)
    visuals: dict = field(default_factory=dict)      # name -> RGB array
    meta: dict = field(default_factory=dict)
    tracks: list = field(default_factory=list)       # per-person summaries (video)
    extras: dict = field(default_factory=dict)       # non-serialisable UI extras (gallery, annotated video path)

    @property
    def display(self):
        return DISPLAY.get(self.verdict, self.verdict.upper())

    def to_dict(self):
        return {"kind": self.kind, "verdict": self.display, "confidence": round(self.confidence, 4),
                "reason": self.reason, "probabilities": self.probs,
                "faces": [vars(f) for f in self.faces],
                "watermark": self.watermark.to_dict() if self.watermark else None,
                "timeline": self.timeline, "tracks": self.tracks, "meta": self.meta}


class DeepfakeDetector:
    def __init__(self, weights=DEFAULT_WEIGHTS, device=None, quantize=True, use_clip_gate=True, tta=True, tta_level=None):
        configure_runtime()
        self.device = device or get_device()
        self.lock = threading.RLock()       # MTCNN / CLIP / CNN are not thread-safe: UI, video job and live engine share one detector
        self.extractor = FaceExtractor(self.device, use_clip=use_clip_gate)
        self.wm = WatermarkChecker()
        self.model = self.cam_model = None
        self.model_device = self.device
        self.meta = {}
        self.tta_level = int(tta_level if tta_level is not None else (1 if tta else 0))   # 0 off | 1 mirror | 2 mirror + zoom
        self.temperature = 1.0              # probability calibration, fitted by src.evaluate / src.train
        self.cfg = DecisionConfig.load(DECISION_CONFIG)     # abstention thresholds (calibrated file or safe defaults)
        self.probe = ClipProbe.load(CLIP_PROBE)             # optional second opinion (models/clip_probe.npz)
        self.embedder = ClipEmbedder(self.probe.model_id, "cuda" if self.device == "cuda" else "cpu") if self.probe else None
        self.use_probe = True
        if Path(weights).exists():
            self.cam_model, self.meta = load_checkpoint(weights, self.device)
            if quantize and self.device == "cpu":
                self.model, self.model_device = quantize_dynamic_cpu(self.cam_model), "cpu"
            else:
                self.model = self.cam_model
        self.ready = self.model is not None
        self.temperature = float(self.meta.get("temperature", 1.0) or 1.0)

    @property
    def tta(self) -> bool:                  # backwards-compatible boolean view
        return self.tta_level > 0

    @tta.setter
    def tta(self, v):
        self.tta_level = 1 if v else 0

    # ------------------------------------------------------------------ core helpers
    def warm_up(self):
        """Pay every one-off start-up cost (kernel selection, CLIP load + text embedding, MTCNN pyramids) before the
        first real request, so the first scan is as fast as the hundredth."""
        with self.lock:
            dummy = np.full((240, 320, 3), 127, np.uint8)
            try:
                self.extractor.mtcnn.detect(dummy)
            except Exception:
                pass
            clip = self.extractor.clip
            if clip is not None:
                try:
                    clip.is_human_batch([np.zeros((224, 224, 3), np.uint8)])
                except Exception:
                    pass
            if self.embedder is not None:
                try:
                    self.embedder.embed([np.zeros((224, 224, 3), np.uint8)])
                except Exception:
                    pass
            if self.ready:
                try:
                    warmup(self.model, self.model_device, (1, 2, 8))
                    GradCAM(self.cam_model)(to_tensor([np.zeros((224, 224, 3), np.uint8)], self.device))
                except Exception:
                    pass
        return self

    def detect_faces(self, rgb, check_clip=True, min_prob=None, max_side=None):
        with self.lock:
            return self.extractor.detect(rgb, check_clip=check_clip, min_prob=min_prob, max_side=max_side)

    def _logits(self, x):
        if self.model_device == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                return self.model(x).float()
        return self.model(x).float()

    def _infer(self, crops, tta=None, tta_level=None) -> np.ndarray:
        """Class probabilities (N, 3). Temperature-calibrated; every TTA view goes through the network in ONE batched pass."""
        if tta_level is None:
            tta_level = self.tta_level if tta is None else (max(1, self.tta_level) if tta else 0)
        out = []
        with self.lock, torch.inference_mode():
            for i in range(0, len(crops), 32):
                x = to_tensor(crops[i:i + 32], self.model_device)
                views = tta_views(x, tta_level)
                logits = self._logits(torch.cat(views, 0) if len(views) > 1 else x)
                probs = torch.softmax(logits / self.temperature, 1).view(len(views), x.size(0), -1).mean(0)
                out.append(probs.cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(CLASSES)), np.float32)

    @property
    def probe_active(self) -> bool:
        return bool(self.use_probe and self.probe is not None and self.embedder is not None and self.embedder.available)

    def _model_probs(self, crops, use_probe=None, **kw) -> list:
        """[CNN probabilities (N,3)] + [CLIP-probe probabilities (N,3)] when the probe file exists. Models that fail are skipped."""
        out = [self._infer(crops, **kw)]
        if (self.use_probe if use_probe is None else use_probe) and self.probe_active and len(crops):
            try:
                out.append(self.probe.predict(self.embedder.embed(crops)))
            except Exception:
                pass
        return out

    def _cam_batch(self, crops) -> np.ndarray:
        with self.lock:
            return GradCAM(self.cam_model)(to_tensor(crops, self.device))

    def _cam(self, crop) -> np.ndarray:
        return self._cam_batch([crop])[0]

    @staticmethod
    def _region(cam):
        if cam is None:
            return "face"
        thr = np.percentile(cam, 80)
        ys, xs = np.nonzero(cam >= thr)
        cy, cx = ys.mean() / cam.shape[0], xs.mean() / cam.shape[1]
        if np.hypot(cy - 0.5, cx - 0.5) > 0.33:
            return "face boundary / blending edge"
        return "eyes and forehead" if cy < 0.42 else "nose and cheeks" if cy < 0.62 else "mouth and jaw"

    def _reason(self, label, conf, cam=None, extra=""):
        reg = self._region(cam)
        txt = {
            "fake": f"Face-manipulation traces ({conf:.0%}): attention concentrated on the {reg}, typical of "
                    f"blending/warping seams left by face-swap or reenactment.",
            "ai_generated": f"Synthetic-image signature ({conf:.0%}): the {reg} shows fine-texture and "
                            f"high-frequency statistics typical of GAN/diffusion generation.",
            "real": f"No manipulation artifacts found ({conf:.0%}): noise and texture around the {reg} are "
                    f"consistent with a camera-captured face.",
        }[label]
        if conf < 0.6:
            txt += " Low confidence - treat as inconclusive."
        return txt + (" " + extra if extra else "")

    @staticmethod
    def _provenance(wm: WatermarkReport | None):
        """Verdict forced by FILE-level evidence (generator metadata / invisible watermark / provenance signature).
        Returns (label, conf, reason, probs) or None when the file carries no such evidence."""
        if wm is None:
            return None
        if wm.ai_metadata or wm.invisible_wm:
            src = wm.invisible_wm and f"invisible generator watermark '{wm.invisible_wm}'" or \
                  "generator metadata (" + ", ".join(wm.ai_metadata[:3]) + ")"
            return "ai_generated", 0.97, f"File carries {src}, which identifies it as AI-generated content.", \
                   {"real": 0.01, "fake": 0.02, "ai_generated": 0.97}
        if wm.visible_wm:                                                 # e.g. the Gemini sparkle still stamped on the image
            return "ai_generated", 0.93, (f"The picture carries a visible generator watermark ({wm.visible_wm}) in its corner, "
                                          f"which identifies it as AI-generated content."), \
                   {"real": 0.03, "fake": 0.04, "ai_generated": 0.93}
        if wm.signature_present and wm.tamper_ratio > 0.01:
            return "fake", 0.92, (f"A provenance signature is embedded but {wm.tamper_ratio:.1%} of image blocks "
                                  f"no longer match it, so the picture was edited after signing."), \
                   {"real": 0.05, "fake": 0.92, "ai_generated": 0.03}
        if wm.signature_present:
            return "real", 0.98, ("Valid provenance signature with no altered blocks: pixels are identical to "
                                  "the signed original."), {"real": 0.98, "fake": 0.01, "ai_generated": 0.01}
        return None

    def _fuse(self, probs, cam, wm: WatermarkReport | None, extra=""):
        """Combine CNN probabilities with watermark/provenance evidence -> (label, conf, reason, probs)."""
        ov = self._provenance(wm)
        if ov is not None:
            return ov
        if probs is None:
            return "unverified", 0.0, "No trained weights found at models/deepfake_best.pt - train on Colab first.", None
        p = dict(zip(CLASSES, map(float, probs)))
        label = max(p, key=p.get)
        if wm is not None and wm.spectral_flag:
            extra = (extra + " Fourier spectrum also shows upsampling peaks (weak extra evidence).").strip()
        return label, p[label], self._reason(label, p[label], cam, extra), p

    def _visuals(self, crop, cam, full_rgb=None):
        v = {}
        if crop is not None:
            v["face"] = crop
            if cam is not None:
                v["gradcam"] = overlay_heatmap(crop, cam)
            v["residual"] = noise_residual(crop)
        if full_rgb is not None:
            v["ela"] = ela_map(fit_max_side(full_rgb, 512))
        return v

    # ------------------------------------------------------------------ image
    def _basis_reason(self, v: Verdict, quality_text: str = "") -> str:
        txt = BASIS_TEXT.get(v.basis, "")
        if v.label == "unclear":
            return (FACE_UNREADABLE_MSG + " " + (quality_text[:1].upper() + quality_text[1:] + ". " if quality_text else "") +
                    "No AI / fake verdict was attempted, because blur, noise, compression and low resolution imitate generation "
                    "artefacts and would cause false alarms. "
                    "Upload a sharper, higher-resolution original (face at least 64 px wide, in focus, evenly lit).")
        return ("Unsure - the evidence does not support a safe verdict. " + txt + (" " + v.detail + "." if v.detail else "") +
                " Treat this as neither real nor fake; a clearer or longer sample may settle it.")

    def _too_low_quality(self, rgb, bgr, iq, wm, t0) -> AnalysisResult:
        """Early exit of analyze_image for a picture that fails the whole-image quality gate."""
        res = AnalysisResult("image", "unclear", 0.0, "", watermark=wm)
        res.reason = (QUALITY_TOO_LOW_MSG + " Insufficient facial data. " + iq.text()[:1].upper() + iq.text()[1:] + ". "
                      "No AI / fake verdict was attempted, because blur, noise, compression and low resolution imitate "
                      "generation artefacts and would cause false alarms. Upload a sharper, higher-resolution original.")
        res.visuals = self._visuals(None, None, rgb)
        res.meta = {"faces_found": 0, "analysed_faces": 0, "too_unclear_faces": 0, "image_quality": iq.status,
                    "quality_reasons": list(iq.reasons), "image_size": list(bgr.shape[1::-1]), "models": "not run (quality gate)",
                    "policy": self.cfg.source, "scan_time_s": round(time.perf_counter() - t0, 2)}
        return res

    def _second_look(self, ana, quals, fors, verd, mp) -> None:
        """Faces that came out UNSURE only because the confidence was a little too low get a second, stronger opinion
        (mirrored + zoomed views of the CNN), instead of staying UNSURE. Faces where the models disagree, or whose quality limits
        the verdict, are left alone: more views of the same blurry pixels cannot fix those."""
        if getattr(self, "tta_level", 2) >= 2 or not hasattr(self, "_infer"):
            return
        idx = [i for i, f in enumerate(ana) if verd[id(f)].label == "inconclusive" and verd[id(f)].basis == "low_confidence"]
        if not idx:
            return
        try:
            cnn = np.asarray(self._infer([ana[i].crop for i in idx], tta_level=2), np.float64)
            if cnn.shape != (len(idx), len(CLASSES)) or not np.isfinite(cnn).all():
                return
            for k, i in enumerate(idx):
                f = ana[i]
                v = decide_face([cnn[k]] + [m[i] for m in mp[1:]], quals[id(f)].status, fors[id(f)].score, self.cfg)
                if v.label != "inconclusive":
                    v.extras = dict(v.extras, second_look=True)
                    verd[id(f)] = v
                    mp[0][i] = cnn[k]
        except Exception:                      # an optional refinement must never break a scan: keep the first-pass verdicts
            return

    def analyze_image(self, bgr, raw: bytes | None = None, run_watermark=True, progress=None) -> AnalysisResult:
        """Every face in the picture is located, quality-checked, classified and explained SEPARATELY (group photos work).
        progress(p, stage_label) is called once per stage (labels in IMAGE_STAGES)."""
        t0 = time.perf_counter()

        def stage(i):
            if progress:
                progress((i + 1) / len(IMAGE_STAGES), IMAGE_STAGES[i])

        stage(0)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        iq = assess_image(bgr)                                            # whole-picture quality gate: runs BEFORE any network
        wm = self.wm.check(bgr, raw) if run_watermark else None
        ov = self._provenance(wm)
        if ov is None and not iq.usable:                                  # hopeless file: do not classify, say so (file-level
            return self._too_low_quality(rgb, bgr, iq, wm, t0)            # generator evidence above still wins over this)
        stage(1)
        faces = sorted(self.detect_faces(rgb), key=lambda f: f.box[0] + f.box[2])          # numbered left -> right
        human = [f for f in faces if f.is_human]
        humans, over_cap = human[:MAX_FACES_IMAGE], human[MAX_FACES_IMAGE:]
        quals = {id(f): limit_by_image(assess_face(rgb, f.box, f.crop), iq) for f in humans}
        ana = [f for f in humans if quals[id(f)].usable]
        res = AnalysisResult("image", "no_human", 0.0, "", watermark=wm)
        stage(2)
        mp = self._model_probs([f.crop for f in ana]) if (self.ready and ana) else None
        stage(3)
        fors = {id(f): pixel_forensics(f.crop) for f in ana}
        verd = {}
        if mp is not None:
            for i, f in enumerate(ana):
                verd[id(f)] = decide_face([m[i] for m in mp], quals[id(f)].status, fors[id(f)].score, self.cfg)
            self._second_look(ana, quals, fors, verd, mp)
        # Grad-CAM: every flagged / doubtful face first, then the rest, up to CAM_MAX_FACES
        cams = {}
        if mp is not None:
            order = sorted(ana, key=lambda f: (verd[id(f)].label == "real", -(1.0 - verd[id(f)].probs["real"])))[:CAM_MAX_FACES]
            for i in range(0, len(order), 12):
                chunk = order[i:i + 12]
                for f, c in zip(chunk, self._cam_batch([f.crop for f in chunk])):
                    cams[id(f)] = c
        stage(4)
        n_unclear = len(humans) - len(ana)
        pos_ana = {id(f): i for i, f in enumerate(ana)}                  # identity maps (FaceDet holds arrays: no ==)
        num = {id(f): n for n, f in enumerate(faces, 1)}
        capped = {id(f) for f in over_cap}
        focus = None
        if ov is not None:                                                # file-level evidence (generator metadata / watermark)
            label, conf, reason, p = ov
        elif humans and not self.ready:
            label, conf, p = "unverified", 0.0, None
            reason = "No trained weights found at models/deepfake_best.pt - train on Colab first."
        elif verd:
            allv = list(verd.values())
            top = overall_verdict(allv, n_unclear)
            label, conf = top.label, top.confidence
            pick = {"fake": lambda: max((f for f in ana if verd[id(f)].label in ("fake", "ai_generated")), key=lambda f: verd[id(f)].confidence),
                    "ai_generated": lambda: max((f for f in ana if verd[id(f)].label in ("fake", "ai_generated")), key=lambda f: verd[id(f)].confidence),
                    "inconclusive": lambda: next(f for f in ana if verd[id(f)].label == "inconclusive"),
                    "real": lambda: min((f for f in ana if verd[id(f)].label == "real"), key=lambda f: verd[id(f)].confidence)}
            if label in pick:
                focus = pick[label]()
            else:                                                         # defensive: never crash a scan on an unexpected label
                label, conf, focus = "inconclusive", 0.0, ana[0]
            fv = verd[id(focus)]
            p = fv.probs
            if label in ("fake", "ai_generated"):
                flagged = [f for f in ana if verd[id(f)].label in ("fake", "ai_generated")]
                head = (f"{len(flagged)} of {len(ana)} analysed faces show manipulation traces. " if len(ana) > 1 else "")
                who = f"Face #{num[id(focus)]}: " if len(ana) > 1 else ""
                reason = head + who + self._reason(label, conf, cams.get(id(focus)))
            elif label == "real":
                reason = self._reason("real", conf, cams.get(id(focus)))
                if len(ana) > 1:
                    reason = f"All {len(ana)} analysed faces look authentic. " + reason
            else:
                reason = self._basis_reason(fv)
            if n_unclear and label != "unclear":
                reason += f" ({n_unclear} other face(s) were too small / blurry to analyse and are not part of this verdict.)"
        elif humans:                                                      # faces found but none clear enough
            best = max(humans, key=lambda f: quals[id(f)].score)
            label, conf, p, focus = "unclear", 0.0, None, best
            reason = self._basis_reason(Verdict("unclear", 0.0, {}, "poor_quality"), quals[id(best)].text())
        elif faces:
            label, conf, p = "non_human", 0.0, None
            reason = f"Subject rejected by the human-only gate: {faces[0].reject_reason}."
        else:
            label, conf, p, reason = "no_human", 0.0, None, "No human face detected - nothing to analyse (humans only)."
            if min(rgb.shape[:2]) < 120:
                reason += " The image is very small; faces under 32 px are not searched."
        res.verdict, res.confidence, res.reason, res.probs = label, conf, reason, p

        # ---- per-face records, numbered on the photo
        crop_for_card, items, cards = {}, [], []
        for n, f in enumerate(faces, 1):
            q, v = quals.get(id(f)), verd.get(id(f))
            fr = FaceResult(tuple(int(x) for x in f.box), bool(f.is_human), n, reject_reason=f.reject_reason, reject_kind=f.reject_kind)
            if id(f) in capped:
                fr.human, fr.label, fr.reject_kind, fr.reject_reason = True, "non_human", "limit", f"more than {MAX_FACES_IMAGE} faces"
            elif not f.is_human:
                fr.label = "non_human"
            else:
                fr.quality = q.to_dict()
                if id(f) in fors:
                    fr.forensic = fors[id(f)].features()
                if v is not None:
                    fr.label, fr.confidence, fr.probs, fr.basis, fr.detail = v.label, v.confidence, v.probs, v.basis, v.detail
                    fr.models_not_real = [round(1.0 - float(m[pos_ana[id(f)]][0]), 4) for m in mp]
                elif not q.usable:
                    fr.label, fr.basis, fr.detail = "unclear", "poor_quality", q.text()
                if ov is not None:
                    fr.model_label, fr.model_confidence = fr.label, fr.confidence
                    fr.label, fr.confidence, fr.probs = ov[0], ov[1], ov[3]
            res.faces.append(fr)
            txt = SHORT.get(fr.label, fr.label) + (f" {fr.confidence:.0%}" if fr.label in CLASSES and fr.confidence else "")
            items.append({"box": f.box, "text": f"#{n} {txt}", "color": COLORS.get(fr.label, "#8a8a99")})
            cards.append({"idx": n, "label": fr.label, "confidence": fr.confidence, "probs": fr.probs, "human": fr.human,
                          "status": (q.status if q else "skipped"), "quality": (q.text() if q else fr.reject_reason),
                          "detail": fr.detail, "reject_kind": fr.reject_kind, "crop": f.crop,
                          "gradcam": overlay_heatmap(f.crop, cams[id(f)]) if id(f) in cams else None,
                          "forensic": overlay_heatmap(f.crop, fors[id(f)].heatmap) if id(f) in fors else None,
                          "forensic_score": fors[id(f)].score if id(f) in fors else None,
                          "models_not_real": fr.models_not_real, "size": quals[id(f)].face_px if id(f) in quals else None})
        if faces:
            res.extras["annotated"] = annotate_faces(rgb, items)
            res.extras["face_cards"] = cards
        crop = focus.crop if focus is not None else None
        res.visuals = self._visuals(crop, cams.get(id(focus)) if focus is not None else None, rgb)
        if focus is not None and id(focus) in fors:
            res.visuals["forensic"] = overlay_heatmap(focus.crop, fors[id(focus)].heatmap)
        if wm is not None and wm.tamper_map is not None and wm.signature_present:
            res.visuals["tamper"] = _inferno(cv2.resize(wm.tamper_map, (256, 256), interpolation=cv2.INTER_NEAREST))
        res.meta = {"faces_found": len(faces), "analysed_faces": len(verd), "too_unclear_faces": n_unclear,
                    "image_quality": iq.status,
                    "skipped_faces": len(faces) - len(humans), "image_size": list(bgr.shape[1::-1]),
                    "models": "CNN + CLIP probe" if (mp is not None and len(mp) > 1) else "CNN",
                    "policy": self.cfg.source, "scan_time_s": round(time.perf_counter() - t0, 2)}
        return res

    # ------------------------------------------------------------------ video
    def analyze_video(self, path, max_frames=60, progress=None, normalize=True, annotate=False,
                      track_people=True, out_video=None, should_cancel=None) -> AnalysisResult:
        """Multi-person, quality-weighted video analysis (see src/video.py). progress(p, message=None).
        annotate: False | True (blocking render) | "defer" (verdict first, render later with render_annotated_video)."""
        from src.video import VideoAnalyzer
        return VideoAnalyzer(self).run(path, max_frames, progress, normalize, annotate, track_people,
                                       out_video=out_video, should_cancel=should_cancel)

    def render_annotated_video(self, res, out_video, progress=None, should_cancel=None):
        """Render the annotated video for a result produced with annotate="defer". Returns (path, playable)."""
        from src.video import VideoAnalyzer
        ctx = res.extras.pop("render_ctx", None)
        if ctx is None:
            return None, False
        return VideoAnalyzer(self).render(ctx, out_video, progress, should_cancel)


# ======================================================================== live webcam
class LiveAnalyzer:
    """One live analysis step (detect -> per-person human gate -> quality -> classify -> explain), used by BOTH the threaded
    streaming engine (src/live.py) and the plain OpenCV window (LiveSession).

    EVERY PERSON IS JUDGED ON THEIR OWN DATA. Each face is a `Track` (src/tracking.py) with its own smoothed probabilities, its
    own human-gate result and its own observation count; faces are matched to tracks one-to-one, so one person's confidence can
    never leak into another person's verdict. A new face needs `min_obs` consecutive classifications before any class verdict is
    shown (one noisy frame can no longer flag somebody).

    Heavy extras are throttled by wall-clock time: the CLIP human gate re-checks each person every ~1.5 s, Grad-CAM runs every
    ~1.2 s, so the per-frame cost stays small and constant."""

    def __init__(self, det: DeepfakeDetector, detect_side=480, cam=True, clip_every=1.5, cam_every=1.2, min_obs=2):
        self.det, self.detect_side, self.cam_on = det, detect_side, cam
        self.clip_every, self.cam_every, self.min_obs = clip_every, cam_every, max(1, int(min_obs))
        self.tracker = FaceTracker()
        self.t_cam = 0.0
        self.last_cam = None
        self.cam_seq = 0
        self.state = {"verdict": "no_human", "confidence": 0.0, "probs": None, "reason": "Scanning for a human face...",
                      "gradcam": None, "n_faces": 0, "cam_seq": 0, "latency_ms": 0.0, "faces": []}

    # ------------------------------------------------------------------ per-person human gate
    def _gate_humans(self, faces, tracks, now):
        """CLIP human-only gate, evaluated PER PERSON (never one shared flag). Only people whose last check is stale are
        re-checked, in one batched pass; everybody else keeps their own cached result."""
        clip = getattr(getattr(self.det, "extractor", None), "clip", None)
        if clip is None:
            return
        due = [(f, t) for f, t in zip(faces, tracks) if f.is_human and (t.clip_ok is None or now - t.clip_t > self.clip_every)]
        if due:
            for (f, t), (ok, _score) in zip(due, clip.is_human_batch([f.crop for f, _ in due])):
                t.clip_ok, t.clip_t = bool(ok), now
        for f, t in zip(faces, tracks):
            if f.is_human and t.clip_ok is False:
                f.is_human, f.reject_reason, f.reject_kind, f.clip_human = False, "appearance looks non-human", "clip", False

    def step(self, bgr):
        """-> (overlay_items, state). overlay item: {"box", "text", "color", "id"}; boxes are in `bgr` pixel coordinates."""
        d, now, t0 = self.det, time.time(), time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        faces = d.detect_faces(rgb, check_clip=False, max_side=self.detect_side)
        tracks = self.tracker.assign([f.box for f in faces], now)
        self._gate_humans(faces, tracks, now)
        pairs = list(zip(faces, tracks))
        humans = [(f, t) for f, t in pairs if f.is_human][:MAX_FACES_LIVE]
        items = [{"box": f.box, "id": t.id, "text": "NON-HUMAN - SKIPPED" if f.reject_kind == "clip" else "NOT ANALYSED",
                  "color": COLORS["non_human"]} for f, t in pairs if not f.is_human]
        face_rows = []
        if not humans:
            self.state.update(verdict="non_human" if faces else "no_human", confidence=0.0, probs=None, n_faces=len(faces),
                              reason=(faces[0].reject_reason if faces else "Scanning for a human face..."), faces=[])
        elif not d.ready:
            self.state.update(verdict="unverified", n_faces=len(humans), faces=[], reason="Train weights first (models/deepfake_best.pt).")
            items += [{"box": f.box, "id": t.id, "text": "MODEL NOT LOADED", "color": COLORS["unverified"]} for f, t in humans]
        else:
            quals = [assess_face(rgb, f.box, f.crop, check_blocks=False) for f, _ in humans]
            ana = [(f, t, q) for (f, t), q in zip(humans, quals) if q.usable]
            for (f, t), q in zip(humans, quals):
                if not q.usable:
                    t.probs, t.n_obs = None, 0                    # stale evidence of this person must not survive a blurry spell
                    items.append({"box": f.box, "id": t.id, "text": "UNCLEAR FACE - " + (q.reasons[0] if q.reasons else "insufficient data"),
                                  "color": COLORS["unclear"]})
                    face_rows.append({"id": t.id, "label": "unclear", "confidence": 0.0, "status": q.status})
            if not ana:
                best = max(quals, key=lambda q: q.score)
                self.state.update(verdict="unclear", confidence=0.0, probs=None, n_faces=len(humans), faces=face_rows,
                                  reason=FACE_UNREADABLE_MSG + " " + best.text()[:1].upper() + best.text()[1:] + ".")
            else:
                P = d._infer([f.crop for f, _, _ in ana], tta_level=0)       # live: speed first (CNN only); one row per person
                settled = []                                                 # (face, track, quality, verdict) of people with enough evidence
                for (f, t, q), p in zip(ana, P):
                    ps = self.tracker.smooth(t, p)                           # THIS person's own EMA
                    if t.n_obs < self.min_obs:
                        items.append({"box": f.box, "id": t.id, "text": "ANALYSING...", "color": COLORS["scanning"]})
                        face_rows.append({"id": t.id, "label": "scanning", "confidence": 0.0, "status": q.status})
                        continue
                    v = decide_face([ps], q.status, None, d.cfg)
                    settled.append((f, t, q, v))
                    txt = SHORT[v.label] + (f" {v.confidence:.0%}" if v.label in CLASSES else "")
                    items.append({"box": f.box, "id": t.id, "text": txt, "color": COLORS[v.label]})
                    face_rows.append({"id": t.id, "label": v.label, "confidence": float(v.confidence) if v.label in CLASSES else 0.0,
                                      "status": q.status})
                n_unclear = len(humans) - len(ana)
                if not settled:
                    self.state.update(verdict="scanning", confidence=0.0, probs=None, n_faces=len(humans), faces=face_rows,
                                      reason="Locking on to the face(s)...")
                else:
                    vs = [v for *_, v in settled]
                    top = overall_verdict(vs, n_unclear)
                    k = next((i for i, v in enumerate(vs) if v.label == top.label), 0)       # person behind the headline
                    if self.cam_on and now - self.t_cam > self.cam_every:
                        self.t_cam = now
                        self.last_cam = d._cam(settled[k][0].crop)
                        self.state["gradcam"] = overlay_heatmap(settled[k][0].crop, self.last_cam)
                        self.cam_seq += 1
                    reason = (d._reason(top.label, top.confidence, self.last_cam) if top.label in CLASSES
                              else d._basis_reason(top, ""))
                    if len(humans) > 1:
                        names = {c: SHORT[c] for c in (*CLASSES, "inconclusive", "unclear")}
                        counts = {}
                        for r in face_rows:
                            counts[r["label"]] = counts.get(r["label"], 0) + 1
                        summary = " · ".join(f"{n} {names.get(lab, lab.upper())}" for lab, n in counts.items() if lab != "scanning")
                        reason = f"{len(humans)} people: {summary}. Headline = most severe person (P{settled[k][1].id}). " + reason
                    self.state.update(verdict=top.label, confidence=top.confidence if top.label in CLASSES else 0.0,
                                      probs=top.probs, n_faces=len(humans), reason=reason, cam_seq=self.cam_seq, faces=face_rows)
        self.state["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return items, dict(self.state)


class LiveSession:
    """Synchronous wrapper used by the OpenCV-window CLI (`python -m src.detect --webcam`)."""

    def __init__(self, det: DeepfakeDetector, frame_skip=4, **kw):
        self.an, self.skip, self.n = LiveAnalyzer(det, **kw), max(1, frame_skip), 0
        self.items, self.state, self.fps, self.t0 = [], dict(self.an.state), 0.0, time.time()

    def process(self, bgr):
        self.n += 1
        updated = self.n == 1 or self.n % self.skip == 0
        if updated:
            self.items, self.state = self.an.step(bgr)
        now = time.time()
        self.fps = 0.9 * self.fps + 0.1 / max(now - self.t0, 1e-3) if self.n > 1 else 0.0
        self.t0 = now
        out = draw_hud(bgr, self.items, (self.n % 90) / 90.0, self.fps, "HUMAN SCAN ACTIVE")
        return out, {**self.state, "updated": updated, "fps": self.fps}


# ======================================================================== CLI
def _cli():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file"); ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--cam", type=int, default=0); ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--skip", type=int, default=4); ap.add_argument("--no-quant", action="store_true")
    ap.add_argument("--no-clip", action="store_true", help="disable CLIP human-only gate")
    ap.add_argument("--no-tta", action="store_true", help="disable test-time augmentation (faster, less accurate)")
    ap.add_argument("--tta-level", type=int, choices=[0, 1, 2], default=None, help="0 off | 1 mirror | 2 mirror + zoom")
    ap.add_argument("--frames", type=int, default=60, help="video: frames to sample")
    ap.add_argument("--annotate", action="store_true", help="video: also write outputs/<name>_annotated.mp4")
    a = ap.parse_args()
    det = DeepfakeDetector(a.weights, quantize=not a.no_quant, use_clip_gate=not a.no_clip, tta=not a.no_tta, tta_level=a.tta_level).warm_up()
    if not det.ready:
        print("WARNING: no weights found - only watermark/gate analysis is available.")
    if a.file:
        p = Path(a.file)
        if p.suffix.lower() in VIDEO_EXT:
            OUTPUT_DIR.mkdir(exist_ok=True)
            res = det.analyze_video(str(p), max_frames=a.frames, annotate=a.annotate,
                                    out_video=str(OUTPUT_DIR / f"{p.stem}_annotated.mp4"))
        else:
            img = cv2.imread(str(p))
            if img is None:
                raise SystemExit(f"Cannot read '{p}' as an image or video.")
            res = det.analyze_image(img, raw=p.read_bytes())
        OUTPUT_DIR.mkdir(exist_ok=True)
        for k, v in res.visuals.items():
            cv2.imwrite(str(OUTPUT_DIR / f"{p.stem}_{k}.png"), cv2.cvtColor(v, cv2.COLOR_RGB2BGR))
        print(json.dumps(res.to_dict(), indent=2, default=str))
    elif a.webcam:
        cap, sess = cv2.VideoCapture(a.cam), LiveSession(det, a.skip)
        while cap.isOpened():
            ok, f = cap.read()
            if not ok:
                break
            out, st = sess.process(cv2.flip(f, 1))
            cv2.imshow("Deepfake Detector - q to quit", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release(); cv2.destroyAllWindows()
    else:
        ap.print_help()


if __name__ == "__main__":
    _cli()
