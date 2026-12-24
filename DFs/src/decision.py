"""Verdict policy: turns raw model probabilities into a verdict you can trust (pure NumPy, no PyTorch).

Why this exists
---------------
A plain `argmax` always answers, even when the evidence is weak, the face is blurry or the file comes from a source the
model never saw. That is how a deepfake becomes "REAL 58%" and a blurry photo becomes "AI-GENERATED". This module makes the
app *abstain* instead of guess, and it is deliberately asymmetric: it is harder to be called REAL than to be flagged.

Verdicts per face / person
    real          P(real) >= thr_real   (default 0.85: a false REAL, i.e. a fake that passes as authentic, is the worst error)
    fake / ai     P(not real) >= thr_not_real (default 0.65); FAKE vs AI-GENERATED = the larger of the two classes
    inconclusive  ("UNSURE") confidence genuinely below those bars, the two models strongly disagree, frames disagree,
                  or pixel forensics veto a REAL
    unclear       quality gate says the face is too small / blurry / dark / compressed -> NO verdict is attempted

Blur-safe rule: blur, compression and low resolution imitate the smooth, over-regularised texture of generated images. A
face that is only MARGINAL in quality therefore needs `marginal_ai_bonus` extra evidence before it may be called
AI-GENERATED; below that it is UNSURE (basis "quality_limited"), never a confident AI call.

Video adds three temporal rules (a swap can be visible in only some frames, which a plain mean dilutes):
    * frame vote   - share of good frames that are individually flagged; >= 50% => flagged even if the mean looks real
    * partial trace- 20-50% flagged frames, or the most suspicious 30% of frames average >= 0.6  => never REAL
    * agreement    - frames must agree (>= 70%) for a REAL verdict

All thresholds live in `DecisionConfig`; `python -m src.calibrate_decision` measures them on held-out data and writes
models/decision_config.json, which the app loads automatically.
"""
from __future__ import annotations
import json
import math
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np

CLASSES = ["real", "fake", "ai_generated"]


@dataclass
class DecisionConfig:
    thr_not_real: float = 0.65           # P(fake)+P(ai) needed to flag a face
    thr_real: float = 0.85               # P(real) needed to call a face authentic (V5 lowered this to 0.70 and a 76 % Gemini video became REAL)
    marginal_bonus: float = 0.05         # added to both thresholds for marginal-quality faces
    marginal_ai_bonus: float = 0.30      # EXTRA evidence for AI-GENERATED on a marginal (blurry / small / compressed) face: in practice ~97%
    disagree_gap: float = 0.60           # two models on opposite sides of 0.5 and this far apart => inconclusive
    max_loaded_thr: float = 0.90         # a calibration file can never push a threshold above this (see load())
    forensic_hi: float | None = None     # pixel-forensic score above which a REAL becomes INCONCLUSIVE (None = advisory only)
    min_good_obs: int = 3                # video: good-quality frames needed for a person verdict
    min_good_share: float = 0.25         # video: ... and at least this share of the person's frames
    agree_real_min: float = 0.70         # video: frame agreement needed for REAL
    topk_frac: float = 0.30              # video: look at the most suspicious 30% of frames
    topk_sus_real_max: float = 0.60      # video: ... if they average above this, never REAL
    frame_vote_flag: float = 0.50        # video: share of frames flagged => flagged
    frame_vote_doubt: float = 0.20       # video: share of frames flagged => never REAL
    source: str = "built-in defaults"

    _PROB_FIELDS = ("thr_not_real", "thr_real", "marginal_bonus", "marginal_ai_bonus", "disagree_gap", "forensic_hi", "min_good_share",
                    "agree_real_min", "topk_frac", "topk_sus_real_max", "frame_vote_flag", "frame_vote_doubt")

    @classmethod
    def load(cls, path) -> "DecisionConfig":
        cfg = cls()
        p = Path(path)
        if p.exists():
            try:
                d = json.loads(p.read_text())
                applied = 0
                for k, v in d.items():
                    if k not in cfg.__dataclass_fields__ or k == "source":
                        continue
                    default = getattr(cfg, k)
                    # a wrong type / out-of-range value in the file must never crash a verdict later: keep the default
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                        if not (default is None and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))):
                            continue
                    if k in cls._PROB_FIELDS and not 0.0 <= float(v) <= 1.0:
                        continue
                    if k == "min_good_obs":
                        v = max(1, int(v))
                    if k in ("thr_real", "thr_not_real"):
                        # a too-strict calibration file (written when the target accuracy was unreachable) used to make the app
                        # answer "UNSURE" almost everywhere; keep every threshold inside a usable range
                        v = min(max(float(v), 0.50), cfg.max_loaded_thr)
                    setattr(cfg, k, v)
                    applied += 1
                if applied:
                    cfg.source = f"calibrated ({p.name})"
            except Exception:
                pass                              # a broken file must never break the app: keep the defaults
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Verdict:
    label: str                       # real | fake | ai_generated | inconclusive | unclear
    confidence: float                # confidence in THIS label (P(real), or P(not real)); 0 for inconclusive / unclear
    probs: dict                      # ensembled class probabilities
    basis: str                       # machine-readable cause (see BASIS_TEXT)
    detail: str = ""                 # short human explanation of the decision (not of the image content)
    extras: dict = field(default_factory=dict)


BASIS_TEXT = {
    "confident": "",
    "poor_quality": "The face is too unclear to analyse reliably.",
    "low_confidence": "The evidence is not strong enough for a safe verdict.",
    "models_disagree": "The two detectors disagree with each other.",
    "forensic_veto": "Pixel-level forensics found anomalies that contradict an 'authentic' result.",
    "frame_vote": "A large share of individual frames were flagged even though the average looked softer.",
    "partial_traces": "Some frames carry manipulation traces, so authenticity cannot be confirmed.",
    "frames_disagree": "The frames disagree with each other, so authenticity cannot be confirmed.",
    "too_few_frames": "Too few usable frames of this person.",
    "quality_limited": "The picture is soft, small or compressed, and those flaws imitate AI-generation artefacts, "
                       "so an 'AI-generated' call would not be reliable.",
}


def _probs_dict(p) -> dict:
    return {c: float(v) for c, v in zip(CLASSES, p)}


def ensemble(probs_list) -> np.ndarray:
    """Equal-weight mean of the models' class probabilities."""
    arr = np.mean([np.asarray(p, np.float64) for p in probs_list], axis=0)
    return arr / max(float(arr.sum()), 1e-9)


def models_disagree(probs_list, cfg: DecisionConfig) -> tuple:
    """(True, per-model P(not real)) when two models sit on opposite sides of 0.5 and are further apart than cfg.disagree_gap."""
    if len(probs_list) < 2:
        return False, []
    nr = [1.0 - float(np.asarray(q)[0]) for q in probs_list]
    return (max(nr) - min(nr) > cfg.disagree_gap and max(nr) >= 0.5 > min(nr)), nr


def _eff(cfg: DecisionConfig, marginal: bool):
    b = cfg.marginal_bonus if marginal else 0.0
    return min(0.97, cfg.thr_not_real + b), min(0.97, cfg.thr_real + b)


# ============================================================================ single face
def decide_face(probs_list, status: str = "ok", forensic: float | None = None,
                cfg: DecisionConfig | None = None) -> Verdict:
    """probs_list: one probability vector per model (CNN, optional CLIP probe). status: ok | marginal | poor."""
    cfg = cfg or DecisionConfig()
    p = ensemble(probs_list)
    pd_ = _probs_dict(p)
    if status == "poor":
        return Verdict("unclear", 0.0, pd_, "poor_quality")
    t_nr, t_r = _eff(cfg, status == "marginal")
    p_nr = 1.0 - float(p[0])

    dis, nr = models_disagree(probs_list, cfg)
    if dis:
        return Verdict("inconclusive", 0.0, pd_, "models_disagree", "per-model P(not real): " + ", ".join(f"{v:.0%}" for v in nr))
    if p_nr >= t_nr:
        lab = "fake" if p[1] >= p[2] else "ai_generated"
        if lab == "ai_generated" and status == "marginal" and p_nr < min(0.97, t_nr + cfg.marginal_ai_bonus):
            return Verdict("inconclusive", 0.0, pd_, "quality_limited",
                           f"AI-generated {p[2]:.0%} on a reduced-quality face (needs {min(0.97, t_nr + cfg.marginal_ai_bonus):.0%})")
        return Verdict(lab, p_nr, pd_, "confident",
                       f"P(not real) {p_nr:.0%}; fake {p[1]:.0%} vs AI-generated {p[2]:.0%}")
    if float(p[0]) >= t_r:
        if cfg.forensic_hi is not None and forensic is not None and forensic >= cfg.forensic_hi:
            return Verdict("inconclusive", 0.0, pd_, "forensic_veto",
                           f"forensic score {forensic:.2f} >= {cfg.forensic_hi:.2f}")
        return Verdict("real", float(p[0]), pd_, "confident")
    return Verdict("inconclusive", 0.0, pd_, "low_confidence",
                   f"best class {CLASSES[int(p.argmax())]} {float(p.max()):.0%}; need real >= {t_r:.0%} or not-real >= {t_nr:.0%}")


# ============================================================================ one person across video frames
def decide_track(P: np.ndarray, weights: np.ndarray, status: list, cfg: DecisionConfig | None = None,
                 forensic: float | None = None, trim: float = 0.2, models_P: list | None = None) -> Verdict:
    """P: (N, 3) per-frame ensembled probabilities; weights: (N,) quality scores; status: per-frame ok|marginal|poor.
    models_P: optional [(N, 3) per model] so that two detectors that disagree about this person give INCONCLUSIVE."""
    cfg = cfg or DecisionConfig()
    v = _decide_track_core(P, weights, status, cfg, forensic, trim)
    if models_P and len(models_P) >= 2 and v.label in ("real", "fake", "ai_generated"):
        good = np.array([s != "poor" for s in status])
        w = (np.asarray(weights, np.float64) + 1e-6)[good]
        means = [(np.asarray(m, np.float64)[good] * w[:, None]).sum(0) / w.sum() for m in models_P]
        dis, nr = models_disagree(means, cfg)
        if dis:
            return Verdict("inconclusive", 0.0, v.probs, "models_disagree",
                           "per-model P(not real): " + ", ".join(f"{x:.0%}" for x in nr), v.extras)
    return v


def _decide_track_core(P, weights, status, cfg, forensic, trim) -> Verdict:
    P = np.asarray(P, np.float64)
    w = np.asarray(weights, np.float64) + 1e-6
    good = np.array([s != "poor" for s in status])
    n, n_good = len(P), int(good.sum())
    if n_good == 0 or n_good < min(cfg.min_good_obs, n) or n_good / max(n, 1) < cfg.min_good_share:
        mean_all = (P * w[:, None]).sum(0) / w.sum() if n else np.array([1.0, 0, 0])
        return Verdict("unclear", 0.0, _probs_dict(mean_all), "poor_quality",
                       f"only {n_good} of {n} frames of this person are clear enough",
                       {"n_good": n_good, "n": n})
    Pg, wg = P[good], w[good]
    stg = [s for s, g in zip(status, good) if g]
    keep = wg >= np.quantile(wg, trim) if len(wg) >= 8 else np.ones(len(wg), bool)
    wk = wg * keep
    mean = (Pg * wk[:, None]).sum(0) / wk.sum()
    mean = mean / mean.sum()
    marginal = sum(s == "marginal" for s in stg) * 2 > len(stg)
    t_nr, _ = _eff(cfg, marginal)

    nr = 1.0 - Pg[:, 0]
    sus_mean = float((nr * wk).sum() / wk.sum())
    k = max(1, int(math.ceil(cfg.topk_frac * len(nr))))
    topk = float(np.sort(nr)[-k:].mean())
    vote = float(((nr >= t_nr) * wk).sum() / wk.sum())
    li = int(mean.argmax())
    agreement = float(((Pg.argmax(1) == li) * wk).sum() / wk.sum())
    flicker = float(np.sqrt((((nr - sus_mean) ** 2) * wk).sum() / wk.sum()))
    ex = {"n_good": n_good, "n": n, "agreement": agreement, "flicker": flicker, "topk_sus": topk, "frame_vote": vote}

    base = decide_face([mean], "marginal" if marginal else "ok", forensic, cfg)
    base.extras = ex
    if base.label in ("fake", "ai_generated"):
        return base
    if vote >= cfg.frame_vote_flag:                   # mean looked soft, but half of the frames are individually flagged
        flagged = (nr >= t_nr)
        pf = (Pg[flagged] * wk[flagged, None]).sum(0) / max(float(wk[flagged].sum()), 1e-9)
        lab = "fake" if pf[1] >= pf[2] else "ai_generated"
        if lab == "ai_generated" and marginal:          # same blur-safe rule as for a single face
            return Verdict("inconclusive", 0.0, _probs_dict(mean), "quality_limited", f"{vote:.0%} of frames flagged as AI-generated, but quality is reduced", ex)
        return Verdict(lab, float(1.0 - pf[0]), _probs_dict(mean), "frame_vote",
                       f"{vote:.0%} of clear frames flagged individually", ex)
    if base.label == "real":
        if vote >= cfg.frame_vote_doubt or topk >= cfg.topk_sus_real_max:
            return Verdict("inconclusive", 0.0, base.probs, "partial_traces",
                           f"{vote:.0%} of frames flagged; most suspicious {cfg.topk_frac:.0%} of frames average {topk:.0%} P(not real)", ex)
        if agreement < cfg.agree_real_min:
            return Verdict("inconclusive", 0.0, base.probs, "frames_disagree", f"frame agreement only {agreement:.0%}", ex)
    return base


# ============================================================================ whole file
def overall_verdict(items: list, n_unclear: int = 0) -> Verdict:
    """items: [Verdict] of every ANALYSED person/face. n_unclear: faces that were skipped by the quality gate.
    Most severe wins: any flagged person flags the file; otherwise any doubt => inconclusive; REAL only if all analysed are real."""
    if not items:
        return Verdict("unclear", 0.0, {}, "poor_quality")
    flagged = [v for v in items if v.label in ("fake", "ai_generated")]
    if flagged:
        top = max(flagged, key=lambda v: v.confidence)
        return Verdict(top.label, top.confidence, top.probs, top.basis, top.detail, {"flagged": len(flagged), "total": len(items)})
    doubt = [v for v in items if v.label == "inconclusive"]
    if doubt:
        return Verdict("inconclusive", 0.0, doubt[0].probs, doubt[0].basis, doubt[0].detail,
                       {"flagged": 0, "total": len(items)})
    clear = [v for v in items if v.label == "real"]
    if clear:
        worst = min(clear, key=lambda v: v.confidence)
        return Verdict("real", worst.confidence, worst.probs, "confident", "", {"flagged": 0, "total": len(items)})
    return Verdict("unclear", 0.0, items[0].probs, "poor_quality")


# ============================================================================ threshold selection (used by calibrate_decision)
def apply_thresholds(P: np.ndarray, t_real: float, t_nr: float):
    """-> (pred, accepted): pred 0=real, 1/2=not real class; accepted=False where the policy abstains."""
    P = np.asarray(P, np.float64)
    nr = 1.0 - P[:, 0]
    pred = np.where(nr >= t_nr, 1 + P[:, 1:].argmax(1), 0)
    accepted = (nr >= t_nr) | (P[:, 0] >= t_real)
    return pred, accepted


def select_thresholds(P: np.ndarray, y: np.ndarray, target_acc: float = 0.95, max_false_real: float = 0.05,
                      grid=None) -> dict:
    """Pick (thr_real, thr_not_real) with the LARGEST coverage such that, on the samples the policy accepts,
    real-vs-not-real accuracy >= target_acc and at most `max_false_real` of the manipulated samples are accepted as REAL.
    Returns metrics for the chosen point (and `feasible`=False + the strictest point when nothing reaches the target)."""
    P, y = np.asarray(P, np.float64), np.asarray(y)
    grid = np.round(np.arange(0.50, 0.995, 0.01), 3) if grid is None else grid
    is_nr = y != 0
    best, strict = None, None
    for t_r in grid:
        for t_n in grid:
            pred, acc_mask = apply_thresholds(P, t_r, t_n)
            if not acc_mask.any():
                continue
            cov = float(acc_mask.mean())
            binacc = float(((pred != 0) == is_nr)[acc_mask].mean())
            fr = float(((pred == 0) & acc_mask & is_nr).sum() / max(is_nr.sum(), 1))
            row = {"thr_real": float(t_r), "thr_not_real": float(t_n), "coverage": cov, "accuracy_accepted": binacc,
                   "false_real_rate": fr, "accepted": int(acc_mask.sum()), "feasible": True}
            if strict is None or (binacc, -fr, cov) > (strict["accuracy_accepted"], -strict["false_real_rate"], strict["coverage"]):
                strict = dict(row, feasible=False)
            if binacc >= target_acc and fr <= max_false_real and (best is None or cov > best["coverage"] + 1e-9):
                best = row
    return best or strict or {"thr_real": 0.97, "thr_not_real": 0.97, "coverage": 0.0, "accuracy_accepted": 0.0,
                              "false_real_rate": 0.0, "accepted": 0, "feasible": False}


def auroc(scores: np.ndarray, is_positive: np.ndarray) -> float:
    """Rank-based AUROC with average ranks for ties (no sklearn needed)."""
    s, y = np.asarray(scores, np.float64), np.asarray(is_positive, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inv]
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
