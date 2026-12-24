"""Measure how trustworthy the detector is and write the app's abstention thresholds (models/decision_config.json).

    python -m src.calibrate_decision --data /content/faces --weights models/deepfake_best.pt

It scores held-out face crops with the CNN (+ the CLIP probe if models/clip_probe.npz exists), then picks the thresholds with the
LARGEST coverage such that on the faces the app answers, real-vs-manipulated accuracy >= --target-acc and at most
--max-false-real of manipulated faces are accepted as REAL. Faces below the thresholds become INCONCLUSIVE in the app.

Use an UNSEEN-SOURCE split (`test_xdomain`, built with `src.preprocess --holdout ...`) whenever you have one: thresholds fitted on
in-domain data look great and then fail on real-world files. It also measures the pixel-forensic score and only lets it veto a
REAL verdict when it is demonstrably informative (AUROC >= 0.70).
"""
from __future__ import annotations
import argparse
import datetime
import json
from pathlib import Path

import numpy as np

from src.decision import DecisionConfig, auroc, select_thresholds
from utils.config import CLASSES, DECISION_CONFIG, IMAGE_EXT


def build_config(P: np.ndarray, y: np.ndarray, forensic: np.ndarray | None, target_acc=0.95, max_false_real=0.05) -> dict:
    """Pure function (unit-tested): probabilities + labels (+ forensic scores) -> config dict + report numbers."""
    sel = select_thresholds(P, y, target_acc, max_false_real)
    d = DecisionConfig()
    if sel["feasible"]:
        cfg = {"thr_real": min(sel["thr_real"], d.max_loaded_thr), "thr_not_real": min(sel["thr_not_real"], d.max_loaded_thr)}
    else:
        # The target accuracy is unreachable with this model. The old behaviour wrote the STRICTEST thresholds, which made the app
        # answer UNSURE for most faces. Keep the balanced defaults instead: a model that cannot reach the target needs more
        # training data, not more silence.
        cfg = {"thr_real": d.thr_real, "thr_not_real": d.thr_not_real}
    rep = {"selection": sel, "n": int(len(y)), "argmax_binary_acc": float(((P.argmax(1) != 0) == (y != 0)).mean())}
    if forensic is not None and len(forensic) == len(y) and (y == 0).any() and (y != 0).any():
        a = auroc(forensic, y != 0)
        rep["forensic_auroc"] = a
        if a >= 0.70:
            cfg["forensic_hi"] = float(np.percentile(forensic[y == 0], 99))
    return {"config": cfg, "report": rep}


def _load(root: Path, split: str):
    paths, labels = [], []
    for i, c in enumerate(CLASSES):
        for p in sorted((root / split / c).glob("*")):
            if p.suffix.lower() in IMAGE_EXT:
                paths.append(p)
                labels.append(i)
    return paths, np.array(labels)


def main(a):
    import cv2
    import torch
    from src.model import load_checkpoint, tta_views, to_tensor
    from src.forensics import pixel_forensics

    root = Path(a.data)
    split = a.split or ("test_xdomain" if (root / "test_xdomain").exists() else "val")
    paths, y = _load(root, split)
    if not len(paths):
        raise SystemExit(f"no images in {root / split}")
    if split != "test_xdomain":
        print("WARNING: calibrating on an in-domain split. Thresholds will be optimistic; build a test_xdomain split "
              "(src.preprocess --holdout <source folders>) for honest numbers.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(a.weights, device)
    temp = float(ck.get("temperature", 1.0) or 1.0)
    from src.clip_probe import ClipEmbedder, ClipProbe
    probe = ClipProbe.load(a.probe) if a.probe != "none" else None
    emb = ClipEmbedder(probe.model_id, device) if probe else None
    print(f"{len(paths)} crops from '{split}' | CNN{' + CLIP probe' if probe else ''} | device {device}")

    Pc, Pp, F = [], [], []
    for i in range(0, len(paths), 64):
        crops = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in paths[i:i + 64]]
        crops = [cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA) for c in crops]
        with torch.inference_mode():
            x = to_tensor(crops, device)
            views = tta_views(x, 1)
            lo = model(torch.cat(views, 0)).float() / temp
            Pc.append(torch.softmax(lo, 1).view(len(views), x.size(0), -1).mean(0).cpu().numpy())
        if probe:
            Pp.append(probe.predict(emb.embed(crops)))
        F += [pixel_forensics(c).score for c in crops]
    Pc = np.concatenate(Pc)
    P = np.mean([Pc, np.concatenate(Pp)], axis=0) if probe else Pc
    F = np.array(F)

    def bin_acc(Q):
        return float(((Q.argmax(1) != 0) == (y != 0)).mean())
    print(f"\nreal-vs-manipulated accuracy if the app ALWAYS answered:  CNN {bin_acc(Pc):.3f}" +
          (f" | CLIP probe {bin_acc(np.concatenate(Pp)):.3f} | ensemble {bin_acc(P):.3f}" if probe else ""))
    out = build_config(P, y, F, a.target_acc, a.max_false_real)
    sel, rep = out["report"]["selection"], out["report"]
    print(f"forensic-score AUROC (real vs manipulated): {rep.get('forensic_auroc', float('nan')):.3f}"
          f"  -> {'used as a REAL-veto' if 'forensic_hi' in out['config'] else 'advisory only (not informative enough)'}")
    print("\ncoverage / accuracy trade-off (what the app answers vs. abstains on):")
    for t in (0.90, 0.95, 0.98):
        s = select_thresholds(P, y, t, a.max_false_real)
        print(f"  target {t:.0%}: answers {s['coverage']:.0%} of faces, accuracy on those {s['accuracy_accepted']:.1%}, "
              f"fakes passed as REAL {s['false_real_rate']:.1%}  (thr real {s['thr_real']:.2f} / flag {s['thr_not_real']:.2f})"
              f"{'' if s['feasible'] else '   <- target NOT reachable with this model'}")
    if not sel["feasible"]:
        print("\nWARNING: the target accuracy is not reachable on this data. The model needs more diverse training data. The balanced "
              "default thresholds were written (NOT the strictest ones), so the app stays decisive; verdicts are only as reliable as "
              "the numbers above.")
    cfg = dict(out["config"], calibrated_on=split, n_samples=rep["n"], target_acc=a.target_acc,
               achieved_accuracy_on_answered=sel["accuracy_accepted"], coverage=sel["coverage"],
               date=datetime.date.today().isoformat())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(cfg, indent=2))
    print("\nsaved ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="models/deepfake_best.pt")
    ap.add_argument("--probe", default="models/clip_probe.npz", help="'none' to ignore the CLIP probe")
    ap.add_argument("--split", default=None, help="default: test_xdomain if present, else val")
    ap.add_argument("--target-acc", type=float, default=0.95)
    ap.add_argument("--max-false-real", type=float, default=0.05)
    ap.add_argument("--out", default=str(DECISION_CONFIG))
    main(ap.parse_args())
