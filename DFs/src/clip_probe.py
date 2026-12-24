"""CLIP linear probe: an independent second opinion that generalises better than the CNN to unseen generators / swap methods.

Why: the EfficientNet is fine-tuned end-to-end on one dataset, so it can latch onto that dataset's quirks. A linear classifier on
FROZEN CLIP features cannot (it has almost no capacity to memorise artefacts) and, in the literature (UnivFD, Ojha et al. CVPR 2023;
DF40, Yan et al. NeurIPS 2024), it transfers to unseen deepfake methods noticeably better. The app averages the CNN and the probe and
answers INCONCLUSIVE when they strongly disagree (src/decision.py).

Train on Colab (needs the face crops produced by src.preprocess):
    python -m src.clip_probe --data /content/faces --out models/clip_probe.npz
    python -m src.clip_probe --data /content/faces --clip-model openai/clip-vit-large-patch14   # stronger, ~5x slower

The app uses the probe automatically when models/clip_probe.npz exists (and ignores it otherwise).
"""
from __future__ import annotations
import argparse
import random
import threading
from pathlib import Path

import cv2
import numpy as np

from utils.config import CLASSES, CLIP_PROBE, IMAGE_EXT

_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


class ClipEmbedder:
    """Frozen CLIP image encoder -> L2-normalised embeddings (batched, NumPy pre-processing)."""

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
        self.model_id, self.device = model_id, device
        self._lock = threading.Lock()
        self.model = None
        self.error = None

    def _load(self):
        with self._lock:
            if self.model is not None or self.error is not None:
                return
            try:
                from transformers import CLIPModel
                self.model = CLIPModel.from_pretrained(self.model_id).to(self.device).eval()
            except Exception as e:                       # offline / transformers missing
                self.error = str(e)

    @property
    def available(self) -> bool:
        self._load()
        return self.model is not None

    def embed(self, crops: list, batch: int = 32) -> np.ndarray:
        import torch
        from src.preprocess import ClipHumanGate
        if not crops:
            return np.zeros((0, 1), np.float32)
        self._load()
        if self.model is None:
            raise RuntimeError(f"CLIP unavailable: {self.error}")
        out = []
        with self._lock, torch.inference_mode():
            for i in range(0, len(crops), batch):
                arr = np.stack([c if c.shape[:2] == (224, 224) else cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA)
                                for c in crops[i:i + batch]]).astype(np.float32) / 255.0
                x = torch.from_numpy(((arr - _MEAN) / _STD).transpose(0, 3, 1, 2).copy()).to(self.device)
                f = ClipHumanGate._feat(self.model.get_image_features(pixel_values=x)).float()
                out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        return np.concatenate(out)


class ClipProbe:
    """Softmax regression on frozen CLIP embeddings; loaded from an .npz file (no scikit-learn needed at inference)."""

    def __init__(self, W: np.ndarray, b: np.ndarray, model_id: str, temperature: float = 1.0, meta: dict | None = None):
        self.W, self.b, self.model_id = W.astype(np.float32), b.astype(np.float32), model_id
        self.temperature, self.meta = float(temperature), meta or {}

    @classmethod
    def load(cls, path=CLIP_PROBE):
        p = Path(path)
        if not p.exists():
            return None
        try:
            z = np.load(p, allow_pickle=False)
            meta = {k: float(z[k]) for k in ("val_acc", "val_macro_f1", "xdomain_acc") if k in z.files}
            return cls(z["W"], z["b"], str(z["model_id"]), float(z["temperature"]), meta)
        except Exception:
            return None

    def predict(self, feats: np.ndarray) -> np.ndarray:
        z = (feats @ self.W.T + self.b) / max(self.temperature, 1e-3)
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)


# ============================================================================ training CLI
def _degrade(rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    """Quality-equalising augmentation (applied to every class): down/up-scale, blur, JPEG."""
    h, w = rgb.shape[:2]
    s = rng.uniform(0.35, 0.8)
    out = cv2.resize(cv2.resize(rgb, (max(32, int(w * s)), max(32, int(h * s))), interpolation=cv2.INTER_AREA), (w, h),
                     interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.5))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 85)])
    return cv2.cvtColor(cv2.imdecode(buf, 1), cv2.COLOR_BGR2RGB)


def _collect(root: Path, split: str, emb: ClipEmbedder, degrade: bool, max_per_class: int | None, seed: int = 0):
    rng = random.Random(seed)
    X, Y = [], []
    for ci, c in enumerate(CLASSES):
        files = [p for p in sorted((root / split / c).glob("*")) if p.suffix.lower() in IMAGE_EXT]
        rng.shuffle(files)
        files = files[:max_per_class] if max_per_class else files
        for i in range(0, len(files), 64):
            imgs = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in files[i:i + 64]]
            imgs = [cv2.resize(a, (224, 224), interpolation=cv2.INTER_AREA) for a in imgs]
            X.append(emb.embed(imgs))
            Y += [ci] * len(imgs)
            if degrade:
                X.append(emb.embed([_degrade(a, rng) for a in imgs]))
                Y += [ci] * len(imgs)
        print(f"  {split}/{c}: {len(files)} images")
    return np.concatenate(X), np.array(Y)


def main(a):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, f1_score

    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb = ClipEmbedder(a.clip_model, device)
    root = Path(a.data)
    print(f"CLIP {a.clip_model} on {device}: extracting features (train gets a degraded copy of every image)")
    Xtr, ytr = _collect(root, "train", emb, True, a.max_per_class)
    Xva, yva = _collect(root, "val", emb, False, a.max_per_class)
    clf = LogisticRegression(C=a.C, max_iter=3000, class_weight="balanced")
    clf.fit(Xtr, ytr)
    pv = clf.predict(Xva)
    acc, f1 = float((pv == yva).mean()), float(f1_score(yva, pv, average="macro"))
    print(f"\nval acc {acc:.4f}  macro-F1 {f1:.4f}")
    print(classification_report(yva, pv, target_names=CLASSES, digits=4, zero_division=0))

    from src.calibration import fit_temperature
    logits = torch.tensor(Xva @ clf.coef_.T + clf.intercept_, dtype=torch.float32)
    temp = fit_temperature(logits, torch.tensor(yva))
    extra = {}
    if (root / "test_xdomain").exists():
        Xx, yx = _collect(root, "test_xdomain", emb, False, a.max_per_class)
        px = clf.predict(Xx)
        extra["xdomain_acc"] = float((px == yx).mean())
        print(f"UNSEEN-SOURCE (test_xdomain) acc {extra['xdomain_acc']:.4f}  <- the number that matters")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, W=clf.coef_.astype(np.float32), b=clf.intercept_.astype(np.float32), model_id=np.array(a.clip_model),
             temperature=np.float32(temp), val_acc=np.float32(acc), val_macro_f1=np.float32(f1),
             **{k: np.float32(v) for k, v in extra.items()})
    print(f"saved -> {out}  (temperature {temp:.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with {train,val[,test_xdomain]}/{real,fake,ai_generated}")
    ap.add_argument("--out", default=str(CLIP_PROBE))
    ap.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--C", type=float, default=1.0, help="inverse regularisation strength (lower = simpler probe)")
    ap.add_argument("--max-per-class", type=int, default=6000)
    main(ap.parse_args())
