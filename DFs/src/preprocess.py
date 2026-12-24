"""Face detection / alignment (MTCNN), human-only gating and dataset preparation.

CLI (also used by the Colab notebook):
    python -m src.preprocess --src data/raw --out data/faces --frames-per-video 8
"""
from __future__ import annotations
import argparse, hashlib, json, math, random, re, threading, warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from utils.config import CLASSES, IMAGE_EXT, VIDEO_EXT, IMG_SIZE
from utils.helpers import get_device


# --------------------------------------------------------------------------- data classes
@dataclass
class FaceDet:
    box: tuple
    prob: float
    landmarks: np.ndarray            # (5,2): left eye, right eye, nose, mouth-left, mouth-right
    crop: np.ndarray | None = None   # aligned RGB crop (IMG_SIZE)
    is_human: bool = True
    reject_reason: str = ""
    reject_kind: str = ""            # "" | "confidence" | "geometry" | "clip"  (why the face was not analysed)
    clip_human: bool | None = None   # None => CLIP gate not evaluated for this face

    @property
    def area(self):
        return max(0, self.box[2] - self.box[0]) * max(0, self.box[3] - self.box[1])


# --------------------------------------------------------------------------- human-only gate
def geometry_check(box, lm, min_face=32) -> str:
    """Return '' if face geometry is consistent with a human face, else a reason string.
    Tolerances are deliberately wide: in group photos many people are turned or tilted, and rejecting them is what made the
    old gate analyse only ONE person. Creatures / masks / cartoons are caught by the CLIP gate, not by this one."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if min(w, h) < min_face:
        return f"face too small ({int(min(w, h))}px)"
    ar = h / w
    if not 0.80 <= ar <= 1.90:
        return f"unusual face proportions ({ar:.2f})"
    le, re_, no, ml, mr = [np.asarray(p, np.float32) for p in lm]
    iod = float(np.linalg.norm(re_ - le))
    if iod < 1:
        return "degenerate landmarks"
    if not 0.18 <= iod / w <= 0.75:
        return "eye spacing outside human range"
    ang = math.atan2(re_[1] - le[1], re_[0] - le[0])          # de-roll the head first
    c, s = math.cos(-ang), math.sin(-ang)
    mid = (le + re_) / 2

    def rot(p):
        d = p - mid
        return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])

    no_r, ml_r, mr_r = rot(no), rot(ml), rot(mr)
    if not (-0.65 * iod <= no_r[0] <= 0.65 * iod):
        return "head turned too far (nose not between the eyes)"
    mouth_y = (ml_r[1] + mr_r[1]) / 2
    if not (0.10 * iod < no_r[1] < mouth_y):
        return "feature ordering (eyes > nose > mouth) violated"
    if not 0.7 <= mouth_y / iod <= 2.6:
        return "eye-to-mouth distance outside human range"
    mw = float(np.linalg.norm(mr - ml)) / iod
    if not 0.35 <= mw <= 1.7:
        return "mouth width outside human range"
    return ""


class ClipHumanGate:
    """Optional zero-shot gate that rejects fictional creatures, hybrids, cartoons, masks and dolls.

    Speed: the text prompts are encoded ONCE at load time (the old code re-ran the CLIP text encoder on every call),
    crops are normalised with NumPy instead of the slow PIL processor, and all faces of a frame go through the image
    encoder in a single batch. A start-up self-check compares the fast path with the reference path and silently falls
    back to the reference implementation if they ever disagree (e.g. after a `transformers` upgrade)."""
    PROMPTS = ["a photo of a real human face", "a photo of a person",
               "a fictional creature or monster face", "a vampire, demon or fantasy character",
               "an animal-human hybrid creature", "a cartoon or video game character",
               "a mask, doll, statue or mannequin"]
    _MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    _STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

    def __init__(self, model_id="openai/clip-vit-base-patch32", threshold=0.5, device="cpu"):
        self.model_id, self.threshold, self.device = model_id, threshold, device
        self.available = None
        self._fast = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ loading
    @staticmethod
    def _feat(x):
        """Tensor from get_*_features across transformers versions."""
        if torch.is_tensor(x):
            return x
        for name in ("image_embeds", "text_embeds", "pooler_output"):
            v = getattr(x, name, None)
            if v is not None:
                return v
        return x[0]

    def _load(self):
        with self._lock:
            if self.available is not None:
                return
            try:
                from transformers import CLIPModel, CLIPProcessor
                self.model = CLIPModel.from_pretrained(self.model_id).to(self.device).eval()
                self.proc = CLIPProcessor.from_pretrained(self.model_id)
                self.available = True
            except Exception as e:  # offline / transformers missing
                warnings.warn(f"CLIP human gate disabled ({e}); falling back to geometry gate only.")
                self.available = False
                return
            try:                                   # ---- fast path: cached text embeddings + NumPy preprocessing
                enc = self.proc.tokenizer(self.PROMPTS, padding=True, return_tensors="pt").to(self.device)
                with torch.inference_mode():
                    t = self._feat(self.model.get_text_features(**enc)).float()
                self._text = torch.nn.functional.normalize(t, dim=-1)
                self._scale = float(self.model.logit_scale.exp())
                probe = (np.random.RandomState(0).rand(224, 224, 3) * 255).astype(np.uint8)
                fast, ref = self._score_fast([probe])[0], self._score_ref(probe)
                self._fast = abs(fast - ref) < 0.03
                if not self._fast:
                    warnings.warn("CLIP fast path disagrees with the reference path - using the reference path.")
            except Exception:
                self._fast = False

    # ------------------------------------------------------------------ scoring
    def _score_ref(self, rgb: np.ndarray) -> float:
        inp = self.proc(text=self.PROMPTS, images=Image.fromarray(rgb), return_tensors="pt", padding=True).to(self.device)
        with torch.inference_mode():
            p = self.model(**inp).logits_per_image.softmax(-1)[0]
        return float(p[:2].sum())

    def _score_fast(self, crops) -> list:
        arr = np.stack([c if c.shape[:2] == (224, 224) else cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA)
                        for c in crops]).astype(np.float32) / 255.0
        x = torch.from_numpy(((arr - self._MEAN) / self._STD).transpose(0, 3, 1, 2).copy()).to(self.device)
        with torch.inference_mode():
            f = self._feat(self.model.get_image_features(pixel_values=x)).float()
            f = torch.nn.functional.normalize(f, dim=-1)
            p = (self._scale * f @ self._text.T).softmax(-1)
        return [float(v) for v in p[:, :2].sum(1).cpu()]

    def is_human_batch(self, crops: list) -> list:
        """[(is_human, score), ...] for a list of aligned RGB crops (one batched forward pass)."""
        if not crops:
            return []
        if self.available is None:
            self._load()
        if not self.available:
            return [(True, 1.0)] * len(crops)
        scores = self._score_fast(crops) if self._fast else [self._score_ref(c) for c in crops]
        return [(s >= self.threshold, s) for s in scores]

    def is_human(self, rgb: np.ndarray):
        return self.is_human_batch([rgb])[0]


# --------------------------------------------------------------------------- alignment
def align_crop(rgb, box, lm, size=IMG_SIZE, margin=1.3):
    """Rotate so the eyes are level, then crop a square (margin x face size) and resize."""
    le, re_ = np.asarray(lm[0], np.float64), np.asarray(lm[1], np.float64)
    angle = math.degrees(math.atan2(re_[1] - le[1], re_[0] - le[0]))
    cx, cy = (le + re_) / 2
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, 1.0)
    bx, by = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    p = M[:, :2] @ np.array([bx, by]) + M[:, 2]
    scale = size / (max(box[2] - box[0], box[3] - box[1]) * margin)
    A = M * scale
    A[:, 2] = scale * (M[:, 2] - p) + size / 2
    return cv2.warpAffine(rgb, A, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# --------------------------------------------------------------------------- extractor
class FaceExtractor:
    def __init__(self, device=None, min_prob=0.90, min_face=32, margin=1.3, use_clip=True, max_side=2400):
        from facenet_pytorch import MTCNN
        self.device = device or get_device()
        self.mtcnn = MTCNN(keep_all=True, device=self.device, post_process=False,
                           thresholds=[0.6, 0.7, 0.7], min_face_size=min_face)
        self.min_prob, self.min_face, self.margin, self.max_side = min_prob, min_face, margin, max_side
        self.clip = ClipHumanGate(device="cuda" if self.device == "cuda" else "cpu") if use_clip else None

    def detect(self, rgb: np.ndarray, check_clip: bool = True, min_prob: float | None = None,
               max_side: int | None = None) -> list[FaceDet]:
        """Detect + align every face. `max_side` overrides the detection resolution (live mode uses a smaller one).
        The default (2400 px) keeps far-away faces in group photos detectable: MTCNN looks for faces >= `min_face` px in the
        image it is given, so shrinking a 12 MP group photo to 960 px (the old default) erased most of the people."""
        h, w = rgb.shape[:2]
        ms = max_side or self.max_side
        s, small = 1.0, rgb
        if max(h, w) > ms:
            s = ms / max(h, w)
            small = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        boxes, probs, pts = self.mtcnn.detect(small, landmarks=True)
        if boxes is None:
            return []
        thr = self.min_prob if min_prob is None else min_prob
        out, need_clip = [], []
        for b, p, l in zip(boxes, probs, pts):
            if p is None:
                continue
            b = np.clip(b / s, 0, [w, h, w, h])
            det = FaceDet(tuple(int(v) for v in b), float(p), (l / s).astype(np.float32))
            if det.box[2] - det.box[0] < 2 or det.box[3] - det.box[1] < 2:      # degenerate box
                continue
            det.crop = align_crop(rgb, det.box, det.landmarks, margin=self.margin)
            reason = "" if det.prob >= thr else f"low face confidence ({det.prob:.2f})"
            kind = "confidence" if reason else ""
            if not reason:
                reason = geometry_check(det.box, det.landmarks, self.min_face)
                kind = "geometry" if reason else ""
            det.is_human, det.reject_reason, det.reject_kind = (reason == ""), reason, kind
            if not reason and check_clip and self.clip is not None:
                need_clip.append(det)
            out.append(det)
        if need_clip:                                   # one batched CLIP pass for every face of the frame
            for det, (ok, score) in zip(need_clip, self.clip.is_human_batch([d.crop for d in need_clip])):
                det.clip_human = ok
                if not ok:
                    det.is_human = False
                    det.reject_kind = "clip"
                    det.reject_reason = f"appearance looks non-human (human score {score:.2f}): creature/mask/cartoon"
        return sorted(out, key=lambda d: -d.area)


# --------------------------------------------------------------------------- dataset preparation
KEYWORDS = {  # checked in this order inside one folder name
    "ai_generated": {"ai", "aigenerated", "generated", "synthetic", "stylegan", "stylegan2", "gan", "gans", "diffusion",
                     "midjourney", "dalle", "sdxl", "sd", "firefly", "aiart"},
    "fake": {"fake", "fakes", "deepfake", "deepfakes", "faceswap", "face2face", "faceshifter", "neuraltextures",
             "swap", "manipulated", "forged", "tampered", "dfdc", "synthesis"},
    "real": {"real", "reals", "original", "originals", "authentic", "pristine", "genuine", "youtube", "celeb"},
}


def label_from_path(path: Path, root: Path, override: dict | None = None):
    """Walk from the deepest folder upward; the first folder whose name matches a keyword decides."""
    parts = list(path.relative_to(root).parts[:-1])[::-1]
    for part in parts:
        if override and part in override:
            return override[part]
        toks = set(re.split(r"[^a-z0-9]+", part.lower())) | {re.sub(r"[^a-z0-9]", "", part.lower())}
        for cls in ("ai_generated", "fake", "real"):
            if toks & KEYWORDS[cls]:
                return cls
    return None


def split_of(rel: str, block: int = 0) -> str:
    """Split by SOURCE file. With block>0, sequentially numbered image files (frame_000123.jpg) are grouped in blocks of
    `block` consecutive numbers per folder, so neighbouring frames of one video do not leak across train/val/test."""
    key = rel
    m = re.search(r"(\d+)\.\w+$", rel)
    if block > 0 and m:
        key = rel[:m.start()] + str(int(m.group(1)) // block)
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "val" if h < 85 else "test"


def prepare_dataset(src, out, frames_per_video=8, max_per_class=None, label_map=None, seed=0, dry_run=False, block_split=0,
                    holdout=()):
    """holdout: top-level folder names (data SOURCES, e.g. "CelebDF") that are written ONLY to `test_xdomain/`, never to
    train/val/test. That split measures what you actually care about: accuracy on a source the model never saw."""
    src, out = Path(src), Path(out)
    holdout = {h.strip() for h in holdout if h.strip()}
    files = defaultdict(list)
    skipped, folder_map = Counter(), defaultdict(Counter)
    for p in sorted(src.rglob("*")):
        if p.suffix.lower() not in IMAGE_EXT | VIDEO_EXT or "__MACOSX" in p.parts:
            continue
        cls = label_from_path(p, src, label_map)
        if cls is None:
            skipped[str(p.parent.relative_to(src))] += 1
            continue
        files[cls].append(p)
        folder_map[str(p.parent.relative_to(src))][cls] += 1
    rng = random.Random(seed)
    print("\nFolder -> label mapping (verify this!)")
    for f, c in sorted(folder_map.items())[:40]:
        print(f"  {f or '.':50s} -> {dict(c)}")
    if skipped:
        print("Unlabelled folders skipped (use --label-map to fix):", dict(list(skipped.items())[:10]))
    for cls in CLASSES:
        rng.shuffle(files[cls])
        if max_per_class:
            files[cls] = files[cls][:max_per_class]
        print(f"  {cls:13s}: {len(files[cls])} source files")
    if dry_run:
        return {}
    if any(len(files[c]) == 0 for c in CLASSES):
        raise SystemExit("A class has no files - check folder names / --label-map.")

    ext = FaceExtractor(use_clip=False, min_prob=0.90)
    counts, fallback = Counter(), Counter()
    for cls in CLASSES:
        for p in tqdm(files[cls], desc=cls):
            rel = str(p.relative_to(src))
            top = Path(rel).parts[0] if len(Path(rel).parts) > 1 else ""
            split = "test_xdomain" if top in holdout else split_of(rel, block_split)
            frames = []
            if p.suffix.lower() in VIDEO_EXT:
                cap = cv2.VideoCapture(str(p))
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                idxs = np.linspace(0, max(n - 1, 0), frames_per_video).astype(int) if n > 0 else [0]
                for i in dict.fromkeys(idxs.tolist()):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    ok, f = cap.read()
                    if ok:
                        frames.append(f)
                cap.release()
            else:
                f = cv2.imread(str(p))
                frames = [f] if f is not None else []
            for k, f in enumerate(frames):
                faces = ext.detect(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), check_clip=False, min_prob=0.90)
                if faces:
                    crop = faces[0].crop
                elif p.suffix.lower() in IMAGE_EXT and max(f.shape[:2]) <= 320:
                    # already a tight face crop that MTCNN could not re-detect: keep it (else hard/blurry samples vanish -> biased data)
                    crop = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
                    fallback[cls] += 1
                else:
                    continue
                d = out / split / cls
                d.mkdir(parents=True, exist_ok=True)
                name = hashlib.md5(rel.encode()).hexdigest()[:10] + f"_{k}.png"
                cv2.imwrite(str(d / name), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
                counts[(split, cls)] += 1
    print("\nFace crops written:")
    for s in ("train", "val", "test", "test_xdomain"):
        if any(counts[(s, c)] for c in CLASSES):
            print(f"  {s:12s}", {c: counts[(s, c)] for c in CLASSES})
    print("Used whole small image (MTCNN found no face):", {c: fallback[c] for c in CLASSES})
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="folder with extracted dataset (images and/or videos)")
    ap.add_argument("--out", required=True, help="output folder: out/{train,val,test}/{real,fake,ai_generated}")
    ap.add_argument("--frames-per-video", type=int, default=8)
    ap.add_argument("--max-per-class", type=int, default=None, help="cap SOURCE files per class (balance/speed)")
    ap.add_argument("--label-map", default=None, help='JSON, e.g. \'{"FF++_C23":"fake","CelebA":"real"}\' (folder name -> class)')
    ap.add_argument("--block-split", type=int, default=0,
                    help="group N consecutive frame numbers per folder into one split unit (reduces frame leakage)")
    ap.add_argument("--holdout", default="", help="comma-separated top-level SOURCE folders kept out of training entirely "
                                                  "(written to test_xdomain/) to measure cross-dataset accuracy")
    ap.add_argument("--dry-run", action="store_true", help="only print folder->label mapping")
    a = ap.parse_args()
    prepare_dataset(a.src, a.out, a.frames_per_video, a.max_per_class,
                    json.loads(a.label_map) if a.label_map else None, dry_run=a.dry_run, block_split=a.block_split,
                    holdout=a.holdout.split(","))
