"""Face-quality gate and pixel-level forensic analysis (NumPy / OpenCV only - no PyTorch needed).

Two jobs, both aimed at *trustworthy* verdicts instead of lucky guesses:

1. QUALITY GATE  (`assess_face`)
   A face that is tiny, blurry, very dark / washed-out or heavily JPEG-compressed does not carry enough evidence for ANY
   detector. Neural networks tend to call such faces "AI-generated" or "fake" simply because blur and blockiness look like
   generation artefacts. So every face is measured first:
        status "ok"       -> analysed normally
        status "marginal" -> analysed, but a stricter confidence is required before a verdict is given
        status "poor"     -> NO class verdict; the app says "Unable to recognise the face - insufficient facial data" and explains why

   `assess_image` does the same for the WHOLE picture (resolution, blur of the sharpest region, noise, JPEG blocks, exposure)
   BEFORE any neural network runs, so a hopeless file is rejected in milliseconds instead of being classified.

2. PIXEL-LEVEL FORENSICS  (`pixel_forensics`)
   Dense, pixel-by-pixel maps computed from the face crop itself (no learned weights):
        * noise inconsistency  - local sensor-noise level versus the rest of the face (spliced / blended / re-synthesised
                                 skin has a different noise fingerprint)
        * blend boundary       - noise and sharpness just inside versus just outside the face contour, in 16 directions
                                 (face-swap seams)
        * spectral peaks       - periodic up-sampling peaks in the 2-D Fourier spectrum (GAN / decoder fingerprints)
   The result is a 0..1 suspicion score and a heat-map. The score is ADVISORY: by itself it never produces a FAKE verdict;
   `src/calibrate_decision.py` measures how useful it is on YOUR data and only then lets it veto a "REAL" verdict.

CLI (to tune thresholds on your own photos):
    python -m src.forensics --image photo.jpg
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass, field

import cv2
import numpy as np

from utils import config as C


# ============================================================================ low-level measures
def blur_extent(gray: np.ndarray, k: int = 9) -> float:
    """No-reference blur measure (Crete et al. 2007): how much neighbouring-pixel variation survives an extra blur.
    0 = sharp ... 1 = already blurry. Content-normalised (a smooth face is not 'blurry' just for lacking texture)."""
    g = gray.astype(np.float32)
    if min(g.shape) < 2 * k:
        return 1.0
    out = []
    for axis, kern in ((1, (k, 1)), (0, (1, k))):
        bl = cv2.blur(g, kern)
        d_f = np.abs(np.diff(g, axis=axis))
        d_b = np.abs(np.diff(bl, axis=axis))
        s_f = float(d_f.sum())
        out.append((s_f - float(np.maximum(0.0, d_f - d_b).sum())) / s_f if s_f > 1e-6 else 1.0)
    return float(max(out))


def blockiness(gray: np.ndarray) -> float:
    """JPEG 8x8 blocking ratio: mean gradient ACROSS block boundaries / mean gradient elsewhere (1.0 = no blocking).
    Only meaningful on pixels still on the original JPEG grid (region must start at a multiple of 8, image not resized)."""
    g = gray.astype(np.float32)
    h, w = g.shape
    if h < 32 or w < 32:
        return 1.0
    ratios = []
    for axis in (1, 0):
        d = np.abs(np.diff(g, axis=axis))
        idx = np.arange(d.shape[axis])
        on = (idx + 1) % 8 == 0
        a = d.take(np.nonzero(on)[0], axis=axis).mean()
        b = d.take(np.nonzero(~on)[0], axis=axis).mean()
        ratios.append(a / (b + 1e-6))
    return float(np.mean(ratios))


# ============================================================================ quality gate
@dataclass
class FaceQuality:
    status: str = "ok"                  # ok | marginal | poor
    score: float = 1.0                  # 0..1, used as a weight for video frames
    face_px: int = 0                    # shorter side of the face box in the ORIGINAL file's pixels
    blur: float = 0.0                   # blur of the WHOLE 224 crop (hair + background included)
    core_blur: float = 0.0              # blur of the SKIN region only (nose / cheeks / mouth): hair can not hide a smudged face
    core_ratio: float = 1.0             # detail in the skin region relative to the rest of the crop (tiny = face smeared, rest sharp)
    blockiness: float = 1.0
    brightness: float = 128.0
    contrast: float = 50.0
    reasons: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"status": self.status, "score": round(self.score, 3), "face_px": self.face_px,
                "blur": round(self.blur, 3), "core_blur": round(self.core_blur, 3), "core_ratio": round(self.core_ratio, 3),
                "blockiness": round(self.blockiness, 3),
                "brightness": round(self.brightness, 1), "contrast": round(self.contrast, 1), "reasons": list(self.reasons)}

    @property
    def usable(self) -> bool:
        return self.status != "poor"

    def text(self) -> str:
        return "; ".join(self.reasons) if self.reasons else "good quality"


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def face_core_measures(crop: np.ndarray) -> tuple:
    """(core_blur, core_ratio) measured on the SKIN region of an aligned 224 px face crop.

    The aligned crop (src/preprocess.align_crop: eyes level, margin 1.3) puts the face box in the middle 172 px; nose, cheeks,
    mouth and chin sit in x 60..164, y 96..190. Hair, ears and background are deliberately NOT in this window.
    V5 measured blur on the whole crop: sharp hair strands made a heavily smudged face look 'sharp' (0.33) and the network then
    called it AI-GENERATED. The skin window of the same face scores 0.78.
    core_ratio = Laplacian variance of the skin window / of the outer ring: tiny when the face is smeared but the rest is sharp."""
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
    if g.shape[:2] != (224, 224):
        g = cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA)
    core = g[96:190, 60:164]
    ring = np.concatenate([g[:48].ravel(), g[-24:].ravel(), g[:, :36].ravel(), g[:, -36:].ravel()])
    core_blur = blur_extent(core, k=7)
    lv_core = float(cv2.Laplacian(core, cv2.CV_32F).var())
    ring_img = g.copy()
    ring_img[48:200, 36:188] = 0
    mask = np.ones_like(g, bool)
    mask[48:200, 36:188] = False
    lv_ring = float(cv2.Laplacian(g, cv2.CV_32F)[mask].var())
    return core_blur, lv_core / (lv_ring + 1e-6)


def assess_face(rgb: np.ndarray, box, crop: np.ndarray, native_scale: float = 1.0, check_blocks: bool = True) -> FaceQuality:
    """Measure whether a detected face carries enough evidence to be analysed.

    rgb          full image / frame the face was found in (RGB)
    box          (x1, y1, x2, y2) of the face in `rgb`
    crop         the aligned 224 px face crop the network will see (blur / light are measured on THIS, i.e. on what the
                 model actually receives)
    native_scale original_file_width / rgb_width (frames of a video are shrunk before detection)
    check_blocks JPEG blockiness is only valid for un-resized still images
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    q = FaceQuality(face_px=int(round(min(x2 - x1, y2 - y1) * native_scale)))
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    q.blur = blur_extent(gray)
    q.core_blur, q.core_ratio = face_core_measures(crop)
    q.brightness, q.contrast = float(gray.mean()), float(gray.std())
    if check_blocks and native_scale <= 1.01:
        h, w = rgb.shape[:2]
        pad = 0.15 * max(x2 - x1, y2 - y1)
        bx1, by1 = int(max(0, x1 - pad)) // 8 * 8, int(max(0, y1 - pad)) // 8 * 8
        bx2, by2 = int(min(w, x2 + pad)), int(min(h, y2 + pad))
        if bx2 - bx1 >= 48 and by2 - by1 >= 48:
            q.blockiness = blockiness(cv2.cvtColor(rgb[by1:by2, bx1:bx2], cv2.COLOR_RGB2GRAY))

    poor, marginal, why = False, False, []
    if q.face_px < C.MIN_FACE_PX_ANALYSE:
        poor = True
        why.append(f"face is only {q.face_px}px wide (at least {C.MIN_FACE_PX_ANALYSE}px needed)")
    elif q.face_px < C.MARGINAL_FACE_PX:
        marginal = True
        why.append(f"small face ({q.face_px}px)")
    if q.blur > C.BLUR_POOR:
        poor = True
        why.append(f"very blurry (blur {q.blur:.2f})")
    elif q.blur > C.BLUR_MARGINAL:
        marginal = True
        why.append(f"soft / slightly blurry (blur {q.blur:.2f})")
    if q.core_blur > C.CORE_BLUR_POOR:
        poor = True
        why.append(f"the face itself is blurred / smudged (skin blur {q.core_blur:.2f})")
    elif q.core_blur > C.CORE_BLUR_MARGINAL:
        marginal = True
        why.append(f"the face is soft (skin blur {q.core_blur:.2f})")
    if q.core_blur > C.CORE_BLUR_SMEAR and q.blur < C.BLUR_MARGINAL and q.core_ratio < C.CORE_RATIO_SMEAR:
        poor = True
        why.append("the face region is smeared while the rest of the picture is sharp")
    if q.blockiness > C.BLOCK_POOR:
        poor = True
        why.append(f"heavy JPEG compression blocks (x{q.blockiness:.2f})")
    elif q.blockiness > C.BLOCK_MARGINAL:
        marginal = True
        why.append(f"visible JPEG compression (x{q.blockiness:.2f})")
    if q.brightness < C.DARK_POOR:
        poor = True
        why.append("far too dark")
    elif q.brightness > C.BRIGHT_POOR:
        poor = True
        why.append("over-exposed / washed out")
    if q.contrast < C.CONTRAST_POOR:
        poor = True
        why.append("almost no contrast")

    s_size = _clip01((q.face_px - 32) / (160 - 32))
    s_blur = _clip01(1.0 - (max(q.blur, q.core_blur) - 0.35) / (0.85 - 0.35))
    s_block = _clip01(1.0 - (q.blockiness - 1.0) / 1.2)
    s_light = _clip01(min((q.brightness - 20) / 40, (245 - q.brightness) / 40, q.contrast / 30))
    q.score = 0.35 * s_size + 0.35 * s_blur + 0.15 * s_block + 0.15 * s_light
    q.status = "poor" if poor else "marginal" if marginal else "ok"
    q.reasons = why
    return q


# ============================================================================ whole-image quality gate
@dataclass
class ImageQuality:
    """Quality of the WHOLE picture, measured before any neural network runs.
    status "poor"     -> the file cannot be analysed reliably: the app answers "Image quality too low for reliable analysis."
    status "marginal" -> analysed, but every face is treated as reduced-quality (stricter bar, no confident AI-GENERATED call)."""
    status: str = "ok"
    score: float = 1.0
    width: int = 0
    height: int = 0
    blur: float = 0.0                  # blur of the SHARPEST tile (0 sharp .. 1 blurry); bokeh backgrounds do not count
    noise: float = 0.0                 # estimated sensor-noise sigma, grey levels
    blockiness: float = 1.0
    brightness: float = 128.0
    contrast: float = 50.0
    reasons: list = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return self.status != "poor"

    def text(self) -> str:
        return "; ".join(self.reasons) if self.reasons else "good quality"

    def to_dict(self) -> dict:
        return {"status": self.status, "score": round(self.score, 3), "size": [self.width, self.height],
                "blur": round(self.blur, 3), "noise": round(self.noise, 2), "blockiness": round(self.blockiness, 3),
                "brightness": round(self.brightness, 1), "contrast": round(self.contrast, 1), "reasons": list(self.reasons)}


def estimate_noise(gray: np.ndarray) -> float:
    """Robust sensor-noise sigma (Immerkaer 1996 Laplacian-difference kernel, MEDIAN instead of mean so edges do not inflate it)."""
    g = gray.astype(np.float32)
    if min(g.shape) < 8:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = np.abs(cv2.filter2D(g, -1, k))[1:-1, 1:-1]
    return float(np.median(r) / (0.6745 * 6.0))


def tile_blur(gray: np.ndarray, grid: int = 4, min_grad: float = 1.0) -> float:
    """Blur of the sharpest informative tile. A portrait with a soft background is NOT blurry; a picture with no sharp tile is.
    Flat tiles (sky, wall, black borders) carry no information and are skipped."""
    h, w = gray.shape
    gh, gw = max(1, min(grid, h // 48)), max(1, min(grid, w // 48))
    vals = []
    for i in range(gh):
        for j in range(gw):
            t = gray[i * h // gh:(i + 1) * h // gh, j * w // gw:(j + 1) * w // gw]
            gx = float(np.abs(np.diff(t.astype(np.float32), axis=1)).mean()) if t.shape[1] > 1 else 0.0
            if gx >= min_grad:
                vals.append(blur_extent(t))
    return float(min(vals)) if vals else 1.0


def assess_image(bgr: np.ndarray) -> ImageQuality:
    """Quality gate for the whole picture. Pure NumPy / OpenCV, a few milliseconds."""
    h, w = bgr.shape[:2]
    q = ImageQuality(width=int(w), height=int(h))
    gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    s = min(1.0, 1280.0 / max(h, w))
    gray = cv2.resize(gray_full, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1.0 else gray_full
    q.brightness, q.contrast = float(gray.mean()), float(gray.std())
    q.blur = tile_blur(gray)
    q.noise = estimate_noise(gray)
    hh, ww = (h // 8) * 8, (w // 8) * 8
    if hh >= 32 and ww >= 32:
        q.blockiness = blockiness(gray_full[:hh, :ww])

    poor, marginal, why = False, False, []
    if max(h, w) < C.IMG_MIN_SIDE_POOR:
        poor = True
        why.append(f"resolution far too low ({w}x{h} px)")
    if q.blur > C.IMG_BLUR_POOR:
        poor = True
        why.append(f"the whole picture is out of focus / blurry (blur {q.blur:.2f})")
    elif q.blur > C.IMG_BLUR_MARGINAL:
        marginal = True
        why.append(f"soft / slightly blurry picture (blur {q.blur:.2f})")
    if q.noise > C.IMG_NOISE_POOR:
        poor = True
        why.append(f"extreme image noise (sigma {q.noise:.0f})")
    elif q.noise > C.IMG_NOISE_MARGINAL:
        marginal = True
        why.append(f"noisy picture (sigma {q.noise:.0f})")
    if q.blockiness > C.IMG_BLOCK_POOR:
        poor = True
        why.append(f"very heavy JPEG compression (x{q.blockiness:.2f})")
    elif q.blockiness > C.IMG_BLOCK_MARGINAL:
        marginal = True
        why.append(f"visible JPEG compression (x{q.blockiness:.2f})")
    if q.brightness < C.IMG_DARK_POOR:
        poor = True
        why.append("far too dark")
    elif q.brightness > C.IMG_BRIGHT_POOR:
        poor = True
        why.append("over-exposed / washed out")
    if q.contrast < C.IMG_CONTRAST_POOR:
        poor = True
        why.append("almost no contrast")

    s_blur = _clip01(1.0 - (q.blur - 0.35) / (C.IMG_BLUR_POOR - 0.35))
    s_noise = _clip01(1.0 - q.noise / C.IMG_NOISE_POOR)
    s_block = _clip01(1.0 - (q.blockiness - 1.0) / (C.IMG_BLOCK_POOR - 1.0))
    s_size = _clip01(max(h, w) / 640.0)
    q.score = 0.4 * s_blur + 0.2 * s_noise + 0.2 * s_block + 0.2 * s_size
    q.status = "poor" if poor else "marginal" if marginal else "ok"
    q.reasons = why
    return q


def limit_by_image(q: FaceQuality, iq: "ImageQuality | None") -> FaceQuality:
    """A face can never be better than the picture it sits in: a 'marginal' picture makes every face at least marginal."""
    if iq is not None and iq.status == "marginal" and q.status == "ok":
        q.status = "marginal"
        q.reasons = list(q.reasons) + ["picture quality is reduced (" + iq.text() + ")"]
    return q


# ============================================================================ pixel-level forensics
@dataclass
class ForensicReport:
    score: float = 0.0            # 0..1 advisory suspicion (0.5*noise + 0.35*boundary + 0.15*spectral)
    noise: float = 0.0
    boundary: float = 0.0
    spectral: float = 0.0
    heatmap: np.ndarray | None = None      # float32 (H, W) in 0..1

    def features(self) -> dict:
        return {"score": round(self.score, 4), "noise": round(self.noise, 4),
                "boundary": round(self.boundary, 4), "spectral": round(self.spectral, 4)}


def _radius(h: int, w: int) -> np.ndarray:
    """Normalised elliptical radius from the crop centre: r == 1 is the face contour of an aligned crop (margin 1.3)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.sqrt(((xx - w / 2) / (0.34 * w)) ** 2 + ((yy - h / 2) / (0.40 * h)) ** 2)


def _local_noise(gray: np.ndarray) -> np.ndarray:
    res = gray - cv2.GaussianBlur(gray, (0, 0), 1.0)
    return np.sqrt(cv2.boxFilter(res * res, -1, (11, 11))) + 1e-3


def _local_sharp(gray: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)), (0, 0), 3.0) + 1e-3


def _spectral_peak(gray: np.ndarray) -> float:
    h, w = gray.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    f = np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * win))
    lp = np.log1p(np.abs(f).astype(np.float32))
    resid = lp - cv2.GaussianBlur(lp, (0, 0), 4.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    band = (rr > 0.30) & (rr < 0.95) & (np.abs(xx - w / 2) > 3) & (np.abs(yy - h / 2) > 3)
    if band.sum() < 100:
        return 0.0
    return _clip01(float(np.percentile(resid[band], 99.9)) / 3.0)


def pixel_forensics(crop_rgb: np.ndarray) -> ForensicReport:
    """Dense forensic maps for one aligned face crop (any size; analysed at 224 px)."""
    if crop_rgb.shape[:2] != (224, 224):
        crop_rgb = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    r = _radius(h, w)
    inside = r < 0.95
    n_map, s_map = _local_noise(gray), _local_sharp(gray)

    # ---- noise inconsistency inside the face
    ln = np.log(n_map)
    med = float(np.median(ln[inside]))
    mad = float(np.median(np.abs(ln[inside] - med)))
    z = np.abs(ln - med) / (1.4826 * mad + 0.08)
    heat_noise = np.clip(z / 4.0, 0, 1) * (r < 1.15)
    noise = _clip01(float(heat_noise[inside].mean()) * 1.6)

    # ---- blend boundary: noise + sharpness just inside vs just outside the contour, per direction
    ang = np.arctan2(np.mgrid[0:h, 0:w][0] - h / 2, np.mgrid[0:h, 0:w][1] - w / 2)
    bins = ((ang + np.pi) / (2 * np.pi) * 16).astype(int) % 16
    inner, outer = (r > 0.78) & (r < 0.96), (r > 1.04) & (r < 1.25)
    d_vals, ring = [], np.zeros((h, w), np.float32)
    for b in range(16):
        mi, mo = inner & (bins == b), outer & (bins == b)
        if mi.sum() < 20 or mo.sum() < 20:
            d_vals.append(0.0)
            continue
        dn = float(np.log(np.median(n_map[mi]) / np.median(n_map[mo])))
        ds = float(np.log(np.median(s_map[mi]) / np.median(s_map[mo])))
        d = _clip01(abs(dn) / 1.0 * 0.5 + abs(ds) / 1.5 * 0.5)
        d_vals.append(d)
        ring[(mi | mo)] = d
    boundary = _clip01(float(np.median(d_vals)) * 1.4)

    # ---- spectral up-sampling peaks
    spectral = _spectral_peak(gray)

    heat = np.clip(0.65 * cv2.GaussianBlur(heat_noise, (0, 0), 3.0) + 0.9 * cv2.GaussianBlur(ring, (0, 0), 2.0), 0, 1)
    return ForensicReport(score=_clip01(0.5 * noise + 0.35 * boundary + 0.15 * spectral), noise=noise, boundary=boundary,
                          spectral=spectral, heatmap=heat.astype(np.float32))


def forensic_batch(crops: list) -> list:
    return [pixel_forensics(c) for c in crops]


# ============================================================================ CLI
def _cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    a = ap.parse_args()
    bgr = cv2.imread(a.image)
    if bgr is None:
        raise SystemExit("cannot read image")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    s = min(h, w)
    box = ((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)
    crop = cv2.resize(rgb[box[1]:box[3], box[0]:box[2]], (224, 224), interpolation=cv2.INTER_AREA)
    print("treating the centre square as the face (this CLI does not run a face detector)")
    print("quality  :", assess_face(rgb, box, crop).to_dict())
    print("forensics:", pixel_forensics(crop).features())


if __name__ == "__main__":
    _cli()
