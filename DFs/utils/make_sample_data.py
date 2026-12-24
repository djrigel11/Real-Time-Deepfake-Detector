"""Generate SAMPLE data for pipeline smoke tests (python -m utils.make_sample_data).

* data/sample/test_images/   - images for the upload feature: signed / tampered / unsigned / fake-AI-metadata
* data/sample_faces/         - tiny SYNTHETIC dataset in train/val/test layout so `src.train` can be smoke-tested.
  These are procedural textures, NOT faces: they only prove the code runs. Use your real dataset.zip for training.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from utils.config import CLASSES, DATA_DIR
from watermark.watermark_check import WatermarkChecker


def _scene(rng, h=256, w=320):
    base = cv2.GaussianBlur((rng.random((h, w, 3)) * 255).astype(np.uint8), (0, 0), 6)
    grad = np.tile(np.linspace(40, 220, w, dtype=np.uint8)[None, :, None], (h, 1, 3))
    img = cv2.addWeighted(base, 0.5, grad, 0.5, 0)
    cv2.ellipse(img, (w // 2, h // 2), (70, 90), 0, 0, 360, (150, 170, 220), -1)
    for dx in (-25, 25):
        cv2.circle(img, (w // 2 + dx, h // 2 - 20), 8, (30, 30, 30), -1)
    cv2.ellipse(img, (w // 2, h // 2 + 35), (22, 9), 0, 0, 180, (40, 40, 160), 3)
    return img


def _synthetic(rng, cls, s=224):
    img = cv2.GaussianBlur((rng.random((s, s, 3)) * 255).astype(np.uint8), (0, 0), 4)
    if cls == "real":
        img = img + rng.normal(0, 6, img.shape).astype(np.int16).clip(-255, 255)
    elif cls == "fake":                      # blending seam
        m = np.zeros((s, s), np.float32); cv2.circle(m, (s // 2, s // 2), 70, 1, -1)
        m = cv2.GaussianBlur(m, (0, 0), 3)[..., None]
        img = img * (1 - m) + cv2.GaussianBlur(img, (0, 0), 2).astype(np.float32) * m + 25 * m
    else:                                    # periodic upsampling grid
        img = img + (np.sin(np.arange(s) * np.pi / 2)[None, :, None] * 12)
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    rng = np.random.default_rng(7)
    out = DATA_DIR / "sample" / "test_images"
    out.mkdir(parents=True, exist_ok=True)
    wc = WatermarkChecker()
    base = _scene(rng)
    cv2.imwrite(str(out / "unsigned_sample.png"), base)
    signed = wc.embed(base)
    cv2.imwrite(str(out / "signed_sample.png"), signed)
    t = signed.copy()
    t[70:170, 110:230] = cv2.GaussianBlur(t[70:170, 110:230], (0, 0), 5)
    t[90:150, 130:210] = np.clip(t[90:150, 130:210].astype(int) + 60, 0, 255)
    cv2.imwrite(str(out / "tampered_sample.png"), t)
    meta = PngInfo()
    meta.add_text("parameters", "portrait photo, Steps: 30, Sampler: Euler a, CFG scale: 7, Model: Stable Diffusion XL")
    Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB)).save(out / "ai_metadata_sample.png", pnginfo=meta)

    root = DATA_DIR / "sample_faces"
    for split, n in (("train", 24), ("val", 8), ("test", 8)):
        for c in CLASSES:
            d = root / split / c
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                cv2.imwrite(str(d / f"{c}_{i:03d}.png"), _synthetic(rng, c))
    print("sample data written to", DATA_DIR)


if __name__ == "__main__":
    main()
