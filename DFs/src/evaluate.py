"""Measure accuracy / calibration of a trained checkpoint on the held-out test split (run BEFORE and AFTER changes).

    python -m src.evaluate --data /content/faces --weights models/deepfake_best.pt
    python -m src.evaluate --data /content/faces --weights models/deepfake_best.pt --save-temperature
        (fits a probability-calibration temperature on the val split and stores it in the checkpoint; a .bak copy is kept)
"""
from __future__ import annotations
import argparse, shutil
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.calibration import collect_logits, expected_calibration_error, fit_temperature
import io
from PIL import Image, ImageFilter
from torchvision import transforms as T

from src.model import load_checkpoint
from src.train import FaceDataset, make_tf, plot_cm
from utils.config import CLASSES


class FixedDegrade:
    """Deterministic 'bad video frame' degradation: 0.5x down/up-scale + blur + JPEG q50."""
    def __call__(self, img):
        w, h = img.size
        img = img.resize((w // 2, h // 2), Image.BILINEAR).resize((w, h), Image.BILINEAR).filter(ImageFilter.GaussianBlur(0.8))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=50)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def main(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(a.weights, device)
    mk = lambda split: DataLoader(FaceDataset(a.data, split, make_tf(False)), a.batch_size, shuffle=False, num_workers=0)
    dl_te, dl_va = mk("test"), mk("val")
    t_ckpt = float(ck.get("temperature", 1.0) or 1.0)
    print(f"checkpoint: backbone={ck['backbone']} val_f1={ck.get('val_f1')} stored temperature={t_ckpt:.3f}\n")

    lv, yv = collect_logits(model, dl_va, device)
    temp = fit_temperature(lv, yv)
    for name, tta in (("no TTA", False), ("flip TTA", True)):
        lt, yt = collect_logits(model, dl_te, device, tta=tta)
        pred, y = lt.argmax(1).numpy(), yt.numpy()
        ece0 = expected_calibration_error(torch.softmax(lt, 1), yt)
        ece1 = expected_calibration_error(torch.softmax(lt / temp, 1), yt)
        print(f"[{name:8s}] acc {np.mean(pred == y):.4f}  macro-F1 {f1_score(y, pred, average='macro'):.4f}  "
              f"test ECE {ece0:.4f} -> {ece1:.4f} (T={temp:.3f})")
        if tta:
            print(classification_report(y, pred, target_names=CLASSES, digits=4, zero_division=0))
            out = Path(a.out); out.mkdir(exist_ok=True)
            plot_cm(confusion_matrix(y, pred, labels=range(len(CLASSES))), out / "confusion_matrix_eval.png")
            print("confusion matrix ->", out / "confusion_matrix_eval.png")
    # robustness check: same test images, degraded like a poor video frame. A big drop = the model leans on image-quality shortcuts.
    dl_deg = DataLoader(FaceDataset(a.data, "test", T.Compose([FixedDegrade(), make_tf(False)])), a.batch_size, shuffle=False, num_workers=0)
    ld, yd = collect_logits(model, dl_deg, device, tta=True)
    pd_, y = ld.argmax(1).numpy(), yd.numpy()
    acc_deg = float(np.mean(pd_ == y))
    print(f"\n[degraded] acc {acc_deg:.4f}  macro-F1 {f1_score(y, pd_, average='macro'):.4f}   (same test set, blurred/low-res/JPEG50)")
    print(classification_report(y, pd_, target_names=CLASSES, digits=4, zero_division=0))
    if acc_deg < float(np.mean(pred == y)) - 0.10:
        print("WARNING: accuracy drops >10 points on degraded images -> the model likely relies on resolution/sharpness/"
              "compression cues instead of manipulation artifacts. Retrain with --degrade-p 0.6 and add matched real data.")
    if (Path(a.data) / "test_xdomain").exists():
        dl_x = DataLoader(FaceDataset(a.data, "test_xdomain", make_tf(False)), a.batch_size, shuffle=False, num_workers=0)
        lx, yx = collect_logits(model, dl_x, device, tta=True)
        px, y = lx.argmax(1).numpy(), yx.numpy()
        acc_x = float(np.mean(px == y))
        print(f"\n[UNSEEN SOURCE / test_xdomain] acc {acc_x:.4f}  macro-F1 {f1_score(y, px, average='macro'):.4f}   "
              f"<- the honest number: data the model never trained on")
        print(classification_report(y, px, target_names=CLASSES, digits=4, zero_division=0))
        in_domain = float(np.mean(pred == yt.numpy()))
        if acc_x < in_domain - 0.15:
            print("WARNING: accuracy on an unseen source is >15 points below in-domain accuracy -> the model does not generalise yet. "
                  "Add more sources/methods to training and run src.calibrate_decision so the app abstains instead of guessing.")
    if a.save_temperature:
        shutil.copy(a.weights, str(a.weights) + ".bak")
        ck["temperature"] = temp
        torch.save(ck, a.weights)
        print(f"\nsaved temperature {temp:.3f} into {a.weights} (backup: {a.weights}.bak)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with {train,val,test}/{real,fake,ai_generated}")
    ap.add_argument("--weights", default="models/deepfake_best.pt")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--save-temperature", action="store_true")
    main(ap.parse_args())
