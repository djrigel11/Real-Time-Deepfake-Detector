"""Transfer-learning training pipeline.

Expected data layout (produced by `python -m src.preprocess`):
    DATA/{train,val,test}/{real,fake,ai_generated}/*.png

    python -m src.train --data /content/faces --backbone efficientnet_b0 --epochs 12 --out models
"""
from __future__ import annotations
import argparse, copy, io, json, math, os, random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm

from src.calibration import collect_logits, expected_calibration_error, fit_temperature
from src.model import BACKBONES, DeepfakeNet
from utils.config import CLASSES, IMAGE_EXT, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE


class RandomJPEG:
    """Compression augmentation so the model does not just learn 'JPEG vs PNG'."""
    def __init__(self, p=0.4, q=(55, 98)):
        self.p, self.q = p, q

    def __call__(self, img):
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=random.randint(*self.q))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomDownscale:
    """Down- then up-scaling: mimics low-resolution / re-encoded video frames (robustness to real-world video)."""
    def __init__(self, p=0.25, min_scale=0.45):
        self.p, self.min_scale = p, min_scale

    def __call__(self, img):
        if random.random() > self.p:
            return img
        w, h = img.size
        s = random.uniform(self.min_scale, 0.9)
        small = img.resize((max(32, int(w * s)), max(32, int(h * s))), random.choice([Image.BILINEAR, Image.BICUBIC, Image.LANCZOS]))
        return small.resize((w, h), random.choice([Image.BILINEAR, Image.BICUBIC]))


class RandomDegrade:
    """Applied to EVERY class. Pushes sharp images (e.g. real photos / AI portraits) toward low-quality video-frame statistics
    so resolution, sharpness and JPEG level cannot be used as a shortcut to tell the classes apart."""
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        w, h = img.size
        s = random.uniform(0.35, 0.8)
        img = img.resize((max(32, int(w * s)), max(32, int(h * s))), random.choice([Image.BILINEAR, Image.BICUBIC, Image.LANCZOS]))
        img = img.resize((w, h), random.choice([Image.BILINEAR, Image.BICUBIC]))
        if random.random() < 0.5:
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.5)))
        if random.random() < 0.7:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=random.randint(25, 75))
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        return img


class AddGaussianNoise:
    """Sensor / compression noise on the [0,1] tensor."""
    def __init__(self, p=0.2, max_sigma=0.03):
        self.p, self.max_sigma = p, max_sigma

    def __call__(self, x):
        if random.random() > self.p:
            return x
        return (x + torch.randn_like(x) * random.uniform(0.003, self.max_sigma)).clamp(0, 1)


class ModelEMA:
    """Exponential moving average of the weights - smoother, usually better-generalising than the raw last step."""
    def __init__(self, model, decay=0.995):
        self.module = copy.deepcopy(model).eval()      # create BEFORE the first forward pass (no cached graph tensors)
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))      # warm start
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


class FaceDataset(Dataset):
    def __init__(self, root, split, tf):
        self.tf = tf
        self.samples = [(p, i) for i, c in enumerate(CLASSES)
                        for p in sorted((Path(root) / split / c).glob("*")) if p.suffix.lower() in IMAGE_EXT]
        if not self.samples:
            raise SystemExit(f"No images found in {Path(root) / split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        return self.tf(Image.open(p).convert("RGB")), y


def make_tf(train: bool, degrade_p: float = 0.5):
    norm = [T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor()] + norm)
    return T.Compose([
        T.Resize((IMG_SIZE + 16, IMG_SIZE + 16)),
        T.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0), ratio=(0.92, 1.08)),   # alignment / margin jitter
        T.RandomHorizontalFlip(),
        T.RandomApply([T.RandomRotation(8)], p=0.3),
        T.RandomApply([T.ColorJitter(0.25, 0.25, 0.25, 0.03)], p=0.5),
        T.RandomApply([T.GaussianBlur(3, (0.1, 1.5))], p=0.2),
        RandomDegrade(degrade_p), RandomJPEG(0.3),
        T.ToTensor(), AddGaussianNoise(0.2)] + norm + [T.RandomErasing(p=0.15, scale=(0.02, 0.10), value=0)])


def run_epoch(model, loader, crit, device, opt=None, scaler=None, amp=False, sched=None, ema=None):
    train = opt is not None
    model.train(train)                       # for EMA runs `model` is the live model; evaluation uses the EMA copy
    loss_sum, ys, ps = 0.0, [], []
    for x, y in tqdm(loader, leave=False, desc="train" if train else "eval"):
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.set_grad_enabled(train):
            with torch.autocast(device_type="cuda" if amp else "cpu", enabled=amp):
                out = model(x)
                loss = crit(out, y)
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            if sched is not None:
                sched.step()
            if ema is not None:
                ema.update(model)
        loss_sum += loss.item() * x.size(0)
        ys += y.tolist()
        ps += out.argmax(1).tolist()
    n = len(ys)
    return loss_sum / n, float(np.mean(np.array(ys) == np.array(ps))), f1_score(ys, ps, average="macro"), ys, ps


def set_backbone_trainable(model, flag):
    for p in model.backbone.parameters():
        p.requires_grad = flag


def plot_cm(cm, path):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="YlOrRd")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=20)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Test confusion matrix")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    nw = 0 if os.name == "nt" else a.workers
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print(f"device={device} backbone={a.backbone} ema={not a.no_ema}")

    tr, va, te = (FaceDataset(a.data, s, make_tf(s == "train", a.degrade_p)) for s in ("train", "val", "test"))
    counts = np.bincount([y for _, y in tr.samples], minlength=len(CLASSES))
    print("train class counts:", dict(zip(CLASSES, counts.tolist())))
    weights = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    mk = lambda ds, sh: DataLoader(ds, a.batch_size, shuffle=sh, num_workers=nw, pin_memory=amp, drop_last=sh)
    dl_tr, dl_va, dl_te = mk(tr, True), mk(va, False), mk(te, False)

    model = DeepfakeNet(a.backbone, pretrained=not a.no_pretrained).to(device)
    ema = None if a.no_ema else ModelEMA(model, a.ema_decay)
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": a.lr},
                             {"params": list(model.artifact.parameters()) + list(model.head.parameters()), "lr": a.lr * 5}],
                            weight_decay=1e-2)
    spe = max(1, len(dl_tr))
    total_steps, warm_steps = a.epochs * spe, spe          # 1 epoch linear warm-up, then cosine to 1% of peak
    lr_fn = lambda st: (st + 1) / warm_steps if st < warm_steps else \
        0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (st - warm_steps) / max(1, total_steps - warm_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    eval_model = ema.module if ema is not None else model

    hist, best, bad = [], -1.0, 0
    for ep in range(1, a.epochs + 1):
        set_backbone_trainable(model, ep > a.warmup)   # warm-up: only head + artifact branch learn
        tl, ta, tf1, *_ = run_epoch(model, dl_tr, crit, device, opt, scaler, amp, sched, ema)
        vl, vacc, vf1, *_ = run_epoch(eval_model, dl_va, crit, device, amp=amp)
        hist.append(dict(epoch=ep, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=vacc, val_f1=vf1))
        print(f"ep {ep:02d} | train loss {tl:.4f} acc {ta:.3f} | val loss {vl:.4f} acc {vacc:.3f} f1 {vf1:.3f}")
        if vf1 > best:
            best, bad = vf1, 0
            torch.save({"state_dict": eval_model.state_dict(), "backbone": a.backbone, "classes": CLASSES,
                        "img_size": IMG_SIZE, "val_f1": vf1}, out / "deepfake_best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping"); break

    ck = torch.load(out / "deepfake_best.pt", map_location=device, weights_only=True)
    eval_model.load_state_dict(ck["state_dict"])
    _, tacc, tf1, ys, ps = run_epoch(eval_model, dl_te, crit, device, amp=amp)
    print(f"\nTEST acc {tacc:.4f}  macro-F1 {tf1:.4f}   (no TTA)")
    lt, yt = collect_logits(eval_model, dl_te, device, tta=True)
    tta_pred = lt.argmax(1).numpy()
    tta_acc, tta_f1 = float((tta_pred == yt.numpy()).mean()), f1_score(yt.numpy(), tta_pred, average="macro")
    print(f"TEST acc {tta_acc:.4f}  macro-F1 {tta_f1:.4f}   (with flip TTA)\n")
    print(classification_report(ys, ps, target_names=CLASSES, digits=4, zero_division=0))

    # temperature calibration on the validation set -> stored in the checkpoint, used by the app
    lv, yv = collect_logits(eval_model, dl_va, device)
    temp = fit_temperature(lv, yv)
    ece_b = expected_calibration_error(torch.softmax(lv, 1), yv)
    ece_a = expected_calibration_error(torch.softmax(lv / temp, 1), yv)
    print(f"calibration: T={temp:.3f}  val ECE {ece_b:.4f} -> {ece_a:.4f}")
    ck.update(temperature=temp, test_acc=tacc, test_macro_f1=tf1, test_acc_tta=tta_acc, test_macro_f1_tta=float(tta_f1))
    torch.save(ck, out / "deepfake_best.pt")

    plot_cm(confusion_matrix(ys, ps, labels=range(len(CLASSES))), out / "confusion_matrix.png")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot([h["train_loss"] for h in hist], label="train"); ax[0].plot([h["val_loss"] for h in hist], label="val")
    ax[0].set_title("loss"); ax[0].legend()
    ax[1].plot([h["val_acc"] for h in hist], label="val acc"); ax[1].plot([h["val_f1"] for h in hist], label="val F1")
    ax[1].set_title("validation"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out / "training_curves.png", dpi=140); plt.close(fig)
    json.dump({"test_acc": tacc, "test_macro_f1": tf1, "test_acc_tta": tta_acc, "test_macro_f1_tta": float(tta_f1),
               "temperature": temp, "val_ece_before": ece_b, "val_ece_after": ece_a,
               "history": hist, "backbone": a.backbone}, open(out / "metrics.json", "w"), indent=2)
    print("saved ->", out / "deepfake_best.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--backbone", default="efficientnet_b0", choices=list(BACKBONES))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=2, help="epochs with frozen backbone")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--degrade-p", type=float, default=0.6,
                    help="probability of the quality-equalising degradation (blur/low-res/JPEG) applied to ALL classes")
    ap.add_argument("--no-ema", action="store_true", help="disable exponential moving average of weights")
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--no-pretrained", action="store_true", help="skip ImageNet weights download (smoke tests)")
    ap.add_argument("--out", default="models")
    main(ap.parse_args())
