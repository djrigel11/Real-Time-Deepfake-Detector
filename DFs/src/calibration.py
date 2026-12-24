"""Logit collection, temperature scaling and calibration error (used by train.py and evaluate.py)."""
from __future__ import annotations
import torch
import torch.nn as nn


@torch.inference_mode()
def collect_logits(model, loader, device, tta=False):
    """Run the model over a loader -> (logits (N,C), labels (N,)). tta=True averages logits of image + mirrored image."""
    model.eval()
    L, Y = [], []
    for x, y in loader:
        x = x.to(device)
        with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
            lo = model(x).float()
            if tta:
                lo = (lo + model(torch.flip(x, dims=[3])).float()) / 2
        L.append(lo.cpu())
        Y.append(y)
    return torch.cat(L), torch.cat(Y)


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Single scalar T minimising NLL of softmax(logits / T) on held-out data (does not change accuracy)."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)
    nll = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = nll(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(0.05, 20.0))


def expected_calibration_error(probs: torch.Tensor, y: torch.Tensor, bins: int = 15) -> float:
    conf, pred = probs.max(1)
    acc = (pred == y).float()
    edges = torch.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += float(m.float().mean()) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return ece
