"""CNN/ViT feature extractor + pixel-level artifact branch + Grad-CAM.

DeepfakeNet = timm backbone (EfficientNet / Xception / ResNet / ViT, ImageNet-pretrained, transfer learning)
            + ArtifactBranch (fixed SRM high-pass filter -> small CNN on the noise residual, i.e. pixel-level traces)
            -> fused MLP head -> {real, fake, ai_generated}
"""
from __future__ import annotations
import copy
import math

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.config import CLASSES, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD

BACKBONES = {
    "efficientnet_b0": "efficientnet_b0",
    "efficientnet_b3": "efficientnet_b3",
    "xception": "legacy_xception",
    "resnet50": "resnet50",
    "vit_small": "vit_small_patch16_224",
}

_SRM = torch.tensor([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                     [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], dtype=torch.float32) / 12.0


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class ArtifactBranch(nn.Module):
    """Fixed high-pass (SRM) residual -> small CNN. Captures pixel-level generation/blending noise."""

    def __init__(self, out=64):
        super().__init__()
        self.register_buffer("kernel", _SRM.view(1, 1, 5, 5).repeat(3, 1, 1, 1))
        self.net = nn.Sequential(_block(3, 32), _block(32, 64), _block(64, out),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.out = out

    def forward(self, x):
        return self.net(F.conv2d(x, self.kernel, padding=2, groups=3).clamp(-3, 3))


class DeepfakeNet(nn.Module):
    def __init__(self, backbone="efficientnet_b0", num_classes=len(CLASSES), pretrained=True, drop=0.3):
        super().__init__()
        self.backbone_name = backbone
        self.backbone = timm.create_model(BACKBONES.get(backbone, backbone), pretrained=pretrained, num_classes=0)
        self.artifact = ArtifactBranch()
        d = self.backbone.num_features
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d + self.artifact.out, 256), nn.GELU(),
                                  nn.Dropout(drop), nn.Linear(256, num_classes))
        self._fmap = None  # last feature map (for Grad-CAM)

    @staticmethod
    def _pool(f):
        return f.mean((2, 3)) if f.ndim == 4 else f[:, 1:].mean(1)   # ViT: mean of patch tokens

    def forward(self, x):
        f = self.backbone.forward_features(x)
        self._fmap = f
        return self.head(torch.cat([self._pool(f), self.artifact(x)], 1))


# ------------------------------------------------------------------------------ Grad-CAM
class GradCAM:
    """Gradient-weighted class activation maps on the backbone's last feature map (CNN or ViT tokens)."""

    def __init__(self, model: DeepfakeNet):
        self.model = model

    def __call__(self, x: torch.Tensor, class_idx=None) -> np.ndarray:
        self.model.eval()
        x = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(x)
            f = self.model._fmap
            f.retain_grad()
            idx = logits.argmax(1) if class_idx is None else torch.full((x.size(0),), class_idx, device=x.device)
            score = logits[torch.arange(x.size(0)), idx].sum()
            self.model.zero_grad(set_to_none=True)
            score.backward()
        g, a = f.grad.detach(), f.detach()
        if a.ndim == 3:   # ViT tokens -> grid
            n = int(math.sqrt(a.size(1) - 1))
            g = g[:, 1:].transpose(1, 2).reshape(a.size(0), -1, n, n)
            a = a[:, 1:].transpose(1, 2).reshape(a.size(0), -1, n, n)
        cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1)).cpu().numpy()
        out = []
        for c in cam:
            c = cv2.resize(c, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
            c = c - c.min()
            out.append(c / (c.max() + 1e-8))
        return np.stack(out)


# ------------------------------------------------------------------------------ utils
_MEAN_T = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
_STD_T = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)


def to_tensor(rgb_list, device=None) -> torch.Tensor:
    """List of RGB uint8 HxWx3 -> normalised float tensor (N,3,224,224).
    The uint8 batch is moved to `device` first and normalised there (4x less host->GPU traffic than float32)."""
    arr = np.stack([cv2.resize(a, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
                    if a.shape[:2] != (IMG_SIZE, IMG_SIZE) else a for a in rgb_list])
    x = torch.from_numpy(arr).permute(0, 3, 1, 2)
    if device is not None:
        x = x.to(device, non_blocking=True)
    x = x.float().div_(255.0)
    return ((x - _MEAN_T.to(x.device)) / _STD_T.to(x.device)).contiguous()


def tta_views(x: torch.Tensor, level: int = 1):
    """Test-time-augmentation views of a batch. 0: original | 1: + mirror | 2: + centre zoom (and its mirror)."""
    if level <= 0:
        return [x]
    views = [x, torch.flip(x, dims=[3])]
    if level >= 2:
        m = IMG_SIZE // 16
        z = F.interpolate(x[:, :, m:-m, m:-m], size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        views += [z, torch.flip(z, dims=[3])]
    return views


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    model = DeepfakeNet(ck["backbone"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).eval()
    if str(device).startswith("cuda"):
        model = model.to(memory_format=torch.channels_last)
    return model, ck


def quantize_dynamic_cpu(model: nn.Module) -> nn.Module:
    """int8 dynamic quantisation of Linear layers (CPU only) - smaller/faster head, used for live mode."""
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).cpu().eval(), {nn.Linear}, dtype=torch.qint8)


@torch.inference_mode()
def warmup(model: nn.Module, device="cpu", batch_sizes=(1, 2)) -> None:
    """Dummy forward passes so the first real request does not pay allocator / kernel-autotune / lazy-init costs."""
    dummy = [np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8)]
    for n in batch_sizes:
        model(to_tensor(dummy * n, device))
