"""Shared helpers: device, visualisation, pixel-level forensic maps, HUD drawing."""
from __future__ import annotations
import cv2
import numpy as np


def get_device() -> str:
    import torch                      # lazy: keeps this module importable without PyTorch
    return "cuda" if torch.cuda.is_available() else "cpu"


def hex_to_bgr(h: str):
    h = h.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


def _inferno(gray01: np.ndarray) -> np.ndarray:
    m = cv2.applyColorMap((np.clip(gray01, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return np.ascontiguousarray(m[:, :, ::-1])  # -> RGB


def overlay_heatmap(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    heat = cv2.resize(_inferno(cam), (rgb.shape[1], rgb.shape[0]))
    return cv2.addWeighted(rgb, 1 - alpha, heat, alpha, 0)


def noise_residual(rgb: np.ndarray) -> np.ndarray:
    """Amplified high-pass residual: exposes pixel-level noise inconsistencies / blending seams."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    res = np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.2))
    return _inferno(res / (np.percentile(res, 99) + 1e-6))


def ela_map(rgb: np.ndarray, quality: int = 90) -> np.ndarray:
    """Error-level analysis: re-compression residual (edited regions respond differently)."""
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    re = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    d = cv2.absdiff(bgr, re).astype(np.float32).max(2)
    return _inferno(d / (np.percentile(d, 99.5) + 1e-6))


def fit_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    s = max_side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- HUD drawing (OpenCV)
def draw_corner_box(img, box, color, t=2):
    x1, y1, x2, y2 = [int(v) for v in box]
    L = max(12, int(min(x2 - x1, y2 - y1) * 0.22))
    for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * L, cy), color, t, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * L), color, t, cv2.LINE_AA)


def draw_scanline(img, phase: float, color=(71, 194, 255), trail=46):
    h = img.shape[0]
    y = int(phase * (h - 1))
    col = np.array(color, np.float32)
    for k in range(trail):
        yy = y - k
        if 0 <= yy < h:
            a = (1 - k / trail) ** 2 * 0.40
            img[yy] = (img[yy] * (1 - a) + col * a).astype(np.uint8)
    cv2.line(img, (0, y), (img.shape[1], y), color, 2, cv2.LINE_AA)


def draw_label(img, box, text, color):
    x1, y1 = int(box[0]), int(box[1])
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    y0 = max(0, y1 - th - 10)
    cv2.rectangle(img, (x1, y0), (x1 + tw + 10, y0 + th + 8), (10, 4, 8), -1)
    cv2.rectangle(img, (x1, y0), (x1 + tw + 10, y0 + th + 8), color, 1)
    cv2.putText(img, text, (x1 + 5, y0 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def draw_hud(frame_bgr, items, phase, fps, status="SCANNING"):
    out = frame_bgr.copy()
    draw_scanline(out, phase)
    for it in items:
        c = hex_to_bgr(it["color"])
        draw_corner_box(out, it["box"], c, 2)
        draw_label(out, it["box"], it["text"], c)
    cv2.putText(out, f"[ {status} ]  {fps:4.1f} FPS", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (71, 194, 255), 1, cv2.LINE_AA)
    return out


def annotate_faces(rgb: np.ndarray, items: list, max_side: int = 1600) -> np.ndarray:
    """Numbered, colour-coded boxes for every face of a (group) photo. items: [{"box", "text", "color"}] in `rgb` pixels.
    Drawn on a down-scaled copy so the output stays light; returns RGB."""
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    out = cv2.cvtColor(cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb.copy(),
                       cv2.COLOR_RGB2BGR)
    for it in items:
        c = hex_to_bgr(it["color"])
        b = [v * s for v in it["box"]]
        draw_corner_box(out, b, c, 2 if max(out.shape[:2]) < 1300 else 3)
        draw_label(out, b, it["text"], c)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
