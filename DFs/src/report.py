"""Exportable analysis reports (no PyTorch / Streamlit needed - works on any AnalysisResult-like object).

    build_html_report(res, filename="photo.jpg")  -> one self-contained .html (images embedded, prints cleanly to PDF)
    results_csv(res)                              -> CSV: one row per face (image) or per person (video)

The HTML is dark red/gold like the app on screen, and switches to a clean white layout when printed (Ctrl+P -> Save as PDF).
Every user-controlled string (file names, reasons, metadata) is HTML-escaped.
"""
from __future__ import annotations
import base64
import csv
import html
import io
import time

import cv2
import numpy as np

from utils.config import CLASSES, COLORS, DISPLAY

VISUAL_TITLES = {"face": "Analysed face", "gradcam": "Grad-CAM attention", "residual": "Noise residual (SRM-like)",
                 "ela": "Error-level analysis", "forensic": "Pixel-forensic map", "tamper": "Provenance tamper map"}


def data_uri(rgb, max_side: int = 480, quality: int = 86) -> str:
    """RGB array -> base64 JPEG data URI (empty string for None / unreadable input)."""
    try:
        a = np.asarray(rgb)
        if a.ndim == 2:
            a = np.stack([a] * 3, -1)
        if a.dtype != np.uint8:
            a = np.clip(a * (255.0 if a.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        h, w = a.shape[:2]
        k = max_side / max(h, w)
        if k < 1:
            a = cv2.resize(a, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""
    except Exception:
        return ""


def _safe(x):
    """Neutralise spreadsheet formula injection (a file called '=HYPERLINK(...)' must not run when the CSV is opened in Excel)."""
    if isinstance(x, str) and x[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + x
    return x


def _e(x) -> str:
    return html.escape(str(x), quote=True)


def _color(label: str) -> str:
    return COLORS.get(label, "#8a8a99")


def _name(label: str) -> str:
    return DISPLAY.get(label, str(label).upper())


def _bars(probs) -> str:
    if not probs:
        return ""
    out = []
    for c in CLASSES:
        v = float(probs.get(c, 0.0) or 0.0)
        out.append(f'<div class="b"><span>{_e(DISPLAY[c])}</span><b>{v:.1%}</b>'
                   f'<i><u style="width:{max(0.0, min(v, 1.0)) * 100:.1f}%;background:{COLORS[c]}"></u></i></div>')
    return "".join(out)


def _fig(rgb, caption, max_side=360) -> str:
    uri = data_uri(rgb, max_side)
    return f'<figure><img src="{uri}" alt="{_e(caption)}"><figcaption>{_e(caption)}</figcaption></figure>' if uri else ""


def _kv(d: dict) -> str:
    rows = "".join(f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in d.items())
    return f"<table class='kv'>{rows}</table>" if rows else ""


def _face_rows(res) -> list:
    """Normalised per-face / per-person rows shared by the HTML table and the CSV."""
    rows = []
    for t in (getattr(res, "tracks", None) or []):
        rows.append({"id": f"person {t.get('id')}", "verdict": t.get("verdict", ""), "label": t.get("label", ""),
                     "confidence": t.get("confidence", 0.0), "detail": t.get("detail") or t.get("reason", ""),
                     "frames": t.get("frames_analysed", ""), "agreement": t.get("agreement", ""),
                     "seen": f"{t.get('first_seen_s', '')}-{t.get('last_seen_s', '')} s", "basis": t.get("basis", ""),
                     "probs": t.get("probabilities")})
    if not rows:
        for f in (getattr(res, "faces", None) or []):
            q = getattr(f, "quality", None) or {}
            rows.append({"id": f"face #{getattr(f, 'idx', '')}", "verdict": _name(f.label), "label": f.label,
                         "confidence": getattr(f, "confidence", 0.0), "frames": "", "agreement": "", "seen": "",
                         "detail": getattr(f, "detail", "") or getattr(f, "reject_reason", "") or q.get("text", ""),
                         "basis": getattr(f, "basis", ""), "probs": getattr(f, "probs", None),
                         "size": q.get("face_px", "")})
    return rows


def results_csv(res) -> str:
    buf = io.StringIO()
    cols = ["subject", "verdict", "confidence", "P_real", "P_fake", "P_ai_generated", "frames_analysed", "frame_agreement", "seen",
            "basis", "detail"]
    w = csv.writer(buf)
    w.writerow(["file_verdict", _name(res.verdict), f"{res.confidence:.4f}"])
    w.writerow([])
    w.writerow(cols)
    for r in _face_rows(res):
        p = r.get("probs") or {}
        w.writerow([_safe(v) for v in (r["id"], _name(r["label"]) if r["label"] else r["verdict"], f"{float(r['confidence'] or 0):.4f}",
                    *[f"{float(p.get(c, 0.0) or 0):.4f}" if p else "" for c in CLASSES], r["frames"], r["agreement"], r["seen"],
                    r["basis"], r["detail"])])
    return buf.getvalue()


CSS = """
:root{--bg:#10040a;--card:#1b0710;--fg:#f6e7c1;--gold:#ffc247;--mut:#bfae85;--line:rgba(255,194,71,.35)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 'Segoe UI',Roboto,Arial,sans-serif}
.wrap{max-width:1000px;margin:0 auto;padding:28px 20px 50px}
h1{font:800 22px 'Segoe UI',Arial;letter-spacing:.12em;color:var(--gold);margin:0 0 2px}h2{font-size:14px;letter-spacing:.14em;color:var(--gold);margin:26px 0 10px;text-transform:uppercase}
.sub{color:var(--mut);font-size:13px}
.hero{border:1px solid var(--vc);border-radius:14px;padding:18px 22px;margin:18px 0;background:linear-gradient(135deg,rgba(255,42,61,.10),rgba(255,194,71,.05));box-shadow:0 0 24px color-mix(in srgb,var(--vc) 30%,transparent)}
.v{font:800 34px 'Segoe UI',Arial;letter-spacing:.1em;color:var(--vc)}.conf{color:var(--mut);margin-top:2px}
.reason{margin-top:10px}
.b{display:grid;grid-template-columns:130px 62px 1fr;gap:8px;align-items:center;margin:4px 0;font-size:13px}.b i{height:9px;border-radius:6px;background:rgba(255,255,255,.1);overflow:hidden}.b u{display:block;height:100%;border-radius:6px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}
figure{margin:0;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--card)}figure img{display:block;width:100%;height:auto}figcaption{padding:6px 10px;font-size:12px;color:var(--mut)}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{color:var(--gold);font-weight:600}
.kv th{width:210px;color:var(--mut);font-weight:500}
.tag{display:inline-block;padding:1px 9px;border-radius:999px;border:1px solid var(--c);color:var(--c);font-weight:600;font-size:12px;white-space:nowrap}
.note{margin-top:30px;padding:12px 14px;border:1px dashed var(--line);border-radius:10px;color:var(--mut);font-size:12.5px}
@media print{:root{--bg:#fff;--card:#fff;--fg:#111;--gold:#7a4b00;--mut:#555;--line:#bbb}.hero{box-shadow:none;background:#fafafa}.b i{background:#e4e4e4}}
"""


def build_html_report(res, filename: str | None = None, title: str = "Deepfake Analysis Report") -> str:
    """A single self-contained HTML document for one AnalysisResult (image or video)."""
    vc = _color(res.verdict)
    ex = getattr(res, "extras", None) or {}
    meta = getattr(res, "meta", None) or {}
    conf = f'<div class="conf">CONFIDENCE {float(res.confidence):.1%}</div>' if getattr(res, "confidence", 0) else ""
    parts = [f'<h1>{_e(title)}</h1><div class="sub">{_e(filename or "uploaded file")} &middot; {_e(res.kind)} analysis &middot; '
             f'generated {_e(time.strftime("%Y-%m-%d %H:%M"))}</div>',
             f'<div class="hero" style="--vc:{vc}"><div class="v">{_e(_name(res.verdict))}</div>{conf}'
             f'<div class="reason">{_e(res.reason)}</div><div style="margin-top:12px">{_bars(getattr(res, "probs", None))}</div></div>']

    if ex.get("annotated") is not None:
        parts.append("<h2>Every face found &middot; numbered</h2><div class='grid' style='grid-template-columns:1fr'>"
                     + _fig(ex["annotated"], "Detected faces with their individual verdicts", 900) + "</div>")

    rows = _face_rows(res)
    if rows:
        body = "".join(
            f'<tr><td>{_e(r["id"])}</td><td><span class="tag" style="--c:{_color(r["label"])}">{_e(_name(r["label"]) if r["label"] else r["verdict"])}</span></td>'
            f'<td>{float(r["confidence"] or 0):.0%}</td><td>{_e(r["detail"])}</td></tr>' for r in rows)
        parts.append("<h2>Per-subject verdicts</h2><table><tr><th>Subject</th><th>Verdict</th><th>Conf.</th><th>Why</th></tr>" + body + "</table>")

    cards = ex.get("face_cards") or []
    if cards:
        figs = ""
        for c in cards[:24]:
            lab = f'#{c.get("idx")} {_name(c.get("label", ""))}'
            figs += _fig(c.get("crop"), lab, 220) + (_fig(c["gradcam"], f'#{c.get("idx")} Grad-CAM', 220) if c.get("gradcam") is not None else "")
        parts.append(f"<h2>Face evidence</h2><div class='grid'>{figs}</div>")

    vis = getattr(res, "visuals", None) or {}
    figs = "".join(_fig(vis[k], VISUAL_TITLES[k]) for k in VISUAL_TITLES if k in vis and vis[k] is not None)
    if figs:
        parts.append(f"<h2>Forensic evidence</h2><div class='grid'>{figs}</div>")

    if ex.get("gallery"):
        figs = ""
        for g in ex["gallery"][:8]:
            top = max(g["probs"], key=g["probs"].get)
            figs += _fig(g.get("face"), f't = {g.get("t")} s &middot; {_name(top)} {g["probs"][top]:.0%}'.replace("&middot;", "-"), 220)
            if g.get("gradcam") is not None:
                figs += _fig(g["gradcam"], "Grad-CAM", 220)
        parts.append(f"<h2>Most representative frames</h2><div class='grid'>{figs}</div>")

    wm = getattr(res, "watermark", None)
    info = {str(k): v for k, v in meta.items()}
    if wm is not None:
        info["watermark / provenance"] = wm.summary()
    if info:
        parts.append("<h2>Scan details</h2>" + _kv(info))

    parts.append('<div class="note"><b>How to read this report.</b> The detector abstains instead of guessing: <i>INCONCLUSIVE</i> means the evidence '
                 'is too weak or conflicting, <i>FACE NOT RECOGNISABLE</i> means the face carried insufficient facial data (too small / blurry / dark / compressed for a safe verdict. '
                 'No detector is 100% accurate - treat this as decision support, not proof.</div>')
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{_e(title)} - {_e(filename or "file")}</title><style>{CSS}</style></head><body><div class="wrap">'
            + "".join(parts) + "</div></body></html>")
