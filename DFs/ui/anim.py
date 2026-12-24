"""Animated result components: pure HTML + CSS + inline SVG (no JavaScript, no extra packages).

Nothing here delays the analysis: the work finishes first, then the result *plays in* (verdict letters drop in, the ring
gauge sweeps, the confidence counts up, probability bars fill, the reason fades in word by word, Grad-CAM wipes over the
face, chart lines draw themselves). A `static=True` render (used on Streamlit reruns, e.g. after pressing a download
button) shows the same card with no animation, so the sequence plays exactly once per result.

IMPORTANT: Streamlit renders `st.markdown(html, unsafe_allow_html=True)` through a Markdown parser: blank lines or lines
indented by 4+ spaces would turn into code blocks, so every snippet goes through flat() (single line, no indentation).
"""
from __future__ import annotations
import base64
import html as _html
import math
import re

import cv2
import numpy as np

from utils.config import CLASSES, COLORS, DISPLAY

esc = _html.escape


def flat(s: str) -> str:
    return re.sub(r"\s*\n\s*", "", s).strip()


def data_uri(rgb: np.ndarray, quality: int = 86, max_side: int | None = None, png: bool = False) -> str:
    """RGB uint8 array -> data: URI (lets us animate the picture with CSS)."""
    if max_side and max(rgb.shape[:2]) > max_side:
        s = max_side / max(rgb.shape[:2])
        rgb = cv2.resize(rgb, (int(rgb.shape[1] * s), int(rgb.shape[0] * s)), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png" if png else ".jpg", bgr, [] if png else [cv2.IMWRITE_JPEG_QUALITY, quality])
    return f"data:image/{'png' if png else 'jpeg'};base64," + base64.b64encode(buf.tobytes()).decode()


# ============================================================================ CSS
ANIM_CSS = """
<style>
@property --n{syntax:'<integer>';initial-value:0;inherits:false}
@keyframes rv{from{opacity:0;transform:translateY(14px) scale(.985)}to{opacity:1;transform:none}}
@keyframes fadein{from{opacity:0}to{opacity:1}}
@keyframes drop{0%{opacity:0;transform:translateY(-30px) scale(1.5);filter:blur(6px)}60%{opacity:1;transform:translateY(3px) scale(1);filter:blur(0)}100%{opacity:1;transform:none}}
@keyframes glitch{0%,100%{transform:none;clip-path:none}92%{transform:translateX(-3px);clip-path:inset(20% 0 55% 0)}94%{transform:translateX(3px);clip-path:inset(55% 0 15% 0)}96%{transform:none;clip-path:none}}
@keyframes cnt{from{--n:0}to{--n:var(--to)}}
@keyframes ring{from{stroke-dashoffset:var(--c)}to{stroke-dashoffset:var(--off)}}
@keyframes grow{from{width:0}to{width:var(--w)}}
@keyframes wipe{from{clip-path:inset(0 100% 0 0)}to{clip-path:inset(0 0 0 0)}}
@keyframes wipeline{from{left:0;opacity:1}90%{opacity:1}to{left:100%;opacity:0}}
@keyframes draw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}
@keyframes pop{0%{opacity:0;transform:scale(0)}70%{transform:scale(1.35)}100%{opacity:1;transform:scale(1)}}
@keyframes sweepdown{from{top:-6%}to{top:106%}}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes blink{50%{opacity:.35}}
@keyframes haloflash{0%{box-shadow:0 0 0 0 var(--vc)}40%{box-shadow:0 0 46px 6px var(--vc)}100%{box-shadow:0 0 18px 0 transparent}}
.rv{animation:rv .6s cubic-bezier(.2,.8,.2,1) var(--d,0s) both}
.fx-card{position:relative;border:1px solid var(--vc);border-radius:16px;padding:1.1rem 1.3rem;overflow:hidden;
  background:linear-gradient(135deg,rgba(255,42,61,.08),rgba(255,194,71,.05));animation:rv .5s ease both,haloflash 1.4s ease .2s both;
  box-shadow:0 0 18px color-mix(in srgb,var(--vc) 35%,transparent)}
.fx-card::after{content:"";position:absolute;left:0;right:0;height:60px;top:-60px;pointer-events:none;
  background:linear-gradient(180deg,transparent,color-mix(in srgb,var(--vc) 35%,transparent));border-bottom:2px solid var(--vc);animation:sweepdown 1.1s ease-out .1s 1 both}
.fx-row{display:flex;gap:1.4rem;align-items:center;flex-wrap:wrap}
.fx-ring{position:relative;width:150px;height:150px;flex:0 0 150px}
.fx-ring svg{transform:rotate(-90deg);width:100%;height:100%}
.fx-ring .trk{stroke:rgba(255,255,255,.09)}
.fx-ring .arc{stroke:var(--vc);stroke-linecap:round;filter:drop-shadow(0 0 6px var(--vc));stroke-dasharray:var(--c);stroke-dashoffset:var(--off);animation:ring 1.3s cubic-bezier(.2,.8,.2,1) .35s both}
.fx-ring .num{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;font-family:'Orbitron',sans-serif}
.fx-ring .count{font-size:2rem;font-weight:800;color:var(--vc);counter-reset:n var(--n);animation:cnt 1.3s cubic-bezier(.2,.8,.2,1) .35s both}
.fx-ring .count::after{content:counter(n) "%"}
.fx-ring small{font-size:.62rem;letter-spacing:.2em;opacity:.7}
.fx-main{flex:1;min-width:230px}
.fx-verdict{font-family:'Orbitron',sans-serif;font-weight:800;letter-spacing:.1em;font-size:clamp(1.5rem,4.6vw,2.7rem);color:var(--vc);
  text-shadow:0 0 14px var(--vc),0 0 38px var(--vc);line-height:1.15;animation:glitch 5s steps(1) 2.4s infinite}
.fx-verdict span{display:inline-block;animation:drop .55s cubic-bezier(.2,.9,.3,1.2) calc(.15s + var(--i)*55ms) both;white-space:pre}
.fx-reason{margin-top:.55rem;font-size:1.05rem;line-height:1.4}
.fx-reason span{animation:fadein .35s ease calc(1.05s + var(--i)*28ms) both}
.fx-bars{margin-top:.9rem}
.fx-bar{margin:.25rem 0 .45rem}
.fx-bar>div:first-child{display:flex;justify-content:space-between;font-size:.9rem}
.fx-bar .trk{height:11px;border-radius:8px;background:rgba(255,255,255,.08);overflow:hidden}
.fx-bar .fill{height:100%;border-radius:8px;width:var(--w);box-shadow:0 0 10px currentColor;animation:grow 1s cubic-bezier(.2,.8,.2,1) calc(.7s + var(--i)*.12s) both}
.fx-chips{margin-top:.6rem}
.fx-chip{display:inline-block;padding:2px 10px;border:1px solid rgba(255,194,71,.45);border-radius:999px;margin:2px 5px 2px 0;font-size:.82rem;animation:pop .4s ease calc(1.3s + var(--i)*80ms) both}
.fx-ev{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.9rem;margin:.6rem 0 1rem}
.fx-fig{margin:0;animation:rv .6s ease var(--d,1.2s) both}
.fx-fig figcaption{font-size:.82rem;opacity:.85;margin-top:.3rem;text-align:center}
.fx-img{position:relative;border-radius:12px;overflow:hidden;border:1px solid rgba(255,194,71,.35);line-height:0}
.fx-img img{width:100%;height:auto;display:block;border-radius:0!important;border:0!important}
.fx-img .top{position:absolute;inset:0;animation:wipe 1.1s cubic-bezier(.4,0,.2,1) calc(var(--d,1.2s) + .25s) both}
.fx-img .beam{position:absolute;top:0;bottom:0;width:3px;background:#ffc247;box-shadow:0 0 14px 4px rgba(255,194,71,.8);animation:wipeline 1.1s cubic-bezier(.4,0,.2,1) calc(var(--d,1.2s) + .25s) both;pointer-events:none}
.fx-sec{font-family:'Orbitron',sans-serif;letter-spacing:.12em;color:#ffc247;font-size:1.02rem;margin:1.1rem 0 .3rem;animation:rv .5s ease var(--d,.9s) both}
.fx-chart{border:1px solid rgba(255,194,71,.3);border-radius:14px;padding:.6rem .8rem .3rem;background:rgba(255,255,255,.02);animation:rv .6s ease var(--d,1.4s) both}
.fx-chart svg{width:100%;height:auto;display:block;overflow:visible}
.fx-chart .ln{fill:none;stroke-width:2.4;stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:1;stroke-dashoffset:0;animation:draw 1.6s cubic-bezier(.4,0,.2,1) calc(var(--d,1.4s) + .2s) both}
.fx-chart .area{animation:fadein 1s ease calc(var(--d,1.4s) + 1.2s) both}
.fx-chart .dot{transform-box:fill-box;transform-origin:center;animation:pop .35s ease calc(var(--d,1.4s) + .4s + var(--i)*28ms) both}
.fx-legend{display:flex;flex-wrap:wrap;gap:.2rem .9rem;font-size:.82rem;padding:.1rem .2rem .4rem}
.fx-legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;box-shadow:0 0 8px currentColor}
.fx-people{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:.9rem}
.fx-person{border:1px solid var(--vc);border-radius:14px;padding:.8rem;background:rgba(255,255,255,.025);animation:rv .6s ease var(--d,1s) both}
.fx-person .hd{display:flex;gap:.8rem;align-items:center;margin-bottom:.4rem}
.fx-person .hd img{width:74px;height:74px;border-radius:12px;object-fit:cover;border:1px solid var(--vc)}
.fx-person .v{font-family:'Orbitron',sans-serif;color:var(--vc);font-weight:800;font-size:1.15rem;text-shadow:0 0 12px var(--vc)}
.fx-mini{font-size:.82rem;opacity:.85}
/* analysis-in-progress card */
.fx-scan{display:grid;grid-template-columns:minmax(150px,260px) 1fr;gap:1.2rem;align-items:center;border:1px solid rgba(255,194,71,.45);
  border-radius:16px;padding:1rem 1.2rem;background:linear-gradient(135deg,rgba(255,42,61,.10),rgba(255,194,71,.05));box-shadow:0 0 22px rgba(255,194,71,.18)}
.fx-scan .pic{position:relative;border-radius:12px;overflow:hidden;line-height:0;border:1px solid rgba(255,194,71,.5);min-height:120px;background:#12030a}
.fx-scan .pic img{width:100%;height:auto;filter:saturate(.6) contrast(1.1)}
.fx-scan .pic::after{content:"";position:absolute;left:0;right:0;height:42px;top:-42px;background:linear-gradient(180deg,transparent,rgba(255,194,71,.30),rgba(255,42,61,.6));border-bottom:2px solid #ffc247;box-shadow:0 6px 22px rgba(255,194,71,.7);animation:sweepdown 1.6s linear infinite}
.fx-scan .pic .cn{position:absolute;width:18px;height:18px;border:2px solid #ffc247}
.fx-scan .cn.a{left:6px;top:6px;border-right:0;border-bottom:0}.fx-scan .cn.b{right:6px;top:6px;border-left:0;border-bottom:0}
.fx-scan .cn.c{left:6px;bottom:6px;border-right:0;border-top:0}.fx-scan .cn.d{right:6px;bottom:6px;border-left:0;border-top:0}
.fx-scan h4{margin:0 0 .5rem;font-size:.95rem}
.fx-st{display:flex;align-items:center;gap:.6rem;padding:.18rem 0;font-size:.98rem;opacity:.45;transition:opacity .2s}
.fx-st.on,.fx-st.ok{opacity:1}
.fx-st .ic{width:18px;height:18px;border-radius:50%;border:2px solid rgba(255,194,71,.5);flex:0 0 18px;display:inline-flex;align-items:center;justify-content:center;font-size:.7rem}
.fx-st.on .ic{border-color:#ffc247 transparent #ff2a3d transparent;animation:spin .8s linear infinite}
.fx-st.ok .ic{background:#3dffb0;border-color:#3dffb0;color:#08130e;font-weight:800}
.fx-st.ok .ic::before{content:"✓"}
.fx-pb{height:6px;border-radius:6px;background:rgba(255,255,255,.1);margin-top:.7rem;overflow:hidden}
.fx-pb>div{height:100%;background:linear-gradient(90deg,#ff2a3d,#ffc247);box-shadow:0 0 10px #ffc247;transition:width .25s ease}
.fx-eta{font-size:.82rem;opacity:.75;margin-top:.35rem}
.static .fx-card,.static .fx-card::after,.static .fx-verdict,.static .fx-verdict span,.static .fx-reason span,.static .fx-bar .fill,.static .fx-chip,.static .fx-fig,
.static .fx-img .top,.static .fx-img .beam,.static .fx-sec,.static .fx-chart,.static .fx-chart .ln,.static .fx-chart .area,.static .fx-chart .dot,.static .fx-person,
.static .fx-ring .arc,.static .fx-ring .count,.static .rv{animation:none!important}
.static .fx-card::after,.static .fx-img .beam{display:none}
.static .fx-ring .count{--n:var(--to)}
@media (prefers-reduced-motion:reduce){.fx-card,.fx-card::after,.fx-verdict,.fx-verdict span,.fx-reason span,.fx-bar .fill,.fx-chip,.fx-fig,.fx-img .top,.fx-img .beam,
.fx-sec,.fx-chart,.fx-chart .ln,.fx-chart .area,.fx-chart .dot,.fx-person,.fx-ring .arc,.fx-ring .count,.rv{animation:none!important}
.fx-card::after,.fx-img .beam{display:none}.fx-ring .count{--n:var(--to)}}
@media (max-width:640px){.fx-scan{grid-template-columns:1fr}.fx-ring{width:120px;height:120px;flex-basis:120px}}
</style>
"""


# ============================================================================ building blocks
def _letters(text: str) -> str:
    return "".join(f'<span style="--i:{i}">{esc(c)}</span>' for i, c in enumerate(text))


def _words(text: str) -> str:
    return " ".join(f'<span style="--i:{i}">{esc(w)}</span>' for i, w in enumerate(text.split()))


def ring_html(conf: float, color: str, label: str = "CONFIDENCE") -> str:
    r = 62
    c = 2 * math.pi * r
    off = c * (1 - max(0.0, min(conf, 1.0)))
    return flat(f"""<div class="fx-ring" style="--c:{c:.1f};--off:{off:.1f};--to:{round(conf * 100)}">
      <svg viewBox="0 0 150 150"><circle class="trk" cx="75" cy="75" r="{r}" fill="none" stroke-width="11"/>
      <circle class="arc" cx="75" cy="75" r="{r}" fill="none" stroke-width="11"/></svg>
      <div class="num"><div class="count" aria-label="{conf:.0%}"></div><small>{label}</small></div></div>""")


def bars_html(probs: dict | None, base_delay: float = 0.0) -> str:
    if not probs:
        return ""
    out = ""
    for i, c in enumerate(CLASSES):
        v = float(probs.get(c, 0.0))
        out += (f'<div class="fx-bar" style="color:{COLORS[c]}"><div><span>{DISPLAY[c]}</span><b>{v:.1%}</b></div>'
                f'<div class="trk"><div class="fill" style="--w:{v * 100:.1f}%;--i:{i};background:{COLORS[c]}"></div></div></div>')
    return f'<div class="fx-bars">{out}</div>'


def hero_html(verdict: str, confidence: float, reason: str, probs: dict | None, chips: list | None = None,
              static: bool = False) -> str:
    color = COLORS.get(verdict, "#8a8a99")
    name = DISPLAY.get(verdict, verdict.upper())
    ring = ring_html(confidence, color) if confidence else ""
    chips_html = "".join(f'<span class="fx-chip" style="--i:{i}">{esc(str(c))}</span>' for i, c in enumerate(chips or []))
    return flat(f"""<div class="{'static' if static else ''}"><div class="fx-card" style="--vc:{color}"><div class="fx-row">{ring}
      <div class="fx-main"><div class="fx-verdict" aria-label="{esc(name)}">{_letters(name)}</div>
      <div class="fx-reason">{_words(reason)}</div>{bars_html(probs)}
      <div class="fx-chips">{chips_html}</div></div></div></div></div>""")


def figure_html(rgb, caption: str, delay: float = 1.2, overlay=None, png: bool = False) -> str:
    """Picture card. With `overlay` (e.g. Grad-CAM) the overlay wipes in over the base image with a scanning beam."""
    base = f'<img src="{data_uri(rgb, max_side=340, png=png)}" alt="{esc(caption)}"/>'
    top = beam = ""
    if overlay is not None:
        top = f'<div class="top"><img src="{data_uri(overlay, max_side=340)}" alt=""/></div>'
        beam = '<div class="beam"></div>'
    return (f'<figure class="fx-fig" style="--d:{delay:.2f}s"><div class="fx-img">{base}{top}{beam}</div>'
            f'<figcaption>{esc(caption)}</figcaption></figure>')


def evidence_html(visuals: dict, static: bool = False, names: dict | None = None, start: float = 1.2) -> str:
    names = names or {"face": "Aligned face (MTCNN)", "gradcam": "Grad-CAM heatmap", "residual": "Noise residual (SRM-like)",
                      "forensic": "Pixel-forensic map (noise / seam)", "ela": "Error-level analysis",
                      "tamper": "Watermark tamper map"}
    figs, i = "", 0
    for k, cap in names.items():
        if k not in visuals:
            continue
        v = visuals[k]
        if k == "gradcam" and "face" in visuals:           # heatmap wipes over the face it explains
            figs += figure_html(visuals["face"], cap, start + 0.18 * i, overlay=v)
        elif k == "face" and "gradcam" in visuals and "face" in names and "gradcam" in names:
            figs += figure_html(v, cap, start + 0.18 * i)
        else:
            figs += figure_html(v, cap, start + 0.18 * i)
        i += 1
    return flat(f'<div class="{"static" if static else ""}"><div class="fx-sec" style="--d:{start - .3:.2f}s">◢ PIXEL-LEVEL EVIDENCE</div>'
                f'<div class="fx-ev">{figs}</div></div>') if figs else ""


def section_html(title: str, delay: float = 1.0, static: bool = False) -> str:
    return flat(f'<div class="{"static" if static else ""}"><div class="fx-sec" style="--d:{delay:.2f}s">◢ {esc(title.upper())}</div></div>')


def chip_panel_html(title: str, body_html: str, static: bool = False, delay: float = 1.4) -> str:
    return flat(f'<div class="{"static" if static else ""}"><div class="holo rv" style="--d:{delay:.2f}s"><h4>{esc(title.upper())}</h4>{body_html}</div></div>')


# ----------------------------------------------------------------------------- charts
def line_chart_html(series: list, title: str = "", ymax: float = 1.0, ref: float | None = 0.5, static: bool = False,
                    delay: float = 1.4, xlabel: str = "time (s)", ylabel: str = "probability") -> str:
    """series: [{"label", "color", "x": [...], "y": [...]}]. Self-drawing SVG lines (stroke-dashoffset animation)."""
    W, H, L, R, T, B = 560, 190, 44, 12, 10, 34
    xs_all = [x for s in series for x in s["x"]]
    if not xs_all:
        return ""
    x0, x1 = min(xs_all), max(xs_all)
    if x1 - x0 < 1e-9:
        x0, x1 = x0 - 0.5, x1 + 0.5
    px = lambda x: L + (x - x0) / (x1 - x0) * (W - L - R)
    py = lambda y: T + (1 - min(max(y / ymax, 0), 1)) * (H - T - B)
    g = ""
    for frac in (0, 0.25, 0.5, 0.75, 1):
        y = T + (1 - frac) * (H - T - B)
        g += (f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ffc24722"/>'
              f'<text x="{L - 6}" y="{y + 3:.1f}" text-anchor="end" font-size="10" fill="#f6e7c1aa">{frac * ymax:.2g}</text>')
    for k in range(6):
        xv = x0 + (x1 - x0) * k / 5
        g += f'<text x="{px(xv):.1f}" y="{H - 16}" text-anchor="middle" font-size="10" fill="#f6e7c1aa">{xv:.1f}</text>'
    g += (f'<text x="{(L + W - R) / 2:.0f}" y="{H - 3}" text-anchor="middle" font-size="10" fill="#ffc247">{esc(xlabel)}</text>'
          f'<text transform="translate(11 {(T + H - B) / 2:.0f}) rotate(-90)" text-anchor="middle" font-size="10" fill="#ffc247">{esc(ylabel)}</text>')
    if ref is not None:
        g += f'<line x1="{L}" x2="{W - R}" y1="{py(ref):.1f}" y2="{py(ref):.1f}" stroke="#ffc247" stroke-opacity=".55" stroke-dasharray="5 4"/>'
    body = ""
    for s in series:
        pts = sorted(zip(s["x"], s["y"]))
        if not pts:
            continue
        d = " ".join(("M" if i == 0 else "L") + f"{px(x):.1f},{py(y):.1f}" for i, (x, y) in enumerate(pts))
        area = d + f" L{px(pts[-1][0]):.1f},{py(0):.1f} L{px(pts[0][0]):.1f},{py(0):.1f} Z"
        col = s["color"]
        body += (f'<path class="area" d="{area}" fill="{col}" fill-opacity=".10"/>'
                 f'<path class="ln" pathLength="1" d="{d}" stroke="{col}" style="filter:drop-shadow(0 0 4px {col})"/>')
        if len(pts) <= 70:
            body += "".join(f'<circle class="dot" style="--i:{i}" cx="{px(x):.1f}" cy="{py(y):.1f}" r="2.8" fill="{col}"/>'
                            for i, (x, y) in enumerate(pts))
    legend = "".join(f'<span style="color:{s["color"]}"><i style="background:{s["color"]}"></i>'
                     f'<span style="color:#f6e7c1">{esc(s["label"])}</span></span>' for s in series)
    return flat(f'<div class="{"static" if static else ""}"><div class="fx-chart" style="--d:{delay:.2f}s">'
                f'<div class="fx-legend">{legend}</div><svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">{g}{body}</svg></div></div>')


# ----------------------------------------------------------------------------- analysis-in-progress card
def scanning_pic_html(rgb: np.ndarray | None, caption: str = "SCANNING") -> str:
    """Static picture block with a looping scan beam (rendered once; the stage list is updated separately)."""
    img = f'<img src="{data_uri(rgb, quality=70, max_side=360)}" alt=""/>' if rgb is not None else '<div style="height:150px"></div>'
    return flat(f'<div class="fx-scan"><div class="pic">{img}<i class="cn a"></i><i class="cn b"></i><i class="cn c"></i><i class="cn d"></i></div>'
                f'<div><h4 class="orb" style="margin:0">◢ {esc(caption)}</h4></div></div>')


def stages_card_html(stages: list, active: int, progress: float | None = None, eta: float | None = None,
                     title: str = "ANALYSING", pic_rgb: np.ndarray | None = None, note: str = "") -> str:
    """Checklist whose rows are driven by REAL pipeline progress: done = tick, active = spinner, pending = dim."""
    rows = ""
    for i, st_ in enumerate(stages):
        cls = "ok" if i < active else "on" if i == active else ""
        rows += f'<div class="fx-st {cls}"><span class="ic"></span><span>{esc(st_)}</span></div>'
    pct = 100 * (progress if progress is not None else (active / max(len(stages), 1)))
    eta_html = f'<div class="fx-eta">≈ {eta:0.0f}s remaining</div>' if eta is not None and eta > 1 else ""
    pic = ""
    if pic_rgb is not None:
        pic = (f'<div class="pic"><img src="{data_uri(pic_rgb, quality=70, max_side=360)}" alt=""/>'
               '<i class="cn a"></i><i class="cn b"></i><i class="cn c"></i><i class="cn d"></i></div>')
    cols = "" if pic else ' style="grid-template-columns:1fr"'
    return flat(f'<div class="fx-scan"{cols}>{pic}<div><h4 class="orb">◢ {esc(title)}</h4>{rows}'
                f'<div class="fx-pb"><div style="width:{pct:.0f}%"></div></div>{eta_html}'
                f'<div class="fx-eta">{esc(note)}</div></div></div>')
