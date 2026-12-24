"""Sci-fi (red/gold, cyberpunk) Streamlit components."""
from __future__ import annotations
import json
import html

import streamlit as st

from src.report import build_html_report, results_csv
from ui import anim
from utils.config import CLASSES, COLORS, DISPLAY

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;800&family=Rajdhani:wght@400;600&display=swap');
:root{--gold:#ffc247;--red:#ff2a3d;--glow:0 0 10px rgba(255,194,71,.55),0 0 34px rgba(255,42,61,.30)}
html,body,[data-testid="stAppViewContainer"]{font-family:'Rajdhani',sans-serif;color:#f6e7c1}
[data-testid="stAppViewContainer"]{
  background:radial-gradient(1100px 600px at 12% -10%,rgba(255,42,61,.30),transparent 60%),
             radial-gradient(900px 520px at 100% 0%,rgba(255,194,71,.20),transparent 60%),
             linear-gradient(180deg,#16040b 0%,#07010a 75%);}
[data-testid="stAppViewContainer"]::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
  background-image:linear-gradient(rgba(255,194,71,.05) 1px,transparent 1px),linear-gradient(90deg,rgba(255,194,71,.05) 1px,transparent 1px);
  background-size:46px 46px;animation:drift 20s linear infinite}
@keyframes drift{to{background-position:0 46px,46px 0}}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#1c050d,#0a0208);border-right:1px solid rgba(255,194,71,.28)}
h1,h2,h3,h4,.orb{font-family:'Orbitron',sans-serif!important;letter-spacing:.08em;color:var(--gold)}
.hero{padding:1.2rem 1.4rem;border:1px solid rgba(255,194,71,.4);border-radius:16px;margin-bottom:1rem;
  background:linear-gradient(120deg,rgba(255,42,61,.18),rgba(255,194,71,.08));box-shadow:var(--glow);position:relative;overflow:hidden;animation:rise .7s ease both}
.hero h1{margin:0;font-size:clamp(1.3rem,3.6vw,2.4rem);text-shadow:var(--glow)}
.hero p{margin:.3rem 0 0;opacity:.85;font-size:1.05rem}
.hero::after{content:"";position:absolute;top:0;bottom:0;width:90px;left:-120px;
  background:linear-gradient(90deg,transparent,rgba(255,194,71,.25),transparent);animation:shine 4.5s ease-in-out infinite}
@keyframes shine{to{left:110%}}
@keyframes rise{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
.holo{background:linear-gradient(135deg,rgba(255,42,61,.10),rgba(255,194,71,.05));border:1px solid rgba(255,194,71,.35);
  border-radius:14px;padding:1rem 1.2rem;box-shadow:var(--glow),inset 0 0 30px rgba(255,194,71,.05);
  backdrop-filter:blur(6px);animation:rise .5s ease both;margin-bottom:.8rem}
.holo h4{margin:0 0 .5rem;font-size:.9rem}
.verdict{font-family:'Orbitron',sans-serif;font-size:clamp(1.6rem,5vw,2.8rem);font-weight:800;letter-spacing:.12em;
  text-shadow:0 0 14px currentColor,0 0 38px currentColor}
.conf{font-size:1.1rem;opacity:.9}
.reason{margin-top:.5rem;font-size:1.05rem;line-height:1.35}
.bar{height:11px;border-radius:8px;background:rgba(255,255,255,.08);overflow:hidden;margin:2px 0 8px}
.bar>div{height:100%;border-radius:8px;box-shadow:0 0 10px currentColor;transition:width .5s ease}
.pill{display:inline-block;padding:2px 10px;border:1px solid rgba(255,194,71,.5);border-radius:999px;margin:2px 4px 2px 0;font-size:.85rem}
.live-dot{display:inline-block;width:10px;height:10px;border-radius:50%;background:var(--red);box-shadow:0 0 12px var(--red);animation:pulse 1s infinite;margin-right:8px}
@keyframes pulse{50%{opacity:.25;transform:scale(.8)}}
.stButton>button,.stDownloadButton>button{background:transparent;color:var(--gold);border:1px solid var(--gold);
  border-radius:10px;font-family:'Orbitron',sans-serif;letter-spacing:.1em;transition:all .25s}
.stButton>button:hover,.stDownloadButton>button:hover{background:var(--gold);color:#12030a;box-shadow:var(--glow)}
button[data-baseweb="tab"]{font-family:'Orbitron',sans-serif;letter-spacing:.1em}
[data-testid="stImage"] img{width:100%!important;height:auto;border-radius:12px;border:1px solid rgba(255,194,71,.35)}
[data-testid="stImage"]{position:relative;overflow:hidden;border-radius:12px}
/* animated scan sweep over the webcam image while the live scanner is on */
.element-container:has(.live-on) ~ .element-container [data-testid="stImage"]::after{content:"";position:absolute;left:0;right:0;height:46px;top:-46px;
  background:linear-gradient(180deg,transparent,rgba(255,194,71,.28),rgba(255,42,61,.55));border-bottom:2px solid #ffc247;
  box-shadow:0 6px 22px rgba(255,194,71,.7);animation:sweep 2.4s linear infinite;pointer-events:none}
@keyframes sweep{to{top:100%}}
@media (max-width:768px){.holo{padding:.7rem .8rem}.hero{padding:.8rem}[data-testid="stSidebar"]{min-width:0}}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(anim.ANIM_CSS, unsafe_allow_html=True)


def hero():
    st.markdown("""<div class="hero"><h1>◢ DEEPFAKE DETECTOR // REAL-TIME</h1>
    <p>Human-only forensic scanner · CNN artifact analysis · Grad-CAM · digital watermark verification</p></div>""",
                unsafe_allow_html=True)


def panel(title: str, body: str):
    st.markdown(f'<div class="holo"><h4>{html.escape(title).upper()}</h4>{body}</div>', unsafe_allow_html=True)


def prob_bars_html(probs: dict | None) -> str:
    if not probs:
        return "<i>no class probabilities</i>"
    out = ""
    for c in CLASSES:
        v = probs.get(c, 0.0)
        out += (f'<div>{DISPLAY[c]} <b style="float:right">{v:.1%}</b></div>'
                f'<div class="bar" style="color:{COLORS[c]}"><div style="width:{v*100:.1f}%;background:{COLORS[c]}"></div></div>')
    return out


def verdict_html(verdict: str, confidence: float, reason: str, probs=None, extra="") -> str:
    color = COLORS.get(verdict, "#8a8a99")
    conf = f'<div class="conf">CONFIDENCE {confidence:.1%}</div>' if confidence else ""
    return (f'<div class="holo" style="border-color:{color}"><div class="verdict" style="color:{color}">'
            f'{DISPLAY.get(verdict, verdict.upper())}</div>{conf}<div class="reason">{html.escape(reason)}</div>'
            f'{extra}<div style="margin-top:.7rem">{prob_bars_html(probs)}</div></div>')


PERSON_COLORS = ["#ff2a3d", "#ffc247", "#3dffb0", "#6aa7ff", "#d98cff", "#ff9d5c"]


def _pills(meta: dict) -> str:
    return "".join(f'<span class="pill">{html.escape(f"{k}: {v}")}</span>' for k, v in meta.items()) or "—"


def _subject_pills(faces) -> str:
    return "".join(
        f'<span class="pill" style="border-color:{COLORS.get(f.label, "#8a8a99")}">'
        f'{"HUMAN" if f.human else "REJECTED"} · {DISPLAY.get(f.label, f.label)} {f.confidence:.0%}'
        f'{" · " + html.escape(f.reject_reason) if f.reject_reason else ""}'
        f'{" · model alone: " + DISPLAY.get(f.model_label, f.model_label) + f" {f.model_confidence:.0%}" if f.model_label else ""}</span>'
        for f in faces)


def _chips(res) -> list:
    m = res.meta
    out = []
    if "scan_time_s" in m:
        out.append(f"scan {m['scan_time_s']}s")
    if "elapsed_s" in m:
        out.append(f"analysed in {m['elapsed_s']}s")
    if "human_faces" in m:
        out.append(f"{m['human_faces']} human face(s)")
    if "sampled_frames" in m:
        out.append(f"{m['sampled_frames']} frames")
    if "people_tracked" in m:
        out.append(f"{m['people_tracked']} person(s)")
    return out


STATUS_TXT = {"ok": "clear", "marginal": "reduced quality", "poor": "too unclear", "skipped": "not analysed"}


def face_cards_html(cards: list, static: bool) -> str:
    """One card per detected face of a (group) photo: numbered like the boxes on the annotated picture."""
    out = ""
    for i, c in enumerate(cards):
        lab = c["label"]
        color = COLORS.get(lab, "#8a8a99")
        name = DISPLAY.get(lab, lab)
        if lab in CLASSES:
            name += f' · {c["confidence"]:.0%}'
        thumbs = f'<img src="{anim.data_uri(c["crop"], max_side=150)}" alt=""/>'
        for k in ("gradcam", "forensic"):
            if c.get(k) is not None:
                thumbs += f'<img src="{anim.data_uri(c[k], max_side=150)}" alt="" title="{k}"/>'
        why = c["detail"] or c["quality"] or ""
        if c.get("size"):
            why = f'{c["size"]}px face · ' + why
        models = ""
        if len(c.get("models_not_real") or []) > 1:
            models = f'<div class="fx-mini">P(not real): CNN {c["models_not_real"][0]:.0%} · CLIP {c["models_not_real"][1]:.0%}</div>'
        out += anim.flat(f"""<div class="fx-person" style="--vc:{color};--d:{1.0 + 0.1 * i:.2f}s"><div class="hd">
          <div><div class="fx-mini">FACE #{c['idx']} · {STATUS_TXT.get(c['status'], c['status']).upper()}</div>
          <div class="v" style="font-size:1rem">{html.escape(name)}</div></div></div>
          <div style="display:flex;gap:4px;margin:.3rem 0">{thumbs}</div>
          <div class="fx-mini">{html.escape(why)}</div>{models}{anim.bars_html(c['probs']) if lab in CLASSES or lab == 'inconclusive' else ''}</div>""")
    return f'<div class="{"static" if static else ""}"><div class="fx-people">{out}</div></div>'



REAL_LIMITS = ("REAL means this model found no manipulation traces. It can only recognise generators and face-swap methods that were in its "
               "training data: clips from newer generators (for example Veo, Sora, Kling) can look real to it. Provenance in the file is "
               "checked, but re-encoding or screen-recording removes it. For Google-made media, Gemini's SynthID check is the authoritative test.")


def _limits_note(verdict, static):
    """Small standing caveat under every REAL verdict (the dangerous mistake is a fake passing as authentic)."""
    if verdict == "real":
        st.markdown(anim.chip_panel_html("Limits of this check", html.escape(REAL_LIMITS), static, 1.4), unsafe_allow_html=True)


def render_result(res, animate: bool = True, filename: str | None = None):
    """Image result. animate=True plays the reveal sequence; False (reruns) renders the same card instantly."""
    static = not animate
    st.markdown(anim.hero_html(res.verdict, res.confidence, res.reason, res.probs, _chips(res), static), unsafe_allow_html=True)
    _limits_note(res.verdict, static)
    ex = res.extras
    if ex.get("annotated") is not None:
        st.markdown(anim.section_html("Every face found · numbered", 0.9, static), unsafe_allow_html=True)
        st.image(ex["annotated"], use_container_width=True)
    if ex.get("face_cards") and (len(ex["face_cards"]) > 1 or res.verdict in ("unclear", "inconclusive")):
        st.markdown(anim.section_html("Per-face verdicts", 1.0, static), unsafe_allow_html=True)
        st.markdown(face_cards_html(ex["face_cards"], static), unsafe_allow_html=True)
    if res.visuals:
        st.markdown(anim.evidence_html(res.visuals, static), unsafe_allow_html=True)
    if res.timeline:
        st.markdown(anim.section_html("Frame-by-frame timeline", 1.2, static), unsafe_allow_html=True)
        st.markdown(anim.line_chart_html([{"label": DISPLAY[c], "color": COLORS[c], "x": [r["t"] for r in res.timeline],
                                           "y": [r[c] for r in res.timeline]} for c in CLASSES], static=static),
                    unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown(anim.chip_panel_html("Scan metadata", _pills(res.meta), static, 1.5), unsafe_allow_html=True)
    with right:
        if res.watermark is not None:
            st.markdown(anim.chip_panel_html("Digital watermark / provenance", html.escape(res.watermark.summary()), static, 1.6),
                        unsafe_allow_html=True)
    if res.faces and not ex.get("face_cards"):
        st.markdown(anim.chip_panel_html("Detected subjects", _subject_pills(res.faces), static, 1.7), unsafe_allow_html=True)
    _export_buttons(res, "deepfake_report", "image", filename)


def _report_html(res, filename) -> str:
    """Encode the report once per result (render_* runs on every Streamlit rerun; re-encoding 20+ JPEGs each time would be wasteful)."""
    cache = st.session_state.setdefault("_report_cache", {})
    key = (id(res), filename)
    if key not in cache:
        if len(cache) >= 4:
            cache.pop(next(iter(cache)))
        cache[key] = build_html_report(res, filename)
    return cache[key]


def _export_buttons(res, stem: str, key: str, filename: str | None = None):
    """HTML (printable to PDF) + CSV + JSON exports. Nothing is re-analysed; images are downscaled."""
    a, b, c = st.columns(3)
    try:
        a.download_button("⬇ REPORT (HTML / PDF)", _report_html(res, filename), file_name=f"{stem}.html", mime="text/html",
                          key=f"dl_html_{key}", help="Self-contained report with all evidence images. Open it and press Ctrl+P to save as PDF.")
    except Exception as e:                                   # a report problem must never hide the verdict
        a.caption(f"HTML report unavailable: {e}")
    b.download_button("⬇ TABLE (CSV)", results_csv(res), file_name=f"{stem}.csv", mime="text/csv", key=f"dl_csv_{key}")
    c.download_button("⬇ RAW DATA (JSON)", json.dumps(res.to_dict(), indent=2, default=str), file_name=f"{stem}.json",
                      mime="application/json", key=f"dl_json_{key}")


def render_video_result(res, animate: bool = True, filename: str | None = None):
    """Video result dashboard. Returns a container where the app puts the (lazily rendered) annotated video."""
    static, ex = not animate, res.extras
    st.markdown(anim.hero_html(res.verdict, res.confidence, res.reason, res.probs, _chips(res), static), unsafe_allow_html=True)
    _limits_note(res.verdict, static)
    video_slot = st.container()
    if res.tracks:
        st.markdown(anim.section_html("People detected", 1.0, static), unsafe_allow_html=True)
        faces = ex.get("track_faces", {})
        cards = ""
        for i, t in enumerate(res.tracks):
            color = COLORS.get(t["label"], "#8a8a99")
            thumb = f'<img src="{anim.data_uri(faces[t["id"]], max_side=160)}" alt=""/>' if t["id"] in faces else ""
            note = (f'<div class="fx-mini">Set by file metadata / watermark · model alone: {html.escape(t["model_verdict"])} '
                    f'{t["model_confidence"]:.0%}</div>') if t.get("provenance_override") else ""
            cards += anim.flat(f"""<div class="fx-person" style="--vc:{color};--d:{1.0 + 0.15 * i:.2f}s"><div class="hd">{thumb}
              <div><div class="fx-mini">PERSON {t['id']}</div><div class="v">{html.escape(t['verdict'])}</div>
              <div class="fx-mini">CONFIDENCE {t['confidence']:.1%}</div></div></div>
              <div class="fx-mini">{t['frames_analysed']} frames · {t['first_seen_s']}s–{t['last_seen_s']}s · {t['agreement']:.0%} frame agreement</div>
              {note}{anim.bars_html(t['probabilities'])}</div>""")
        st.markdown(f'<div class="{"static" if static else ""}"><div class="fx-people">{cards}</div></div>', unsafe_allow_html=True)
    if res.timeline:
        st.markdown(anim.section_html("Frame-by-frame timeline", 1.3, static), unsafe_allow_html=True)
        a, b = st.columns(2)
        with a:
            st.caption("Manipulation probability per person")
            series = [{"label": f"ID{t['id']} · {t['verdict']}", "color": PERSON_COLORS[(t["id"] - 1) % len(PERSON_COLORS)],
                       "x": [r["t"] for r in res.timeline if r["track"] == t["id"]],
                       "y": [1 - r["real"] for r in res.timeline if r["track"] == t["id"]]} for t in res.tracks]
            st.markdown(anim.line_chart_html(series, static=static, delay=1.4, ylabel="P(manipulated)"), unsafe_allow_html=True)
        with b:
            pid = ex.get("primary_track", 1)
            st.caption(f"Class probabilities · person {pid} (most suspicious)")
            rows = [r for r in res.timeline if r["track"] == pid]
            st.markdown(anim.line_chart_html([{"label": DISPLAY[c], "color": COLORS[c], "x": [r["t"] for r in rows],
                                               "y": [r[c] for r in rows]} for c in CLASSES], static=static, delay=1.5), unsafe_allow_html=True)
    if ex.get("gallery"):
        st.markdown(anim.section_html("Most representative frames · face + Grad-CAM", 1.6, static), unsafe_allow_html=True)
        figs = ""
        for i, g in enumerate(ex["gallery"]):
            top = max(g["probs"], key=g["probs"].get)
            figs += anim.figure_html(g["face"], f"t = {g['t']}s · {DISPLAY[top]} {g['probs'][top]:.0%}", 1.7 + 0.2 * i, overlay=g["gradcam"])
        st.markdown(f'<div class="{"static" if static else ""}"><div class="fx-ev">{figs}</div></div>', unsafe_allow_html=True)
    if res.visuals:
        keys = {"forensic": "Pixel-forensic map (noise / seam)", "residual": "Noise residual (SRM-like)", "ela": "Error-level analysis"}
        st.markdown(anim.evidence_html({k: v for k, v in res.visuals.items() if k in keys}, static, keys, start=2.0), unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown(anim.chip_panel_html("Scan metadata", _pills(res.meta), static, 2.2), unsafe_allow_html=True)
    with right:
        if res.watermark is not None:
            st.markdown(anim.chip_panel_html("Metadata / provenance", html.escape(res.watermark.summary()), static, 2.3),
                        unsafe_allow_html=True)
    _export_buttons(res, "deepfake_video_report", "video", filename)
    return video_slot
