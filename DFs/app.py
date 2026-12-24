"""Real-Time Deepfake Detector - Streamlit entry point.   Run:  streamlit run app.py

Responsiveness design (why this version never "gets stuck"):
  * the detector is built and WARMED UP once (cache_resource) - the first scan is as fast as the next ones
  * video analysis and annotated-video rendering run in background threads (src/jobs.py); the page only polls them with
    st.fragment, shows real stage progress + ETA, and has a working CANCEL button
  * the live scanner is a threaded MJPEG engine (src/live.py): the Streamlit script returns immediately, the video is as
    smooth as the camera allows, and the other tabs keep working while it runs
  * results play in with an animation (ui/anim.py) AFTER the work is done - nothing waits for an animation
"""
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

try:                                    # stops Streamlit's file watcher from crashing/slowing on torch.classes
    import torch
    torch.classes.__path__ = []
except Exception:
    pass

st.set_page_config(page_title="Deepfake Detector", page_icon="🛰️", layout="wide", initial_sidebar_state="expanded")

from src.detect import IMAGE_STAGES, DeepfakeDetector, LiveAnalyzer
from src.jobs import Job
from src.live import LiveEngine
from ui import anim
from ui.live_panel import live_panel_html
from ui.sounds import SOUND_ID, sound, sound_setup
from ui.ui import hero, inject_css, panel, render_result, render_video_result, verdict_html
from utils import ffmpeg_utils
from utils.config import DEFAULT_WEIGHTS, IMAGE_EXT, VIDEO_DEPTH, VIDEO_EXT
from utils.perf import LRU, sha1

inject_css()
hero()

VIDEO_STAGES = ["Opening video & sampling frames", "Detecting faces & tracking people", "Neural classification",
                "Grad-CAM evidence", "Fusing verdict"]
ACCURACY = {"Fast": 0, "Balanced": 1, "Max": 2}
LIVE_SIZES = {"Fast (320)": 320, "Balanced (480)": 480, "Sharp (640)": 640}
CAM_RES = {"1280 x 720 (sharper - best for groups)": (1280, 720), "640 x 480 (fastest)": (640, 480)}


@st.cache_resource(show_spinner="Initialising neural core (MTCNN / CNN / CLIP) and warming up...")
def get_detector(weights: str, quantize: bool, clip_gate: bool):
    return DeepfakeDetector(weights, quantize=quantize, use_clip_gate=clip_gate).warm_up()


@st.cache_resource
def image_cache() -> LRU:
    return LRU(8)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### ⚙ CONTROL DECK")
    weights = st.text_input("Weights file", str(DEFAULT_WEIGHTS))
    quantize = st.toggle("int8 quantisation (CPU)", True, help="Dynamic quantisation of linear layers when running on CPU")
    clip_gate = st.toggle("Strict human-only gate (CLIP)", True,
                          help="Rejects creatures, hybrids, cartoons, masks. Downloads ~600 MB on first use.")
    run_wm = st.toggle("Watermark / provenance check", True)
    acc_mode = st.select_slider("Accuracy mode (images & video)", list(ACCURACY), "Balanced",
                                help="Fast: single pass. Balanced: + mirrored view. Max: + mirrored and zoomed views "
                                     "(about 2x the classifier time of Balanced). Live mode always uses Fast.")
    animate_on = st.toggle("Play result animations", True)
    sound_on = st.toggle("Scan sound", True, help="Plays the HUD sound (static/sounds/hud_sound.mp3) while an uploaded image / video is analysed "
                                                  "and while the live scanner is running. Browsers only allow sound after you click / upload something on the page.")
    sound_vol = st.slider("Sound volume", 0.0, 1.0, 1.0, 0.05, disabled=not sound_on)
    if sound_on and st.button("🔊 Test sound", help="Plays the sound for a few seconds so you can set the volume."):
        sound("test", sound_on, sound_vol)
    st.caption(f"Sound: **{SOUND_ID}** (your HUD sound, embedded in the page).")
    st.markdown("**Live scanner**")
    cam_idx = st.number_input("Camera index", 0, 8, 0)
    live_size = st.select_slider("Detection size", list(LIVE_SIZES), "Balanced (480)",
                                 help="Smaller = faster AI updates, larger = finds smaller / farther faces. The video itself is always smooth.")
    cam_res = st.selectbox("Camera resolution", list(CAM_RES), 0,
                           help="More pixels per face = more reliable verdicts when several people are in view. Use 640 x 480 on a slow PC.")
    live_cam = st.toggle("Live Grad-CAM", True)
    st.caption(f"FFmpeg: {'✔ detected' if ffmpeg_utils.available() else '✘ not found (optional)'}")

sound_setup(sound_on, sound_vol)         # volume / on-off / file list -> browser engine (also stops sounds when switched off)
det = get_detector(weights, quantize, clip_gate)
det.tta_level = ACCURACY[acc_mode]
with st.sidebar:
    if det.probe is not None:
        det.use_probe = st.toggle("CLIP second opinion", True, help="Frozen-CLIP linear probe (models/clip_probe.npz). When it and the CNN "
                                                                    "strongly disagree the verdict is UNSURE instead of a guess.")
    st.caption(f"Verdict policy: {det.cfg.source} · flag ≥ {det.cfg.thr_not_real:.0%}, REAL ≥ {det.cfg.thr_real:.0%} · "
               f"second opinion: {'on' if det.probe_active else 'off'}")
if not det.ready:
    st.warning("No trained weights at the path above. Train on Google Colab (notebooks/train_colab.ipynb) and place "
               "`deepfake_best.pt` in /models. Until then only the human-only gate and watermark/metadata checks work.")
with st.sidebar:
    st.caption(f"Compute: {det.device.upper()} · {'model ready' if det.ready else 'no model'} · accuracy {acc_mode}")

tab_live, tab_file, tab_video, tab_about = st.tabs(["◉ LIVE SCAN", "⇪ IMAGE ANALYSIS", "▶ VIDEO ANALYSIS", "ⓘ ABOUT"])


# ------------------------------------------------------------------ helpers
def _first_frame(path: str):
    """A representative thumbnail (RGB) for the progress card."""
    try:
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n > 8:
            cap.set(cv2.CAP_PROP_POS_FRAMES, n // 4)
        ok, f = cap.read()
        cap.release()
        return cv2.cvtColor(f, cv2.COLOR_BGR2RGB) if ok else None
    except Exception:
        return None


def _dispose_video(vs):
    """Cancel running work and delete every temp file belonging to an old video session."""
    if not vs:
        return
    for k in ("job", "render_job"):
        j = vs.get(k)
        if j is not None and not j.done:
            j.cancel()
    res = vs.get("result")
    if res is not None:
        ctx = res.extras.pop("render_ctx", None)
        if ctx is not None:
            ctx.release()
    shutil.rmtree(vs.get("dir", ""), ignore_errors=True)


def _stage_index(progress: float) -> int:
    return 0 if progress < 0.04 else 1 if progress < 0.57 else 2 if progress < 0.81 else 3 if progress < 0.97 else 4


# ------------------------------------------------------------------ live webcam
with tab_live:
    st.caption("Runs on the machine hosting Streamlit (use it locally in VS Code). Only human faces are analysed. "
               "The scanner runs in the background: you can keep using the other tabs while it is on.")
    run = st.toggle("ACTIVATE LIVE SCANNER", key="live_run")
    eng = st.session_state.get("live_engine")
    cfg = (int(cam_idx), LIVE_SIZES[live_size], bool(live_cam), id(det), CAM_RES[cam_res])
    if run:
        if eng is not None and (not eng.running or getattr(eng, "cfg", None) != cfg):
            eng.stop()
            eng = None
        if eng is None:
            eng = LiveEngine(LiveAnalyzer(det, detect_side=cfg[1], cam=cfg[2]), cam_index=cfg[0], width=cfg[4][0], height=cfg[4][1])
            eng.cfg = cfg
            with st.spinner("Opening camera..."):
                started = eng.start()
            if not started:
                st.error(eng.error)
                eng = None
            st.session_state["live_engine"] = eng
        if eng is not None:
            components.html(live_panel_html(eng), height=700, scrolling=True)
    else:
        if eng is not None:
            eng.stop()
            st.session_state["live_engine"] = None
        st.markdown(verdict_html("no_human", 0, "Scanner offline. Toggle ACTIVATE to start the webcam."), unsafe_allow_html=True)

# ------------------------------------------------------------------ image upload
with tab_file:
    up = st.file_uploader("Drop an image", type=[e.strip(".") for e in sorted(IMAGE_EXT)])
    def _image_tab(up):                  # a function (not st.stop()) so an error here never blanks the other tabs
        raw = up.getvalue()
        settings = (quantize, clip_gate, run_wm, ACCURACY[acc_mode], weights, det.use_probe)
        key = sha1(raw, *settings)
        entry = st.session_state.get("img")
        if entry is None or entry["key"] != key:
            res = image_cache().get(key)
            if res is None:
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    st.error("Could not decode this image.")
                    return
                pic = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                holder = st.empty()
                holder.markdown(anim.stages_card_html(IMAGE_STAGES, 0, 0.0, title="SCANNING IMAGE", pic_rgb=pic),
                                unsafe_allow_html=True)
                sound("scan_start", sound_on, sound_vol)

                def on_stage(p, msg):          # real pipeline progress -> checklist (ticks appear as stages finish)
                    i = IMAGE_STAGES.index(msg) if msg in IMAGE_STAGES else 0
                    if i:
                        sound("stage", sound_on, sound_vol)
                    sound("progress", sound_on, sound_vol, i / max(len(IMAGE_STAGES) - 1, 1))
                    holder.markdown(anim.stages_card_html(IMAGE_STAGES, i, i / len(IMAGE_STAGES), title="SCANNING IMAGE",
                                                          pic_rgb=pic), unsafe_allow_html=True)
                try:
                    res = det.analyze_image(img, raw=raw, run_watermark=run_wm, progress=on_stage)
                except Exception as e:
                    holder.empty()
                    sound("scan_stop", sound_on, sound_vol)
                    st.error(f"Analysis failed: {e}")
                    return
                holder.empty()
                image_cache().put(key, res)
            entry = {"key": key, "res": res, "played": False}
            st.session_state["img"] = entry
        play = animate_on and not entry["played"]
        if not entry["played"]:
            sound(entry["res"].verdict if entry["res"].verdict in ("real", "fake", "ai_generated", "inconclusive", "unclear") else "scan_stop",
                  sound_on, sound_vol)
        entry["played"] = True
        with st.expander("Preview", expanded=False):
            st.image(raw)
        render_result(entry["res"], animate=play, filename=up.name)

    if up is not None:
        _image_tab(up)


# ------------------------------------------------------------------ video upload
@st.fragment(run_every=0.3)
def analysis_progress():
    """Polls the background analysis job; shows real stage progress, ETA and a working CANCEL button."""
    vs = st.session_state.get("vid")
    if not vs:
        return
    job = vs["job"]
    if job.done:
        st.rerun(scope="app")
        return
    i = _stage_index(job.progress)
    if vs.get("stage") != i:
        if vs.get("stage") is not None:
            sound("stage", sound_on, sound_vol)
        vs["stage"] = i
    if abs(job.progress - vs.get("snd_p", -1.0)) >= 0.03:          # scan loop gets brighter / faster with real progress
        vs["snd_p"] = job.progress
        sound("progress", sound_on, sound_vol, job.progress)
    st.markdown(anim.stages_card_html(VIDEO_STAGES, i, job.progress, job.eta, title="ANALYSING VIDEO",
                                      pic_rgb=vs.get("thumb"), note=job.message), unsafe_allow_html=True)
    if st.button("✖ CANCEL ANALYSIS", key="cancel_video"):
        job.cancel()


@st.fragment(run_every=0.5)
def render_progress():
    """Annotated video renders after the verdict is already on screen."""
    vs = st.session_state.get("vid")
    job = vs.get("render_job") if vs else None
    if job is None:
        return
    if job.done:
        st.rerun(scope="app")
        return
    st.markdown(anim.stages_card_html(["Rendering annotated video (boxes, verdicts, timeline strip)"], 0, job.progress, job.eta,
                                      title="RENDERING ANNOTATED VIDEO"), unsafe_allow_html=True)
    if st.button("✖ SKIP RENDER", key="cancel_render"):
        job.cancel()


with tab_video:
    st.caption("Upload a video clip. Frames are sampled across the whole clip, every human face is tracked as a separate "
               "person, and per-frame predictions are combined (sharp, large faces weigh more) into one verdict per person. "
               "Analysis runs in the background - the page stays responsive and you can cancel at any time.")
    v1, v2, v3, v4 = st.columns(4)
    depth = v1.select_slider("Analysis depth", list(VIDEO_DEPTH), "Standard",
                             help="Frames sampled across the clip: " + ", ".join(f"{k}={n}" for k, n in VIDEO_DEPTH.items()))
    multi = v2.toggle("Track multiple people", True)
    annotate = v3.toggle("Annotated video", True, help="Renders boxes + verdicts onto the video (first 2 minutes) AFTER the verdict is shown")
    repair = v4.toggle("FFmpeg repair", ffmpeg_utils.available(), disabled=not ffmpeg_utils.available(),
                       help="Only used when OpenCV cannot decode the file; healthy files are analysed directly (much faster)")
    upv = st.file_uploader("Drop a video", type=[e.strip(".") for e in sorted(VIDEO_EXT)], key="video_up")
    vs = st.session_state.get("vid")
    if upv is None:
        if vs:
            _dispose_video(vs)
            st.session_state["vid"] = None
    else:
        vkey = (upv.name, upv.size, depth, multi, annotate, repair, quantize, clip_gate, run_wm, ACCURACY[acc_mode], weights, det.use_probe)
        if vs is None or vs["key"] != vkey:
            _dispose_video(vs)
            vdir = tempfile.mkdtemp(prefix="dfd_up_")
            path = os.path.join(vdir, "upload" + Path(upv.name).suffix.lower())
            with open(path, "wb") as fh:
                fh.write(upv.getbuffer())
            job = Job(det.analyze_video, path, max_frames=VIDEO_DEPTH[depth], normalize=repair,
                      annotate="defer" if annotate else False, track_people=multi, name="video")
            vs = {"key": vkey, "job": job, "dir": vdir, "path": path, "thumb": _first_frame(path), "played": False,
                  "result": None, "render_job": None, "annotated": None, "stage": None, "snd_p": -1.0, "stopped": False}
            st.session_state["vid"] = vs
            sound("scan_start", sound_on, sound_vol)
        job = vs["job"]
        if not job.done:
            analysis_progress()
        elif job.failed:
            if not vs.get("stopped"):
                vs["stopped"] = True
                sound("scan_stop", sound_on, sound_vol)
            st.error(f"Could not analyse this video: {job.error}")
            if job.trace:
                with st.expander("Technical details"):
                    st.code(job.trace)
        elif job.cancelled or job.error is not None:
            if not vs.get("stopped"):
                vs["stopped"] = True
                sound("scan_stop", sound_on, sound_vol)
            st.info("Analysis cancelled. Change a setting or re-upload to run it again.")
        else:
            res = vs["result"] = vs["result"] or job.result
            play = animate_on and not vs["played"]
            if not vs["played"]:
                sound(res.verdict if res.verdict in ("real", "fake", "ai_generated", "inconclusive", "unclear") else "scan_stop",
                      sound_on, sound_vol)
            vs["played"] = True
            with st.expander("Original video", expanded=False):
                st.video(vs["path"])
            slot = render_video_result(res, animate=play, filename=upv.name)
            with slot:
                if vs["annotated"] is None and vs["render_job"] is None and res.extras.get("render_ctx") is not None:
                    out = os.path.join(vs["dir"], "annotated.mp4")
                    vs["render_job"] = Job(det.render_annotated_video, res, out, name="render")
                rj = vs["render_job"]
                if rj is not None and not rj.done:
                    render_progress()
                elif rj is not None and vs["annotated"] is None:
                    if rj.failed:
                        st.warning(f"Annotated video could not be rendered: {rj.error}")
                    elif not rj.cancelled and rj.result and rj.result[0] and os.path.exists(rj.result[0]):
                        with open(rj.result[0], "rb") as fh:
                            vs["annotated"] = {"bytes": fh.read(), "playable": rj.result[1]}
                if rj is not None and rj.done and vs["annotated"] is None and not rj.failed and not rj.cancelled:
                    st.warning("The annotated video could not be created for this file (the verdict above is unaffected).")
                if vs["annotated"]:
                    st.markdown(anim.section_html("Annotated playback", 0.1, not play), unsafe_allow_html=True)
                    if vs["annotated"]["playable"]:
                        st.video(vs["annotated"]["bytes"])
                    else:
                        st.info("FFmpeg was not found, so the annotated video cannot be previewed in the browser. "
                                "Download it below (VLC plays it) or install FFmpeg for in-page playback.")
                    st.download_button("⬇ DOWNLOAD ANNOTATED VIDEO", vs["annotated"]["bytes"], file_name="deepfake_annotated.mp4",
                                       mime="video/mp4")

# ------------------------------------------------------------------ about
with tab_about:
    panel("Pipeline", "whole-image quality gate → MTCNN finds EVERY face (full-resolution, up to 40 per photo / 12 per video) → human-only gate → face quality gate "
                      "(size, blur, light, JPEG blocks) → EfficientNet + SRM noise branch (+ CLIP linear probe) → decision policy "
                      "(REAL / FAKE / AI-GENERATED / UNSURE / FACE NOT RECOGNISABLE) → Grad-CAM + pixel-forensic maps → "
                      "fused with watermark and metadata evidence.")
    panel("Why you can trust a verdict", "The picture is quality-checked BEFORE any network runs: a blurry / tiny / dark / over-compressed file "
                                         "gets 'Unable to recognise the face: insufficient facial data' (or 'Image quality too low') because blur and compression imitate AI artefacts. "
                                         "A soft or small face can never be called AI-GENERATED on weak evidence. Weak or conflicting evidence "
                                         "gets 'UNSURE'; every person in a group or in the live view is judged only on their own face; in video "
                                         "a swap visible in only some frames can never be called REAL. "
                                         "Thresholds are measured on held-out data by src/calibrate_decision.py.")
    panel("Speed design", "Detector warmed up once · batched CLIP and CNN passes (TTA views in one forward pass) · threaded "
                          "live engine with a smooth MJPEG stream · video sampled by seeking, decoded in the background · "
                          "background jobs with cancel · annotated video rendered after the verdict.")
    panel("Honest limits", "No detector is 100% accurate. Accuracy depends on the training data you provide; new generators "
                           "and heavy compression reduce reliability. Treat verdicts as decision support, not proof. "
                           "A 'Real' verdict from the watermark module only means the file matches a signed original.")
