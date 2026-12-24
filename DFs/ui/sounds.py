"""Analysis sound for the Streamlit app: ONE sound file - static/sounds/hud_sound.mp3 (the user's own HUD sound) - used everywhere.

    sound_setup(on, vol)                 once per script run: pushes volume + on/off to the browser engine (and sends the file once per session)
    sound("scan_start", on, vol)         image / video upload analysis starts -> the HUD sound plays (looping) at full strength
    sound("progress" | "stage" | ..., )  keep-alive only (the sound simply keeps playing)
    sound("real" | "fake" | ... , ...)   verdict is ready -> the sound fades out
    sound("scan_stop", ...)              fade the sound out (always honoured, even when sounds are switched off)
    sound("test", on, vol)               plays the sound for a few seconds so you can check the volume

Live scanner: ui/live_panel.py tells the engine the scanner is running; the same sound loops while it is active (SOUND button = mute).

The engine lives in ui/audio_engine.js and is installed once on the parent page, so it survives Streamlit reruns.
The mp3 is EMBEDDED in the page (base64, sent once per browser session), so it does not depend on Streamlit's static-file
serving or on the browser cache. To change the sound, replace static/sounds/hud_sound.mp3 (keep the name).
Browsers only allow audio after a user gesture (uploading a file / clicking anything counts).
"""
from __future__ import annotations
import base64
import functools
import json
import time
from pathlib import Path

ENGINE_VERSION = 6
SOUND_ID = "hud-sound-user-v1"                 # shown in the sidebar
ROOT = Path(__file__).resolve().parent.parent
SOUND_DIR = ROOT / "static" / "sounds"
SOUND_FILE = SOUND_DIR / "hud_sound.mp3"

_ENGINE_SRC = (Path(__file__).with_name("audio_engine.js")).read_text(encoding="utf-8")

_TEMPLATE = r"""
<script>
(function(){
  try {
    var P = window.parent, V = __VERSION__;
    if (!P.__dfdAudio || P.__dfdAudio.v !== V) {
      var src = __ENGINE__;
      try {                                   // run the engine in the PARENT realm: it must outlive this tiny iframe
        var el = P.document.createElement('script');
        el.text = src + "\nwindow.__dfdAudio = __dfdMakeEngine(window);";
        P.document.head.appendChild(el);
      } catch (e) {}
      if (!P.__dfdAudio || P.__dfdAudio.v !== V) { P.__dfdAudio = (new Function(src + "\nreturn __dfdMakeEngine;"))()(P); }
    }
    P.__dfdAudio.exec(__CMD__);
  } catch (e) { try { console.warn('[dfd-audio]', e); } catch (x) {} }
})();
</script>
<!--__NONCE__-->
"""


@functools.lru_cache(maxsize=2)
def _b64(signature: tuple) -> str:
    return base64.b64encode(SOUND_FILE.read_bytes()).decode("ascii")


def sound_signature() -> tuple:
    st = SOUND_FILE.stat()
    return (st.st_size, st.st_mtime_ns)


def sound_b64() -> str:
    """The user's mp3 as base64 (re-read automatically when the file is replaced)."""
    return _b64(sound_signature())


def build_html(event: str, enabled: bool = True, volume: float = 1.0, value=None, with_data: bool = False) -> str:
    """The component HTML for one command (separate from sound() so it can be tested without Streamlit).
    with_data=True also carries the embedded mp3 (only needed once per browser session)."""
    cfg = {"enabled": bool(enabled), "vol": max(0.0, min(1.0, float(volume)))}
    if with_data:
        cfg["data"], cfg["pack"] = sound_b64(), SOUND_ID
    cmd = {"ev": event, "value": value, "cfg": cfg}
    return (_TEMPLATE.replace("__VERSION__", str(ENGINE_VERSION))
            .replace("__ENGINE__", json.dumps(_ENGINE_SRC).replace("</", "<\\/"))
            .replace("__CMD__", json.dumps(cmd).replace("</", "<\\/"))
            .replace("__NONCE__", str(time.time_ns())))


def sound(event: str, enabled: bool = True, volume: float = 1.0, value=None) -> None:
    """Play one sound event in the browser. `scan_stop` is always sent so a disabled toggle never leaves the sound running."""
    if not enabled and event not in ("scan_stop", "setup"):
        return
    import streamlit.components.v1 as components          # imported lazily so build_html() / the tests work without Streamlit
    components.html(build_html(event, enabled, volume, value), height=0)


def sound_setup(enabled: bool = True, volume: float = 1.0) -> None:
    """Push volume / on-off to the engine and pre-load the sound (so the first play is instant)."""
    import streamlit.components.v1 as components
    import streamlit as st
    sig = (SOUND_ID, sound_signature())
    first = st.session_state.get("_dfd_sound_pack") != sig        # new browser session (or replaced file): send the mp3 once
    st.session_state["_dfd_sound_pack"] = sig
    components.html(build_html("preload" if enabled else "setup", enabled, volume, with_data=first), height=0)
