"""Threaded live-scan engine with an MJPEG stream.

Why: the old Streamlit loop (read frame -> analyse -> st.image -> repeat) ran camera, AI and browser transfer in ONE
thread, so every slow AI step froze the picture and the whole script (other tabs unusable, "stuck" on stop).

Now
    capture thread  : camera -> mirror -> draw HUD (eased boxes) -> JPEG   (runs at camera speed, never waits for the AI)
    inference thread: always analyses the NEWEST frame (stale frames are dropped, never queued)
    HTTP thread     : 127.0.0.1 only, random secret token in every URL
                        /<token>/stream.mjpg   smooth video   (<img src=...> in the page)
                        /<token>/state.json    verdict, probabilities, fps, latency (polled by the page)
                        /<token>/cam.jpg       latest Grad-CAM
The Streamlit script returns immediately, so the rest of the app stays usable while the scanner runs, and the camera is
released automatically when the browser tab is closed (idle watchdog).

This module has no PyTorch dependency; it talks to any object with  step(bgr) -> (items, state)  (src.detect.LiveAnalyzer).
"""
from __future__ import annotations
import json
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from utils.config import COLORS, DISPLAY
from utils.helpers import draw_hud


def open_camera(index: int, width=1280, height=720):
    """Open a webcam quickly: DirectShow first on Windows (MSMF can take 30 s to open), small buffer, MJPG for higher FPS."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for be in backends:
        cap = cv2.VideoCapture(int(index), be)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        ok, _ = cap.read()
        if ok:
            return cap
        cap.release()
    return None


class LiveEngine:
    def __init__(self, analyzer, cam_index=0, width=1280, height=720, jpeg_quality=80, idle_timeout=25.0,
                 capture_factory=None, max_fps=30):
        self.an, self.cam_index, self.size = analyzer, cam_index, (width, height)
        self.q, self.idle_timeout, self.max_fps = int(jpeg_quality), idle_timeout, max_fps
        self._open = capture_factory or (lambda: open_camera(cam_index, width, height))
        self.token = secrets.token_urlsafe(12)
        self.port: int | None = None
        self.error = ""
        self.running = False
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._frame, self._frame_id = None, 0
        self._jpeg, self._jpeg_id = None, 0
        self._items, self._state, self._state_t = [], dict(analyzer.state) if hasattr(analyzer, "state") else {}, 0.0
        self._cam_jpeg, self._cam_seq = None, -1
        self._disp: list = []                       # eased boxes actually drawn
        self.fps = self.infer_fps = 0.0
        self._clients, self._last_seen = 0, time.time()
        self._threads: list = []
        self._server = None
        self._cap = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> bool:
        if self.running:
            return True
        self._stop.clear()
        self.error = ""
        try:
            self._cap = self._open()
        except Exception as e:                       # driver exceptions
            self._cap, self.error = None, f"Camera error: {e}"
        if self._cap is None:
            self.error = self.error or "Cannot open the camera. Check the index, permissions, and that no other app is using it."
            return False
        engine = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _ok(self, ctype, body=None, extra=()):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")
                for k, v in extra:
                    self.send_header(k, v)
                if body is not None:
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body is not None:
                    self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?")[0].strip("/").split("/")
                if len(path) != 2 or path[0] != engine.token:
                    self.send_error(404)
                    return
                engine._last_seen = time.time()
                try:
                    if path[1] == "state.json":
                        self._ok("application/json", json.dumps(engine.state_json()).encode())
                    elif path[1] == "cam.jpg" and engine._cam_jpeg:
                        self._ok("image/jpeg", engine._cam_jpeg)
                    elif path[1] == "snap.jpg" and engine._jpeg:
                        self._ok("image/jpeg", engine._jpeg)
                    elif path[1] == "stream.mjpg":
                        self._stream()
                    else:
                        self.send_error(404)
                except (BrokenPipeError, ConnectionError, OSError):
                    pass

            def _stream(self):
                self._ok("multipart/x-mixed-replace; boundary=frame")
                engine._clients += 1
                last = 0
                try:
                    while not engine._stop.is_set():
                        with engine._cond:
                            engine._cond.wait_for(lambda: engine._jpeg_id != last or engine._stop.is_set(), timeout=1.0)
                            jpg, last = engine._jpeg, engine._jpeg_id
                        if jpg is None or engine._stop.is_set():
                            continue
                        engine._last_seen = time.time()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                finally:
                    engine._clients -= 1

        class Srv(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._server = Srv(("127.0.0.1", 0), H)           # loopback only: the webcam is never exposed to the network
        self.port = self._server.server_address[1]
        self.running = True
        self._last_seen = time.time()
        for fn, name in ((self._capture_loop, "capture"), (self._infer_loop, "infer"),
                         (self._server.serve_forever, "http"), (self._watchdog, "watchdog")):
            t = threading.Thread(target=fn, daemon=True, name=f"dfd-live-{name}")
            t.start()
            self._threads.append(t)
        return True

    def stop(self):
        if not self.running and self._cap is None:
            return
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._server is not None:
            threading.Thread(target=self._server.shutdown, daemon=True).start()
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(timeout=2.0)
        self._threads = []
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._server is not None:
            self._server.server_close()
            self._server = None
        self.running = False

    def url(self, name: str) -> str:
        return f"http://127.0.0.1:{self.port}/{self.token}/{name}"

    # ------------------------------------------------------------------ threads
    def _ease(self, items, rate=0.45):
        """Move drawn boxes toward the newest detections so overlays glide instead of jumping.
        A box only ever glides from ITS OWN previous position (matched by the person's track id), never from a neighbour's."""
        prev = {d["id"]: d for d in self._disp if d.get("id") is not None}
        out = []
        for it in items:
            b = np.array(it["box"], np.float32)
            old = prev.get(it.get("id"))
            if old is not None:
                ob = np.array(old["box"], np.float32)
                if float(np.hypot(*(((b[:2] + b[2:]) - (ob[:2] + ob[2:])) / 2))) < max(b[2] - b[0], 60) * 1.5:
                    b = ob * (1 - rate) + b * rate
            out.append({**it, "box": tuple(float(v) for v in b)})
        self._disp = out
        return out

    def _capture_loop(self):
        fails, n, t_prev, min_dt = 0, 0, time.time(), 1.0 / self.max_fps
        while not self._stop.is_set():
            t_loop = time.time()
            try:
                ok, frame = self._cap.read()
            except Exception:
                ok, frame = False, None
            if not ok or frame is None:
                fails += 1
                if fails > 60:
                    self.error = "The camera stopped delivering frames."
                    break
                time.sleep(0.03)
                continue
            fails, n = 0, n + 1
            frame = cv2.flip(frame, 1)
            with self._cond:
                self._frame, self._frame_id = frame, self._frame_id + 1
                self._cond.notify_all()
            items = self._items if time.time() - self._state_t < 2.0 else []     # stale detections are hidden
            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 / max(now - t_prev, 1e-3) if n > 1 else 0.0
            t_prev = now
            out = draw_hud(frame, self._ease(items), (n % 90) / 90.0, self.fps, "HUMAN SCAN ACTIVE")
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, self.q])
            if ok:
                with self._cond:
                    self._jpeg, self._jpeg_id = buf.tobytes(), self._jpeg_id + 1
                    self._cond.notify_all()
            dt = time.time() - t_loop
            if dt < min_dt:
                time.sleep(min_dt - dt)
        self.running = False
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    def _infer_loop(self):
        last_id, t_prev = 0, None
        while not self._stop.is_set():
            with self._cond:
                self._cond.wait_for(lambda: self._frame_id != last_id or self._stop.is_set(), timeout=0.5)
                frame, last_id = self._frame, self._frame_id
            if frame is None or self._stop.is_set():
                continue
            try:
                items, state = self.an.step(frame)
            except Exception as e:                    # never let one bad frame kill the scanner
                self.error = f"analysis error: {e}"
                time.sleep(0.2)
                continue
            now = time.time()
            self.infer_fps = 0.8 * self.infer_fps + 0.2 / max(now - t_prev, 1e-3) if t_prev else 0.0
            t_prev = now
            g = state.get("gradcam")
            if g is not None and state.get("cam_seq", 0) != self._cam_seq:
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(g, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    self._cam_jpeg, self._cam_seq = buf.tobytes(), state.get("cam_seq", 0)
            elif g is None and not state.get("probs"):
                self._cam_jpeg = None
            self._items, self._state, self._state_t = items, state, now

    def _watchdog(self):
        """Release the camera when the browser tab has been closed (no stream client, no state polling)."""
        while not self._stop.wait(2.0):
            if self._clients <= 0 and time.time() - self._last_seen > self.idle_timeout:
                self.error = "idle"
                threading.Thread(target=self.stop, daemon=True).start()
                return

    # ------------------------------------------------------------------ state for the page
    def state_json(self) -> dict:
        s = self._state or {}
        v = s.get("verdict", "no_human")
        return {"verdict": v, "label": DISPLAY.get(v, v.upper()), "color": COLORS.get(v, "#8a8a99"),
                "confidence": float(s.get("confidence", 0.0)), "probs": s.get("probs"),
                "reason": s.get("reason", ""), "n_faces": s.get("n_faces", 0), "cam_seq": self._cam_seq,
                "faces": [{"id": f["id"], "label": DISPLAY.get(f["label"], f["label"].upper()), "color": COLORS.get(f["label"], "#8a8a99"),
                           "confidence": float(f.get("confidence", 0.0))} for f in (s.get("faces") or [])],
                "fps": round(self.fps, 1), "ai_fps": round(self.infer_fps, 1), "latency_ms": s.get("latency_ms", 0),
                "running": self.running, "error": self.error}
