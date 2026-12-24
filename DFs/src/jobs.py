"""Tiny background-job runner: heavy work runs in a worker thread, the UI only polls a plain object.

The Streamlit script never blocks, the page stays responsive, and CANCEL really stops the work (the pipeline checks
`job.cancelled` through its progress callback). Worker threads never call `st.*`."""
from __future__ import annotations
import threading
import time
import traceback


class Job:
    def __init__(self, fn, *args, name="job", **kw):
        """fn(*args, progress=<cb(p, msg)>, should_cancel=<cb()>, **kw) -> result"""
        self.name, self.progress, self.message = name, 0.0, "Queued..."
        self.result, self.error, self.trace = None, None, ""
        self.done = False
        self.t0, self.t1 = time.time(), None
        self._cancel = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(fn, args, kw), daemon=True, name=f"dfd-{name}")
        self._thread.start()

    # -------------------------------------------------------------- worker
    def _run(self, fn, args, kw):
        try:
            self.result = fn(*args, progress=self._on_progress, should_cancel=self._cancel.is_set, **kw)
        except Exception as e:                       # includes video.Cancelled
            self.error = e
            if type(e).__name__ != "Cancelled":
                self.trace = traceback.format_exc()
        finally:
            self.done, self.t1 = True, time.time()

    def _on_progress(self, p, msg=""):
        self.progress = float(min(max(p, 0.0), 1.0))
        if msg:
            self.message = msg

    # -------------------------------------------------------------- control / status
    def cancel(self):
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def failed(self) -> bool:
        return self.done and self.error is not None and type(self.error).__name__ != "Cancelled"

    @property
    def elapsed(self) -> float:
        return (self.t1 or time.time()) - self.t0

    @property
    def eta(self) -> float | None:
        """Seconds left, extrapolated from progress so far (None while too early to tell)."""
        if self.done or self.progress < 0.08:
            return None
        return self.elapsed * (1 - self.progress) / self.progress
