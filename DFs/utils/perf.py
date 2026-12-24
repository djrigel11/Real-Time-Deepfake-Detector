"""Runtime tuning and tiny performance helpers (no extra dependencies)."""
from __future__ import annotations
import hashlib
import os
import threading
import time
from collections import OrderedDict

_configured = False


def configure_runtime(cpu_threads: int | None = None) -> None:
    """One-time PyTorch / OpenCV tuning. Safe to call many times.

    * PyTorch intra-op threads = physical-ish core count (leaving one core for the UI / camera / encoder threads)
    * OpenCV keeps its own pool small so it does not fight PyTorch for cores
    * cuDNN autotuner on (fixed 224x224 input => the best kernel is picked once)
    """
    global _configured
    if _configured:
        return
    _configured = True
    try:
        import cv2
        cv2.setNumThreads(2)
    except Exception:
        pass
    try:
        import torch
        n = cpu_threads or max(1, min(8, (os.cpu_count() or 4) - 1))
        torch.set_num_threads(n)
        try:
            torch.set_num_interop_threads(max(1, min(2, n)))
        except RuntimeError:           # already started
            pass
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass


def sha1(data: bytes, *extra) -> str:
    h = hashlib.sha1(data)
    for e in extra:
        h.update(repr(e).encode())
    return h.hexdigest()


class LRU:
    """Small thread-safe LRU cache (used for image results so re-uploads / reruns are instant)."""

    def __init__(self, size: int = 8):
        self.size, self._d, self._lock = size, OrderedDict(), threading.Lock()

    def get(self, key, default=None):
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                return self._d[key]
        return default

    def put(self, key, value):
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.size:
                self._d.popitem(last=False)

    def clear(self):
        with self._lock:
            self._d.clear()


class Stopwatch:
    """with Stopwatch() as sw: ...; sw.ms"""

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.ms = (time.perf_counter() - self.t0) * 1000.0
