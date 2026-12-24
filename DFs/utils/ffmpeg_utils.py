"""FFmpeg helpers (optional: everything degrades gracefully when ffmpeg is absent)."""
from __future__ import annotations
import json, shutil, subprocess, tempfile
from pathlib import Path


def available() -> bool:
    return shutil.which("ffmpeg") is not None


def probe(path: str) -> dict:
    if shutil.which("ffprobe") is None:
        return {}
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name,width,height,r_frame_rate,duration", "-of", "json", path], timeout=30)
        return json.loads(out).get("streams", [{}])[0]
    except Exception:
        return {}


def normalize_video(src: str, max_height: int = 720, fps: int = 25, dst_dir: str | None = None,
                    timeout: int = 900) -> str | None:
    """Transcode to H.264/yuv420p, capped height and fps, so OpenCV decodes any container reliably.
    Only used as a REPAIR step (see video.needs_normalize) - it is slow on long clips, so it is skipped for files
    OpenCV can already read."""
    if not available():
        return None
    dst = str(Path(dst_dir or tempfile.mkdtemp(prefix="dfd_")) / "normalized.mp4")
    cmd = ["ffmpeg", "-y", "-i", src, "-an", "-vf", f"scale=-2:'min({max_height},ih)',fps={fps}",
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p", "-threads", "0", dst]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=timeout)
        return dst
    except Exception:
        return None
