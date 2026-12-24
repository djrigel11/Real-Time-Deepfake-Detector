"""One-shot installer: handles the facenet-pytorch version-pin conflict."""
import subprocess, sys

def run(*args):
    print(">", *args)
    subprocess.check_call([sys.executable, "-m", "pip", *args])

if __name__ == "__main__":
    run("install", "--upgrade", "pip")
    run("install", "-r", "requirements.txt")
    run("install", "--no-deps", "facenet-pytorch==2.6.0")
    print("\nDone. Optional extras: pip install -r requirements-extra.txt")
    print("FFmpeg (optional, video preprocessing): https://ffmpeg.org/download.html")
