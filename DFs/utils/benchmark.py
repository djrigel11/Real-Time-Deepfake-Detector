"""Measure where the time goes on YOUR machine:   python -m utils.benchmark [--image photo.jpg] [--no-clip]

Prints milliseconds per pipeline stage (median of several runs, after warm-up) and the resulting live-scan AI rate."""
from __future__ import annotations
import argparse
import statistics
import time

import cv2
import numpy as np


def med(fn, n=7):
    fn()                                           # warm-up
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="a photo containing a face (needed for the detection / CLIP timings)")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--no-clip", action="store_true")
    a = ap.parse_args()

    from src.detect import DeepfakeDetector, LiveAnalyzer
    from utils.config import DEFAULT_WEIGHTS
    t = time.perf_counter()
    det = DeepfakeDetector(a.weights or DEFAULT_WEIGHTS, use_clip_gate=not a.no_clip).warm_up()
    print(f"device: {det.device} | model ready: {det.ready} | start-up + warm-up: {time.perf_counter() - t:.1f}s\n")

    crops = [(np.random.rand(224, 224, 3) * 255).astype(np.uint8)] * 4
    if det.ready:
        for lvl, name in ((0, "no TTA"), (1, "mirror TTA"), (2, "mirror+zoom TTA")):
            print(f"classifier, 1 face, {name:16s}: {med(lambda: det._infer(crops[:1], tta_level=lvl)):7.1f} ms")
        print(f"classifier, 4 faces, no TTA        : {med(lambda: det._infer(crops, tta_level=0)):7.1f} ms")
        print(f"Grad-CAM, 1 face                   : {med(lambda: det._cam(crops[0])):7.1f} ms")
    if a.image:
        bgr = cv2.imread(a.image)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for side in (320, 480, 640, 960):
            print(f"face detection @ {side:3d}px            : {med(lambda: det.detect_faces(rgb, check_clip=False, max_side=side)):7.1f} ms")
        if det.extractor.clip is not None:
            faces = det.detect_faces(rgb, check_clip=False)
            if faces:
                print(f"CLIP human gate, 1 face            : {med(lambda: det.extractor.clip.is_human_batch([faces[0].crop])):7.1f} ms")
        print(f"watermark/provenance check         : {med(lambda: det.wm.check(bgr, open(a.image, 'rb').read())):7.1f} ms")
        an = LiveAnalyzer(det, detect_side=480)
        ms = med(lambda: an.step(bgr), n=15)
        print(f"\nlive AI step @480px (typical)      : {ms:7.1f} ms  ->  ~{1000 / ms:.1f} AI updates/s "
              f"(the camera picture itself runs at full camera speed, independent of this)")
    else:
        print("\n(pass --image photo.jpg to time detection, the CLIP gate and the live step)")


if __name__ == "__main__":
    main()
