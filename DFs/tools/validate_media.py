"""Validate the WHOLE detector on YOUR real media - one command, explicit pass / fail rules.

    python -m tools.validate_media --dir testset            (add --csv report.csv, --frames 60, --no-clip)

Put files into these folders (any folder may be missing or empty; video folders take .mp4 .mov .avi .mkv .webm):

    testset/real_images/            authentic photos of one or more people          PASS = REAL        FAIL = flagged FAKE / AI-GENERATED
    testset/ai_images/              AI-generated portraits (Midjourney, SD, Gemini)  PASS = AI / FAKE   FAIL = REAL  <- critical
    testset/blurry_faces/           blurred / tiny / smudged faces                   PASS = FACE NOT RECOGNISABLE   FAIL = any REAL / FAKE / AI call
    testset/no_face/                landscapes, objects, animals, text               PASS = NO HUMAN FACE
    testset/single_person_video/    real clips with exactly ONE person               PASS = 1 person and REAL   FAIL = 2+ people or flagged
    testset/multi_person_video/     clips with several people; name them x_2p.mp4, x_3p.mp4 ... for the exact head-count
    testset/ai_video/               AI-generated clips (Gemini / Veo, Sora, Kling...) PASS = AI / FAKE   FAIL = REAL  <- critical
    testset/low_quality_video/      heavily compressed / tiny / dark clips           PASS = UNSURE or NOT RECOGNISABLE

SAFE = the app abstained instead of guessing (not a failure, but not a success either).  CHECK = needs your eyes.
Exit code 1 when any FAIL exists, so it can be used as a release gate.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

FLAGGED = ("fake", "ai_generated")
ABSTAIN = ("inconclusive", "unclear")
NO_FACE = ("no_human", "non_human")
CATEGORIES = ("real_images", "ai_images", "blurry_faces", "no_face", "single_person_video", "multi_person_video", "ai_video",
              "low_quality_video")
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VID_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def expected_people(name: str):
    m = re.search(r"_(\d+)p\b", name)
    return int(m.group(1)) if m else None


def judge(category: str, verdict: str, people: int | None = None, name: str = "") -> tuple:
    """(PASS | SAFE | CHECK | FAIL, why) for one result. `verdict` is the internal key (real, fake, ai_generated, inconclusive, ...)."""
    v = verdict
    if category == "real_images":
        return ("PASS", "authentic -> REAL") if v == "real" else ("SAFE", "abstained") if v in ABSTAIN else \
            ("FAIL", "false alarm: authentic photo flagged") if v in FLAGGED else ("FAIL", f"unexpected '{v}'")
    if category == "ai_images":
        return ("PASS", "AI image flagged") if v in FLAGGED else ("SAFE", "abstained (AI image not caught, but not passed as real)") \
            if v in ABSTAIN else ("FAIL", "CRITICAL: AI image passed as REAL") if v == "real" else ("FAIL", f"unexpected '{v}'")
    if category == "blurry_faces":
        return ("PASS", "face not recognisable") if v == "unclear" else ("SAFE", "unsure") if v == "inconclusive" else \
            ("FAIL", f"verdict '{v}' on a blurry face (should abstain)")
    if category == "no_face":
        return ("PASS", "no human face") if v in NO_FACE else ("FAIL", f"verdict '{v}' but there is no face")
    if category == "single_person_video":
        if people is not None and people != 1:
            return "FAIL", f"{people} people reported for a one-person clip"
        return ("PASS", "1 person, REAL") if v == "real" else ("SAFE", "1 person, abstained") if v in ABSTAIN else \
            ("FAIL", "false alarm on real footage") if v in FLAGGED else ("FAIL", f"unexpected '{v}'")
    if category == "multi_person_video":
        want = expected_people(name)
        if people is None:
            return "FAIL", "no people count"
        if want is not None:
            return ("PASS", f"{people} people") if people == want else ("FAIL", f"{people} people, expected {want}")
        return ("PASS", f"{people} people") if people >= 2 else ("FAIL", f"{people} person(s), expected 2+")
    if category == "ai_video":
        return ("PASS", "AI video flagged") if v in FLAGGED else ("SAFE", "abstained (AI video not caught, but not passed as real)") \
            if v in ABSTAIN else ("FAIL", "CRITICAL: AI video passed as REAL") if v == "real" else ("FAIL", f"unexpected '{v}'")
    if category == "low_quality_video":
        return ("PASS", "abstained") if v in ABSTAIN else ("CHECK", f"class verdict '{v}' on a low-quality clip - verify by eye")
    return "CHECK", "unknown category"


def collect(root: Path) -> list:
    items = []
    for cat in CATEGORIES:
        d = root / cat
        if d.is_dir():
            ext = VID_EXT if cat.endswith("video") else IMG_EXT
            items += [(cat, p) for p in sorted(d.iterdir()) if p.suffix.lower() in ext]
    return items


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--no-clip", action="store_true")
    a = ap.parse_args(argv)
    items = collect(Path(a.dir))
    if not items:
        print(f"No media found under {a.dir}. Create the folders listed in --help and add files.")
        return 2
    import cv2
    from src.detect import DEFAULT_WEIGHTS, DeepfakeDetector
    det = DeepfakeDetector(a.weights or DEFAULT_WEIGHTS, use_clip_gate=not a.no_clip).warm_up()
    if not det.ready:
        print("No model weights (models/deepfake_best.pt): the classifier cannot be validated.")
        return 2
    rows = []
    print(f"{'category':22s} {'file':34s} {'verdict':22s} {'conf':>6s} {'ppl':>3s}  result")
    for cat, p in items:
        try:
            if cat.endswith("video"):
                res = det.analyze_video(str(p), max_frames=a.frames)
                people = int(res.meta.get("people_tracked", len(res.tracks)))
            else:
                img = cv2.imread(str(p))
                if img is None:
                    raise ValueError("cannot read image")
                res = det.analyze_image(img, raw=p.read_bytes())
                people = None
            status, why = judge(cat, res.verdict, people, p.stem)
            row = [cat, p.name, res.display, f"{res.confidence:.2f}", "" if people is None else people, status, why, res.reason[:140]]
        except Exception as e:                                        # one broken file must not stop the run
            row = [cat, p.name, "ERROR", "", "", "FAIL", f"{type(e).__name__}: {e}", ""]
        rows.append(row)
        print(f"{row[0]:22s} {row[1][:34]:34s} {row[2][:22]:22s} {row[3]:>6s} {str(row[4]):>3s}  {row[5]}: {row[6]}")
    tally = {k: sum(r[5] == k for r in rows) for k in ("PASS", "SAFE", "CHECK", "FAIL")}
    critical = sum("CRITICAL" in r[6] for r in rows)
    print(f"\nTOTAL {len(rows)}: {tally}   critical (AI passed as REAL): {critical}")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["category", "file", "verdict", "confidence", "people", "status", "why", "reason"])
            w.writerows(rows)
        print("CSV written:", a.csv)
    return 1 if tally["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
