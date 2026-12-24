"""Central configuration."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
DEFAULT_WEIGHTS = MODELS_DIR / "deepfake_best.pt"

CLASSES = ["real", "fake", "ai_generated"]
DISPLAY = {
    "real": "REAL", "fake": "FAKE", "ai_generated": "AI-GENERATED",
    "inconclusive": "UNSURE", "unclear": "FACE NOT RECOGNISABLE",
    "no_human": "NO HUMAN FACE", "non_human": "NON-HUMAN SUBJECT", "unverified": "MODEL NOT LOADED", "scanning": "ANALYSING",
}
COLORS = {  # hex
    "real": "#3dffb0", "fake": "#ff2a3d", "ai_generated": "#ffc247",
    "inconclusive": "#b69cff", "unclear": "#6fb7d6",
    "no_human": "#8a8a99", "non_human": "#8a8a99", "unverified": "#8a8a99", "scanning": "#c9b8ff",
}
SHORT = {"real": "REAL", "fake": "FAKE", "ai_generated": "AI-GEN", "inconclusive": "UNSURE", "unclear": "UNCLEAR FACE",
         "no_human": "NO FACE", "non_human": "SKIPPED", "unverified": "NO MODEL", "scanning": "ANALYSING"}   # compact labels for boxes on images / video
# Verdicts that are a statement about authenticity (the others say "no verdict could be given").
CLASS_VERDICTS = ("real", "fake", "ai_generated")
NO_VERDICT = ("inconclusive", "unclear", "no_human", "non_human", "unverified")

# ---- group photos / videos: how many people are analysed
MAX_FACES_IMAGE = 40          # was 6
MAX_PEOPLE_VIDEO = 12         # was 6
MAX_FACES_LIVE = 10           # live scanner: faces classified per step (each one independently; was 6)

# ---- face-quality gate (a file that is too small / blurry / dark / over-compressed gets "FACE NOT RECOGNISABLE / insufficient facial data", never a guess)
# Blur is measured with the Crete blur-extent on the 224 px crop the network receives (0 = sharp ... 1 = blurry).
# Measured on natural photos: sigma-2 Gaussian blur ~0.63, a face enlarged 4x ~0.60, sigma-3 ~0.74 (see tests/test_quality_gate.py).
# The previous limits (0.68 / 0.80) let clearly blurry faces through as "good", and the network then called them AI-GENERATED.
MIN_FACE_PX_DETECT = 32       # MTCNN does not look for faces smaller than this (native pixels)
MIN_FACE_PX_ANALYSE = 64      # below: face is listed but "too small to analyse"
MARGINAL_FACE_PX = 96         # 64..96: analysed with stricter confidence requirements
BLUR_POOR, BLUR_MARGINAL = 0.66, 0.54        # Crete blur extent 0 (sharp) .. 1 (blurry)
# Blur of the SKIN region only (nose / cheeks / mouth of the aligned crop). Measured: the user's smudged face 0.78, sharp natural
# texture <= 0.37, sigma-2.2 Gaussian blur 0.67.
CORE_BLUR_POOR, CORE_BLUR_MARGINAL = 0.72, 0.60
CORE_BLUR_SMEAR, CORE_RATIO_SMEAR = 0.60, 0.08   # skin blurry AND < 8 % of the detail of the sharp surroundings => face smeared
BLOCK_POOR, BLOCK_MARGINAL = 1.75, 1.35      # JPEG 8x8 blockiness ratio (1.0 = none)
DARK_POOR, BRIGHT_POOR = 28.0, 238.0         # mean luminance limits
CONTRAST_POOR = 14.0                         # luminance std-dev below this = flat / washed-out

# ---- whole-image quality gate (src/forensics.assess_image), run BEFORE any neural network
IMG_MIN_SIDE_POOR = 96        # longest side below this (px): nothing reliable can be analysed
IMG_BLUR_POOR, IMG_BLUR_MARGINAL = 0.70, 0.56   # blur of the SHARPEST tile of the picture (bokeh backgrounds do not count)
IMG_NOISE_POOR, IMG_NOISE_MARGINAL = 28.0, 14.0  # estimated sensor-noise sigma (grey levels, Immerkaer)
IMG_BLOCK_POOR, IMG_BLOCK_MARGINAL = 2.2, 1.5   # global JPEG blockiness ratio
IMG_DARK_POOR, IMG_BRIGHT_POOR = 18.0, 242.0
IMG_CONTRAST_POOR = 10.0
QUALITY_TOO_LOW_MSG = "Image quality too low for reliable analysis."      # the WHOLE picture is unusable
FACE_UNREADABLE_MSG = "Unable to recognise the face: insufficient facial data."   # a face was found but carries too little detail

DECISION_CONFIG = MODELS_DIR / "decision_config.json"   # written by src/calibrate_decision.py
CLIP_PROBE = MODELS_DIR / "clip_probe.npz"               # written by src/clip_probe.py (optional second opinion)
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

# Video tab: "analysis depth" -> number of frames sampled across the clip
VIDEO_DEPTH = {"Quick": 24, "Standard": 60, "Deep": 120, "Max": 240}

# Key used by the demo provenance watermark (override with env var for real use)
WATERMARK_KEY = os.environ.get("DFD_WATERMARK_KEY", "deepfake-detector-demo-key")
