# INSTALL — Real-Time Deepfake Detector (beginner guide)

No database is used. There is no build step: Streamlit runs the Python files directly.
Needs **Python 3.10, 3.11 or 3.12** (check with `python --version`; install from https://www.python.org/downloads/ and tick
"Add Python to PATH" on Windows). The first launch downloads about 600 MB (CLIP model) when the *strict human-only gate* is on, so be online once.

## 1. Open the project in VS Code
1. Unzip `DFs.zip`.
2. VS Code → **File → Open Folder…** → choose the `DFs` folder.
3. **Terminal → New Terminal** (this opens a terminal inside the folder).

## 2. ONE copy-paste block — Windows (PowerShell, the default VS Code terminal)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python setup_env.py
python -m unittest discover -s tests -t .
streamlit run app.py
```
If PowerShell refuses to activate: run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, then repeat.

## 2b. ONE copy-paste block — macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python setup_env.py
python -m unittest discover -s tests -t .
streamlit run app.py
```
The browser opens at http://localhost:8501. The line with `unittest` should end in `OK` (163 tests, takes ~20 s, needs no GPU or model).

## 3. Every command, one by one
| Purpose | Windows PowerShell | macOS / Linux |
|---|---|---|
| Create virtual environment | `python -m venv .venv` | `python3 -m venv .venv` |
| Activate it (every new terminal) | `.\.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |
| Install everything (handles the facenet-pytorch pin) | `python setup_env.py` | `python setup_env.py` |
| …or manually | `pip install -r requirements.txt` then `pip install --no-deps facenet-pytorch==2.6.0` | same |
| Optional: invisible-watermark decoder | `pip install -r requirements-extra.txt` | same |
| Optional: FFmpeg (repairs odd videos) | `winget install Gyan.FFmpeg` | `brew install ffmpeg` / `sudo apt install ffmpeg` |
| Environment variable (optional watermark key) | `$env:DFD_WATERMARK_KEY="my-secret"` | `export DFD_WATERMARK_KEY="my-secret"` |
| Run the tests | `python -m unittest discover -s tests -t .` | same |
| **Development server** (auto-reload on save is off by design) | `streamlit run app.py` | same |
| Single image / video from the command line | `python -m src.detect --file photo.jpg` | same |
| Webcam in a plain OpenCV window | `python -m src.detect --webcam` | same |
| Per-stage speed on your PC | `python -m utils.benchmark --image photo.jpg` | same |
| **Build** | not needed (optional syntax check: `python -m compileall -q .`) | same |
| **Production run (this PC only; webcam needs a local machine)** | `streamlit run app.py --server.headless true --server.port 8501` | same |
| Production run reachable from other PCs (no live webcam there) | `streamlit run app.py --server.headless true --server.address 0.0.0.0 --server.port 8501` | same |
| **Validate on YOUR media** (real model; see `python -m tools.validate_media --help` for the folder layout) | `python -m tools.validate_media --dir testset --csv report.csv` | same |
| Check a photo with your own eyes (quality numbers) | `python -m src.forensics --image photo.jpg` | same |

## 4. Model files (put in `models/`)
- `deepfake_best.pt` — already included. Without it the app only does the quality / human / watermark checks.
- `clip_probe.npz` and `decision_config.json` — optional; produced by `notebooks/train_colab_v2.ipynb` on Google Colab.
  After retraining run `python -m src.calibrate_decision --data <faces folder>` to fit the thresholds to your data.

## 5. Using the app
- **LIVE SCAN**: toggle *ACTIVATE*. Set *Camera resolution* in the sidebar (1280×720 is better for groups; 640×480 for slow PCs).
  Each person gets their own box and label; "ANALYSING…" shows for about half a second after a face appears.
- **IMAGE ANALYSIS**: drop a photo. A blurry / tiny / dark / heavily compressed one answers *"Image quality too low for reliable analysis."*
- **VIDEO ANALYSIS**: drop a clip.
- Browsers only play sound after a click or upload; use the sidebar *Test sound* button.

## 6. Troubleshooting
| Problem | Fix |
|---|---|
| `streamlit` not found | the virtual environment is not active → run the activate command again |
| Camera does not open | close Zoom/Teams/Camera app; change *Camera index* (0, 1, 2) in the sidebar |
| First start is slow | models load once and are cached; the CLIP gate downloads once. Switch off *Strict human-only gate* to skip it |
| No sound / old sound | the sidebar must say `Sound: hud-sound-user-v1`; click once in the page, press *Test sound*, check the volume slider, hard-refresh with Ctrl+F5. A small orange notice appears bottom-left if a sound fails to load |
| A person is listed twice / blurred face gets a verdict | run `python -m tools.validate_media` and send me the CSV; the app now abstains on faces it cannot read |
| Everything is "UNSURE" | delete `models/decision_config.json` to return to the built-in balanced thresholds, then recalibrate |
| `pip` conflicts with facenet-pytorch | use `python setup_env.py`, not `pip install -r` alone |

## 7. Stop / reset
`Ctrl+C` in the terminal stops the server. To start clean: delete the `.venv` folder and repeat §2.

## 8. Check these on YOUR machine once (they could not be run where this version was built)
0. **Fastest way:** create the `testset/` folders (see `python -m tools.validate_media --help`), add a few real files per folder, run `python -m tools.validate_media --dir testset --csv report.csv`. Any `FAIL` line names the file and the reason.
1. `streamlit run app.py` starts without a red error box; all four tabs open (LIVE, IMAGE, VIDEO, ABOUT — there is no BATCH tab any more).
2. Image tab: a sharp photo of a person → a verdict; the same photo blurred heavily (e.g. in Paint) → "Image quality too low…".
3. Live tab with 2–4 people in view: every face has its own box and label; the chips under the verdict list each person (P1, P2…).
4. Press *Test sound*, then analyse an image: your HUD sound plays during the scan and fades out at the verdict.
5. If your trained model is still too eager to say FAKE/UNSURE on your own photos, tune `models/decision_config.json` with `src.calibrate_decision`.
