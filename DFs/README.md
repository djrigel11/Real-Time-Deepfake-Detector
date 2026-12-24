# 🛰️ Real-Time Deepfake Detector System

## ✅ V6 — audit release (see `CHANGELOG.md`)

Blurred faces → *"Unable to recognise the face: insufficient facial data"* (skin-region blur gate) · one person is one person (rebuilt
video tracker with appearance re-identification) · REAL needs 85 % again and carries a limits note · MP4 / C2PA metadata scanned ·
new sound pack embedded in the page (no static-serving dependency) · `python -m tools.validate_media --dir testset` validates everything
on your real media.  **Gemini/Veo clips can still look real to a network that never saw them; retrain with such clips, or use Gemini's
SynthID check for Google-made media.**

## ✅ V5 — reliability release

| Reported problem | Root cause found | Fix |
|---|---|---|
| Blurry photos labelled **AI-generated** | the face quality gate let clearly blurry faces through (σ=2 blur scored 0.63, "ok" below 0.68); no whole-image check; AI label needed no extra proof on soft faces; metadata scan searched raw pixel bytes and treated camera C2PA credentials as AI | whole-image quality gate **before any network runs** ("Image quality too low for reliable analysis."); blur limits re-measured on natural photos; a soft / small / compressed face needs ≈97 % evidence for AI-GENERATED; metadata scan reads only real metadata and ignores C2PA / ordinary words |
| Live camera, several people: most **UNSURE / FAKE**, one REAL | one shared "is human" flag copied from the largest face to every face; greedy face matching let neighbours share smoothed scores; single-frame verdicts; small faces got stricter bars | one **track per person** with its own smoothing, own human check and own verdict; one-to-one matching; a new face needs 2 observations; per-person list in the panel; 1280×720 camera default; up to 10 people |
| Too many **UNSURE** | REAL needed 85 %, flag 70 % (+7 % for soft faces); a strict `decision_config.json` could push thresholds to 99 % | REAL ≥ 70 %, flag ≥ 65 %, UNSURE only in between; UNSURE faces get a **second look** with extra views; calibration can no longer write absurd thresholds |
| **Batch** tab broken | could not be reproduced and verified without a running Streamlit session | **removed completely** (UI, backend, CSV exporter, tests, docs) |
| Analysis sound | – | all old sounds removed; the only sound is your HUD sound `static/sounds/hud_sound.mp3`, played loud and clear for image / video upload and the live scanner |

Setup for beginners: `INSTALL.md`.  Tests: `python -m unittest discover -s tests -t .` (163 tests, no GPU or model needed).

> **Honest limit:** these fixes remove the logic errors and add safeguards. How often your *trained model* is right on real faces still depends on `models/deepfake_best.pt` and its training data; after retraining run `python -m src.calibrate_decision` to fit the thresholds to your data.

## 🔊 V4 — analysis sound, reports, bug fixes

| Area | What changed |
|---|---|
| **Analysis sound** | One sound only: `static/sounds/hud_sound.mp3` (your HUD sound). It loops while an uploaded image / video is analysed and fades out at the verdict. Engine: `ui/audio_engine.js` (unfiltered, boosted through a limiter, volume slider, test button). |
| **Change the sound** | Replace `static/sounds/hud_sound.mp3` with another mp3 (keep the name), then hard-refresh the page. |
| **Live scanner** | The same HUD sound loops while the scanner is running; 🔊 mute button in the panel. |
| **Reports** | HTML report (all evidence embedded, prints to PDF), CSV table and JSON for every image / video result. |
| **Bugs fixed** | A malformed `decision_config.json` (wrong value type) crashed every verdict → values are now validated; an error in the Image tab used `st.stop()` and blanked the other tabs; toggling *CLIP second opinion* did not re-run a video; the scan sound re-fired on every rerun after a failed/cancelled video; the old sound loop lived in a short-lived iframe; defensive guard for an unexpected label in `analyze_image`; CLI crashed on an unreadable image. |

`streamlit` must serve `./static` (`enableStaticServing = true` is already in `.streamlit/config.toml`). Tests: `python -m unittest discover -s tests` (includes the JS engine via Node if installed).

Human-only deepfake forensics with a red/gold sci-fi Streamlit UI.
Verdicts: **REAL / FAKE / AI-GENERATED**, each with a short reason, confidence, Grad-CAM heatmap and watermark/provenance report.

## 🛡️ Trust release — what changed and why

Three faults were reported after testing; each has a root cause and a fix.

| Reported fault | Root cause found in the code | Fix |
|---|---|---|
| **Group photo/video: only one face analysed** | (1) photos were shrunk to 960 px before face search, so far-away people vanished; (2) the face gate rejected turned heads and faces < 40 px *silently*; (3) hard caps of 6 faces / 6 people; (4) the result showed just the "most suspicious" face; (5) video people had to appear in 15 % of frames | Full-resolution detection (up to 2400 px / 1600 px video frames), tolerant head-pose gate, caps raised to **40 faces per photo / 12 people per video**, people who appear briefly are kept. Every face gets **its own verdict card**, a numbered annotated photo, and rejected faces are *listed with the reason* instead of dropped |
| **Deepfake video shown as REAL; AI-GENERATED only with watermarks** | `argmax` always answered, even at 55 %; a swap visible in only some frames was averaged away; the model was trained on one source per class (it learned the *source*, see "Your dataset" below) so unseen deepfakes look "real" | New **decision policy** (`src/decision.py`): REAL needs ≥ 70 % and flagging ≥ 65 % (V5 recalibration, see above); weak/conflicting evidence → **UNSURE**; in video a **frame vote** + "most suspicious 30 % of frames" rule means a partial swap can never be called REAL; optional **CLIP second opinion** (`src/clip_probe.py`) — if it and the CNN disagree the answer is INCONCLUSIVE; **pixel-level forensics** (`src/forensics.py`: noise-inconsistency map, blend-seam analysis, spectral peaks). Thresholds are *measured* by `src/calibrate_decision.py` on an unseen-source split. **Retraining on more sources is still required for real accuracy gains** — see `notebooks/train_colab_v2.ipynb` |
| **Low-quality photo shown as AI-GENERATED** | blur / JPEG blocks resemble generation artefacts and the training data confounded sharpness with class | **Quality gate** (face size, blur, light, contrast, JPEG blockiness, measured on what the model actually sees). Poor faces get **"Image quality too low for reliable analysis"** with the reasons — no class is guessed. Marginal faces need a stricter confidence |

Also new: scan / tick / verdict **sounds** (sidebar toggle + volume, synthesised in the browser, no files), per-face evidence in the JSON report, `test_xdomain` split + unseen-source evaluation.

### Verdicts
`REAL` · `FAKE` · `AI-GENERATED` · `UNSURE` (evidence genuinely too weak / detectors strongly disagree / frames disagree) · `IMAGE QUALITY TOO LOW` (quality gate) · `NO HUMAN FACE` · `NON-HUMAN SUBJECT`.
A file with several people is flagged if **any** analysed person is flagged; REAL only if all analysed people are real.

### Train for trust (Colab)
Open `notebooks/train_colab_v2.ipynb` → it gives direct dataset links (OpenFake, 140k Real and Fake Faces, Celeb-DF, FaceForensics++, DFDC, DF40), builds a source-balanced dataset with a held-out *unseen source*, trains the CNN + CLIP probe, prints the unseen-source accuracy and writes `deepfake_best.pt`, `clip_probe.npz`, `decision_config.json` → copy all three into `models/`.
Without `clip_probe.npz` / `decision_config.json` the app still runs (CNN only, built-in conservative thresholds).
Tests: `python -m unittest discover -s tests` (no GPU needed). Tune the quality gate on your own photos: `python -m src.forensics --image photo.jpg`.

## ⚡ Speed, stability & animation upgrade (this release)
Goal: smooth and efficient, never stuck, results that *play in* instead of popping up.

| Area | Before | Now |
|---|---|---|
| Live scan | camera, AI and browser transfer in ONE loop; every slow AI step froze the picture and the whole page | threaded engine (`src/live.py`): camera runs at full speed, AI always analyses the newest frame (stale frames dropped), picture streamed as MJPEG on `127.0.0.1` (random secret token). Other tabs keep working; camera is released automatically when the tab is closed |
| Live overlay | boxes jumped every N frames | boxes glide (eased), per-face smoothing, CLIP gate and Grad-CAM throttled by *time* (≈1.5 s / 1.2 s) |
| Video | FFmpeg re-encoded EVERY clip first; every frame of the file was decoded; page blocked until done | FFmpeg only as a *repair* when OpenCV cannot read the file; sparse sampling **seeks**; decode runs in a background thread overlapped with face detection; analysis in a worker thread with real stage progress, ETA and a working **Cancel** |
| Annotated video | rendered before the verdict, mp4v file + second FFmpeg pass | verdict shows first; annotated video renders afterwards, frames piped straight into H.264 (`ultrafast`), with Skip |
| CLIP gate | text prompts re-encoded on every call, slow PIL pre-processing, one face at a time | text embeddings computed once, NumPy pre-processing, all faces of a frame in one batch; self-check falls back to the reference path if it ever disagrees |
| Classifier | TTA views = separate passes | all TTA views in ONE batched pass; uint8 tensors moved to the device before normalising; Grad-CAMs of a video computed in one batched backward pass |
| Start-up | first scan paid MTCNN/CLIP/kernel set-up | `warm_up()` once at launch (cached) – first scan is as fast as the next |
| Watermark | per-8x8-block Python loop | vectorised DCT (≈6x faster on a 12 MP photo, results identical on the sample images) |
| Memory / disk | matplotlib figures never closed, 1 GB uploads kept in RAM, FFmpeg temp dirs never deleted | SVG charts (no matplotlib in the UI), uploads stored on disk, all temp files cleaned on new upload / exit |
| Results | popped up instantly | animated: scanning card with real stage ticks → verdict letters drop in, ring gauge sweeps, confidence counts up, bars fill, reason fades in word-by-word, Grad-CAM wipes over the face, chart lines draw themselves. Plays once per result (reruns render it instantly); sidebar toggle + `prefers-reduced-motion` turn it off |
| New controls | – | *Accuracy mode* (Fast / Balanced / Max extra TTA views), live detection size, live Grad-CAM, animation toggle |

Run the checks: `python -m unittest discover -s tests -v` (no GPU or model needed) and `python -m utils.benchmark --image photo.jpg`
to see milliseconds per stage on your machine. Note: video "Quick/Standard" detect faces at 720 px (retrying at full size if none are
found); "Deep/Max" always use full size.

## Architecture
```
frame/image ─► MTCNN detect + landmark alignment (src/preprocess.py)
            ─► HUMAN-ONLY GATE: landmark geometry + optional CLIP zero-shot
               (rejects creatures, hybrids, vampires, cartoons, masks, dolls)
            ─► DeepfakeNet (src/model.py)
                 backbone: EfficientNet / Xception / ResNet / ViT (timm, ImageNet transfer learning)
                 ‖ artifact branch: fixed SRM high-pass filter → small CNN on the noise residual (pixel-level traces)
            ─► Grad-CAM heatmap + noise residual + error-level analysis
            ─► fusion with watermark module (watermark/watermark_check.py)
            ─► verdict + reason (src/detect.py) ─► Streamlit dashboard (app.py, ui/ui.py)
```
Real-time speed: frame skipping (AI runs every N frames, overlay every frame), EMA smoothing, int8 dynamic quantisation on CPU, fp16 autocast on GPU, CLIP gate re-checked only every 10th inference.

## Folder structure
```
deepfake-detector/
├── app.py                  Streamlit entry point
├── setup_env.py            installs deps (handles facenet-pytorch pin conflict)
├── requirements.txt / requirements-extra.txt
├── src/   preprocess.py  model.py  train.py  detect.py        core code
│          decision.py  forensics.py  clip_probe.py  calibrate_decision.py   verdict policy, quality gate + pixel forensics, CLIP probe, threshold calibration
│          video.py  calibration.py  evaluate.py              video pipeline, calibration, evaluation
│          live.py  jobs.py                                    threaded live engine (MJPEG), background jobs (cancel/progress)
├── ui/    ui.py  anim.py  live_panel.py  sounds.py            sci-fi CSS, animated result components, live JS panel, HUD sound (Web Audio)
├── tests/ test_core.py                                        dependency-light tests
├── utils/ config.py helpers.py ffmpeg_utils.py perf.py benchmark.py make_sample_data.py
├── watermark/ watermark_check.py                              provenance / watermark checks
├── models/                 put deepfake_best.pt here
├── data/                   datasets (+ generated samples)
└── notebooks/train_colab_v2.ipynb  (train_colab.ipynb = old)   Colab training
```

## 1 · Setup (VS Code)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
python setup_env.py
```
Python 3.10–3.12 recommended. Optional: install FFmpeg (video normalisation) and `pip install -r requirements-extra.txt`
(decodes the Stable-Diffusion-style invisible watermark).
Open the folder in VS Code, select the `.venv` interpreter; `.vscode/launch.json` has ready run configs.

## 2 · Train on Google Colab
1. Zip this folder as `deepfake-detector.zip`.
2. Open `notebooks/train_colab.ipynb` in Colab, enable a **GPU**, run the cells top to bottom (upload `dataset.zip` + project zip).
3. The notebook auto-labels your dataset from folder names (verify the printed mapping), crops aligned faces, trains, evaluates (confusion matrix, F1) and downloads `deepfake_best.pt`.
4. Copy it to `models/deepfake_best.pt`.

Dataset conventions: class is inferred from the nearest folder name (`real|original|authentic`, `fake|deepfake|swap|manipulated`,
`ai|gan|diffusion|generated|synthetic`). Images and videos both work. Override with `--label-map`.
You need examples of **all three classes**; the AI-generated class needs real generator output (e.g. StyleGAN / diffusion faces).

## 3 · Run
```bash
streamlit run app.py                         # full UI
python -m src.detect --webcam                # OpenCV window, q to quit
python -m src.detect --file photo.jpg        # JSON verdict + heatmaps in outputs/
```
- **Live Scan** tab: toggle the scanner; smooth video with HUD overlay, animated live verdict, ring gauge and Grad-CAM. Works on the machine running Streamlit (run it locally). It runs in the background, so the other tabs stay usable.
- **Image Analysis** tab: upload an image → verdict, reason, probabilities, Grad-CAM, noise residual, ELA, tamper map, JSON export.
- **Video Analysis** tab (new): upload a clip (mp4/avi/mov/mkv/webm/m4v, up to 1 GB) → see *Video upload feature* below.

## Video upload feature
1. Pick an **analysis depth** (Quick 24 / Standard 60 / Deep 120 / Max 240 frames sampled evenly across the clip) and drop a video.
2. Every sampled frame goes through MTCNN → human-only gate. **Each person is tracked separately** (IoU + centre-distance tracker), so a
   clip with a real person and a face-swapped person gives two verdicts.
3. Per-frame probabilities (with flip TTA) are combined per person by a **quality-weighted mean** (blurry / tiny / low-confidence faces
   count less); the report shows frame agreement and frame-to-frame instability.
4. Outputs: overall verdict (most suspicious person), per-person cards, manipulation-probability timeline, the most representative
   frames with Grad-CAM, noise residual + ELA, JSON report and an **annotated video** (boxes, verdicts, per-frame verdict strip; first 2 min).
CLI: `python -m src.detect --file clip.mp4 --frames 120 --annotate` (writes `outputs/clip_annotated.mp4`).
Needs FFmpeg for in-browser playback of the annotated video and for repairing files OpenCV cannot decode (the app still works without it).
Audio is not analysed or kept in the annotated copy.

## Accuracy upgrades (this release)
| Where | Change | Needs retraining? |
|---|---|---|
| Inference | Flip **test-time augmentation** (sidebar toggle; off in Live mode) | no |
| Inference | **Temperature calibration** read from the checkpoint (`temperature`) → more honest confidences | run `python -m src.evaluate --save-temperature` once, or retrain |
| Video | Quality-weighted, trimmed temporal aggregation; per-person tracking; CLIP gate decided by majority vote of 3 frames (old code could analyse a creature video after the first frames) | no |
| Training | Random-resized-crop, rotation, down-scaling, noise, random-erasing, 50% JPEG; **EMA weights**; warm-up + cosine LR per step; calibration saved automatically | yes (Colab) |
| Preprocess | 12 frames per training video (was 8) in the notebook | yes |
| Tooling | `src/evaluate.py`: accuracy / macro-F1 / ECE with and without TTA, confusion matrix | no |
Measure before/after on your own test split with `python -m src.evaluate` — gains depend on your data; the best lever is still more diverse
training data (several face-swap methods, several generators, compressed video).

## Your dataset: findings (dataset.zip, 9,122 JPEGs)
| Folder | Files | Looks like | Size | Median sharpness (Laplacian var) |
|---|---|---|---|---|
| `real` | 2,125 | wild portrait photos (FFHQ-style) | 256×256 | ~966 |
| `Fake` | 3,023 | Celeb-DF face-swap video frames (DF40) | 260×260 | ~13 |
| `Ai_Generated` | 3,974 | OpenFake generator images | 260×260 | ~134 |
Folder names map correctly (`real`→real, `Fake`→fake, `Ai_Generated`→ai_generated); no cross-class duplicates.
**Problem:** each class comes from a different source, so resolution (256 vs 260), sharpness and JPEG level separate the classes by themselves.
A validation F1 of 0.997 therefore mostly proves the model can recognise the *source*, and it will probably call blurry/low-res REAL video
"FAKE". Frames of one video also sit in neighbouring file numbers and used to leak across train/val/test.
What this release does about it: `--degrade-p` (blur/low-res/JPEG on ALL classes), `--block-split 100` (neighbouring frames stay in one split),
fallback for tight face crops MTCNN cannot re-detect, and `python -m src.evaluate` now also scores a degraded copy of the test set and warns
if accuracy collapses. **Best fix:** add real images matched to each source (real frames from Celeb-DF real videos, the real set of OpenFake)
and keep one generator/identity group out of training as a true test set.

## 4 · Smoke test with sample data (no real dataset needed)
```bash
python -m utils.make_sample_data                       # writes data/sample/ and data/sample_faces/
python -m src.train --data data/sample_faces --epochs 2 --warmup 1 --batch-size 8 --no-pretrained --out models_smoke
```
`data/sample/test_images/` holds `signed_sample.png` (valid watermark), `tampered_sample.png` (edited after signing),
`unsigned_sample.png`, `ai_metadata_sample.png` (fake generator metadata) — upload them to see the watermark panel work.
Sign your own images: `python -m watermark.watermark_check embed in.png signed.png` (save lossless PNG).
The synthetic training images are procedural textures, not faces — they only prove the code runs.

## Digital watermark module — what it does and doesn't do
| Signal | Meaning |
|---|---|
| Provenance signature (DCT-QIM) | File matches a copy signed by *this* project; block-level tamper map shows edits. Survives JPEG ≥ ~85; breaks on crop/resize/heavy compression. |
| Generator metadata | EXIF / PNG text / C2PA / IPTC AI markers → AI-generated |
| Invisible generator watermark | Default Stable-Diffusion-style payload (optional package) |
| Spectral score | Upsampling peaks; weak, informational only |
It cannot detect arbitrary hidden watermarks, and absence of a watermark proves nothing. Set `DFD_WATERMARK_KEY` for your own key.

## Limitations (please read)
- Accuracy is whatever your training data supports. Detectors generalise poorly to unseen generators and heavy compression; always report held-out test metrics. Treat output as decision support, not proof.
- Human-only gate is a heuristic (MTCNN + landmark geometry + CLIP). Strict by design: strong profile views may be rejected; a photorealistic fictional-creature deepfake could still pass. Toggle CLIP in the sidebar (first use downloads ~600 MB).
- Without `models/deepfake_best.pt` the app runs the human gate and watermark checks only and says so.
- Webcam capture uses OpenCV on the host machine, so remote/cloud deployment needs a WebRTC component instead.
