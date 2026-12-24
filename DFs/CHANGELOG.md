# CHANGELOG

## V10 - Gemini images no longer pass as REAL when they still carry Google provenance

- **Symptom:** Gemini-generated images were scored REAL by the CNN (it never saw Gemini output) and nothing at file level contradicted it.
- **Fixes (watermark/watermark_check.py, src/detect.py):**
  - PNG `caBX` and WebP `C2PA` chunks (where Gemini's Content Credentials live) are now read; before only JPEG/PNG-text/WebP-EXIF/XMP were.
  - New Google markers in metadata only: "Made with Google AI", Gemini, Imagen 3/4, Nano Banana, SynthID text, compositeSynthetic.
    Bare "google" is deliberately not a marker (Pixel cameras also write C2PA).
  - New visible-logo detector for the Gemini sparkle in the bottom-right corner (multi-scale template match + position, contrast and symmetry checks) -> AI-GENERATED (93 %).
  - The "no markers found" text now says plainly that Google SynthID is invisible and cannot be checked here.
- **Limits:** SynthID itself cannot be decoded outside Google; screenshots, crops and re-encodes remove metadata and the sparkle.
  The sparkle detector was tested on synthetic stamps (72/72) and 411 clean images (0 false positives), not on real Gemini files.
- Tests: `tests/test_gemini_provenance.py`.

## V8 - one sound: the user's HUD sound
- **Removed completely:** all 10 generated WAV sounds, the old `custom/scan_loop.mp3`, `tools/make_sounds.py`, the sound licence file, the
  built-in synthesised backup tones and the old verdict / tick / stage / lock cues.
- **Added:** `static/sounds/hud_sound.mp3` (your uploaded file, unmodified) as the only sound. `ui/sounds.py` embeds it in the page;
  `ui/audio_engine.js` (engine v6) plays it unfiltered, boosted about +7 dB through a limiter (loud, no clipping).
- **Upload (image and video):** the sound starts when the analysis starts, loops, and fades out when the verdict is ready or the scan stops.
- **Live scanner:** the sound loops while the scanner is running; the panel's SOUND button mutes it.
- Sidebar: sound toggle, volume slider (default 100 %), *Test sound* button. Nothing else in the project was changed.
- Tests: sound tests rewritten for the single file (`tests/test_sounds_report.py`, `tests/audio_engine_node_test.js`); report tests kept.

## V7 - sci-fi scanner sound pack
- **Why:** the old `hud-datastream-v2` loop was 43 % sub-bass drone (41/62 Hz) plus random-pitch blips and random 6-10 kHz sparkle, which sounded eerie.
- **New pack `scifi-scanner-v1`** (`tools/make_sounds.py`, still 100 % synthesised, CC0): 120 BPM, C major / A minor, plucked arpeggio over
  Cmaj9-Am9-Fmaj7-G6, a scan beam that sweeps left to right every 4 s, soft pad, round bass pulse, data ticks, ping-pong echo.
  New power-up, tick, stage-complete and target-lock cues. Verdict stingers unchanged.
- **Engine v5** (`ui/audio_engine.js`): progress no longer speeds the loop up (it pushed it out of tune); it only opens the filter (5 -> 14 kHz)
  and raises the level. The backup synth now matches the new style.
- Test: `test_scan_loop_is_clean_scifi_not_eerie` (no drone, in key).

## V6 — audit release (second round, driven by your screenshots)

V5 passed its own tests but failed on real media. This round starts from the evidence: your two screenshots were used as real
test data (`tests/fixtures/`), every root cause was **reproduced on the previous code first**, and each fix has a regression test.
Honest scope: the build sandbox still has no PyTorch / Streamlit / webcam / Gemini clip, so your trained network was not run.
Everything around it (decoding, quality gates, tracking, decision policy, provenance, audio engine) is tested with real files;
the classifier is a stand-in. `tools/validate_media.py` runs the same checks on YOUR media with the real model.

### 1. Blurred face labelled "AI-GENERATED 92 %"  → now "FACE NOT RECOGNISABLE / insufficient facial data"
- **Root cause (reproduced):** V5 measured blur on the *whole* 224 px crop. In your image the hair strands are sharp, so the crop
  scored **0.33 ("sharp")** while the skin of the same face scores **0.83 (hopelessly blurred)**. The network then guessed AI.
- **Fix** `src/forensics.py` `face_core_measures()`: blur and detail are now measured on the **skin window** (nose / cheeks / mouth)
  of the aligned crop, plus a "face smeared while the rest is sharp" rule. Limits `CORE_BLUR_*` in `utils/config.py`.
  Your face: skin blur 0.83, detail ratio 0.005 → *poor*. Sharp natural textures: 0.21–0.45 → *ok*.
- **Wording:** "Unable to recognise the face: insufficient facial data." (face level), "Image quality too low for reliable analysis."
  (whole picture); labels FACE NOT RECOGNISABLE / UNCLEAR FACE. No AI/fake verdict is attempted. Live boxes show "UNCLEAR FACE".
- Tests: `tests/test_quality_gate.py::UsersBlurredFace` (image path, live path, the classifier is never even called).

### 2. Analysis sound "not changed"
- **Root causes found:** (a) the engine ran the scan loop through a **700 Hz low-pass** (live: 1100 Hz) tuned for the old dark hum, so the
  new loop's blips (1.5–10 kHz) were filtered away and it still sounded like the old drone; (b) any load failure silently played the
  **old built-in synth** (hum + radar sweeps); (c) sounds depended on Streamlit's static-file serving, which silently switches off when
  the app is started from another folder (Streamlit reads `.streamlit/config.toml` from the current directory), and were fetched
  with `force-cache`.
- **Fix** `ui/audio_engine.js` (v4), `ui/sounds.py`: low-pass retuned (3.2 kHz → 12.5 kHz with progress); the pack is **embedded in the
  page** (base64, sent once per session) so no static serving, no cache; fetched files use revalidation; the fallback synth was rebuilt
  in the new style (sub bed + clustered blips) and a **visible notice** appears if any sound fails to load; old engines are forced out
  by the version bump. Pack rendered at 32 kHz (3.3 MB). The sidebar shows `Sound pack: hud-datastream-v2`.
- Tests: Node engine test (14 checks: embedded pack plays with zero fetches, custom files win, one notice on failure, old low-pass /
  hum / radar sweep absent from the source) and Python tests (embedded bytes identical to the files, engine version).

### 3. Gemini-generated video classified REAL
- **Root cause 1 (mine, reproduced from your screenshot):** the card said REAL **76.1 %**. Under the V4 policy (REAL needs 85 %) that is
  UNSURE; V5 lowered the bar to 70 % to reduce "Unsure" and turned it into REAL. **Restored `thr_real = 0.85`** (a fake passing as
  authentic is the worst error). Test uses your exact numbers (45 frames, 92 % agreement, 76 % real → UNSURE).
- **Root cause 2 (V5 regression):** my metadata rewrite understood only JPEG/PNG/WebP, so **MP4 metadata was no longer scanned at all**.
  New `WatermarkChecker.file_metadata_blobs()` reads ISO-BMFF atoms (moov/udta/meta/ilst, XMP, `uuid` boxes where C2PA credentials live),
  never the media data. A C2PA manifest that declares `trainedAlgorithmicMedia` (or a generator name such as Veo) → AI-GENERATED even if
  the network says real; camera C2PA credentials do **not** count as AI. Tests with real MP4 files incl. an FFmpeg-tagged one.
- **Root cause 3 (cannot be fixed by code alone):** the network only knows the generators in its training data. Veo's SynthID
  watermark is proprietary (no public local detector), and re-encoding / screen-recording strips metadata. So a REAL verdict now carries a
  standing "Limits of this check" note, and for Google-made media Gemini's own SynthID verification is the authoritative test.
  To catch such clips you need them in the training data (see notebooks) and then `python -m src.calibrate_decision`.

### 4. One person shown as two
- **Root cause (reproduced on the old code: 2 tracks of 9 and 46 observations, exactly as in the screenshot):** the old tracker linked a face to
  the previous sample only if it overlapped or moved < 0.6 face-widths. A head turn + zoom jumps further, so the woman **started a new track**;
  nothing remembered what she looked like, nothing knew "one person cannot appear twice in a frame", and any track with 2 sightings counted as a person.
- **Rebuilt** as `src/person_tracking.py`: duplicate boxes removed per frame; one-to-one Hungarian assignment using position, size and
  **appearance** (skin / hair / background colour + histogram, validated on your thumbnails: same woman d = 0.24, worst augmented 0.42, a
  different person 0.89); a far jump is allowed when the look matches, a link is refused when it clearly does not (cut to somebody else
  in the same spot); **tracklet merging** of tracks that never share a frame (cannot-link); unreadable fragments are *ignored detections*, not
  "Person 2". `video.py` now reports `merged_tracks`, `duplicate_boxes_removed`, `ignored_unreadable_detections`.
- Limit: appearance is colour-based, so it identifies "the same person in the same clip", not people in general; two different people with
  near-identical colouring who never share a frame can be merged.
- Tests: `tests/test_person_tracking.py` (17: unit + real MP4 end-to-end).

### 5. Further findings from the audit
- `_second_look` guarded only the network call; a malformed result could crash a scan → whole refinement now guarded + test.
- Headline of a video ignored people too blurry to judge → the one-person clip got a confident REAL from a fragment (see 4).
- `calibrate_decision` clamp (V5) kept; thresholds can never exceed 0.90 from a file.
- Error handling verified: corrupt / empty / truncated / missing video → one clear message; 1×1, black, white, grey images → "unclear".
- Result cards: explanation text is generated from Grad-CAM *attention*, not proof; treat it as a hint.

### 6. Validation tooling and tests
- `tools/validate_media.py`: put your real media in `testset/{real_images,ai_images,blurry_faces,no_face,single_person_video,
  multi_person_video,ai_video,low_quality_video}/` and run `python -m tools.validate_media --dir testset --csv report.csv`
  → PASS / SAFE / CHECK / FAIL per file; "AI passed as REAL" is reported as CRITICAL; exit code 1 on any FAIL.
- `tests/test_scenarios.py`: the same categories through the real pipeline with real MP4 files (stand-in classifier).
- **163 Python tests** (was 110) + 14 audio-engine checks.

---

## V5 — reliability release

Priorities: accuracy and reliability over new features. Every change below has a regression test (`tests/`), and the two
live-scanner bugs and the false-AI bug were reproduced on the original V4 code first.

### 1. False "AI-generated" on blurry / low-quality images
**Root causes found**
- `utils/config.py`: blur limits (`BLUR_MARGINAL 0.68`, `BLUR_POOR 0.80`) were far too lax. Measured on natural photos, a σ=2 Gaussian
  blur scores 0.63 and a face enlarged 4× scores 0.60, so both counted as *good quality* and went to the network, which answers
  "AI-generated" for soft images.
- There was no check of the whole picture, only of individual faces.
- Nothing stopped a soft or compressed face from receiving a confident AI label.
- `watermark/watermark_check.py`: the metadata scan searched the first 4 MB of raw file bytes for strings such as `sdxl`, `c2pa`,
  `openai`, `imagen`. Random pixel bytes can match short strings; real cameras write C2PA credentials to prove authenticity; "imagen" is
  Spanish for "image".

**Changes**
- `src/forensics.py`: new `assess_image()` whole-picture gate (resolution, blur of the *sharpest* region so bokeh backgrounds do not
  count, robust noise estimate, JPEG blockiness, exposure, contrast), `estimate_noise()`, `tile_blur()`, `limit_by_image()`.
- `src/detect.py` `analyze_image()`: the gate runs **before** face detection and every network. A hopeless file returns
  *"Image quality too low for reliable analysis."* with the measured reasons (new `_too_low_quality()`); no classifier runs.
  A merely "marginal" picture makes every face at least "marginal".
  Explicit generator metadata still wins (file-level evidence, not a guess).
- `utils/config.py`: face blur limits re-measured (`0.54` marginal / `0.66` poor); new `IMG_*` limits for the whole-image gate; labels
  `unclear` → "IMAGE QUALITY TOO LOW", `inconclusive` → "UNSURE".
- `src/decision.py`: **blur-safe rule** — a marginal face needs ≈97 % evidence (`marginal_ai_bonus`) for AI-GENERATED, otherwise
  UNSURE with basis `quality_limited`. Same rule for the video frame-vote path. Face-swap (FAKE) evidence is not affected.
- `watermark/watermark_check.py`: metadata is read only from real containers (JPEG APPn/COM, PNG tEXt/zTXt/iTXt/eXIf, WebP EXIF/XMP);
  never from compressed pixels. Removed markers `c2pa`, `openai`, `imagen`. Corrupt files never raise.

### 2. Multiple people in the live camera
**Root causes found (reproduced on V4: with the largest face non-human, *every* face became "NON-HUMAN – SKIPPED" from the second step)**
- One shared `clip_ok` flag, copied from the largest face, was applied to all faces between CLIP checks.
- `_Smoother` matched faces greedily and non-exclusively and overwrote boxes while matching, so neighbours could share/swap scores.
- A verdict came from a single frame; small faces (typical in groups) were held to stricter bars.

**Changes**
- New `src/tracking.py` (`FaceTracker`): one `Track` per person with its own smoothed probabilities, observation count and human-gate
  result; one-to-one assignment (IoU + centre distance); small stable ids.
- `src/detect.py` `LiveAnalyzer` rewritten: per-person CLIP gate (only people whose check is stale are re-checked, in one batch);
  each face classified and decided on its own data; a new face shows "ANALYSING…" until it has `min_obs` (2) observations;
  up to `MAX_FACES_LIVE = 10` people (was 6); stale evidence is cleared when a face turns blurry.
- Headline text for groups: "4 people: 3 REAL · 1 FAKE. Headline = most severe person (P4)". New per-person chips in the panel
  (`ui/live_panel.py`) and `faces` list in `state.json` (`src/live.py`).
- `src/live.py`: box easing matches by person id (no gliding from a neighbour's position); camera defaults to 1280×720 (more pixels per
  face); sidebar selector *Camera resolution*.

### 3. Too many "Unsure"
- `src/decision.py` defaults: REAL ≥ **0.70** (was 0.85), flag ≥ **0.65** (was 0.70), marginal bonus 0.05 (was 0.07), model-disagreement
  gap 0.60 (was 0.50). UNSURE now means "genuinely in between".
- `DecisionConfig.load()` clamps thresholds from a calibration file to 0.50–0.90.
- `src/calibrate_decision.py`: when the target accuracy is unreachable it used to write the *strictest* thresholds (UNSURE almost
  everywhere). It now writes the balanced defaults and says so.
- `src/detect.py` `_second_look()`: faces that are UNSURE only because confidence was a little low get a second opinion with mirrored +
  zoomed views before staying UNSURE. Faces whose quality limits the verdict or whose models disagree are left alone.

### 4. Batch processing — removed
Could not be reproduced or verified without a running Streamlit session, so it was removed completely (as you specified):
the BATCH tab and its code in `app.py`, `batch_csv()` in `src/report.py`, its test, and the README rows. No stubs left.

### 5. New original analysis sound
- Analysed the reference only for *character* (≈70 % of energy in the sub-bass, dense clusters of tiny blips ~8/s, bright sparkle, calm
  low resolve). **No audio from the reference is used or derived.**
- `tools/make_sounds.py`: new `scan_loop` (8 s seamless), `scan_start`, `tick`, `stage`, `lock`, synthesised from sine waves, noise and
  filters. Verdict stingers (real/fake/ai/unsure/low-quality) are unchanged original synths.
- `static/sounds/LICENSE.txt`: CC0 1.0. Rendered files in `static/sounds/*.wav`; re-render with `python -m tools.make_sounds`.
- Measured: loop seam jump 0.010 vs 0.117 normal step (inaudible), peak 0.70, ≈70 % sub / ≈27 % ≥2 kHz; waveform cross-correlation with
  the reference 0.03 (unrelated audio ≈ 0.01–0.03; a copy ≈ 1.0).

### 6. Validation and clean-up
- 110 automated tests (was 55): decision policy, blur-safe rule, quality gate on degraded natural photos, metadata parser, second look,
  tracker, live multi-person flow, end-to-end live engine (threads + HTTP + JPEG), sound pack (seamless/unclipped/deterministic/licensed).
- Removed unused imports (`app.py`, `src/detect.py`, `src/video.py`, `src/clip_probe.py`, tests, `utils/make_sample_data.py`).
- `requirements.txt`: removed unused `requests`; added `scipy` (used by the sound renderer).
- Wording: README, About tab, HTML report, sidebar caption updated to "UNSURE" / "IMAGE QUALITY TOO LOW".

### Not verified in the build environment (please check on your PC — see INSTALL.md §8)
The build sandbox had no PyTorch, Streamlit, webcam, browser or internet. Therefore the real neural network, the Streamlit pages and real
speaker playback were **not** run. They were verified by logic tests with a stand-in classifier, static checks, a Node test of the audio
engine, and an HTTP/JPEG end-to-end test of the live engine.
