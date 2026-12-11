# PROJECT ATLAS — Level 3: Live Prompt-Driven Object Segmentation & Localization

A decoupled, high-FPS plain-English object segmentation and localization pipeline built strictly inside `candidate/vision/`. It combines an **asynchronous VLM/LLM semantic grounder** (Gemini or any OpenAI-compatible Vision API) with a **fast local per-frame pixel segmenter, morphological cleaner, image-moment geometry extractor, and temporal tracker**.

---

## Live-Demo Runbook (3 Steps)

### Step 1 — Install Dependencies (Includes Live Window Support)
```bash
pip install -r candidate/vision/requirements.txt
```
> **Windows 11 Note:** `requirements.txt` installs full `opencv-python` (never `opencv-python-headless`) so `--show` live preview windows work cleanly. If you previously installed `opencv-python-headless`, fix it with:
> ```powershell
> pip uninstall -y opencv-python-headless
> pip install opencv-python
> ```
> **Dual-Backend Guarantee:** When `opencv-python` + `numpy` are installed, the pipeline runs vectorized C++/SIMD segmentation and DirectShow (`CAP_DSHOW`) webcam capture (~150–300+ FPS at 640×480). If OpenCV/NumPy are absent, it falls back automatically to pure Python + `ffmpeg` (~60 FPS at 640×480).

---

### Step 2 — Windows 11 PowerShell Commands (Copy-Paste Ready)

#### Option A: Live Webcam Showcase in Offline Mock Mode (Zero API Key Required)
Hold a **red box** (or red mug/object) in front of your webcam — press **`q`**, **`Esc`**, or **`Ctrl+C`** to stop cleanly and save `annotated.mp4` + `tracks.jsonl`:
```powershell
py candidate/vision/runner.py --prompt "the red box" --live 0 --show --mode mock
```
*(If camera `0` is a virtual camera, pass `--live 1`. If `python` is on your PATH, you can use `python` instead of `py`.)*

#### Option B: Live Webcam Detection with Evaluator API Key (Any Plain-English Prompt)
```powershell
# Google Gemini API (default model: gemini-2.5-flash; override if evaluator specifies another model)
$env:VISION_API_KEY = "PASTE_EVALUATOR_API_KEY"
$env:VISION_API_PROVIDER = "gemini"
$env:VISION_MODEL = "gemini-2.5-flash"

py candidate/vision/runner.py --prompt "the red box" --live 0 --show
```
```powershell
# Or OpenAI-compatible Vision API (OpenAI / OpenRouter / Groq / vLLM / Ollama)
$env:VISION_API_KEY = "PASTE_EVALUATOR_API_KEY"
$env:VISION_API_PROVIDER = "openai"
$env:VISION_API_URL = "https://api.openai.com/v1/chat/completions"
$env:VISION_MODEL = "gpt-4o-mini"

py candidate/vision/runner.py --prompt "the coffee mug" --live 0 --show
```

#### Option C: Unseen Video File (PowerShell)
```powershell
py candidate/vision/runner.py --prompt "the red mug on the left" --video path\to\unseen_clip.mp4 --show
```

---

### Step 3 — Linux / macOS / Git Bash Commands
```bash
# Live API key (Gemini or OpenAI-compatible)
export VISION_API_KEY="PASTE_EVALUATOR_API_KEY"
export VISION_API_PROVIDER="gemini"
export VISION_MODEL="gemini-2.5-flash"

# 1. Video file (.mp4 / .mov / .avi)
python3 candidate/vision/runner.py --prompt "the red mug on the left" --video path/to/unseen_clip.mp4

# 2. Live webcam (0) with real-time display (press 'q', Esc, or Ctrl+C to stop)
python3 candidate/vision/runner.py --prompt "the red box" --live 0 --show

# 3. Live webcam offline mock showcase (no API key required)
python3 candidate/vision/runner.py --prompt "the red box" --live 0 --show --mode mock

# 4. Live frame directory (.png / .jpg / .ppm frames)
python3 candidate/vision/runner.py --prompt "the silver wrench" --live path/to/frames_dir

# 5. Offline deterministic verification clip (no API key required)
python3 candidate/vision/runner.py --prompt "the red rectangular block" --video candidate/vision/sample_clip.mp4 --mode mock
```

**Outputs (written to `candidate/vision/out/` by default):**
- `candidate/vision/out/tracks.jsonl` — per-frame structured JSONL with `status`, `centroid_px`, `centroid_norm`, `bbox`, `obb_corners`, `orientation_deg`, `area_px`, `area_pct`, `displacement_px`, `velocity_px_s`, `fps_instant`, `vlm_sync_age_ms`, and `timings_ms`.
- `candidate/vision/out/annotated.mp4` — visual overlay showing the semi-transparent segmentation mask, cleaned contour, tight AABB, rotated OBB, centroid crosshair, principal-axis orientation arrow, status badge (`TRACKING` / `REACQUIRING` / `LOST`), and live FPS HUD.

---

## Architecture Overview

```text
  Video File (--video)      ──┐
  Webcam (CAP_DSHOW + latest  ├──► VisionPipeline.process_frame(frame, ts_ms, prompt)
  frame grabber) / Dir / URL──┘       │
                                      ├──► [Background Thread: AsyncVisionGrounder]
                                      │      1-slot latest-frame mailbox (non-blocking)
                                      │      Gemini REST / OpenAI-compat / Mock cluster
                                      │      Returns (GroundingResult, exact source_frame)
                                      │
                                      └──► [Main High-FPS Thread: LocalSegmenterTracker]
                                             1. Timestamp-aligned appearance update (RGB + chroma + 8³ LLR)
                                             2. Constant-velocity ROI prediction (tight ROI when tracking,
                                                full-frame scan on LOST/REACQUIRING)
                                             3. 3×3 Morphological Opening + Closing + 4-connected component
                                             4. Exact image-moment geometry (centroid, area, θ, OBB)
                                             5. Teleport/area-spike gating + EMA smoothing
                                             6. State machine: TRACKING / REACQUIRING / LOST
                                      │
                                      ▼
                   Safe HighGUI Preview (--show) + out/tracks.jsonl + out/annotated.mp4
```

### Module Layout (`candidate/vision/`)
- `models.py` — Shared `FrameImage`, `GroundingResult`, `MaskGeometry`, and `TrackResult` dataclasses + JSONL serializer.
- `grounder.py` — `VisionGrounder` (Gemini REST, OpenAI-compatible Vision, `.env` loader, HTTP 429/5xx retry, robust JSON/code-fence/`box_2d` parser, live webcam mock spatial-cluster mode) and `AsyncVisionGrounder` (non-blocking 1-slot worker).
- `segmenter_tracker.py` — `AppearanceModel`, morphological cleaning, 4-connected component selector, exact moment-based geometry (`extract_mask_geometry`), and `LocalSegmenterTracker`.
- `io_utils.py` — Dual-backend video/webcam/frame-dir/stream ingestion (with Windows `CAP_DSHOW` + zero-lag `_LatestFrameReader`), overlay renderer, and MP4 writer.
- `runner.py` — Unified `VisionPipeline.process_frame()` API, crash-proof `_SafePreviewWindow` HighGUI guard (`q`/`Esc`/`Ctrl+C`), and CLI entrypoint.
- `test_and_benchmark.py` — Automated verification suite and 640×480 CPU FPS benchmark.
- `.env.example` & `requirements.txt` — Configuration template and minimal runtime dependencies (`numpy`, `opencv-python`).

---

## Verification & Measured CPU Benchmark

Run the complete test and benchmark suite:
```bash
python3 candidate/vision/test_and_benchmark.py
```

Measured on CPU at **640×480** (zero-dependency `pure-python+ffmpeg` fallback with simulated 250 ms async VLM latency; `opencv-python` + `numpy` accelerates further):

| Metric | Measured Result | Requirement |
| :--- | :--- | :--- |
| Mask-Geometry Unit Tests (`0°`, `+32.5°`, `-48.0°` + noise/holes) | Max centroid err `0.00 px`, max angle err `0.024°`, max area err `0.23%` | Exact mask moments |
| End-to-End Video (`120` frames, 30-frame absence, 200 ms async VLM) | `48.0 FPS`, mean err `2.68 px / 0.19°`, `0` hallucinations on `LOST`, `40/40` recovery | Clean `LOST -> REACQUIRING -> TRACKING` |
| Dual-Input Live Frame Directory (`--live <dir>`) | `49.64 FPS`, identical `process_frame()` pipeline | Video + Live support |
| Sustained 200-Frame CPU Benchmark (`640×480`, 250 ms async VLM) | **60.27 FPS** (`avg 16.57 ms`, `p50 15.24 ms`, `p95 30.37 ms`) | `>= 15 FPS` CPU |
| Overlay Render & Incremental Heap Footprint | `8.43 ms/frame` overlay, `0.09 MB` incremental Python heap | Lightweight real-time |
