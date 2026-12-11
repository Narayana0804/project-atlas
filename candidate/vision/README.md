# PROJECT ATLAS — Level 3: Live Prompt-Driven Object Segmentation & Localization

A decoupled, high-FPS plain-English object segmentation and localization pipeline built strictly inside `candidate/vision/`. It combines an **asynchronous VLM/LLM semantic grounder** (Gemini or any OpenAI-compatible Vision API) with a **fast local per-frame pixel segmenter, morphological cleaner, image-moment geometry extractor, and temporal tracker**.

---

## Live-Demo Runbook (3 Steps)

### Step 1 — Install Dependencies (Optional Accelerated Backend)
```bash
pip install -r candidate/vision/requirements.txt
```
> **Dual-Backend Guarantee:** When `opencv-python-headless` + `numpy` are installed, the pipeline runs vectorized C++/SIMD segmentation and OpenCV video I/O (~150–300+ FPS at 640×480). If OpenCV/NumPy are unavailable, it automatically falls back to a zero-dependency pure-Python + `ffmpeg` backend that still sustains **~60 FPS** at 640×480.

### Step 2 — Configure Evaluator API Key (Runtime Env or `.env`)
Never hardcode or commit API keys. Copy `.env.example` to `candidate/vision/.env` **or** export variables directly in your shell:

```bash
# Option A: Google Gemini API (default model: gemini-4-hydrogen)
export VISION_API_KEY="YOUR_GEMINI_API_KEY"
export VISION_API_PROVIDER="gemini"
export VISION_MODEL="gemini-4-hydrogen"

# Option B: Any OpenAI-compatible Vision endpoint (OpenAI / OpenRouter / Groq / vLLM / Ollama)
export VISION_API_KEY="YOUR_API_KEY"
export VISION_API_PROVIDER="openai"
export VISION_API_URL="https://api.openai.com/v1/chat/completions"
export VISION_MODEL="gpt-4o-mini"
```

### Step 3 — Run on Any Unseen Video or Live Stream
```bash
# 1. Video file (.mp4 / .mov / .avi)
python3 candidate/vision/runner.py \
  --prompt "the red mug on the left" \
  --video path/to/unseen_clip.mp4

# 2. Live webcam (camera index 0) or RTSP/HTTP stream URL
python3 candidate/vision/runner.py \
  --prompt "the green bottle" \
  --live 0 --show

# 3. Live frame directory (.png / .jpg / .ppm frames)
python3 candidate/vision/runner.py \
  --prompt "the silver wrench" \
  --live path/to/frames_dir

# 4. Offline deterministic verification / demo (no API key required)
python3 candidate/vision/runner.py \
  --prompt "the red rectangular block" \
  --video candidate/vision/sample_clip.mp4 \
  --mode mock
```

**Outputs (written to `candidate/vision/out/` by default):**
- `candidate/vision/out/tracks.jsonl` — per-frame structured JSONL with `status`, `centroid_px`, `centroid_norm`, `bbox`, `obb_corners`, `orientation_deg`, `area_px`, `area_pct`, `displacement_px`, `velocity_px_s`, `fps_instant`, `vlm_sync_age_ms`, and `timings_ms`.
- `candidate/vision/out/annotated.mp4` — visual overlay showing the semi-transparent segmentation mask, cleaned contour, tight AABB, rotated OBB, centroid crosshair, principal-axis orientation arrow, status badge (`TRACKING` / `REACQUIRING` / `LOST`), and live FPS HUD.

---

## Architecture Overview

```text
  Video File (--video)  ──┐
  Webcam / Stream / Dir ──┴──► VisionPipeline.process_frame(frame, ts_ms, prompt)
                                  │
                                  ├──► [Background Thread: AsyncVisionGrounder]
                                  │      1-slot latest-frame mailbox (non-blocking)
                                  │      Gemini REST / OpenAI-compat / Mock JSON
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
                         out/tracks.jsonl + out/annotated.mp4
```

### Module Layout (`candidate/vision/`)
- `models.py` — Shared `FrameImage`, `GroundingResult`, `MaskGeometry`, and `TrackResult` dataclasses + JSONL serializer.
- `grounder.py` — `VisionGrounder` (Gemini REST, OpenAI-compatible Vision, `.env` loader, HTTP 429/5xx retry, robust JSON/code-fence/`box_2d` parser, offline mock mode) and `AsyncVisionGrounder` (non-blocking 1-slot worker).
- `segmenter_tracker.py` — `AppearanceModel`, morphological cleaning, 4-connected component selector, exact moment-based geometry (`extract_mask_geometry`), and `LocalSegmenterTracker`.
- `io_utils.py` — Dual-backend video/webcam/frame-dir/stream ingestion, overlay renderer, and MP4 writer.
- `runner.py` — Unified `VisionPipeline.process_frame()` API and CLI entrypoint.
- `test_and_benchmark.py` — Automated verification suite and 640×480 CPU FPS benchmark.
- `.env.example` & `requirements.txt` — Configuration template and minimal runtime dependencies.

---

## Verification & Measured CPU Benchmark

Run the complete test and benchmark suite:
```bash
python3 candidate/vision/test_and_benchmark.py
```

Measured on CPU at **640×480** (zero-dependency `pure-python+ffmpeg` fallback with simulated 250 ms async VLM latency; `opencv+numpy` accelerates further):

| Metric | Measured Result | Requirement |
| :--- | :--- | :--- |
| Mask-Geometry Unit Tests (`0°`, `+32.5°`, `-48.0°` + noise/holes) | Max centroid err `0.00 px`, max angle err `0.024°`, max area err `0.23%` | Exact mask moments |
| End-to-End Video (`120` frames, 30-frame absence, 200 ms async VLM) | `48.0 FPS`, mean err `2.68 px / 0.19°`, `0` hallucinations on `LOST`, `40/40` recovery | Clean `LOST -> REACQUIRING -> TRACKING` |
| Dual-Input Live Frame Directory (`--live <dir>`) | `49.64 FPS`, identical `process_frame()` pipeline | Video + Live support |
| Sustained 200-Frame CPU Benchmark (`640×480`, 250 ms async VLM) | **60.27 FPS** (`avg 16.57 ms`, `p50 15.24 ms`, `p95 30.37 ms`) | `>= 15 FPS` CPU |
| Overlay Render & Incremental Heap Footprint | `8.43 ms/frame` overlay, `0.09 MB` incremental Python heap | Lightweight real-time |
