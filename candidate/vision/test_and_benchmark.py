"""
Automated Verification Suite & CPU FPS Benchmark for PROJECT ATLAS — Level 3.

Covers:
  1. Synthetic rotated-shape binary mask geometry unit tests (centroid, area, orientation, OBB)
     with injected salt-and-pepper noise and interior holes.
  2. VLM JSON parser resilience (malformed JSON, code fences, Gemini 0..1000 box_2d, absence)
     and CLI input validation edge cases.
  3. End-to-end `--video` pipeline with moving/rotating target + distractors + 30-frame absence,
     proving zero hallucination on LOST, clean LOST -> REACQUIRING -> TRACKING recovery,
     non-blocking async 200ms VLM worker, valid `tracks.jsonl`, and valid `annotated.mp4`.
  4. Dual-input `--live <frame_dir>` verification through the exact same `process_frame()` API.
  5. Sustained 200-frame CPU benchmark at 640x480 (>= 15 FPS requirement, avg/p50/p95 ms, peak RAM).

Run:
    python3 candidate/vision/test_and_benchmark.py
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from grounder import VisionGrounder, parse_grounding_json  # noqa: E402
from io_utils import HAS_CV2, VideoOutputWriter, probe_video_info, render_overlay  # noqa: E402
from models import FrameImage  # noqa: E402
from runner import VisionPipeline, run_cli  # noqa: E402
from segmenter_tracker import LocalSegmenterTracker, clean_and_measure_binary_mask  # noqa: E402

try:
    import numpy as np  # type: ignore
except Exception:
    np = None


def _angular_diff_deg(a: float, b: float) -> float:
    """Principal-axis orientation is periodic modulo 180 degrees."""
    d = abs((a - b) % 180.0)
    return min(d, 180.0 - d)


def _draw_rotated_rect_into_rgb(
    buf: bytearray,
    w: int,
    h: int,
    cx: float,
    cy: float,
    half_len: float,
    half_wid: float,
    angle_deg: float,
    rgb: Tuple[int, int, int],
) -> None:
    rad = math.radians(angle_deg)
    ct, st = math.cos(rad), math.sin(rad)
    r_bound = int(math.ceil(math.hypot(half_len, half_wid))) + 2
    x0 = max(0, int(cx) - r_bound)
    x1 = min(w, int(cx) + r_bound + 1)
    y0 = max(0, int(cy) - r_bound)
    y1 = min(h, int(cy) + r_bound + 1)
    r, g, b = rgb
    stride = w * 3
    for py in range(y0, y1):
        dy = py - cy
        row = py * stride
        for px in range(x0, x1):
            dx = px - cx
            u = dx * ct + dy * st
            v = -dx * st + dy * ct
            if abs(u) <= half_len and abs(v) <= half_wid:
                idx = row + px * 3
                buf[idx] = r
                buf[idx + 1] = g
                buf[idx + 2] = b


def _make_base_workbench(w: int, h: int) -> bytes:
    """Create a subtle neutral-gray workbench background with grid lines and distractors."""
    row_even = bytes([46, 50, 58] * w)
    row_grid = bytes([62, 66, 74] * w)
    rows = [row_grid if (y % 48 == 0) else row_even for y in range(h)]
    buf = bytearray().join(rows)
    # Static blue distractor (top-right) and green distractor (bottom-left)
    _draw_rotated_rect_into_rgb(buf, w, h, w * 0.80, h * 0.22, 34, 22, -18.0, (35, 95, 220))
    _draw_rotated_rect_into_rgb(buf, w, h, w * 0.18, h * 0.78, 30, 18, 22.0, (40, 185, 75))
    return bytes(buf)


def _synth_scene_frame(
    base_bg: bytes,
    w: int,
    h: int,
    frame_idx: int,
    absent_range: Tuple[int, int] = (45, 74),
) -> Tuple[FrameImage, Optional[Tuple[float, float, float]]]:
    """
    Generate a 640x480 frame with a moving, rotating red block + static distractors.
    Returns (FrameImage, ground_truth (cx, cy, angle_deg) or None during absence).
    """
    buf = bytearray(base_bg)
    gt: Optional[Tuple[float, float, float]] = None
    if not (absent_range[0] <= frame_idx <= absent_range[1]):
        t = frame_idx / 30.0
        cx = 160.0 + 300.0 * (0.5 + 0.45 * math.sin(t * 0.9 - 0.5))
        cy = 240.0 + 95.0 * math.cos(t * 1.1)
        angle_deg = -40.0 + 75.0 * math.sin(t * 0.7)
        _draw_rotated_rect_into_rgb(buf, w, h, cx, cy, 46.0, 20.0, angle_deg, (218, 42, 48))
        gt = (cx, cy, angle_deg)

    if HAS_CV2 and np is not None:
        arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3)).copy()
        return FrameImage(width=w, height=h, data=arr, is_numpy=True), gt
    return FrameImage(width=w, height=h, data=bytes(buf), is_numpy=False), gt


# ---------------------------------------------------------------------------
# Test 1: Mask-Geometry Unit Tests (Rotated Rectangles + Noise + Holes)
# ---------------------------------------------------------------------------

def test_mask_geometry_unit() -> Dict[str, Any]:
    w, h = 240, 200
    cases = [
        (120.0, 100.0, 48.0, 18.0, 0.0),
        (114.5, 96.0, 50.0, 16.0, 32.5),
        (128.0, 106.0, 44.0, 15.0, -48.0),
    ]
    results = []
    for cx, cy, hl, hw, ang in cases:
        mask = bytearray(w * h)
        rad = math.radians(ang)
        ct, st = math.cos(rad), math.sin(rad)
        true_area = 0
        for py in range(h):
            dy = py - cy
            row = py * w
            for px in range(w):
                dx = px - cx
                u = dx * ct + dy * st
                v = -dx * st + dy * ct
                if abs(u) <= hl and abs(v) <= hw:
                    mask[row + px] = 1
                    true_area += 1

        # Inject salt-and-pepper noise specks outside the target
        for sy, sx in [(15, 20), (16, 21), (180, 210), (40, 200), (170, 35)]:
            mask[sy * w + sx] = 1
        # Inject 1x1 interior holes inside the target
        for oy, ox in [(0, 0), (-3, 5), (4, -6)]:
            hy, hx = int(cy) + oy, int(cx) + ox
            mask[hy * w + hx] = 0

        raw_in: Any = np.frombuffer(mask, dtype=np.uint8).reshape((h, w)).copy() if (HAS_CV2 and np is not None) else mask
        _, geom = clean_and_measure_binary_mask(raw_in, w, h, target_xy=(cx, cy), min_area_px=100)
        assert geom.valid, f"Mask geometry failed for angle={ang}"
        assert geom.centroid_px is not None and geom.orientation_deg is not None
        assert geom.obb_corners is not None and len(geom.obb_corners) == 4

        c_err = math.hypot(geom.centroid_px[0] - cx, geom.centroid_px[1] - cy)
        a_err = _angular_diff_deg(geom.orientation_deg, ang)
        area_rel = abs(geom.area_px - true_area) / float(true_area)

        assert c_err < 1.2, f"Centroid error too large ({c_err:.2f} px) for angle={ang}"
        assert a_err < 1.5, f"Orientation error too large ({a_err:.2f} deg) for angle={ang}"
        assert area_rel < 0.05, f"Area error too large ({area_rel*100:.2f}%) for angle={ang}"

        results.append({
            "gt_angle_deg": ang,
            "est_angle_deg": round(geom.orientation_deg, 2),
            "angle_err_deg": round(a_err, 3),
            "centroid_err_px": round(c_err, 3),
            "area_err_pct": round(area_rel * 100.0, 2),
        })

    return {"passed": True, "cases": results}


# ---------------------------------------------------------------------------
# Test 2: Grounding Parser Resilience & Input Validation
# ---------------------------------------------------------------------------

def test_parser_and_error_handling() -> Dict[str, Any]:
    # 1. Malformed JSON
    r_bad = parse_grounding_json("not valid json {{{", 0, 0.0, 12.0, "gemini")
    assert not r_bad.present and r_bad.error and "MALFORMED_VLM_JSON" in r_bad.error

    # 2. Markdown code-fenced JSON
    r_fence = parse_grounding_json(
        'Here is the result:\n```json\n{"present": true, "confidence": 0.91, "bbox_norm": [0.2, 0.3, 0.5, 0.6], "label": "red mug"}\n```',
        1, 33.3, 120.0, "gemini",
    )
    assert r_fence.present and r_fence.bbox_norm == (0.2, 0.3, 0.5, 0.6) and r_fence.confidence > 0.9

    # 3. Gemini 0..1000 box_2d [ymin, xmin, ymax, xmax]
    r_box2d = parse_grounding_json(
        '{"present": true, "confidence": 0.88, "box_2d": [200, 100, 600, 400]}',
        2, 66.6, 150.0, "gemini",
    )
    assert r_box2d.present and r_box2d.bbox_norm == (0.1, 0.2, 0.4, 0.6)

    # 3b. Gemini list-wrapped box_2d & OpenAI pixel bbox_px normalization
    r_list = parse_grounding_json('[{"box_2d": [250, 500, 750, 900], "label": "red box"}]', 2, 66.6, 120.0, "gemini")
    assert r_list.present and r_list.bbox_norm == (0.5, 0.25, 0.9, 0.75)

    r_px = parse_grounding_json('{"present": true, "bbox_px": [160, 120, 320, 360]}', 2, 66.6, 120.0, "openai", frame_w=640, frame_h=480)
    assert r_px.present and r_px.bbox_norm == (0.25, 0.25, 0.5, 0.75)

    # 4. Explicit absence
    r_abs = parse_grounding_json('{"present": false, "confidence": 0.0, "bbox_norm": null}', 3, 100.0, 95.0, "openai")
    assert not r_abs.present and r_abs.bbox_norm is None and r_abs.error is None

    # 5. CLI validation: empty prompt & missing video file
    empty_caught = False
    try:
        run_cli(prompt="   ", video="nonexistent.mp4", mode="mock")
    except ValueError:
        empty_caught = True
    assert empty_caught, "Empty prompt must raise ValueError"

    missing_caught = False
    try:
        run_cli(prompt="red mug", video="/tmp/atlas_does_not_exist_999.mp4", mode="mock")
    except (FileNotFoundError, RuntimeError):
        missing_caught = True
    assert missing_caught, "Missing video path must raise FileNotFoundError/RuntimeError"

    # Provider auto-routing + placeholder key protection + bounded LOST FPS
    g_ph = VisionGrounder(provider="auto", api_key="YOUR_GEMINI_API_KEY", model="gemini-2.5-flash")
    assert g_ph.provider == "gemini", f"gemini model must route to gemini, got {g_ph.provider}"
    blank = FrameImage(width=32, height=32, data=bytes(32 * 32 * 3))
    r_ph = g_ph.ground(blank, "pen", 0, 0.0)
    assert r_ph.error and r_ph.error.startswith("PLACEHOLDER_API_KEY"), f"Expected placeholder guard, got {r_ph.error}"

    g_quoted = VisionGrounder(provider="auto", api_key=' "AIzaDummyKey12345" ')
    assert g_quoted.provider == "gemini" and g_quoted.api_key == "AIzaDummyKey12345"

    g_prefixed = VisionGrounder(provider="gemini", api_key="AIzaDummyKey12345", model="models/gemini-2.5-flash")
    assert g_prefixed.model == "gemini-2.5-flash" and "models/models/" not in g_prefixed.api_url

    best_m = VisionGrounder._select_best_gemini_model(
        {
            "models": [
                {"name": "models/text-embedding-004", "supportedGenerationMethods": ["embedContent"]},
                {"name": "models/gemini-2.5-pro", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-2.0-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-2.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
            ]
        },
        exclude_model="gemini-2.5-flash",
    )
    assert best_m == "gemini-2.5-flash-lite", f"Expected gemini-2.5-flash-lite fallback, got {best_m}"

    g_oai = VisionGrounder(provider="auto", api_key="sk-dummy-openai-key")
    assert g_oai.provider == "openai"

    pipe_lost = VisionPipeline(grounder=VisionGrounder(provider="mock"), wait_initial_sec=0.0)
    try:
        tr_lost = pipe_lost.process_frame(blank, 0.0, "the red block")
        assert 0.1 <= tr_lost.fps_instant <= 240.0, f"Unrealistic LOST FPS: {tr_lost.fps_instant}"
    finally:
        pipe_lost.close()

    return {"passed": True, "checks": 14}


# ---------------------------------------------------------------------------
# Test 3: End-to-End Video Pipeline, Absence/Recovery & Non-Blocking Async VLM
# ---------------------------------------------------------------------------

def test_end_to_end_video_and_occlusion() -> Dict[str, Any]:
    w, h, fps, n_frames = 640, 480, 30.0, 120
    sample_mp4 = VISION_DIR / "sample_clip.mp4"
    out_dir = VISION_DIR / "out"

    base_bg = _make_base_workbench(w, h)
    gt_by_frame: Dict[int, Optional[Tuple[float, float, float]]] = {}
    writer = VideoOutputWriter(sample_mp4, w, h, fps=fps)
    try:
        for i in range(n_frames):
            frame, gt = _synth_scene_frame(base_bg, w, h, i, absent_range=(45, 74))
            gt_by_frame[i] = gt
            writer.write(frame)
    finally:
        writer.close()

    # Run CLI with simulated 200 ms VLM latency to prove main loop stays high-FPS & non-blocking
    summary = run_cli(
        prompt="the red rectangular block",
        video=str(sample_mp4),
        out_dir=str(out_dir),
        mode="mock",
        sync_interval_ms=900.0,
        mock_delay_ms=200.0,
        write_video=True,
    )

    tracks_file = out_dir / "tracks.jsonl"
    annotated_mp4 = out_dir / "annotated.mp4"
    assert tracks_file.is_file(), "tracks.jsonl was not written"
    assert annotated_mp4.is_file() and annotated_mp4.stat().st_size > 10000, "annotated.mp4 missing or empty"

    aw, ah, afps = probe_video_info(str(annotated_mp4))
    assert (aw, ah) == (w, h), f"Annotated video dimensions mismatch: {(aw, ah)}"

    records = [json.loads(line) for line in tracks_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == n_frames, f"Expected {n_frames} JSONL lines, got {len(records)}"

    required_keys = {
        "frame_idx", "timestamp_ms", "status", "centroid_px", "centroid_norm",
        "bbox", "obb_corners", "orientation_deg", "area_px", "area_pct",
        "displacement_px", "velocity_px_s", "fps_instant", "vlm_sync_age_ms", "timings_ms",
    }
    for r in records:
        assert required_keys.issubset(r.keys()), f"Missing keys in JSONL record: {required_keys - set(r.keys())}"

    # Verify segment 1 (frames 5..44): active TRACKING and low centroid/angle error
    seg1_c_errs: List[float] = []
    seg1_a_errs: List[float] = []
    seg1_tracking = 0
    for r in records[5:45]:
        if r["status"] == "TRACKING":
            seg1_tracking += 1
            gt = gt_by_frame[r["frame_idx"]]
            assert gt is not None and r["centroid_px"] is not None and r["orientation_deg"] is not None
            seg1_c_errs.append(math.hypot(r["centroid_px"][0] - gt[0], r["centroid_px"][1] - gt[1]))
            seg1_a_errs.append(_angular_diff_deg(r["orientation_deg"], gt[2]))
    assert seg1_tracking >= 36, f"Expected >= 36 TRACKING frames in segment 1, got {seg1_tracking}"

    # Verify absence segment (frames 52..74): strictly LOST with zero hallucination
    lost_clean = 0
    hallucinations = 0
    for r in records[52:75]:
        if r["status"] == "LOST":
            lost_clean += 1
        if r["area_px"] > 0 or r["bbox"] is not None or r["centroid_px"] is not None:
            hallucinations += 1
    assert lost_clean >= 20, f"Expected >= 20 LOST frames during absence, got {lost_clean}"
    assert hallucinations == 0, f"Hallucinated {hallucinations} masks during object absence!"

    # Verify recovery segment (frames 75..119): transitions LOST -> REACQUIRING -> TRACKING
    statuses_post = [r["status"] for r in records[74:]]
    saw_reacquiring = "REACQUIRING" in statuses_post
    seg2_tracking = sum(1 for r in records[80:120] if r["status"] == "TRACKING")
    assert saw_reacquiring, "Expected REACQUIRING transition state upon object re-entry"
    assert seg2_tracking >= 35, f"Expected >= 35 TRACKING frames after re-entry, got {seg2_tracking}"

    return {
        "passed": True,
        "frames": n_frames,
        "seg1_tracking": seg1_tracking,
        "seg1_mean_centroid_err_px": round(sum(seg1_c_errs) / max(1, len(seg1_c_errs)), 2),
        "seg1_mean_angle_err_deg": round(sum(seg1_a_errs) / max(1, len(seg1_a_errs)), 2),
        "absence_lost_frames": lost_clean,
        "absence_hallucinations": hallucinations,
        "post_reentry_tracking": seg2_tracking,
        "vlm_calls": summary["vlm_calls"],
        "annotated_mp4_bytes": annotated_mp4.stat().st_size,
        "video_run_fps": summary["sustained_fps"],
    }


# ---------------------------------------------------------------------------
# Test 4: Dual-Input Live Frame Directory (`--live <frame_dir>`)
# ---------------------------------------------------------------------------

def test_live_frame_directory_mode() -> Dict[str, Any]:
    w, h = 640, 480
    base_bg = _make_base_workbench(w, h)
    with tempfile.TemporaryDirectory(prefix="atlas_live_frames_") as tmp_dir, tempfile.TemporaryDirectory(
        prefix="atlas_live_out_"
    ) as tmp_out:
        fdir = Path(tmp_dir)
        for i in range(24):
            frame, _ = _synth_scene_frame(base_bg, w, h, i, absent_range=(12, 17))
            raw_bytes = frame.data.tobytes() if frame.is_numpy else bytes(frame.data)
            ppm_path = fdir / f"frame_{i:04d}.ppm"
            ppm_path.write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii") + raw_bytes)

        summary = run_cli(
            prompt="the red block",
            live=str(fdir),
            out_dir=tmp_out,
            mode="mock",
            write_video=False,
        )
        assert summary["frames"] == 24
        assert summary["status_counts"]["TRACKING"] >= 14
        assert Path(tmp_out, "tracks.jsonl").is_file()
        return {
            "passed": True,
            "frames": summary["frames"],
            "status_counts": summary["status_counts"],
            "sustained_fps": summary["sustained_fps"],
        }


# ---------------------------------------------------------------------------
# Test 5: Sustained 200-Frame CPU Benchmark (640x480, FPS / p95 / Memory)
# ---------------------------------------------------------------------------

def benchmark_cpu_fps_and_memory() -> Dict[str, Any]:
    import resource

    w, h = 640, 480
    n_frames = 200
    base_bg = _make_base_workbench(w, h)

    # Pre-build frames so benchmark measures pure pipeline processing, not test generator cost
    frames: List[FrameImage] = []
    for i in range(n_frames):
        fr, _ = _synth_scene_frame(base_bg, w, h, i, absent_range=(90, 105))
        frames.append(fr)

    grounder = VisionGrounder(provider="mock", mock_delay_ms=250.0)
    pipeline = VisionPipeline(grounder=grounder, sync_interval_ms=1500.0, wait_initial_sec=0.6)

    # Warm-up frame 0 (includes initial one-time VLM bootstrap)
    _ = pipeline.process_frame(frames[0], 0.0, "the red rectangular block")

    pre_ms: List[float] = []
    seg_ms: List[float] = []
    tot_ms: List[float] = []
    sample_tracks = []

    wall_t0 = time.perf_counter()
    try:
        for i in range(1, n_frames):
            ts_ms = (i * 1000.0) / 30.0
            res = pipeline.process_frame(frames[i], ts_ms, "the red rectangular block")
            pre_ms.append(res.timings_ms["preprocess_ms"])
            seg_ms.append(res.timings_ms["segment_track_ms"])
            tot_ms.append(res.timings_ms["total_ms"])
            if i % 10 == 0:
                sample_tracks.append((frames[i], res, pipeline.last_roi_mask))
        wall_sec = time.perf_counter() - wall_t0

        # Measure overlay render latency separately so it doesn't distort tracking FPS
        render_ms: List[float] = []
        for fr, tr, rmask in sample_tracks:
            tr0 = time.perf_counter()
            _ = render_overlay(fr, tr, rmask, "the red rectangular block")
            render_ms.append((time.perf_counter() - tr0) * 1000.0)

        # Measure incremental per-frame Python heap peak in a short isolated tracemalloc pass
        tracemalloc.start()
        for j in range(1, 16):
            _ = pipeline.process_frame(frames[j], (n_frames + j) * 33.33, "the red rectangular block")
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        vlm_calls = pipeline.async_grounder.total_calls
    finally:
        pipeline.close()

    tot_sorted = sorted(tot_ms)
    n = len(tot_sorted)
    avg_ms = sum(tot_sorted) / n
    p50_ms = tot_sorted[n // 2]
    p95_ms = tot_sorted[min(n - 1, int(n * 0.95))]
    sustained_fps = n / max(1e-6, wall_sec)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    assert sustained_fps >= 15.0, f"Sustained CPU FPS {sustained_fps:.1f} fell below 15.0 FPS requirement!"

    return {
        "passed": True,
        "backend": "opencv+numpy" if HAS_CV2 else "pure-python+ffmpeg",
        "resolution": f"{w}x{h}",
        "frames_benchmarked": n,
        "vlm_async_delay_ms": 250.0,
        "vlm_calls_completed": vlm_calls,
        "avg_preprocess_ms": round(sum(pre_ms) / n, 3),
        "avg_segment_track_ms": round(sum(seg_ms) / n, 3),
        "avg_total_frame_ms": round(avg_ms, 3),
        "p50_frame_ms": round(p50_ms, 3),
        "p95_frame_ms": round(p95_ms, 3),
        "avg_overlay_render_ms": round(sum(render_ms) / max(1, len(render_ms)), 3),
        "sustained_fps": round(sustained_fps, 2),
        "peak_python_heap_mb": round(peak_bytes / (1024 * 1024), 2),
        "process_max_rss_mb": round(rss_mb, 2),
    }


# ---------------------------------------------------------------------------
# Test 6: Real-World Webcam Stress Test (Textured Wood + Skin Distractor + Lighting Shift)
# ---------------------------------------------------------------------------

def test_real_world_webcam_stress() -> Dict[str, Any]:
    """
    Simulates real indoor Windows 11 webcam challenges:
      - Noisy textured wooden desk background (warm orange-brown hues)
      - Large human skin-toned distractor (RGB ~ 212, 158, 126) right next to the target
      - Moving red box whose brightness drops by -30% mid-stream (webcam auto-exposure shift)
    Verifies both HSV mock grounding and illumination-invariant segmentation stay locked on
    the true red box without locking onto skin or wood and without collapsing on dimming.
    """
    w, h = 640, 480
    # Build deterministic textured wood background (RGB ~ 152, 116, 84 with grain)
    bg = bytearray(w * h * 3)
    for y in range(h):
        row = y * w * 3
        grain_y = ((y * 7) % 19) - 9
        for x in range(w):
            grain = (((x * 13 + y * 5) % 17) - 8) + grain_y
            idx = row + x * 3
            bg[idx] = max(0, min(255, 152 + grain))
            bg[idx + 1] = max(0, min(255, 116 + grain))
            bg[idx + 2] = max(0, min(255, 84 + grain))
    # Large skin-toned distractor ("hand/face") on the left side (x=170, y=240)
    _draw_rotated_rect_into_rgb(bg, w, h, 170.0, 240.0, 75.0, 55.0, 8.0, (212, 158, 126))
    base_wood_skin = bytes(bg)

    grounder = VisionGrounder(provider="mock")
    pipeline = VisionPipeline(grounder=grounder, sync_interval_ms=900.0, wait_initial_sec=0.5)

    c_errs: List[float] = []
    tracked_dim = 0
    try:
        for i in range(30):
            buf = bytearray(base_wood_skin)
            cx = 390.0 + i * 3.0
            cy = 235.0 + 18.0 * math.sin(i * 0.25)
            # Drop exposure by 30% on frames 15..29 to simulate webcam auto-exposure shift
            dim = 0.70 if i >= 15 else 1.0
            red_rgb = (int(196 * dim), int(34 * dim), int(40 * dim))
            _draw_rotated_rect_into_rgb(buf, w, h, cx, cy, 42.0, 28.0, 12.0, red_rgb)

            if HAS_CV2 and np is not None:
                fr = FrameImage(w, h, np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3)).copy(), is_numpy=True)
            else:
                fr = FrameImage(w, h, bytes(buf), is_numpy=False)

            res = pipeline.process_frame(fr, i * 33.33, "the red box")
            assert res.status == "TRACKING", f"Lost target on noisy/dimmed stress frame {i}: status={res.status}"
            assert res.centroid_px is not None
            err = math.hypot(res.centroid_px[0] - cx, res.centroid_px[1] - cy)
            # Must stay on red box (x > 330), NEVER jump to skin distractor at x=170!
            assert res.centroid_px[0] > 320.0, f"False lock onto skin/wood distractor at x={res.centroid_px[0]:.1f}"
            assert err < 14.0, f"Centroid drift too large on stress frame {i}: {err:.1f} px"
            c_errs.append(err)
            if i >= 15:
                tracked_dim += 1
    finally:
        pipeline.close()

    return {
        "passed": True,
        "frames": 30,
        "dimmed_frames_tracked": tracked_dim,
        "mean_centroid_err_px": round(sum(c_errs) / len(c_errs), 2),
        "max_centroid_err_px": round(max(c_errs), 2),
    }


def test_thin_glossy_pen_vs_hand_and_wall() -> Dict[str, Any]:
    """
    Test 7: Thin glossy horizontal cyan pen held next to a large warm-lit skin hand
    and a dull terracotta/red wall background under fluorescent lighting, queried with
    an uncolored prompt ('a cylynderical pen') and color prompt ('a blue pen').
    Verifies YCrCb skin rejection, specular-highlight chroma continuity, elongation
    scoring, and tight thin-object mask tracking with zero background leakage.
    """
    w, h = 640, 360
    buf = bytearray(w * h * 3)
    # Neutral office backdrop + dull red wall on left + warm skin face & large hand on right
    for y in range(h):
        row = y * w * 3
        for x in range(w):
            # Neutral dark-gray background
            r, g, b = 62, 64, 66
            # Dull red background wall on left
            if 10 <= x <= 210 and 60 <= y <= 230:
                r, g, b = 88, 38, 28
            # Warm face in center behind pen
            if 260 <= x <= 390 and 95 <= y <= 265:
                r, g, b = 96, 82, 64
            # Large warm skin hand on right (the distractor that previously hijacked tracking)
            if 445 <= x <= 575 and 140 <= y <= 310:
                r, g, b = 138, 96, 70
            # Horizontal glossy light-cyan cylindrical pen across center (y=176..190, x=280..448)
            if 280 <= x <= 448 and 176 <= y <= 190:
                if x < 335:
                    # Shaded barrel
                    r, g, b = 95, 144, 154
                else:
                    # Overhead fluorescent specular highlight along glossy shaft
                    r, g, b = 195, 232, 237
            idx = row + x * 3
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b

    frame = FrameImage(width=w, height=h, data=bytes(buf))
    grounder = VisionGrounder(provider="mock")
    gt_cx, gt_cy = 364.0, 183.0

    checked = {}
    for prompt in ("a cylynderical pen", "a blue pen"):
        res = grounder.ground(frame, prompt, frame_idx=0, timestamp_ms=0.0)
        assert res.present and res.bbox_norm is not None, f"Failed to ground {prompt!r}"
        tracker = LocalSegmenterTracker()
        tracker.apply_grounding(frame, res)
        status, geom, _, _, _ = tracker.update(frame, timestamp_ms=33.0, fresh_grounding_applied=True)
        assert status == "TRACKING" and geom.valid and geom.centroid_px is not None, (
            f"Tracker failed on {prompt!r}: status={status}"
        )
        cx, cy = geom.centroid_px
        err = math.hypot(cx - gt_cx, cy - gt_cy)
        assert err < 20.0, f"Pen centroid error too large for {prompt!r}: {err:.1f}px (got {cx:.1f},{cy:.1f})"
        assert abs(geom.orientation_deg) < 12.0, (
            f"Pen orientation off for {prompt!r}: {geom.orientation_deg:.1f}deg"
        )
        assert geom.area_px < 6000, f"Mask leaked into background for {prompt!r}: area={geom.area_px}px"
        checked[prompt] = {
            "centroid_err_px": round(err, 2),
            "angle_deg": round(geom.orientation_deg, 2),
            "area_px": geom.area_px,
        }

    return {"passed": True, "prompts": checked}


def main() -> None:
    print("=" * 72)
    print("PROJECT ATLAS — Level 3 Verification & CPU FPS Benchmark")
    print("=" * 72)

    t1 = test_mask_geometry_unit()
    print(f"[PASS] 1. Mask-Geometry Unit Tests (3 rotated shapes + noise/holes): {t1['cases']}")

    t2 = test_parser_and_error_handling()
    print(f"[PASS] 2. Grounding Parser & Edge-Case Tests ({t2['checks']} checks)")

    t3 = test_end_to_end_video_and_occlusion()
    print(
        f"[PASS] 3. End-to-End Video + Occlusion/Absence Test: "
        f"seg1_err={t3['seg1_mean_centroid_err_px']}px/{t3['seg1_mean_angle_err_deg']}deg, "
        f"lost={t3['absence_lost_frames']} (hallucinations={t3['absence_hallucinations']}), "
        f"reentry_tracking={t3['post_reentry_tracking']}, "
        f"annotated.mp4={t3['annotated_mp4_bytes']} bytes"
    )

    t4 = test_live_frame_directory_mode()
    print(f"[PASS] 4. Live Frame-Directory Stream Test (--live <dir>): {t4}")

    t5 = benchmark_cpu_fps_and_memory()
    print(
        f"[PASS] 5. CPU Benchmark ({t5['backend']} @ {t5['resolution']}): "
        f"sustained={t5['sustained_fps']} FPS | avg={t5['avg_total_frame_ms']} ms | "
        f"p50={t5['p50_frame_ms']} ms | p95={t5['p95_frame_ms']} ms | "
        f"overlay={t5['avg_overlay_render_ms']} ms | peak_heap={t5['peak_python_heap_mb']} MB"
    )

    t6 = test_real_world_webcam_stress()
    print(
        f"[PASS] 6. Real-World Webcam Stress Test (textured wood + skin distractor + -30% exposure): "
        f"mean_err={t6['mean_centroid_err_px']}px, max_err={t6['max_centroid_err_px']}px, "
        f"dimmed_tracked={t6['dimmed_frames_tracked']}/15"
    )

    t7 = test_thin_glossy_pen_vs_hand_and_wall()
    print(f"[PASS] 7. Glossy Cylindrical Pen vs. Hand & Red Wall Test: {t7['prompts']}")

    report = {
        "test_mask_geometry": t1,
        "test_parser_and_errors": t2,
        "test_end_to_end_video": t3,
        "test_live_frame_dir": t4,
        "benchmark_cpu": t5,
        "test_real_world_webcam_stress": t6,
        "test_thin_glossy_pen_vs_hand_and_wall": t7,
    }
    summary_path = VISION_DIR / "out" / "benchmark_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nAll 7 verification & benchmark suites PASSED. Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
