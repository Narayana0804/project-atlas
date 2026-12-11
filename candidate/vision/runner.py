"""
PROJECT ATLAS — Level 3 Runner & Unified Frame-Processing Pipeline.

Exposes:
  1. `VisionPipeline.process_frame(frame, timestamp_ms, description) -> TrackResult`
     (identical core API for both complete video files and live frame-by-frame streams)
  2. CLI entrypoint:
       python3 candidate/vision/runner.py --prompt "the red mug" --video clip.mp4
       python3 candidate/vision/runner.py --prompt "the red mug" --live 0
       python3 candidate/vision/runner.py --prompt "the red mug" --live path/to/frames_dir
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from grounder import AsyncVisionGrounder, VisionGrounder, load_dotenv_file, short_error_code  # noqa: E402
from io_utils import (  # noqa: E402
    HAS_CV2,
    VideoOutputWriter,
    iter_live_frames,
    iter_video_frames,
    probe_video_info,
    render_overlay,
)
from models import FrameImage, TrackResult  # noqa: E402
from segmenter_tracker import LocalSegmenterTracker, RoiMask  # noqa: E402

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None


class VisionPipeline:
    """
    Hybrid non-blocking plain-English segmentation & localization pipeline.
    Decouples slow semantic VLM/LLM grounding (background worker thread) from
    high-FPS local segmentation, morphological mask cleaning, and geometry extraction.
    """

    def __init__(
        self,
        grounder: Optional[VisionGrounder] = None,
        sync_interval_ms: float = 1500.0,
        min_area_px: int = 80,
        wait_initial_sec: float = 1.5,
    ) -> None:
        self.grounder = grounder or VisionGrounder()
        self.async_grounder = AsyncVisionGrounder(self.grounder)
        self.tracker = LocalSegmenterTracker(min_area_px=min_area_px)
        self.sync_interval_ms = float(sync_interval_ms)
        self.wait_initial_sec = float(wait_initial_sec)

        self.frame_idx = 0
        self.last_vlm_sync_ts_ms: Optional[float] = None
        self.last_vlm_error: Optional[str] = None
        self.grounder_status: str = "PENDING"
        self.mode_label: str = (
            "MOCK(NO_KEY)"
            if (self.grounder.provider == "mock" and not self.grounder.api_key)
            else ("MOCK" if self.grounder.provider == "mock" else f"API:{self.grounder.provider}")
        )
        self._last_roi_mask: Optional[RoiMask] = None
        self._initialized = False
        self._last_wall_ts: Optional[float] = None
        self._ema_fps: Optional[float] = None

    def process_frame(
        self,
        frame: FrameImage,
        timestamp_ms: float,
        description: str,
    ) -> TrackResult:
        """
        Core unified per-frame API required for both video files and live frame streams.
        Never blocks waiting on slow VLM network requests after optional startup bootstrap.
        """
        t_start = time.perf_counter()
        idx = self.frame_idx
        self.frame_idx += 1

        # 1. Poll any completed async VLM grounding result (non-blocking)
        t_pre0 = time.perf_counter()
        fresh_pair = self.async_grounder.poll_result()
        fresh_applied = False

        if not self._initialized:
            self._initialized = True
            self.async_grounder.submit(frame, description, idx, timestamp_ms, min_cooldown_sec=0.0)
            if self.wait_initial_sec > 0:
                init_pair = self.async_grounder.wait_for_initial(timeout_sec=self.wait_initial_sec)
                if init_pair is not None:
                    fresh_pair = init_pair

        if fresh_pair is not None:
            fresh_grounding, src_frame = fresh_pair
            if fresh_grounding.error:
                self.last_vlm_error = fresh_grounding.error
                self.grounder_status = short_error_code(fresh_grounding.error)
            else:
                self.last_vlm_error = None
                self.last_vlm_sync_ts_ms = fresh_grounding.timestamp_ms
                self.grounder_status = "OK" if fresh_grounding.present else "NO_TARGET"
                reanchored = self.tracker.apply_grounding(src_frame, fresh_grounding, current_frame_idx=idx)
                fresh_applied = reanchored and fresh_grounding.present
        t_pre_ms = (time.perf_counter() - t_pre0) * 1000.0

        # 2. Fast local segmentation, morphological cleaning & moment geometry
        t_seg0 = time.perf_counter()
        status, geom, roi_mask, disp_px, vel_px_s = self.tracker.update(
            frame, timestamp_ms, fresh_grounding_applied=fresh_applied
        )
        self._last_roi_mask = roi_mask
        t_seg_ms = (time.perf_counter() - t_seg0) * 1000.0

        # 3. Schedule non-blocking background VLM sync on periodic keyframes or when LOST/REACQUIRING
        vlm_age_ms = (
            max(0.0, timestamp_ms - self.last_vlm_sync_ts_ms)
            if self.last_vlm_sync_ts_ms is not None
            else None
        )
        needs_urgent_sync = status in ("LOST", "REACQUIRING")
        needs_periodic_sync = vlm_age_ms is None or vlm_age_ms >= self.sync_interval_ms
        if needs_urgent_sync or needs_periodic_sync:
            auth_err = self.grounder_status in (
                "ERR:HTTP_401",
                "ERR:HTTP_403",
                "ERR:PLACEHOLDER_KEY",
                "ERR:NO_KEY",
            )
            if auth_err:
                cooldown = 5.0
            else:
                urgent_cd = 0.20 if self.grounder.provider == "mock" else 0.60
                cooldown = urgent_cd if needs_urgent_sync else max(0.5, self.sync_interval_ms / 1000.0)
            self.async_grounder.submit(frame, description, idx, timestamp_ms, min_cooldown_sec=cooldown)

        now_ts = time.perf_counter()
        total_ms = max(0.05, (now_ts - t_start) * 1000.0)
        if self._last_wall_ts is not None:
            dt_wall = max(1e-3, now_ts - self._last_wall_ts)
            raw_fps = min(240.0, 1.0 / dt_wall)
            self._ema_fps = raw_fps if self._ema_fps is None else (0.25 * raw_fps + 0.75 * self._ema_fps)
        else:
            self._ema_fps = min(240.0, 1000.0 / max(1.0, total_ms))
        self._last_wall_ts = now_ts
        fps_instant = self._ema_fps

        return TrackResult(
            frame_idx=idx,
            timestamp_ms=timestamp_ms,
            status=status,
            centroid_px=list(geom.centroid_px) if geom.centroid_px else None,
            centroid_norm=list(geom.centroid_norm) if geom.centroid_norm else None,
            bbox=list(geom.bbox) if geom.bbox else None,
            obb_corners=[list(p) for p in geom.obb_corners] if geom.obb_corners else None,
            orientation_deg=geom.orientation_deg,
            area_px=geom.area_px,
            area_pct=geom.area_pct,
            displacement_px=disp_px,
            velocity_px_s=[vel_px_s[0], vel_px_s[1]],
            fps_instant=fps_instant,
            vlm_sync_age_ms=vlm_age_ms,
            timings_ms={
                "preprocess_ms": round(t_pre_ms, 3),
                "segment_track_ms": round(t_seg_ms, 3),
                "total_ms": round(total_ms, 3),
            },
            grounder_status=self.grounder_status,
            mode_label=self.mode_label,
        )

    @property
    def last_roi_mask(self) -> Optional[RoiMask]:
        return self._last_roi_mask

    def close(self) -> None:
        self.async_grounder.close()


class _SafePreviewWindow:
    """
    Crash-proof OpenCV HighGUI window wrapper.
    Gracefully detects headless OpenCV builds (cv2.error: 'The function is not implemented'),
    prints the exact pip fix once, disables preview without crashing, and lets recording finish.
    """

    HEADLESS_FIX_MSG = (
        "[vision] Warning: OpenCV GUI window is unavailable (headless OpenCV build detected). "
        "Fix with: pip uninstall -y opencv-python-headless && pip install opencv-python "
        "(continuing headlessly to save annotated.mp4 and tracks.jsonl)."
    )

    def __init__(self, enabled: bool, title: str = "ATLAS Level 3 Vision (press 'q' or Esc to stop)") -> None:
        self.title = title
        self.enabled = False
        self._window_created = False
        if not enabled:
            return
        if not HAS_CV2 or cv2 is None:
            print(
                "[vision] Warning: --show requested but OpenCV is not installed. "
                "Install with: pip install -r candidate/vision/requirements.txt"
            )
            return
        try:
            cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
            self._window_created = True
            self.enabled = True
        except Exception:
            print(self.HEADLESS_FIX_MSG)
            self.enabled = False

    def show_and_check_exit(self, annotated: FrameImage) -> bool:
        """Display frame and return True if user requested exit via 'q', Esc, or window close."""
        if not self.enabled or cv2 is None:
            return False
        try:
            bgr = cv2.cvtColor(annotated.data, cv2.COLOR_RGB2BGR)
            cv2.imshow(self.title, bgr)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # 'q' or Esc
                return True
            if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                return True
            return False
        except Exception:
            print(self.HEADLESS_FIX_MSG)
            self.enabled = False
            self._window_created = False
            return False

    def close(self) -> None:
        if not self._window_created or cv2 is None:
            return
        try:
            cv2.destroyWindow(self.title)
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        self._window_created = False
        self.enabled = False


def run_cli(
    prompt: str,
    video: Optional[str] = None,
    live: Optional[str] = None,
    out_dir: str = str(VISION_DIR / "out"),
    mode: str = "auto",
    model: Optional[str] = None,
    api_url: Optional[str] = None,
    sync_interval_ms: Optional[float] = None,
    mock_json: Optional[str] = None,
    mock_delay_ms: float = 0.0,
    max_frames: Optional[int] = None,
    write_video: bool = True,
    show: bool = False,
) -> Dict[str, Any]:
    if not prompt or not prompt.strip():
        raise ValueError("--prompt must be a non-empty plain-English object description.")
    if bool(video) == bool(live):
        raise ValueError("Specify exactly one input source: --video <file> OR --live <camera|frame_dir|stream>.")

    load_dotenv_file()
    is_webcam = bool(live is not None and live.isdigit())
    default_sync = 1000.0 if is_webcam else 1500.0
    eff_sync_ms = float(sync_interval_ms or os.environ.get("VISION_SYNC_INTERVAL_MS") or default_sync)
    grounder = VisionGrounder(
        provider=mode,
        api_url=api_url,
        model=model,
        mock_delay_ms=mock_delay_ms,
        mock_json_path=mock_json,
    )

    if mode in ("gemini", "openai") and not grounder.api_key:
        raise ValueError(
            f"--mode {mode} requires VISION_API_KEY.\n"
            "  PowerShell: $env:VISION_API_KEY=\"YOUR_KEY\"; $env:VISION_API_PROVIDER=\"" + mode + "\"\n"
            "  Bash/macOS: export VISION_API_KEY=\"YOUR_KEY\" VISION_API_PROVIDER=\"" + mode + "\"\n"
            "Or run offline without an API key using `--mode mock`."
        )

    # Keep live webcam startup instant (don't freeze UI waiting 1.5s on frame 0)
    init_wait = 0.15 if is_webcam else (1.5 if grounder.provider != "mock" else 0.5)
    pipeline = VisionPipeline(
        grounder=grounder,
        sync_interval_ms=eff_sync_ms,
        wait_initial_sec=init_wait,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tracks_path = out_path / "tracks.jsonl"
    video_out_path = out_path / "annotated.mp4"

    fps_out = 30.0
    if video:
        _, _, fps_out = probe_video_info(video)
        source_desc = f"video ({video})"
        frame_iter = iter_video_frames(video, max_frames=max_frames)
    else:
        assert live is not None
        if is_webcam:
            source_desc = f"live webcam (index {live})"
        elif Path(live).is_dir():
            source_desc = f"live frame dir ({live})"
        else:
            source_desc = f"live stream ({live})"
        frame_iter = iter_live_frames(live, assumed_fps=fps_out, max_frames=max_frames)

    mode_label = (
        "OFFLINE MOCK (local color/chroma grounder)"
        if grounder.provider == "mock"
        else f"LIVE API ({grounder.provider})"
    )
    print(
        f"[vision] Starting Level 3 pipeline\n"
        f"  Source  : {source_desc}\n"
        f"  Backend : {'opencv+numpy' if HAS_CV2 else 'pure-python+ffmpeg'}\n"
        f"  Mode    : {mode_label} | model={grounder.model} | sync={eff_sync_ms:.0f}ms\n"
        f"  Prompt  : {prompt!r}\n"
        f"  Display : {'ON (press q, Esc, or Ctrl+C to stop)' if show else 'OFF (headless)'}"
    )
    if mode == "auto" and grounder.provider == "mock" and not mock_json:
        print(
            "[vision] Note: VISION_API_KEY is not set -> using offline mock mode. "
            "To use a live VLM, set VISION_API_KEY (PowerShell: $env:VISION_API_KEY='...'; "
            "Bash: export VISION_API_KEY='...')."
        )

    writer: Optional[VideoOutputWriter] = None
    preview = _SafePreviewWindow(enabled=show)
    frame_times_ms: List[float] = []
    render_times_ms: List[float] = []
    status_counts: Dict[str, int] = {"TRACKING": 0, "REACQUIRING": 0, "LOST": 0}
    total_frames = 0
    reported_vlm_err: Optional[str] = None

    try:
        with tracks_path.open("w", encoding="utf-8") as tf:
            for frame, ts_ms in frame_iter:
                track = pipeline.process_frame(frame, ts_ms, prompt)
                frame_times_ms.append(track.timings_ms["total_ms"])
                status_counts[track.status] = status_counts.get(track.status, 0) + 1
                total_frames += 1

                if pipeline.last_vlm_error and pipeline.last_vlm_error != reported_vlm_err:
                    reported_vlm_err = pipeline.last_vlm_error
                    print(f"[vision] VLM warning: {reported_vlm_err}", file=sys.stderr)

                tf.write(json.dumps(track.to_jsonl_dict()) + "\n")

                if write_video or preview.enabled:
                    t_r0 = time.perf_counter()
                    annotated = render_overlay(frame, track, pipeline.last_roi_mask, prompt)
                    render_times_ms.append((time.perf_counter() - t_r0) * 1000.0)
                    if write_video:
                        if writer is None:
                            writer = VideoOutputWriter(video_out_path, frame.width, frame.height, fps=fps_out)
                        writer.write(annotated)
                    if preview.enabled and preview.show_and_check_exit(annotated):
                        print("[vision] Stop requested from preview window — finalizing outputs...")
                        break
    except KeyboardInterrupt:
        print("\n[vision] Interrupted by user (Ctrl+C) — finalizing annotated.mp4 and tracks.jsonl...")
    finally:
        # Explicitly close frame generator so webcam capture thread & camera handle release immediately
        if hasattr(frame_iter, "close"):
            try:
                frame_iter.close()  # type: ignore[attr-defined]
            except Exception:
                pass
        if writer is not None:
            writer.close()
        preview.close()
        pipeline.close()

    if total_frames == 0:
        raise RuntimeError("No frames were decoded from the input source.")

    sorted_ft = sorted(frame_times_ms)
    avg_ms = sum(sorted_ft) / len(sorted_ft)
    p95_ms = sorted_ft[min(len(sorted_ft) - 1, int(len(sorted_ft) * 0.95))]
    avg_fps = 1000.0 / max(0.01, avg_ms)

    summary = {
        "frames": total_frames,
        "source": source_desc,
        "provider": grounder.provider,
        "model": grounder.model,
        "backend": "opencv+numpy" if HAS_CV2 else "pure-python+ffmpeg",
        "avg_frame_ms": round(avg_ms, 3),
        "p95_frame_ms": round(p95_ms, 3),
        "avg_render_ms": round(sum(render_times_ms) / max(1, len(render_times_ms)), 3),
        "sustained_fps": round(avg_fps, 2),
        "vlm_calls": pipeline.async_grounder.total_calls,
        "status_counts": status_counts,
        "last_vlm_error": pipeline.last_vlm_error,
        "tracks_jsonl": str(tracks_path),
        "annotated_mp4": str(video_out_path) if write_video else None,
    }
    print(
        f"[vision] Complete: {total_frames} frames | avg={avg_ms:.2f}ms | p95={p95_ms:.2f}ms | "
        f"FPS={avg_fps:.1f} | status={status_counts} | vlm_calls={summary['vlm_calls']}"
    )
    if pipeline.last_vlm_error:
        print(f"[vision] Warning (VLM): {pipeline.last_vlm_error}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PROJECT ATLAS Level 3 — Live Prompt-Driven Object Segmentation & Localization"
    )
    parser.add_argument("--prompt", required=True, help="Plain-English description of target object")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="Path to input video file (.mp4, .mov, .avi, etc.)")
    src.add_argument("--live", help="Live source: camera index (0), frame directory path, or stream URL")
    parser.add_argument("--out-dir", default=str(VISION_DIR / "out"), help="Output directory for tracks.jsonl & annotated.mp4")
    parser.add_argument("--mode", default="auto", choices=["auto", "gemini", "openai", "mock"], help="VLM grounder provider mode")
    parser.add_argument("--model", default=None, help="Override VISION_MODEL")
    parser.add_argument("--api-url", default=None, help="Override VISION_API_URL")
    parser.add_argument("--sync-interval-ms", type=float, default=None, help="Periodic VLM sync interval in ms")
    parser.add_argument("--mock-grounding", default=None, help="Path to a static mock VLM grounding JSON file")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit")
    parser.add_argument("--no-video", action="store_true", help="Skip writing annotated.mp4 (tracks.jsonl only)")
    parser.add_argument("--show", action="store_true", help="Display live preview window (requires OpenCV GUI)")
    args = parser.parse_args()

    try:
        run_cli(
            prompt=args.prompt,
            video=args.video,
            live=args.live,
            out_dir=args.out_dir,
            mode=args.mode,
            model=args.model,
            api_url=args.api_url,
            sync_interval_ms=args.sync_interval_ms,
            mock_json=args.mock_grounding,
            max_frames=args.max_frames,
            write_video=not args.no_video,
            show=args.show,
        )
    except Exception as exc:
        print(f"[vision] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
