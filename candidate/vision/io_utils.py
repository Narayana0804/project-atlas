"""
Dual-Input Frame Ingestion (Video File, Webcam, Frame Directory, Live Stream)
and Visual Overlay Rendering (`annotated.mp4` + live preview + `tracks.jsonl`).

Works natively with OpenCV + NumPy when installed, and seamlessly falls back to
FFmpeg rawvideo pipes + pure-Python overlay drawing when OpenCV is absent.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple

from models import FrameImage, TrackResult
from segmenter_tracker import RoiMask

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore
    HAS_CV2 = True
except Exception:
    cv2 = None
    np = None
    HAS_CV2 = False


# Minimal 3x5 pixel bitmap font for zero-OpenCV HUD text rendering
_FONT_3X5 = {
    "A": ["010", "101", "111", "101", "101"],
    "B": ["110", "101", "110", "101", "110"],
    "C": ["011", "100", "100", "100", "011"],
    "D": ["110", "101", "101", "101", "110"],
    "E": ["111", "100", "110", "100", "111"],
    "F": ["111", "100", "110", "100", "100"],
    "G": ["011", "100", "101", "101", "011"],
    "H": ["101", "101", "111", "101", "101"],
    "I": ["111", "010", "010", "010", "111"],
    "K": ["101", "101", "110", "101", "101"],
    "L": ["100", "100", "100", "100", "111"],
    "M": ["101", "111", "101", "101", "101"],
    "N": ["111", "101", "101", "101", "101"],
    "O": ["010", "101", "101", "101", "010"],
    "P": ["110", "101", "110", "100", "100"],
    "Q": ["010", "101", "101", "111", "011"],
    "R": ["110", "101", "110", "101", "101"],
    "S": ["011", "100", "010", "001", "110"],
    "T": ["111", "010", "010", "010", "010"],
    "U": ["101", "101", "101", "101", "111"],
    "V": ["101", "101", "101", "101", "010"],
    "W": ["101", "101", "101", "111", "101"],
    "X": ["101", "101", "010", "101", "101"],
    "Y": ["101", "101", "010", "010", "010"],
    "Z": ["111", "001", "010", "100", "111"],
    "0": ["111", "101", "101", "101", "111"],
    "1": ["010", "110", "010", "010", "111"],
    "2": ["110", "001", "010", "100", "111"],
    "3": ["110", "001", "010", "001", "110"],
    "4": ["101", "101", "111", "001", "001"],
    "5": ["111", "100", "110", "001", "110"],
    "6": ["011", "100", "111", "101", "111"],
    "7": ["111", "001", "010", "010", "010"],
    "8": ["111", "101", "111", "101", "111"],
    "9": ["111", "101", "111", "001", "110"],
    ".": ["000", "000", "000", "000", "010"],
    ":": ["000", "010", "000", "010", "000"],
    "-": ["000", "000", "111", "000", "000"],
    "_": ["000", "000", "000", "000", "111"],
    "/": ["001", "001", "010", "100", "100"],
    "%": ["101", "001", "010", "100", "101"],
    "|": ["010", "010", "010", "010", "010"],
    " ": ["000", "000", "000", "000", "000"],
}


def probe_video_info(video_path: str) -> Tuple[int, int, float]:
    """Return (width, height, fps) of a video file using OpenCV or ffprobe."""
    if HAS_CV2:
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            cap.release()
            if w > 0 and h > 0:
                return w, h, fps if fps > 1.0 else 30.0

    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate",
        "-of", "json", video_path,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)
    if proc.returncode != 0:
        raise RuntimeError(f"Could not probe video '{video_path}': {proc.stderr.decode('utf-8', errors='replace')}")
    info = json.loads(proc.stdout.decode("utf-8"))
    stream = (info.get("streams") or [{}])[0]
    w = int(stream.get("width", 640))
    h = int(stream.get("height", 480))
    rate = str(stream.get("r_frame_rate", "30/1"))
    if "/" in rate:
        num, den = rate.split("/", 1)
        fps = float(num) / max(1.0, float(den))
    else:
        fps = float(rate or 30.0)
    return w, h, fps if fps > 1.0 else 30.0


def iter_video_frames(video_path: str, max_frames: Optional[int] = None) -> Iterator[Tuple[FrameImage, float]]:
    """Yield (FrameImage, timestamp_ms) from a video file."""
    p = Path(video_path)
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if HAS_CV2:
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 1.0:
            fps = 30.0
        idx = 0
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                ts_ms = (idx * 1000.0) / fps
                yield FrameImage(width=rgb.shape[1], height=rgb.shape[0], data=rgb, is_numpy=True), ts_ms
                idx += 1
        finally:
            cap.release()
        return

    w, h, fps = probe_video_info(str(p))
    frame_bytes = w * h * 3
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(p),
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    idx = 0
    try:
        assert proc.stdout is not None
        while True:
            if max_frames is not None and idx >= max_frames:
                break
            chunk = proc.stdout.read(frame_bytes)
            if len(chunk) < frame_bytes:
                break
            ts_ms = (idx * 1000.0) / fps
            yield FrameImage(width=w, height=h, data=chunk, is_numpy=False), ts_ms
            idx += 1
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.terminate()
        proc.wait(timeout=3)


def _load_image_file(img_path: Path) -> FrameImage:
    if HAS_CV2:
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Could not decode image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return FrameImage(width=rgb.shape[1], height=rgb.shape[0], data=rgb, is_numpy=True)

    # Fast PPM (P6) direct loader or ffmpeg decode for PNG/JPG
    if img_path.suffix.lower() == ".ppm":
        raw = img_path.read_bytes()
        parts: List[bytes] = []
        i = 0
        n = len(raw)
        while len(parts) < 4 and i < n:
            while i < n and raw[i] in b" \t\r\n":
                i += 1
            if i < n and raw[i:i + 1] == b"#":
                while i < n and raw[i:i + 1] != b"\n":
                    i += 1
                continue
            start = i
            while i < n and raw[i] not in b" \t\r\n":
                i += 1
            parts.append(raw[start:i])
        i += 1  # single whitespace after maxval
        w, h = int(parts[1]), int(parts[2])
        return FrameImage(width=w, height=h, data=raw[i:i + w * h * 3], is_numpy=False)

    w, h, _ = probe_video_info(str(img_path))
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(img_path),
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5)
    if proc.returncode != 0 or len(proc.stdout) < w * h * 3:
        raise RuntimeError(f"Failed to decode image {img_path}")
    return FrameImage(width=w, height=h, data=proc.stdout[:w * h * 3], is_numpy=False)


def _open_cv2_live_capture(cam_src: object, source_label: str) -> Any:
    """
    Open a webcam index or network stream with OpenCV.
    On Windows (os.name == 'nt'), prefers DirectShow (CAP_DSHOW) for reliable
    fast initialization on Windows 11 and falls back to the default backend.
    """
    cap = None
    if isinstance(cam_src, int) and os.name == "nt" and hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(cam_src, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = None

    if cap is None:
        cap = cv2.VideoCapture(cam_src)

    if not cap.isOpened():
        cap.release()
        if isinstance(cam_src, int):
            raise RuntimeError(
                f"Could not open webcam index {cam_src}. "
                f"Try `--live {cam_src + 1}` if you have multiple cameras, close other apps using the camera "
                "(Teams/Zoom/Browser), or check Windows Settings -> Privacy & security -> Camera permissions."
            )
        raise RuntimeError(f"Could not open live stream source: {source_label}")

    # Minimize internal capture buffer lag and cap default webcam resolution to 640x480 for high CPU FPS
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if isinstance(cam_src, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    except Exception:
        pass
    return cap


class _LatestFrameReader:
    """
    Background webcam/stream grabber that continuously drains the OS capture buffer
    and keeps only the single newest frame, eliminating display lag behind async VLM calls.
    """

    def __init__(self, cap: Any) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._latest_bgr: Any = None
        self._latest_seq: int = 0
        self._eof = False
        self._thread = threading.Thread(target=self._loop, name="webcam-reader", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        consecutive_failures = 0
        while not self._stop.is_set():
            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                consecutive_failures += 1
                if consecutive_failures >= 15:
                    with self._cond:
                        self._eof = True
                        self._cond.notify_all()
                    return
                time.sleep(0.01)
                continue
            consecutive_failures = 0
            with self._cond:
                self._latest_bgr = bgr
                self._latest_seq += 1
                self._cond.notify_all()

    def read_latest(self, last_seq: int, timeout_sec: float = 3.0) -> Tuple[Optional[Any], int]:
        deadline = time.perf_counter() + timeout_sec
        with self._cond:
            while not self._stop.is_set() and not self._eof and self._latest_seq == last_seq:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return None, last_seq
                self._cond.wait(timeout=min(0.1, remaining))
            if self._latest_bgr is None or self._latest_seq == last_seq:
                return None, last_seq
            return self._latest_bgr, self._latest_seq

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=1.5)
        try:
            self._cap.release()
        except Exception:
            pass


def iter_live_frames(
    source: str,
    assumed_fps: float = 30.0,
    max_frames: Optional[int] = None,
) -> Iterator[Tuple[FrameImage, float]]:
    """
    Yield (FrameImage, timestamp_ms) from a live source:
      - Directory of image frames (sorted .png/.jpg/.jpeg/.ppm)
      - Webcam index (e.g. "0") — uses CAP_DSHOW on Windows & drops stale queued frames
      - Live RTSP/HTTP stream URL
    """
    src_path = Path(source)
    if src_path.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".ppm"}
        files = sorted(f for f in src_path.iterdir() if f.is_file() and f.suffix.lower() in exts)
        if not files:
            raise FileNotFoundError(f"No image frames found in directory: {source}")
        for idx, fpath in enumerate(files):
            if max_frames is not None and idx >= max_frames:
                break
            frame = _load_image_file(fpath)
            yield frame, (idx * 1000.0) / assumed_fps
        return

    # Webcam index or network stream
    cam_src: object = int(source) if source.isdigit() else source
    if HAS_CV2:
        cap = _open_cv2_live_capture(cam_src, source)
        reader = _LatestFrameReader(cap)
        t0 = time.perf_counter()
        idx = 0
        last_seq = 0
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                bgr, seq = reader.read_latest(last_seq, timeout_sec=3.0 if idx == 0 else 2.0)
                if bgr is None:
                    if idx == 0 and isinstance(cam_src, int):
                        raise RuntimeError(
                            f"Webcam index {cam_src} opened but returned no frames. "
                            f"Try `--live {cam_src + 1}` or check Windows Camera privacy settings."
                        )
                    break
                last_seq = seq
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                ts_ms = (time.perf_counter() - t0) * 1000.0
                yield FrameImage(width=rgb.shape[1], height=rgb.shape[0], data=rgb, is_numpy=True), ts_ms
                idx += 1
        finally:
            reader.close()
        return

    if isinstance(cam_src, str) and (cam_src.startswith("http://") or cam_src.startswith("https://") or cam_src.startswith("rtsp://")):
        yield from iter_video_frames(cam_src, max_frames=max_frames)
        return

    raise RuntimeError(
        f"Live camera index '{source}' requires OpenCV (`pip install -r candidate/vision/requirements.txt`). "
        "Directory streams (--live <frame_dir>) and video files work in both OpenCV and fallback mode."
    )


def _py_draw_line(buf: bytearray, w: int, h: int, x0: int, y0: int, x1: int, y1: int, rgb: Tuple[int, int, int], thickness: int = 1) -> None:
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    r, g, b = rgb
    while True:
        for oy in range(-thickness // 2, thickness // 2 + 1):
            py = y0 + oy
            if 0 <= py < h:
                row = py * w * 3
                for ox in range(-thickness // 2, thickness // 2 + 1):
                    px = x0 + ox
                    if 0 <= px < w:
                        idx = row + px * 3
                        buf[idx] = r
                        buf[idx + 1] = g
                        buf[idx + 2] = b
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def _py_draw_text(buf: bytearray, w: int, h: int, x: int, y: int, text: str, rgb: Tuple[int, int, int], scale: int = 2) -> None:
    r, g, b = rgb
    cx = x
    for ch in text.upper():
        glyph = _FONT_3X5.get(ch, _FONT_3X5[" "])
        for gy, row_bits in enumerate(glyph):
            for gx, bit in enumerate(row_bits):
                if bit == "1":
                    for sy in range(scale):
                        py = y + gy * scale + sy
                        if 0 <= py < h:
                            row_off = py * w * 3
                            for sx in range(scale):
                                px = cx + gx * scale + sx
                                if 0 <= px < w:
                                    idx = row_off + px * 3
                                    buf[idx] = r
                                    buf[idx + 1] = g
                                    buf[idx + 2] = b
        cx += 4 * scale


def render_overlay(
    frame: FrameImage,
    track: TrackResult,
    roi_mask: Optional[RoiMask],
    prompt: str,
) -> FrameImage:
    """
    Render semi-transparent binary mask, cleaned contour, tight bbox, OBB,
    centroid crosshair, principal-axis orientation arrow, status badge, and FPS HUD.
    """
    status_colors = {
        "TRACKING": (34, 197, 94),     # green
        "REACQUIRING": (245, 158, 11), # amber
        "LOST": (239, 68, 68),         # red
    }
    badge_rgb = status_colors.get(track.status, (148, 163, 184))
    w, h = frame.width, frame.height

    if frame.is_numpy and HAS_CV2:
        out = frame.data.copy()
        if roi_mask is not None and track.area_px > 0:
            x0, y0, mw, mh = roi_mask.x0, roi_mask.y0, roi_mask.width, roi_mask.height
            m = roi_mask.data
            region = out[y0:y0 + mh, x0:x0 + mw]
            fg = m > 0
            # Semi-transparent cyan-green mask blend
            region[fg, 0] = (region[fg, 0] * 0.55 + 30 * 0.45).astype(np.uint8)
            region[fg, 1] = (region[fg, 1] * 0.55 + 225 * 0.45).astype(np.uint8)
            region[fg, 2] = (region[fg, 2] * 0.55 + 165 * 0.45).astype(np.uint8)

            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                shifted = [c + np.array([[[x0, y0]]], dtype=np.int32) for c in contours]
                cv2.drawContours(out, shifted, -1, (0, 255, 220), 2)

        if track.bbox:
            bx, by, bw, bh = track.bbox
            cv2.rectangle(out, (bx, by), (bx + bw, by + bh), badge_rgb, 1)

        if track.obb_corners:
            pts = np.array([[int(p[0]), int(p[1])] for p in track.obb_corners], dtype=np.int32)
            cv2.polylines(out, [pts], isClosed=True, color=(56, 189, 248), thickness=2)

        if track.centroid_px:
            cx, cy = int(round(track.centroid_px[0])), int(round(track.centroid_px[1]))
            cv2.line(out, (cx - 10, cy), (cx + 10, cy), (255, 255, 255), 2)
            cv2.line(out, (cx, cy - 10), (cx, cy + 10), (255, 255, 255), 2)
            if track.orientation_deg is not None:
                rad = math.radians(track.orientation_deg)
                ax = int(round(cx + 38 * math.cos(rad)))
                ay = int(round(cy + 38 * math.sin(rad)))
                cv2.arrowedLine(out, (cx, cy), (ax, ay), (250, 204, 21), 2, tipLength=0.25)

        # Top HUD bar: tracking status + FPS + geometry
        cv2.rectangle(out, (0, 0), (w, 34), (15, 23, 42), -1)
        cv2.rectangle(out, (8, 6), (138, 28), badge_rgb, -1)
        cv2.putText(out, track.status, (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 23, 42), 2)
        hud = f"FPS:{track.fps_instant:5.1f} | Area:{track.area_px}px | Angle:{track.orientation_deg if track.orientation_deg is not None else 0:.1f}deg"
        cv2.putText(out, hud, (148, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (226, 232, 240), 1)

        # Bottom HUD bar: active mode (API vs MOCK) + grounder status + prompt
        g_stat = track.grounder_status or "PENDING"
        g_rgb = (34, 197, 94) if g_stat == "OK" else ((239, 68, 68) if g_stat.startswith("ERR") else (245, 158, 11))
        cv2.rectangle(out, (0, h - 28), (w, h), (15, 23, 42), -1)
        cv2.putText(out, f"{track.mode_label}", (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (148, 163, 184), 1)
        cv2.putText(out, f"GND:{g_stat}", (118, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.46, g_rgb, 2)
        cv2.putText(out, f"Prompt: {prompt[:34]}", (275, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (226, 232, 240), 1)
        return FrameImage(width=w, height=h, data=out, is_numpy=True)

    # Pure-Python overlay renderer
    buf = bytearray(frame.data)
    stride = w * 3

    if roi_mask is not None and track.area_px > 0:
        x0, y0 = roi_mask.x0, roi_mask.y0
        mw, mh, sc = roi_mask.width, roi_mask.height, roi_mask.scale
        m = roi_mask.data
        for gy in range(mh):
            row = gy * mw
            for gx in range(mw):
                if not m[row + gx]:
                    continue
                is_edge = (
                    gx == 0 or gy == 0 or gx == mw - 1 or gy == mh - 1
                    or not m[row + gx - 1] or not m[row + gx + 1]
                    or not m[row - mw + gx] or not m[row + mw + gx]
                )
                for dy in range(sc):
                    py = y0 + gy * sc + dy
                    if py >= h:
                        continue
                    prow = py * stride
                    for dx in range(sc):
                        px = x0 + gx * sc + dx
                        if px >= w:
                            continue
                        idx = prow + px * 3
                        if is_edge:
                            buf[idx] = 0
                            buf[idx + 1] = 255
                            buf[idx + 2] = 220
                        else:
                            buf[idx] = (buf[idx] * 55 + 30 * 45) // 100
                            buf[idx + 1] = (buf[idx + 1] * 55 + 225 * 45) // 100
                            buf[idx + 2] = (buf[idx + 2] * 55 + 165 * 45) // 100

    if track.bbox:
        bx, by, bw, bh = track.bbox
        _py_draw_line(buf, w, h, bx, by, bx + bw, by, badge_rgb, 1)
        _py_draw_line(buf, w, h, bx + bw, by, bx + bw, by + bh, badge_rgb, 1)
        _py_draw_line(buf, w, h, bx + bw, by + bh, bx, by + bh, badge_rgb, 1)
        _py_draw_line(buf, w, h, bx, by + bh, bx, by, badge_rgb, 1)

    if track.obb_corners and len(track.obb_corners) == 4:
        pts = [(int(round(p[0])), int(round(p[1]))) for p in track.obb_corners]
        for i in range(4):
            p1, p2 = pts[i], pts[(i + 1) % 4]
            _py_draw_line(buf, w, h, p1[0], p1[1], p2[0], p2[1], (56, 189, 248), 2)

    if track.centroid_px:
        cx, cy = int(round(track.centroid_px[0])), int(round(track.centroid_px[1]))
        _py_draw_line(buf, w, h, cx - 9, cy, cx + 9, cy, (255, 255, 255), 2)
        _py_draw_line(buf, w, h, cx, cy - 9, cx, cy + 9, (255, 255, 255), 2)
        if track.orientation_deg is not None:
            rad = math.radians(track.orientation_deg)
            ax = int(round(cx + 38 * math.cos(rad)))
            ay = int(round(cy + 38 * math.sin(rad)))
            _py_draw_line(buf, w, h, cx, cy, ax, ay, (250, 204, 21), 2)

    # Top dark HUD strip + status pill + text
    for py in range(min(30, h)):
        row_off = py * stride
        for px in range(w):
            idx = row_off + px * 3
            if 6 <= px <= 110 and 5 <= py <= 24:
                buf[idx], buf[idx + 1], buf[idx + 2] = badge_rgb
            else:
                buf[idx], buf[idx + 1], buf[idx + 2] = 15, 23, 42

    _py_draw_text(buf, w, h, 12, 10, track.status, (15, 23, 42), scale=2)
    ang_str = f"{track.orientation_deg:.1f}" if track.orientation_deg is not None else "NA"
    hud = f"FPS:{track.fps_instant:.1f} | AREA:{track.area_px} | ANG:{ang_str}"
    _py_draw_text(buf, w, h, 120, 10, hud, (226, 232, 240), scale=2)

    # Bottom HUD bar: mode (API vs MOCK) + grounder status
    g_stat = track.grounder_status or "PENDING"
    g_rgb = (34, 197, 94) if g_stat == "OK" else ((239, 68, 68) if g_stat.startswith("ERR") else (245, 158, 11))
    bot_h = min(24, h)
    for py in range(h - bot_h, h):
        row_off = py * stride
        buf[row_off:row_off + stride] = bytes([15, 23, 42] * w)
    _py_draw_text(buf, w, h, 10, h - 16, f"{track.mode_label} | GND:{g_stat}", g_rgb, scale=2)
    return FrameImage(width=w, height=h, data=buf, is_numpy=False)


class VideoOutputWriter:
    """Streams annotated RGB FrameImages to MP4 via OpenCV VideoWriter or FFmpeg."""

    def __init__(self, out_path: Path, width: int, height: int, fps: float = 30.0) -> None:
        self.out_path = out_path
        self.width = width
        self.height = height
        self.fps = fps
        self._cv_writer = None
        self._ff_proc: Optional[subprocess.Popen] = None
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if HAS_CV2:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
            if writer.isOpened():
                self._cv_writer = writer
                return

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", f"{fps:.2f}",
            "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(out_path),
        ]
        self._ff_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: FrameImage) -> None:
        if self._cv_writer is not None and HAS_CV2:
            bgr = cv2.cvtColor(frame.data, cv2.COLOR_RGB2BGR)
            self._cv_writer.write(bgr)
            return
        if self._ff_proc is not None and self._ff_proc.stdin is not None:
            raw = frame.data.tobytes() if frame.is_numpy else bytes(frame.data)
            self._ff_proc.stdin.write(raw)

    def close(self) -> None:
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None
        if self._ff_proc is not None:
            if self._ff_proc.stdin:
                self._ff_proc.stdin.close()
            self._ff_proc.wait(timeout=10)
            self._ff_proc = None
