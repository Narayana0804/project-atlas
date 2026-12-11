"""
Pluggable Asynchronous Plain-English VLM/LLM Vision Grounder.

Supports:
  1. Google Gemini REST API (`generativelanguage.googleapis.com`, default model: `gemini-2.5-flash`)
     using Gemini's native `[ymin, xmin, ymax, xmax]` 0..1000 `box_2d` grounding format.
  2. Any OpenAI-compatible Vision Chat Completions endpoint (`VISION_API_URL`)
     using normalized `[xmin, ymin, xmax, ymax]` `[0.0, 1.0]` `bbox_norm` format.
  3. Offline/Mock mode (`mode="mock"` or `--mock-grounding path.json`) using proper
     HSV dual-hue color masks + morphological opening/closing + largest connected component
     so real webcam red objects are detected cleanly without false-locking onto skin tones
     or wooden backgrounds.

Design Guarantees:
  - Reads credentials strictly from environment variables / local `.env` (never hardcoded).
  - Runs network VLM requests asynchronously on a background worker thread with a
    single-slot "latest frame wins" mailbox so the main tracking loop NEVER blocks.
  - Reports every API/network/parse error visibly with exact HTTP status and short HUD code.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from models import FrameImage, GroundingResult

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore
    HAS_CV2 = True
except Exception:
    cv2 = None
    np = None
    HAS_CV2 = False


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

GEMINI_GROUNDING_PROMPT = (
    "You are a precise real-time visual grounding engine for robotics.\n"
    "Locate the single best matching object for the user's plain-English description.\n"
    "Respond ONLY with a single JSON object using Gemini's native 0..1000 box_2d format:\n"
    "{\n"
    '  "present": true or false,\n'
    '  "confidence": float in [0.0, 1.0],\n'
    '  "box_2d": [ymin, xmin, ymax, xmax] integers in [0, 1000] (or null if absent),\n'
    '  "dominant_color": "short color name or null",\n'
    '  "label": "short canonical label"\n'
    "}\n"
    "CRITICAL RULES:\n"
    "- box_2d MUST be [ymin, xmin, ymax, xmax] scaled 0..1000 where (0,0) is top-left and (1000,1000) is bottom-right.\n"
    "- Fit box_2d tightly around the visible object only (exclude hands holding it if not requested).\n"
    "- If the described object is NOT visible, return present=false, box_2d=null, confidence=0.0. Never hallucinate."
)

OPENAI_GROUNDING_PROMPT = (
    "You are a precise real-time visual grounding engine for robotics.\n"
    "Locate the single best matching object for the user's plain-English description.\n"
    "Respond ONLY with a single JSON object matching this exact schema:\n"
    "{\n"
    '  "present": true or false,\n'
    '  "confidence": float in [0.0, 1.0],\n'
    '  "bbox_norm": [x_min, y_min, x_max, y_max] floats in [0.0, 1.0] (or null if absent),\n'
    '  "point_norm": [cx, cy] interior point in [0.0, 1.0] (or null if absent),\n'
    '  "dominant_color": "short color name or null",\n'
    '  "label": "short canonical label"\n'
    "}\n"
    "If the described object is NOT visible, return present=false, bbox_norm=null, point_norm=null, confidence=0.0."
)


def load_dotenv_file(dotenv_path: Optional[Path] = None) -> None:
    """Zero-dependency .env loader (never overwrites already-exported shell env vars)."""
    candidates = [
        dotenv_path,
        Path(__file__).resolve().parent / ".env",
        Path.cwd() / ".env",
    ]
    for path in candidates:
        if path is None or not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'").strip()
            if key and not os.environ.get(key, "").strip() and val:
                os.environ[key] = val


def _is_placeholder_api_key(key: str) -> bool:
    """Detect common unreplaced template strings so users get an instant actionable hint."""
    k = key.strip().strip('"').strip("'").strip().lower()
    if not k:
        return False
    placeholders = (
        "your_gemini_api_key",
        "your_api_key",
        "your_key",
        "paste_your_key_here",
        "paste_key_here",
        "api_key_here",
        "replace_me",
        "changeme",
        "xxx",
    )
    return k in placeholders or "your_key" in k or "your_gemini" in k or "paste_your" in k


def short_error_code(error_msg: Optional[str]) -> str:
    """Convert verbose grounder error string into a concise HUD status tag."""
    if not error_msg:
        return "OK"
    m = re.match(
        r"^(HTTP_\d{3}|TIMEOUT|MISSING_API_KEY|PLACEHOLDER_API_KEY|MALFORMED_VLM_JSON|IMAGE_ENCODE_ERROR)",
        error_msg,
    )
    if m:
        tag = m.group(1)
        if tag == "MALFORMED_VLM_JSON":
            return "ERR:BAD_JSON"
        if tag == "MISSING_API_KEY":
            return "ERR:NO_KEY"
        if tag == "PLACEHOLDER_API_KEY":
            return "ERR:PLACEHOLDER_KEY"
        return f"ERR:{tag}"
    if "timed out" in error_msg.lower() or "timeout" in error_msg.lower():
        return "ERR:TIMEOUT"
    return "ERR:API"


def encode_frame_jpeg(frame: FrameImage, max_width: int = 512, quality: int = 82) -> bytes:
    """
    Encode an RGB FrameImage to compact JPEG bytes for fast VLM transport.
    Note: `frame.data` is strictly RGB; OpenCV `imencode` expects BGR, so we convert RGB -> BGR
    before encoding so the VLM receives true natural colors.
    """
    if HAS_CV2 and frame.is_numpy:
        img = frame.data
        h, w = img.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            img = cv2.resize(img, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            return buf.tobytes()

    scale_w = min(frame.width, max_width)
    scale_h = max(2, int(round(frame.height * (scale_w / float(frame.width)))))
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{frame.width}x{frame.height}",
        "-i", "pipe:0",
        "-vf", f"scale={scale_w}:{scale_h}",
        "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "5",
        "pipe:1",
    ]
    raw = frame.data.tobytes() if frame.is_numpy else bytes(frame.data)
    proc = subprocess.run(cmd, input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"JPEG encode failed: {proc.stderr.decode('utf-8', errors='replace')[:200]}")
    return proc.stdout


def parse_grounding_json(
    raw_text: str,
    frame_idx: int,
    timestamp_ms: float,
    latency_ms: float,
    source: str,
    frame_w: int = 640,
    frame_h: int = 480,
) -> GroundingResult:
    """
    Robustly parse JSON from VLM responses:
      - Strips markdown ```json ... ``` fences or leading/trailing prose.
      - Unwraps single-element JSON lists (common in Gemini spatial responses).
      - Correctly maps:
          * `box_2d`: [ymin, xmin, ymax, xmax] scaled 0..1000 (or 0..1 if <= 1.05)
          * `bbox_norm`: [xmin, ymin, xmax, ymax] in 0..1 (or 0..1000 / pixel fallback)
          * `bbox_px` / `bbox`: [xmin, ymin, xmax, ymax] in 0..1 or pixels (normalized by frame_w, frame_h)
    """
    text = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*([\{\[].*?[\}\]])\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"[\{\[].*[\}\]]", text, flags=re.DOTALL)
        if brace:
            text = brace.group(0)

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return GroundingResult(
            present=False,
            confidence=0.0,
            bbox_norm=None,
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            latency_ms=latency_ms,
            source=source,
            error=f"MALFORMED_VLM_JSON: {exc} | raw={text[:120]!r}",
        )

    if isinstance(parsed, list):
        if parsed and isinstance(parsed[0], dict):
            payload = parsed[0]
            payload.setdefault("present", True)
        else:
            payload = {"present": False}
    elif isinstance(parsed, dict):
        payload = parsed
    else:
        payload = {"present": False}

    # Determine which box field was returned
    key_used = None
    raw_box = None
    for k in ("box_2d", "bbox_norm", "bbox_px", "bbox"):
        if payload.get(k) is not None:
            key_used = k
            raw_box = payload.get(k)
            break

    present = bool(payload.get("present", raw_box is not None))
    confidence = float(payload.get("confidence", 0.85 if present else 0.0) or 0.0)
    confidence = max(0.0, min(1.0, confidence))

    bbox_norm: Optional[Tuple[float, float, float, float]] = None
    if present and isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        try:
            vals = [float(v) for v in raw_box]
        except (TypeError, ValueError):
            vals = []

        if len(vals) == 4:
            vmax = max(vals)
            if key_used == "box_2d":
                # Gemini native convention: [ymin, xmin, ymax, xmax] in 0..1000 (or 0..1)
                if vmax > 1.05:
                    vals = [v / 1000.0 for v in vals]
                y0, x0, y1, x1 = vals
            elif key_used == "bbox_px":
                # Explicit pixel coordinates [x1, y1, x2, y2]
                x0 = vals[0] / max(1.0, float(frame_w))
                y0 = vals[1] / max(1.0, float(frame_h))
                x1 = vals[2] / max(1.0, float(frame_w))
                y1 = vals[3] / max(1.0, float(frame_h))
            else:
                # bbox_norm or bbox: expected [xmin, ymin, xmax, ymax] in 0..1
                if vmax > 1.05:
                    if source == "gemini" and vmax <= 1000.0:
                        vals = [v / 1000.0 for v in vals]
                        x0, y0, x1, y1 = vals
                    else:
                        # Model returned pixel coords in bbox_norm/bbox
                        x0 = vals[0] / max(1.0, float(frame_w))
                        y0 = vals[1] / max(1.0, float(frame_h))
                        x1 = vals[2] / max(1.0, float(frame_w))
                        y1 = vals[3] / max(1.0, float(frame_h))
                else:
                    x0, y0, x1, y1 = vals

            x0, x1 = sorted((max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))))
            y0, y1 = sorted((max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))))
            if (x1 - x0) >= 0.008 and (y1 - y0) >= 0.008:
                bbox_norm = (x0, y0, x1, y1)
            else:
                present = False

    if not bbox_norm:
        present = False

    raw_pt = payload.get("point_norm")
    point_norm: Optional[Tuple[float, float]] = None
    if present and isinstance(raw_pt, (list, tuple)) and len(raw_pt) == 2:
        px, py = float(raw_pt[0]), float(raw_pt[1])
        if max(px, py) > 1.05:
            if source == "gemini" and max(px, py) <= 1000.0:
                px, py = px / 1000.0, py / 1000.0
            else:
                px, py = px / max(1.0, float(frame_w)), py / max(1.0, float(frame_h))
        point_norm = (max(0.0, min(1.0, px)), max(0.0, min(1.0, py)))
    elif bbox_norm:
        point_norm = (0.5 * (bbox_norm[0] + bbox_norm[2]), 0.5 * (bbox_norm[1] + bbox_norm[3]))

    return GroundingResult(
        present=present,
        confidence=confidence if present else 0.0,
        bbox_norm=bbox_norm,
        point_norm=point_norm,
        dominant_color=payload.get("dominant_color"),
        label=str(payload.get("label") or ""),
        frame_idx=frame_idx,
        timestamp_ms=timestamp_ms,
        latency_ms=latency_ms,
        source=source,
    )


# ---------------------------------------------------------------------------
# HSV Dual-Hue Offline Mock Grounder (Rejects Skin Tones, Warm Wood & Clutter)
# ---------------------------------------------------------------------------

def _rgb_to_hsv_180(r: int, g: int, b: int) -> Tuple[int, int, int]:
    """Match OpenCV's exact HSV convention: H in [0..179], S in [0..255], V in [0..255]."""
    mx = r if (r >= g and r >= b) else (g if g >= b else b)
    mn = r if (r <= g and r <= b) else (g if g <= b else b)
    diff = mx - mn
    v = mx
    if mx == 0:
        return 0, 0, 0
    s = (diff * 255) // mx
    if diff == 0:
        return 0, s, v
    if mx == r:
        h_deg = (60.0 * ((g - b) / float(diff))) % 360.0
    elif mx == g:
        h_deg = 60.0 * ((b - r) / float(diff)) + 120.0
    else:
        h_deg = 60.0 * ((r - g) / float(diff)) + 240.0
    return int(round(h_deg * 0.5)) % 180, s, v


def _hsv_color_ranges(color_name: Optional[str]) -> List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]:
    """
    Return list of ((h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi)) ranges in OpenCV HSV space.
    Calibrated for real indoor webcam lighting (fluorescent/warm bulbs):
      - Red uses dual-hue bands H in [0..8] OR [170..179] with S >= 115, V >= 75 (excludes dull walls & skin).
      - Cyan/Blue/Green allow S >= 52..58 so real pastel/matte pens & bottles under office lights are detected.
    """
    ranges = {
        "red": [((0, 115, 75), (8, 255, 255)), ((170, 115, 75), (179, 255, 255))],
        "crimson": [((0, 115, 75), (8, 255, 255)), ((170, 115, 75), (179, 255, 255))],
        "blue": [((88, 55, 55), (134, 255, 255))],
        "cyan": [((82, 50, 65), (104, 255, 255))],
        "teal": [((82, 50, 65), (104, 255, 255))],
        "green": [((36, 55, 55), (84, 255, 255))],
        "yellow": [((20, 95, 95), (36, 255, 255))],
        "orange": [((10, 145, 95), (19, 255, 255))],
        "purple": [((131, 65, 55), (165, 255, 255))],
    }
    if color_name in ranges:
        return ranges[color_name]
    # Generic non-skin chromatic fallback when prompt has no color word (e.g., "a cylindrical pen"):
    # S >= 58, V >= 75 captures indoor objects while YCrCb skin masking removes hands/faces.
    return [((0, 58, 75), (179, 255, 255))]


def _is_skin_ycrcb(r: int, g: int, b: int) -> bool:
    """ITU-R BT.601 YCrCb human skin-tone detector (covers light, medium, and dark skin indoors)."""
    y = (77 * r + 150 * g + 29 * b) >> 8
    cr = int((r - y) * 0.713 + 128.0)
    cb = int((b - y) * 0.564 + 128.0)
    return 131 <= cr <= 178 and 75 <= cb <= 126


def _prompt_wants_elongated(desc: str) -> bool:
    """Detect shape cues for thin/cylindrical objects (including common spelling variants)."""
    keywords = (
        "pen", "pencil", "marker", "stylus", "cylind", "cylynd", "cylend",
        "stick", "rod", "tube", "brush", "toothbrush", "wrench", "ruler",
        "screwdriver", "wand", "straw", "bottle",
    )
    return any(k in desc for k in keywords)


def _prompt_wants_person_or_hand(desc: str) -> bool:
    return any(k in desc for k in ("hand", "face", "person", "finger", "human", "skin", "arm"))


def _py_morph_open_close_3x3(src: bytearray, w: int, h: int) -> bytearray:
    def erode(buf: bytearray) -> bytearray:
        out = bytearray(w * h)
        for y in range(1, h - 1):
            row = y * w
            up, dn = row - w, row + w
            for x in range(1, w - 1):
                if (
                    buf[row + x] and buf[row + x - 1] and buf[row + x + 1]
                    and buf[up + x] and buf[dn + x]
                    and buf[up + x - 1] and buf[up + x + 1]
                    and buf[dn + x - 1] and buf[dn + x + 1]
                ):
                    out[row + x] = 1
        return out

    def dilate(buf: bytearray) -> bytearray:
        out = bytearray(w * h)
        for y in range(1, h - 1):
            row = y * w
            up, dn = row - w, row + w
            for x in range(1, w - 1):
                if (
                    buf[row + x] or buf[row + x - 1] or buf[row + x + 1]
                    or buf[up + x] or buf[dn + x]
                    or buf[up + x - 1] or buf[up + x + 1]
                    or buf[dn + x - 1] or buf[dn + x + 1]
                ):
                    out[row + x] = 1
        return out

    if w < 3 or h < 3:
        return src
    opened = dilate(erode(src))
    return erode(dilate(opened))


def _offline_mock_ground(
    frame: FrameImage,
    description: str,
    frame_idx: int,
    timestamp_ms: float,
    simulated_delay_ms: float = 0.0,
    static_override: Optional[Dict[str, Any]] = None,
) -> GroundingResult:
    """
    Offline/local HSV + YCrCb skin-filtered + shape-aware grounder for development,
    CPU FPS benchmarks, and live webcam showcases without paid API keys.
    - Explicitly excludes human skin tones (hands/faces) unless requested in prompt.
    - Uses indoor-calibrated HSV bands + morphological cleanup + connected components.
    - Scores components using spatial hints and elongation/aspect-ratio cues for
      cylindrical/pen-like prompts so thin held objects beat background walls.
    """
    t0 = time.perf_counter()
    if simulated_delay_ms > 0:
        time.sleep(simulated_delay_ms / 1000.0)

    if static_override is not None:
        return parse_grounding_json(
            json.dumps(static_override),
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            source="mock-json",
            frame_w=frame.width,
            frame_h=frame.height,
        )

    desc = description.lower()
    chosen_color = None
    for cname in ("red", "crimson", "cyan", "teal", "blue", "green", "yellow", "orange", "purple"):
        if cname in desc:
            chosen_color = cname
            break

    want_left = "left" in desc
    want_right = "right" in desc
    want_top = "top" in desc or "upper" in desc
    want_bottom = "bottom" in desc or "lower" in desc
    want_elongated = _prompt_wants_elongated(desc)
    exclude_skin = (not _prompt_wants_person_or_hand(desc)) and (chosen_color not in ("orange",))

    w, h = frame.width, frame.height
    hsv_bands = _hsv_color_ranges(chosen_color)
    min_area_full = max(180, int(0.0007 * w * h))

    def score_component(area: int, bx: int, by: int, bw: int, bh: int, cx: float, cy: float, aspect: float) -> float:
        # Penalize huge static wall regions covering > 25% of frame or hugging far edges
        frac = area / max(1.0, float(w * h))
        if frac > 0.28:
            return -1.0
        # Mild center preference when no color keyword was given (held objects sit near center)
        center_dist = math.hypot((cx / w) - 0.5, (cy / h) - 0.5)
        center_weight = 1.0 / (1.0 + (1.8 if chosen_color is None else 0.4) * center_dist)

        if want_elongated:
            # Strongly reward thin/cylindrical objects (aspect >= 2.2), penalize bulky blobs
            if aspect >= 2.4:
                shape_boost = 1.0 + min(5.0, aspect) * 1.4
            elif aspect >= 1.7:
                shape_boost = 1.0
            else:
                shape_boost = 0.22
            # Use sqrt(area) so a clean thin pen beats a huge bulky wall patch
            return math.sqrt(float(area)) * shape_boost * center_weight

        return float(area) * center_weight

    allow_specular_chroma = chosen_color in (None, "cyan", "teal", "blue", "green", "purple")

    if frame.is_numpy and HAS_CV2:
        hsv = cv2.cvtColor(frame.data, cv2.COLOR_RGB2HSV)
        mask = np.zeros((h, w), dtype=np.uint8)
        chroma_map = None
        if allow_specular_chroma:
            rgb_max = frame.data.max(axis=2)
            rgb_min = frame.data.min(axis=2)
            chroma_map = rgb_max - rgb_min
        for lo, hi in hsv_bands:
            band = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            mask = cv2.bitwise_or(mask, band)
            if allow_specular_chroma and chroma_map is not None:
                # Specular fluorescent highlights on glossy colored objects keep high chroma (max-min >= 30)
                # even though HSV saturation S=(max-min)/max drops to 34..55 when V >= 150.
                spec_lo = np.array((lo[0], 34, 150), dtype=np.uint8)
                spec_hi = np.array((hi[0], 255, 255), dtype=np.uint8)
                spec_band = cv2.inRange(hsv, spec_lo, spec_hi)
                spec_band[chroma_map < 30] = 0
                mask = cv2.bitwise_or(mask, spec_band)

        # Suppress human skin tones (hands/faces) via YCrCb when not looking for a hand/person
        if exclude_skin:
            ycrcb = cv2.cvtColor(frame.data, cv2.COLOR_RGB2YCrCb)
            cr = ycrcb[:, :, 1]
            cb = ycrcb[:, :, 2]
            if chosen_color in ("red", "crimson"):
                # True red has very high Cr (>= 156); reject skin (Cr 131..155, Cb 75..126)
                skin = (cr >= 130) & (cr <= 156) & (cb >= 75) & (cb <= 126)
            else:
                # For cyan/blue/green/generic prompts, reject full warm skin + terracotta wall band
                skin = (cr >= 131) & (cr <= 178) & (cb >= 75) & (cb <= 126)
            mask[skin] = 0

        if want_left:
            mask[:, int(w * 0.65):] = 0
        if want_right:
            mask[:, :int(w * 0.35)] = 0
        if want_top:
            mask[int(h * 0.65):, :] = 0
        if want_bottom:
            mask[:int(h * 0.35), :] = 0

        k_sz = 3 if want_elongated else 5
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best_lbl = -1
        best_score = -1.0
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area_full:
                continue
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
            aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
            if want_elongated:
                # Also compute rotated aspect ratio via eigenvalues so diagonal pens score accurately!
                ys_c, xs_c = np.nonzero(labels == lbl)
                if xs_c.shape[0] > 8:
                    dx = xs_c.astype(np.float64) - cx
                    dy = ys_c.astype(np.float64) - cy
                    m20 = float(np.mean(dx * dx))
                    m02 = float(np.mean(dy * dy))
                    m11 = float(np.mean(dx * dy))
                    tr = m20 + m02
                    det_term = math.sqrt(max(0.0, (m20 - m02) ** 2 + 4.0 * m11 * m11))
                    lam1 = max(1e-3, 0.5 * (tr + det_term))
                    lam2 = max(1e-3, 0.5 * (tr - det_term))
                    aspect = max(aspect, math.sqrt(lam1 / lam2))
            sc = score_component(area, bx, by, bw, bh, cx, cy, aspect)
            if sc > best_score:
                best_score = sc
                best_lbl = lbl

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if best_lbl <= 0:
            return GroundingResult(
                present=False,
                confidence=0.0,
                bbox_norm=None,
                dominant_color=chosen_color,
                label=description[:48],
                frame_idx=frame_idx,
                timestamp_ms=timestamp_ms,
                latency_ms=latency_ms,
                source="mock-hsv",
            )

        bx = int(stats[best_lbl, cv2.CC_STAT_LEFT])
        by = int(stats[best_lbl, cv2.CC_STAT_TOP])
        bw = int(stats[best_lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[best_lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[best_lbl][0]), float(centroids[best_lbl][1])
        pad = 4
        x0 = max(0.0, (bx - pad) / float(w))
        y0 = max(0.0, (by - pad) / float(h))
        x1 = min(1.0, (bx + bw + pad) / float(w))
        y1 = min(1.0, (by + bh + pad) / float(h))
        return GroundingResult(
            present=True,
            confidence=0.92,
            bbox_norm=(x0, y0, x1, y1),
            point_norm=(cx / float(w), cy / float(h)),
            dominant_color=chosen_color,
            label=description[:48],
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            latency_ms=latency_ms,
            source="mock-hsv",
        )

    # Pure-Python HSV + YCrCb skin-filtered fallback on adaptive grid
    step = max(2, w // 200)
    sw = max(3, w // step)
    sh = max(3, h // step)
    mask_py = bytearray(sw * sh)
    buf = memoryview(frame.data)
    stride = w * 3

    for gy in range(sh):
        py = gy * step
        if want_top and py > h * 0.65:
            continue
        if want_bottom and py < h * 0.35:
            continue
        row_off = py * stride
        dst_row = gy * sw
        for gx in range(sw):
            px = gx * step
            if want_left and px > w * 0.65:
                continue
            if want_right and px < w * 0.35:
                continue
            idx = row_off + px * 3
            r, g, b = buf[idx], buf[idx + 1], buf[idx + 2]
            if exclude_skin:
                y_l = (77 * r + 150 * g + 29 * b) >> 8
                cr_l = int((r - y_l) * 0.713 + 128.0)
                cb_l = int((b - y_l) * 0.564 + 128.0)
                if chosen_color in ("red", "crimson"):
                    if 130 <= cr_l <= 156 and 75 <= cb_l <= 126:
                        continue
                else:
                    if 131 <= cr_l <= 178 and 75 <= cb_l <= 126:
                        continue
            hv, sv, vv = _rgb_to_hsv_180(r, g, b)
            chroma = max(r, g, b) - min(r, g, b)
            for (hl, sl, vl), (hh, sh_i, vh) in hsv_bands:
                if hl <= hv <= hh:
                    if (sl <= sv <= sh_i and vl <= vv <= vh) or (
                        allow_specular_chroma and chroma >= 30 and sv >= 34 and vv >= 150
                    ):
                        mask_py[dst_row + gx] = 1
                        break

    if want_elongated:
        # Preserve thin 10-16px cylindrical barrels on downsampled grids (avoid aggressive 3x3 vertical erosion)
        clean = bytearray(sw * sh)
        for gy in range(1, sh - 1):
            row = gy * sw
            up, dn = row - sw, row + sw
            for gx in range(1, sw - 1):
                if mask_py[row + gx]:
                    # Keep pixel if it has at least 2 8-connected neighbors (removes isolated speckles, keeps thin bars)
                    nb = (
                        mask_py[row + gx - 1] + mask_py[row + gx + 1]
                        + mask_py[up + gx] + mask_py[dn + gx]
                        + mask_py[up + gx - 1] + mask_py[up + gx + 1]
                        + mask_py[dn + gx - 1] + mask_py[dn + gx + 1]
                    )
                    if nb >= 2:
                        clean[row + gx] = 1
    else:
        clean = _py_morph_open_close_3x3(mask_py, sw, sh)
    min_grid = max(8, min_area_full // (step * step))

    visited = bytearray(sw * sh)
    best_comp: List[Tuple[int, int]] = []
    best_score = -1.0
    for idx_c in range(sw * sh):
        if not clean[idx_c] or visited[idx_c]:
            continue
        stack = [idx_c]
        visited[idx_c] = 1
        comp: List[Tuple[int, int]] = []
        while stack:
            cur = stack.pop()
            cy_g, cx_g = divmod(cur, sw)
            comp.append((cx_g, cy_g))
            if cx_g > 0 and clean[cur - 1] and not visited[cur - 1]:
                visited[cur - 1] = 1
                stack.append(cur - 1)
            if cx_g + 1 < sw and clean[cur + 1] and not visited[cur + 1]:
                visited[cur + 1] = 1
                stack.append(cur + 1)
            if cy_g > 0 and clean[cur - sw] and not visited[cur - sw]:
                visited[cur - sw] = 1
                stack.append(cur - sw)
            if cy_g + 1 < sh and clean[cur + sw] and not visited[cur + sw]:
                visited[cur + sw] = 1
                stack.append(cur + sw)
        if len(comp) < min_grid:
            continue
        gxs = [p[0] * step for p in comp]
        gys = [p[1] * step for p in comp]
        bx0, bx1 = min(gxs), max(gxs) + step
        by0, by1 = min(gys), max(gys) + step
        bw_c, bh_c = max(step, bx1 - bx0), max(step, by1 - by0)
        cx_c = sum(gxs) / len(gxs)
        cy_c = sum(gys) / len(gys)
        aspect = max(bw_c, bh_c) / max(1.0, float(min(bw_c, bh_c)))
        if want_elongated and len(comp) > 8:
            m20 = sum((x - cx_c) ** 2 for x in gxs) / len(gxs)
            m02 = sum((y - cy_c) ** 2 for y in gys) / len(gys)
            m11 = sum((x - cx_c) * (y - cy_c) for x, y in zip(gxs, gys)) / len(gxs)
            tr = m20 + m02
            det_t = math.sqrt(max(0.0, (m20 - m02) ** 2 + 4.0 * m11 * m11))
            lam1 = max(1e-3, 0.5 * (tr + det_t))
            lam2 = max(1e-3, 0.5 * (tr - det_t))
            aspect = max(aspect, math.sqrt(lam1 / lam2))
        sc = score_component(len(comp) * step * step, bx0, by0, bw_c, bh_c, cx_c, cy_c, aspect)
        if sc > best_score:
            best_score = sc
            best_comp = comp

    latency_ms = (time.perf_counter() - t0) * 1000.0
    if not best_comp:
        return GroundingResult(
            present=False,
            confidence=0.0,
            bbox_norm=None,
            dominant_color=chosen_color,
            label=description[:48],
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            latency_ms=latency_ms,
            source="mock-hsv",
        )

    gxs = [p[0] * step for p in best_comp]
    gys = [p[1] * step for p in best_comp]
    pad = step * 2
    x0 = max(0.0, (min(gxs) - pad) / float(w))
    x1 = min(1.0, (max(gxs) + pad) / float(w))
    y0 = max(0.0, (min(gys) - pad) / float(h))
    y1 = min(1.0, (max(gys) + pad) / float(h))
    cx = (sum(gxs) / len(gxs)) / float(w)
    cy = (sum(gys) / len(gys)) / float(h)

    return GroundingResult(
        present=True,
        confidence=0.92,
        bbox_norm=(x0, y0, x1, y1),
        point_norm=(cx, cy),
        dominant_color=chosen_color,
        label=description[:48],
        frame_idx=frame_idx,
        timestamp_ms=timestamp_ms,
        latency_ms=latency_ms,
        source="mock-hsv",
    )


class VisionGrounder:
    """
    Synchronous pluggable VLM/LLM grounding client.
    Resolves provider/key/URL strictly from environment variables (or explicit init args).
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: Optional[float] = None,
        mock_delay_ms: float = 0.0,
        mock_json_path: Optional[str] = None,
    ) -> None:
        load_dotenv_file()
        self.api_url = (api_url or os.environ.get("VISION_API_URL") or "").strip().strip('"').strip("'")
        self.api_key = (
            api_key
            or os.environ.get("VISION_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip().strip('"').strip("'").strip()
        raw_provider = (provider or os.environ.get("VISION_API_PROVIDER") or "auto").strip().lower()
        env_model = (model or os.environ.get("VISION_MODEL") or "").strip().strip('"').strip("'")
        self.timeout_sec = float(timeout_sec or os.environ.get("VISION_TIMEOUT_SEC") or 12.0)
        self.mock_delay_ms = float(mock_delay_ms)
        self._mock_override: Optional[Dict[str, Any]] = None
        if mock_json_path:
            self._mock_override = json.loads(Path(mock_json_path).read_text(encoding="utf-8"))

        if raw_provider in ("gemini", "openai", "mock"):
            self.provider = raw_provider
        else:
            model_lc = env_model.lower()
            if not self.api_key:
                self.provider = "mock"
            elif (
                "generativelanguage.googleapis.com" in self.api_url
                or model_lc.startswith("gemini")
                or (
                    not self.api_url
                    and (
                        os.environ.get("GEMINI_API_KEY")
                        or self.api_key.startswith(("AIza", "AQ."))
                    )
                )
            ):
                self.provider = "gemini"
            elif (
                "openai.com" in self.api_url
                or self.api_key.startswith("sk-")
                or model_lc.startswith(("gpt-", "o1", "o3", "o4"))
            ):
                self.provider = "openai"
            else:
                # Default to Gemini when no OpenAI key/model/URL indicator is present
                self.provider = "gemini"

        if self.provider == "gemini":
            chosen_model = (env_model or DEFAULT_GEMINI_MODEL).strip()
            if chosen_model.startswith("models/"):
                chosen_model = chosen_model[len("models/"):]
            self.model = chosen_model or DEFAULT_GEMINI_MODEL
            if not self.api_url:
                self.api_url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.model}:generateContent"
                )
            elif "generativelanguage.googleapis.com" in self.api_url and ":generateContent" not in self.api_url:
                base = self.api_url.rstrip("/")
                if base.endswith("/models"):
                    self.api_url = f"{base}/{self.model}:generateContent"
                else:
                    self.api_url = f"{base}/models/{self.model}:generateContent"
        elif self.provider == "openai":
            self.model = env_model or DEFAULT_OPENAI_MODEL
            if not self.api_url:
                self.api_url = "https://api.openai.com/v1/chat/completions"
        else:
            self.model = env_model or "mock-hsv"
        self._tried_model_discovery = False
        self._disable_thinking_config = False

    def ground(self, frame: FrameImage, description: str, frame_idx: int, timestamp_ms: float) -> GroundingResult:
        if self.provider == "mock":
            return _offline_mock_ground(
                frame,
                description,
                frame_idx,
                timestamp_ms,
                simulated_delay_ms=self.mock_delay_ms,
                static_override=self._mock_override,
            )

        if not self.api_key:
            return GroundingResult(
                present=False,
                confidence=0.0,
                bbox_norm=None,
                frame_idx=frame_idx,
                timestamp_ms=timestamp_ms,
                source=self.provider,
                error=(
                    "MISSING_API_KEY: Set VISION_API_KEY (PowerShell: $env:VISION_API_KEY='...'; "
                    "Bash: export VISION_API_KEY='...') or run offline with `--mode mock`."
                ),
            )

        if _is_placeholder_api_key(self.api_key):
            return GroundingResult(
                present=False,
                confidence=0.0,
                bbox_norm=None,
                frame_idx=frame_idx,
                timestamp_ms=timestamp_ms,
                source=self.provider,
                error=(
                    f"PLACEHOLDER_API_KEY: VISION_API_KEY is still set to template text ({self.api_key!r}). "
                    "Replace it with a real Gemini key (starts with 'AIza...') or OpenAI key ('sk-...'), "
                    "or run offline with `--mode mock`."
                ),
            )

        t0 = time.perf_counter()
        try:
            jpeg_bytes = encode_frame_jpeg(frame)
            b64_img = base64.b64encode(jpeg_bytes).decode("ascii")
        except Exception as exc:
            return GroundingResult(
                present=False,
                confidence=0.0,
                bbox_norm=None,
                frame_idx=frame_idx,
                timestamp_ms=timestamp_ms,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                source=self.provider,
                error=f"IMAGE_ENCODE_ERROR: {exc}",
            )

        last_err = ""
        for attempt in range(3):
            try:
                if self.provider == "gemini":
                    raw_text = self._call_gemini_rest(b64_img, description)
                else:
                    raw_text = self._call_openai_compat(b64_img, description)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return parse_grounding_json(
                    raw_text,
                    frame_idx=frame_idx,
                    timestamp_ms=timestamp_ms,
                    latency_ms=latency_ms,
                    source=self.provider,
                    frame_w=frame.width,
                    frame_h=frame.height,
                )
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace").replace("\n", " ")[:260]
                except Exception:
                    pass
                if exc.code == 400 and self.provider == "gemini" and not self._disable_thinking_config and "thinking" in body.lower():
                    # Older Gemini models don't support thinkingConfig — disable and retry immediately
                    self._disable_thinking_config = True
                    continue
                if exc.code == 404 and self.provider == "gemini" and not self._tried_model_discovery:
                    self._tried_model_discovery = True
                    old_model = self.model
                    # 1. Check if the 404 message itself recommends an updated replacement model
                    rec_match = re.search(r"use\s+(?:models/)?(gemini-[a-zA-Z0-9._-]+)", body, re.IGNORECASE)
                    discovered = rec_match.group(1).strip() if rec_match else None
                    if not discovered or discovered.lower() == old_model.lower():
                        discovered = self._discover_available_gemini_model(exclude_model=old_model)
                    if discovered:
                        self.model = discovered
                        self.api_url = (
                            f"https://generativelanguage.googleapis.com/v1beta/models/"
                            f"{self.model}:generateContent"
                        )
                        print(
                            f"[vision] Gemini model '{old_model}' returned HTTP 404 — "
                            f"auto-switched to available model '{self.model}'.",
                            file=sys.stderr,
                            flush=True,
                        )
                        continue
                if exc.code == 404:
                    last_err = (
                        f"HTTP_404 (model '{self.model}' not found): {body} | "
                        f"Try `--model {DEFAULT_GEMINI_MODEL}` or set $env:VISION_MODEL"
                    )
                elif exc.code in (401, 403):
                    last_err = f"HTTP_{exc.code} (API key rejected for {self.provider}): {body}"
                else:
                    last_err = f"HTTP_{exc.code}: {body}"
                if exc.code in (429, 500, 502, 503, 504) and attempt == 0:
                    time.sleep(0.6)
                    continue
                break
            except (TimeoutError, socket.timeout) as exc:
                last_err = f"TIMEOUT ({self.timeout_sec:.0f}s): {exc}"
                if attempt == 0:
                    time.sleep(0.4)
                    continue
                break
            except Exception as exc:
                prefix = "TIMEOUT" if "timed out" in str(exc).lower() else "API_REQUEST_ERROR"
                last_err = f"{prefix}: {exc}"
                if attempt == 0:
                    time.sleep(0.4)
                    continue
                break

        return GroundingResult(
            present=False,
            confidence=0.0,
            bbox_norm=None,
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            source=self.provider,
            error=last_err,
        )

    @staticmethod
    def _select_best_gemini_model(
        models_payload: Dict[str, Any],
        exclude_model: Optional[str] = None,
    ) -> Optional[str]:
        """Pick the fastest available vision-capable Gemini model from a ListModels JSON response."""
        exclude_clean = (exclude_model or "").removeprefix("models/").lower()
        blocked_tokens = (
            "embedding", "aqa", "imagen", "veo", "tts", "audio", "live",
            "robotics", "computer-use", "deep-research", "bisheng",
        )
        candidates: List[str] = []
        for entry in models_payload.get("models") or []:
            methods = entry.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            name = str(entry.get("name") or "").strip().removeprefix("models/")
            nl = name.lower()
            if not name or not nl.startswith("gemini"):
                continue
            if nl == exclude_clean:
                continue
            if any(tok in nl for tok in blocked_tokens):
                continue
            candidates.append(name)

        if not candidates:
            return None

        preferred_order = (
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-3-flash-preview",
            "gemini-3-flash",
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-2.0-flash-lite",
            "gemini-2.5-pro",
        )
        lower_map = {c.lower(): c for c in candidates}
        for pref in preferred_order:
            if pref in lower_map:
                return lower_map[pref]
        # Prefer any flash model before pro/other
        for c in candidates:
            if "flash" in c.lower():
                return c
        return candidates[0]

    def _discover_available_gemini_model(self, exclude_model: Optional[str] = None) -> Optional[str]:
        """Query Gemini ListModels endpoint with the user's API key to self-heal HTTP 404 model mismatches."""
        list_url = (
            f"https://generativelanguage.googleapis.com/v1beta/models"
            f"?key={urllib.parse.quote(self.api_key)}"
        )
        try:
            req = urllib.request.Request(list_url, method="GET")
            with urllib.request.urlopen(req, timeout=min(6.0, self.timeout_sec)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return self._select_best_gemini_model(data, exclude_model=exclude_model)
        except Exception:
            return None

    def _call_gemini_rest(self, b64_img: str, description: str) -> str:
        url = self.api_url
        if "key=" not in url:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}key={urllib.parse.quote(self.api_key)}"
        gen_cfg: Dict[str, Any] = {
            "responseMimeType": "application/json",
            "temperature": 0.0,
        }
        if "2.5" in self.model and not self._disable_thinking_config:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        payload = {
            "systemInstruction": {"parts": [{"text": GEMINI_GROUNDING_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inlineData": {"mimeType": "image/jpeg", "data": b64_img}},
                        {"text": f"Detect and return tight box_2d for: {description}"},
                    ],
                }
            ],
            "generationConfig": gen_cfg,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        candidates = data.get("candidates") or []
        if not candidates:
            return "{}"
        parts = candidates[0].get("content", {}).get("parts") or []
        return "".join(str(p.get("text", "")) for p in parts if not p.get("thought"))

    def _call_openai_compat(self, b64_img: str, description: str) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": OPENAI_GROUNDING_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Locate and return tight bbox_norm for: {description}"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_img}", "detail": "low"},
                        },
                    ],
                },
            ],
        }
        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices") or []
        if not choices:
            return "{}"
        return str(choices[0].get("message", {}).get("content", "{}"))


class AsyncVisionGrounder:
    """
    Non-blocking background grounding worker.
    Maintains a 1-slot latest-frame mailbox so slow VLM API calls (200 ms - 3 s)
    never stall the high-FPS per-frame tracking and segmentation loop.
    """

    def __init__(self, grounder: VisionGrounder) -> None:
        self.grounder = grounder
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._pending: Optional[Tuple[FrameImage, str, int, float]] = None
        self._in_flight = False
        self._latest_result: Optional[Tuple[GroundingResult, FrameImage]] = None
        self._latest_consumed = True
        self._last_submit_wall = 0.0
        self._total_calls = 0
        self._worker = threading.Thread(target=self._run_loop, name="vlm-grounder-worker", daemon=True)
        self._worker.start()

    def submit(
        self,
        frame: FrameImage,
        description: str,
        frame_idx: int,
        timestamp_ms: float,
        min_cooldown_sec: float = 0.25,
    ) -> bool:
        """Enqueue latest frame for async grounding without blocking. Returns True if scheduled."""
        now = time.perf_counter()
        with self._lock:
            if self._in_flight or (now - self._last_submit_wall) < min_cooldown_sec:
                return False
            data_copy = frame.data.copy() if frame.is_numpy else bytes(frame.data)
            self._pending = (
                FrameImage(width=frame.width, height=frame.height, data=data_copy, is_numpy=frame.is_numpy),
                description,
                frame_idx,
                timestamp_ms,
            )
            self._last_submit_wall = now
            self._event.set()
            return True

    def poll_result(self) -> Optional[Tuple[GroundingResult, FrameImage]]:
        """Non-blocking check for a freshly completed (grounding, source_frame) pair."""
        with self._lock:
            if self._latest_result is not None and not self._latest_consumed:
                self._latest_consumed = True
                return self._latest_result
            return None

    def is_busy(self) -> bool:
        with self._lock:
            return self._in_flight or self._pending is not None

    def wait_for_initial(self, timeout_sec: float = 2.0) -> Optional[Tuple[GroundingResult, FrameImage]]:
        """Optional bounded wait on frame 0 (capped low so startup stays snappy)."""
        deadline = time.perf_counter() + timeout_sec
        while time.perf_counter() < deadline:
            res = self.poll_result()
            if res is not None:
                return res
            time.sleep(0.005)
        return None

    @property
    def total_calls(self) -> int:
        with self._lock:
            return self._total_calls

    def close(self) -> None:
        with self._lock:
            self._stop = True
            self._event.set()
        self._worker.join(timeout=1.0)

    def _run_loop(self) -> None:
        while True:
            self._event.wait(timeout=0.1)
            with self._lock:
                if self._stop:
                    return
                job = self._pending
                self._pending = None
                self._event.clear()
                if job is None:
                    continue
                self._in_flight = True

            frame, desc, fidx, ts_ms = job
            result = self.grounder.ground(frame, desc, fidx, ts_ms)

            with self._lock:
                self._latest_result = (result, frame)
                self._latest_consumed = False
                self._in_flight = False
                self._total_calls += 1
