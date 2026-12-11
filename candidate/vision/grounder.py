"""
Pluggable Asynchronous Plain-English VLM/LLM Vision Grounder.

Supports:
  1. Google Gemini REST API (`generativelanguage.googleapis.com`, default model: `gemini-4-hydrogen`)
  2. Any OpenAI-compatible Vision Chat Completions endpoint (`VISION_API_URL`)
  3. Offline/Mock mode (`mode="mock"` or `--mock-grounding path.json`) for zero-key
     development, deterministic verification, and CPU FPS benchmarking.

Design Guarantees:
  - Reads credentials strictly from environment variables / local `.env` (never hardcoded).
  - Runs network VLM requests asynchronously on a background worker thread with a
    single-slot "latest frame wins" mailbox so the main tracking loop NEVER blocks.
  - Handles timeouts, HTTP 429/5xx backoff, malformed JSON, and absent targets cleanly.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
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


DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

GROUNDING_SYSTEM_PROMPT = (
    "You are a precise visual grounding engine for a real-time robotics vision pipeline. "
    "Given an image and a plain-English target description, locate the single best matching object. "
    "Respond ONLY with a valid JSON object matching this exact schema:\n"
    "{\n"
    '  "present": true or false,\n'
    '  "confidence": float in [0.0, 1.0],\n'
    '  "bbox_norm": [x_min, y_min, x_max, y_max] with floats in [0.0, 1.0] (or null if not present),\n'
    '  "point_norm": [cx, cy] interior point on the object in [0.0, 1.0] (or null if not present),\n'
    '  "dominant_color": "short color name or null",\n'
    '  "label": "short canonical label"\n'
    "}\n"
    "If the described object is NOT visible in the image, set present=false, bbox_norm=null, "
    "point_norm=null, and confidence=0.0. Do not hallucinate objects."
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
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ and val:
                os.environ[key] = val


def encode_frame_jpeg(frame: FrameImage, max_width: int = 512, quality: int = 80) -> bytes:
    """Encode an RGB FrameImage to compact JPEG bytes for fast VLM transport."""
    if HAS_CV2 and frame.is_numpy:
        img = frame.data
        h, w = img.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            img = cv2.resize(img, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            return buf.tobytes()

    # Fallback via ffmpeg (available on Linux/macOS/Windows) for zero-OpenCV environments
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


def parse_grounding_json(raw_text: str, frame_idx: int, timestamp_ms: float, latency_ms: float, source: str) -> GroundingResult:
    """Robustly parse JSON from VLM responses (handles code fences & [0..1000] coords)."""
    text = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if brace:
            text = brace.group(0)

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        return GroundingResult(
            present=False,
            confidence=0.0,
            bbox_norm=None,
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            latency_ms=latency_ms,
            source=source,
            error=f"MALFORMED_VLM_JSON: {exc}",
        )

    present = bool(payload.get("present", False))
    confidence = float(payload.get("confidence", 0.0) or 0.0)
    confidence = max(0.0, min(1.0, confidence))

    raw_box = payload.get("bbox_norm") or payload.get("bbox") or payload.get("box_2d")
    bbox_norm: Optional[Tuple[float, float, float, float]] = None
    if present and isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        vals = [float(v) for v in raw_box]
        # Auto-normalize if model returned 0..1000 scale (common Gemini box_2d convention)
        if max(vals) > 1.5:
            vals = [v / 1000.0 for v in vals]
        # Support Gemini box_2d [y_min, x_min, y_max, x_max] if key was explicitly box_2d
        if "box_2d" in payload and "bbox_norm" not in payload:
            y0, x0, y1, x1 = vals
        else:
            x0, y0, x1, y1 = vals
        x0, x1 = sorted((max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))))
        y0, y1 = sorted((max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))))
        if (x1 - x0) >= 0.005 and (y1 - y0) >= 0.005:
            bbox_norm = (x0, y0, x1, y1)
        else:
            present = False

    if not bbox_norm:
        present = False

    raw_pt = payload.get("point_norm")
    point_norm: Optional[Tuple[float, float]] = None
    if present and isinstance(raw_pt, (list, tuple)) and len(raw_pt) == 2:
        px, py = float(raw_pt[0]), float(raw_pt[1])
        if max(px, py) > 1.5:
            px, py = px / 1000.0, py / 1000.0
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


def _offline_mock_ground(
    frame: FrameImage,
    description: str,
    frame_idx: int,
    timestamp_ms: float,
    simulated_delay_ms: float = 0.0,
    static_override: Optional[Dict[str, Any]] = None,
) -> GroundingResult:
    """
    Offline/local test grounder for development and FPS benchmarking without paid API keys.
    - If `static_override` JSON is provided (e.g., pasted web-chat VLM response), returns it directly.
    - Otherwise parses plain-English color + spatial qualifiers ("red", "blue", "green", "yellow",
      "orange", "cyan", "purple", "left", "right", "top", "bottom") on a coarse grid to locate
      the target blob cleanly.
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
        )

    desc = description.lower()
    color_rules = {
        "red": lambda r, g, b: r > 140 and r > g * 1.45 and r > b * 1.45,
        "crimson": lambda r, g, b: r > 140 and r > g * 1.45 and r > b * 1.45,
        "blue": lambda r, g, b: b > 130 and b > r * 1.4 and b > g * 1.25,
        "green": lambda r, g, b: g > 120 and g > r * 1.35 and g > b * 1.35,
        "yellow": lambda r, g, b: r > 160 and g > 150 and b < 110 and abs(r - g) < 70,
        "orange": lambda r, g, b: r > 170 and 70 < g < 180 and b < 90 and r > g * 1.2,
        "cyan": lambda r, g, b: g > 130 and b > 130 and r < 100,
        "purple": lambda r, g, b: r > 110 and b > 110 and g < 95,
        "silver": lambda r, g, b: 145 < r < 225 and abs(r - g) < 18 and abs(g - b) < 18,
    }
    chosen_color = None
    matcher = None
    for cname, fn in color_rules.items():
        if cname in desc:
            chosen_color = cname
            matcher = fn
            break

    # Spatial hint weighting
    want_left = "left" in desc
    want_right = "right" in desc
    want_top = "top" in desc or "upper" in desc
    want_bottom = "bottom" in desc or "lower" in desc

    w, h = frame.width, frame.height
    step = max(2, w // 160)
    raw = frame.data

    # Default salient chromatic detector when no color word is mentioned in mock mode
    if matcher is None:
        matcher = lambda r, g, b: (max(r, g, b) - min(r, g, b)) > 65

    # Gather matching coarse pixels and pick spatially consistent cluster
    xs: List[int] = []
    ys: List[int] = []
    if frame.is_numpy:
        sub = raw[::step, ::step]
        sh, sw = sub.shape[:2]
        for gy in range(sh):
            py = gy * step
            if want_top and py > h * 0.65:
                continue
            if want_bottom and py < h * 0.35:
                continue
            row = sub[gy]
            for gx in range(sw):
                px = gx * step
                if want_left and px > w * 0.65:
                    continue
                if want_right and px < w * 0.35:
                    continue
                r, g, b = int(row[gx, 0]), int(row[gx, 1]), int(row[gx, 2])
                if matcher(r, g, b):
                    xs.append(px)
                    ys.append(py)
    else:
        buf = memoryview(raw)
        stride = w * 3
        for py in range(0, h, step):
            if want_top and py > h * 0.65:
                continue
            if want_bottom and py < h * 0.35:
                continue
            row_off = py * stride
            for px in range(0, w, step):
                if want_left and px > w * 0.65:
                    continue
                if want_right and px < w * 0.35:
                    continue
                idx = row_off + px * 3
                r, g, b = buf[idx], buf[idx + 1], buf[idx + 2]
                if matcher(r, g, b):
                    xs.append(px)
                    ys.append(py)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    if len(xs) < 12:
        return GroundingResult(
            present=False,
            confidence=0.0,
            bbox_norm=None,
            dominant_color=chosen_color,
            label=description[:48],
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            latency_ms=latency_ms,
            source="mock-local",
        )

    # Trim 5% outliers to avoid stray background pixels inflating the box
    xs.sort()
    ys.sort()
    lo = int(len(xs) * 0.03)
    hi = max(lo + 1, int(len(xs) * 0.97) - 1)
    pad = step * 2
    x0 = max(0.0, (xs[lo] - pad) / float(w))
    x1 = min(1.0, (xs[hi] + pad) / float(w))
    y0 = max(0.0, (ys[lo] - pad) / float(h))
    y1 = min(1.0, (ys[hi] + pad) / float(h))
    cx = (sum(xs) / len(xs)) / float(w)
    cy = (sum(ys) / len(ys)) / float(h)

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
        source="mock-local",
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
        self.api_url = (api_url or os.environ.get("VISION_API_URL") or "").strip()
        self.api_key = (
            api_key
            or os.environ.get("VISION_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        raw_provider = (provider or os.environ.get("VISION_API_PROVIDER") or "auto").strip().lower()
        self.timeout_sec = float(timeout_sec or os.environ.get("VISION_TIMEOUT_SEC") or 12.0)
        self.mock_delay_ms = float(mock_delay_ms)
        self._mock_override: Optional[Dict[str, Any]] = None
        if mock_json_path:
            self._mock_override = json.loads(Path(mock_json_path).read_text(encoding="utf-8"))

        # Resolve provider deterministically
        if raw_provider in ("gemini", "openai", "mock"):
            self.provider = raw_provider
        else:
            if not self.api_key:
                self.provider = "mock"
            elif "generativelanguage.googleapis.com" in self.api_url or (
                not self.api_url and (os.environ.get("GEMINI_API_KEY") or self.api_key.startswith("AIza"))
            ):
                self.provider = "gemini"
            else:
                self.provider = "openai"

        env_model = (model or os.environ.get("VISION_MODEL") or "").strip()
        if self.provider == "gemini":
            self.model = env_model or DEFAULT_GEMINI_MODEL
            if not self.api_url:
                self.api_url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.model}:generateContent"
                )
        elif self.provider == "openai":
            self.model = env_model or DEFAULT_OPENAI_MODEL
            if not self.api_url:
                self.api_url = "https://api.openai.com/v1/chat/completions"
        else:
            self.model = env_model or "mock-local"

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
                error="MISSING_API_KEY: Set VISION_API_KEY (or GEMINI_API_KEY / OPENAI_API_KEY) or pass --mode mock.",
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
        for attempt in range(2):
            try:
                if self.provider == "gemini":
                    raw_text = self._call_gemini_rest(b64_img, description)
                else:
                    raw_text = self._call_openai_compat(b64_img, description)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return parse_grounding_json(raw_text, frame_idx, timestamp_ms, latency_ms, self.provider)
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")[:240]
                except Exception:
                    pass
                last_err = f"HTTP_{exc.code}: {body}"
                if exc.code in (429, 500, 502, 503, 504) and attempt == 0:
                    time.sleep(0.6)
                    continue
                break
            except Exception as exc:
                last_err = f"API_REQUEST_ERROR: {exc}"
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

    def _call_gemini_rest(self, b64_img: str, description: str) -> str:
        url = self.api_url
        if "key=" not in url:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}key={urllib.parse.quote(self.api_key)}"
        payload = {
            "systemInstruction": {"parts": [{"text": GROUNDING_SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inlineData": {"mimeType": "image/jpeg", "data": b64_img}},
                        {"text": f"Locate this target object: {description}"},
                    ],
                }
            ],
            "generationConfig": {"responseMimeType": "application/json"},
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
        return "".join(str(p.get("text", "")) for p in parts)

    def _call_openai_compat(self, b64_img: str, description: str) -> str:
        payload = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Locate this target object: {description}"},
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
            # Shallow copy raw frame buffer so caller can safely reuse buffers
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
