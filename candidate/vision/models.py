"""
Core data structures for the Level 3 Live Prompt-Driven Vision Pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class FrameImage:
    """
    Backend-agnostic RGB frame container.
    - When NumPy/OpenCV is available: `data` is an `np.ndarray` of shape (H, W, 3) uint8 RGB.
    - In pure-Python fallback mode: `data` is a `bytes` or `bytearray` of length H * W * 3 (RGB24).
    """
    width: int
    height: int
    data: Any
    is_numpy: bool = False


@dataclass
class GroundingResult:
    """Structured semantic localization returned asynchronously by a VLM/LLM grounder."""
    present: bool
    confidence: float
    bbox_norm: Optional[Tuple[float, float, float, float]]  # (x_min, y_min, x_max, y_max) in [0, 1]
    point_norm: Optional[Tuple[float, float]] = None        # (cx, cy) in [0, 1]
    dominant_color: Optional[str] = None
    label: str = ""
    frame_idx: int = 0
    timestamp_ms: float = 0.0
    latency_ms: float = 0.0
    source: str = "vlm"
    error: Optional[str] = None


@dataclass
class MaskGeometry:
    """Exact spatial geometry computed directly from the cleaned binary segmentation mask."""
    valid: bool
    area_px: int = 0
    area_pct: float = 0.0
    centroid_px: Optional[Tuple[float, float]] = None
    centroid_norm: Optional[Tuple[float, float]] = None
    bbox: Optional[Tuple[int, int, int, int]] = None  # tight axis-aligned [x, y, w, h]
    obb_corners: Optional[List[Tuple[float, float]]] = None
    orientation_deg: Optional[float] = None           # principal axis angle in [-90, 90]


@dataclass
class TrackResult:
    """Per-frame structured tracking & segmentation output matching Level 3 schema."""
    frame_idx: int
    timestamp_ms: float
    status: str  # "TRACKING" | "REACQUIRING" | "LOST"
    centroid_px: Optional[List[float]]
    centroid_norm: Optional[List[float]]
    bbox: Optional[List[int]]
    obb_corners: Optional[List[List[float]]]
    orientation_deg: Optional[float]
    area_px: int
    area_pct: float
    displacement_px: float
    velocity_px_s: List[float]
    fps_instant: float
    vlm_sync_age_ms: Optional[float]
    timings_ms: Dict[str, float] = field(default_factory=dict)
    grounder_status: str = "PENDING"  # "OK" | "NO_TARGET" | "PENDING" | "ERR:<CODE>"
    mode_label: str = "MOCK"

    def to_jsonl_dict(self) -> Dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "timestamp_ms": round(self.timestamp_ms, 2),
            "status": self.status,
            "centroid_px": [round(v, 2) for v in self.centroid_px] if self.centroid_px else None,
            "centroid_norm": [round(v, 5) for v in self.centroid_norm] if self.centroid_norm else None,
            "bbox": self.bbox,
            "obb_corners": (
                [[round(p[0], 1), round(p[1], 1)] for p in self.obb_corners]
                if self.obb_corners
                else None
            ),
            "orientation_deg": round(self.orientation_deg, 2) if self.orientation_deg is not None else None,
            "area_px": self.area_px,
            "area_pct": round(self.area_pct, 4),
            "displacement_px": round(self.displacement_px, 2),
            "velocity_px_s": [round(v, 2) for v in self.velocity_px_s],
            "fps_instant": round(self.fps_instant, 2),
            "vlm_sync_age_ms": round(self.vlm_sync_age_ms, 2) if self.vlm_sync_age_ms is not None else None,
            "grounder_status": self.grounder_status,
            "timings_ms": self.timings_ms,
        }
