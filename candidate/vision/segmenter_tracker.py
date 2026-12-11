"""
High-FPS Real-World Local Segmentation, Morphological Mask Cleaning,
Geometry Extraction, and Temporal Tracking Engine.

Supports dual execution backends:
  - Primary (OpenCV + NumPy): Illumination-invariant CIE Lab + 2D (a, b) chroma
    & 3D Lab log-likelihood ratios learned from a fast 1-iteration GrabCut
    silhouette (with border-ring fallback) inside each grounded VLM box ->
    100-300+ FPS @ 640x480 with strong resistance to webcam auto-exposure,
    shadows, glossy glare, and textured room clutter.
  - Fallback (Pure Python): Exposure-invariant normalized chromaticity (r/S, g/S)
    + quantized foreground/background log-likelihood ratios -> ~50-60+ FPS @ 640x480.

Every spatial metric (centroid, area, tight bbox, OBB corners, principal-axis
orientation) is computed directly from the cleaned binary segmentation mask via
image moments — never copied from raw VLM bounding boxes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from models import FrameImage, GroundingResult, MaskGeometry

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore
    HAS_CV2 = True
except Exception:
    cv2 = None
    np = None
    HAS_CV2 = False


@dataclass
class RoiMask:
    """Compact ROI-local binary mask (values 0 or 1) mapped onto full frame coordinates."""
    x0: int
    y0: int
    width: int
    height: int
    scale: int               # 1 = native pixel grid; 2 or 4 = downsampled working grid
    data: Any                # np.ndarray (H, W) uint8 {0,1} OR bytearray of length width * height
    is_numpy: bool = False


class AppearanceModel:
    """
    Illumination-invariant foreground vs. background appearance model learned
    from a grounded VLM bounding box.
    - OpenCV path: CIE Lab mean/std + 16x16 (a,b) chroma LLR + 8x16x16 (L,a,b) LLR,
      seeded via fast downscaled GrabCut (with inner-core/outer-ring fallback).
    - Pure-Python path: Normalized chromaticity (r/sum, g/sum) + luminance +
      8x8x8 quantized chroma-RGB LLR table.
    """

    def __init__(self) -> None:
        self.initialized = False
        # OpenCV CIE Lab statistics & LLR tables
        self.lab_mean = (128.0, 128.0, 128.0)
        self.lab_std = (32.0, 18.0, 18.0)
        self.ab_llr: Any = None    # np.ndarray shape (16, 16) float32
        self.lab_llr: Any = None   # np.ndarray shape (8, 16, 16) float32
        self.is_chromatic = True

        # Pure-Python illumination-invariant normalized-chroma + RGB statistics
        self.fg_lum_mean = 128.0
        self.fg_lum_std = 42.0
        self.fg_norm_rg = (0.33, 0.33)      # (r / sum, g / sum)
        self.fg_norm_rg_std = (0.07, 0.07)
        self.fg_hist: List[float] = [0.0] * 512  # 8x8x8 (lum, rn, gn) log-likelihood ratio table
        self.ref_area_px: float = 0.0

    @staticmethod
    def _py_chroma_bin(r: int, g: int, b: int) -> Tuple[int, float, float, float]:
        s = r + g + b
        if s < 12:
            rn, gn = 0.333, 0.333
        else:
            inv_s = 1.0 / float(s)
            rn, gn = r * inv_s, g * inv_s
        lum = (r * 77 + g * 150 + b * 29) >> 8
        # Quantize into 8 lum x 8 rn x 8 gn (robust to auto-exposure)
        bl = lum >> 5
        br = min(7, max(0, int(rn * 8.0)))
        bg = min(7, max(0, int(gn * 8.0)))
        return (bl << 6) | (br << 3) | bg, float(lum), rn, gn

    def _cv2_grabcut_fg_bg(
        self,
        rgb: Any,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
    ) -> Tuple[Optional[Any], Optional[Any]]:
        """
        Run a fast 1-iteration GrabCut on a downscaled (<= 140px) ROI around the grounded
        box to separate exact object silhouette pixels from cluttered background/hands.
        Returns (fg_lab_pixels, bg_lab_pixels) or (None, None) if degenerate.
        """
        h, w = rgb.shape[:2]
        bw, bh = x1 - x0, y1 - y0
        # Aspect-aware padding so thin elongated objects (pens/wrenches) are NOT squashed vertically
        pad_x = max(14, min(60, int(bw * 0.25)))
        pad_y = max(14, min(60, int(bh * 0.85 if bh < bw * 0.5 else bh * 0.35)))
        rx0, ry0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        rx1, ry1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw < 16 or rh < 16:
            return None, None

        patch = rgb[ry0:ry1, rx0:rx1]
        max_dim = max(rw, rh)
        scale = 1.0
        if max_dim > 180 and min(bw, bh) >= 30:
            scale = 180.0 / float(max_dim)
            sw = max(12, int(round(rw * scale)))
            sh = max(12, int(round(rh * scale)))
            small_rgb = cv2.resize(patch, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sw, sh = rw, rh
            small_rgb = patch

        gx0 = max(1, min(sw - 3, int(round((x0 - rx0) * scale))))
        gy0 = max(1, min(sh - 3, int(round((y0 - ry0) * scale))))
        gw = max(2, min(sw - gx0 - 1, int(round(bw * scale))))
        gh = max(2, min(sh - gy0 - 1, int(round(bh * scale))))
        if gw < 3 or gh < 3:
            return None, None

        try:
            gc_mask = np.zeros((sh, sw), dtype=np.uint8)
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            small_bgr = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2BGR)
            cv2.grabCut(small_bgr, gc_mask, (gx0, gy0, gw, gh), bgd_model, fgd_model, 1, cv2.GC_INIT_WITH_RECT)
            fg_bool = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
            fg_cnt = int(np.count_nonzero(fg_bool))
            box_area = max(1, gw * gh)
            if fg_cnt < max(12, int(0.10 * box_area)) or fg_cnt > int(0.96 * sw * sh):
                return None, None
            lab_small = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB)
            fg_lab = lab_small[fg_bool]
            bg_lab = lab_small[~fg_bool]
            if bg_lab.shape[0] < 12:
                return None, None
            return fg_lab, bg_lab
        except Exception:
            return None, None

    def update_from_box(self, frame: FrameImage, bbox_norm: Tuple[float, float, float, float]) -> bool:
        w, h = frame.width, frame.height
        x0 = max(0, min(w - 2, int(round(bbox_norm[0] * w))))
        y0 = max(0, min(h - 2, int(round(bbox_norm[1] * h))))
        x1 = max(x0 + 2, min(w, int(round(bbox_norm[2] * w))))
        y1 = max(y0 + 2, min(h, int(round(bbox_norm[3] * h))))
        bw, bh = x1 - x0, y1 - y0
        if bw < 4 or bh < 4:
            return False

        if frame.is_numpy and HAS_CV2:
            img = frame.data
            fg_lab, bg_lab = self._cv2_grabcut_fg_bg(img, x0, y0, x1, y1)

            if fg_lab is None or bg_lab is None:
                # Fallback: inner 65% foreground core vs surrounding background ring
                fx0 = x0 + int(bw * 0.18)
                fx1 = max(fx0 + 2, x1 - int(bw * 0.18))
                fy0 = y0 + int(bh * 0.18)
                fy1 = max(fy0 + 2, y1 - int(bh * 0.18))
                fg_rgb = img[fy0:fy1, fx0:fx1]
                if fg_rgb.size < 12:
                    return False
                fg_lab = cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3)

                pad = max(14, int(max(bw, bh) * 0.40))
                bx0, by0 = max(0, x0 - pad), max(0, y0 - pad)
                bx1, by1 = min(w, x1 + pad), min(h, y1 + pad)
                strips = []
                if by0 < y0:
                    strips.append(img[by0:y0:2, bx0:bx1:2])
                if y1 < by1:
                    strips.append(img[y1:by1:2, bx0:bx1:2])
                if bx0 < x0:
                    strips.append(img[y0:y1:2, bx0:x0:2])
                if x1 < bx1:
                    strips.append(img[y0:y1:2, x1:bx1:2])
                if strips:
                    bg_lab = np.concatenate(
                        [cv2.cvtColor(s, cv2.COLOR_RGB2LAB).reshape(-1, 3) for s in strips if s.size > 0],
                        axis=0,
                    )
                else:
                    bg_lab = np.array([[128, 128, 128]], dtype=np.uint8)

            med = np.median(fg_lab, axis=0)
            sd = np.maximum(np.std(fg_lab, axis=0), np.array([22.0, 12.0, 12.0]))
            new_mean = (float(med[0]), float(med[1]), float(med[2]))
            new_std = (float(sd[0]), float(sd[1]), float(sd[2]))

            # Determine whether object has meaningful chromaticity (indoor pastel pens ~9-16 Lab chroma)
            chroma_mag = math.hypot(new_mean[1] - 128.0, new_mean[2] - 128.0)
            self.is_chromatic = chroma_mag >= 8.5

            # 16x16 2D (a, b) chroma histogram LLR (exposure-invariant!)
            fg_ab_h = np.full((16, 16), 0.35, dtype=np.float32)
            bg_ab_h = np.full((16, 16), 0.35, dtype=np.float32)
            np.add.at(fg_ab_h, (fg_lab[:, 1] >> 4, fg_lab[:, 2] >> 4), 1.0)
            np.add.at(bg_ab_h, (bg_lab[:, 1] >> 4, bg_lab[:, 2] >> 4), 1.0)
            fg_ab_p = fg_ab_h / float(np.sum(fg_ab_h))
            bg_ab_p = bg_ab_h / float(np.sum(bg_ab_h))
            new_ab_llr = np.clip(np.log(fg_ab_p / bg_ab_p), -3.5, 3.5).astype(np.float32)

            # 8x16x16 3D (L, a, b) histogram LLR (handles monochrome & dark/bright objects too!)
            fg_3d = np.full((8, 16, 16), 0.25, dtype=np.float32)
            bg_3d = np.full((8, 16, 16), 0.25, dtype=np.float32)
            np.add.at(fg_3d, (fg_lab[:, 0] >> 5, fg_lab[:, 1] >> 4, fg_lab[:, 2] >> 4), 1.0)
            np.add.at(bg_3d, (bg_lab[:, 0] >> 5, bg_lab[:, 1] >> 4, bg_lab[:, 2] >> 4), 1.0)
            fg_3d_p = fg_3d / float(np.sum(fg_3d))
            bg_3d_p = bg_3d / float(np.sum(bg_3d))
            new_lab_llr = np.clip(np.log(fg_3d_p / bg_3d_p), -3.5, 3.5).astype(np.float32)

            if self.initialized and self.ab_llr is not None and self.lab_llr is not None:
                # Smooth online adaptation to gradual webcam lighting/exposure changes
                alpha = 0.72
                self.lab_mean = tuple(alpha * n + (1.0 - alpha) * o for n, o in zip(new_mean, self.lab_mean))
                self.lab_std = tuple(alpha * n + (1.0 - alpha) * o for n, o in zip(new_std, self.lab_std))
                self.ab_llr = alpha * new_ab_llr + (1.0 - alpha) * self.ab_llr
                self.lab_llr = alpha * new_lab_llr + (1.0 - alpha) * self.lab_llr
            else:
                self.lab_mean = new_mean
                self.lab_std = new_std
                self.ab_llr = new_ab_llr
                self.lab_llr = new_lab_llr

            self.ref_area_px = max(self.ref_area_px * 0.4 + 0.6 * (bw * bh * 0.65), bw * bh * 0.30)
            self.initialized = True
            return True

        # Pure-Python illumination-invariant normalized-chroma + luminance model
        # For thin/elongated boxes, sample tighter along the short axis so background strips don't pollute stats.
        x_inset = 0.10 if bw > bh * 2.2 else 0.18
        y_inset = 0.10 if bh > bw * 2.2 else (0.24 if bw > bh * 2.2 else 0.18)
        fx0 = x0 + int(bw * x_inset)
        fx1 = max(fx0 + 2, x1 - int(bw * x_inset))
        fy0 = y0 + int(bh * y_inset)
        fy1 = max(fy0 + 2, y1 - int(bh * y_inset))

        pad_x = max(14, int(bw * 0.35))
        pad_y = max(14, int(bh * 0.65 if bw > bh * 2.2 else bh * 0.35))
        bx0, by0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        bx1, by1 = min(w, x1 + pad_x), min(h, y1 + pad_y)

        fg_counts = [0.35] * 512
        bg_counts = [0.35] * 512
        fg_total = 0.35 * 512
        bg_total = 0.35 * 512

        lums: List[float] = []
        rns: List[float] = []
        gns: List[float] = []
        buf = memoryview(frame.data)
        stride = w * 3
        step = max(1, min(bw, bh) // 24)

        for py in range(fy0, fy1, step):
            row_off = py * stride
            for px in range(fx0, fx1, step):
                idx = row_off + px * 3
                bidx, lum, rn, gn = self._py_chroma_bin(buf[idx], buf[idx + 1], buf[idx + 2])
                lums.append(lum)
                rns.append(rn)
                gns.append(gn)
                fg_counts[bidx] += 1.0
                fg_total += 1.0

        if len(lums) < 4:
            return False

        mid = len(lums) // 2
        mlum = sorted(lums)[mid]
        mrn = sorted(rns)[mid]
        mgn = sorted(gns)[mid]
        slum = max(24.0, math.sqrt(sum((v - mlum) ** 2 for v in lums) / len(lums)))
        srn = max(0.055, math.sqrt(sum((v - mrn) ** 2 for v in rns) / len(rns)))
        sgn = max(0.055, math.sqrt(sum((v - mgn) ** 2 for v in gns) / len(gns)))

        bg_step = max(2, step * 2)
        for py in range(by0, by1, bg_step):
            row_off = py * stride
            in_y = y0 <= py < y1
            for px in range(bx0, bx1, bg_step):
                if in_y and x0 <= px < x1:
                    continue
                idx = row_off + px * 3
                bidx, _, _, _ = self._py_chroma_bin(buf[idx], buf[idx + 1], buf[idx + 2])
                bg_counts[bidx] += 1.0
                bg_total += 1.0

        new_hist = [
            max(-3.5, min(3.5, math.log((fg_counts[i] / fg_total) / (bg_counts[i] / bg_total))))
            for i in range(512)
        ]

        if self.initialized:
            alpha = 0.72
            self.fg_lum_mean = alpha * mlum + (1.0 - alpha) * self.fg_lum_mean
            self.fg_lum_std = alpha * slum + (1.0 - alpha) * self.fg_lum_std
            self.fg_norm_rg = (
                alpha * mrn + (1.0 - alpha) * self.fg_norm_rg[0],
                alpha * mgn + (1.0 - alpha) * self.fg_norm_rg[1],
            )
            self.fg_norm_rg_std = (
                alpha * srn + (1.0 - alpha) * self.fg_norm_rg_std[0],
                alpha * sgn + (1.0 - alpha) * self.fg_norm_rg_std[1],
            )
            self.fg_hist = [alpha * n + (1.0 - alpha) * o for n, o in zip(new_hist, self.fg_hist)]
        else:
            self.fg_lum_mean = mlum
            self.fg_lum_std = slum
            self.fg_norm_rg = (mrn, mgn)
            self.fg_norm_rg_std = (srn, sgn)
            self.fg_hist = new_hist

        self.is_chromatic = math.hypot(self.fg_norm_rg[0] - 0.333, self.fg_norm_rg[1] - 0.333) >= 0.030
        self.ref_area_px = max(self.ref_area_px * 0.4 + 0.6 * (bw * bh * 0.65), bw * bh * 0.30)
        self.initialized = True
        return True


# ---------------------------------------------------------------------------
# Pure-Python Morphological Ops, Connected Components & Moment Geometry
# ---------------------------------------------------------------------------

def _py_erode_3x3(src: bytearray, w: int, h: int) -> bytearray:
    dst = bytearray(w * h)
    for y in range(1, h - 1):
        row = y * w
        up = row - w
        dn = row + w
        for x in range(1, w - 1):
            if (
                src[row + x]
                and src[row + x - 1]
                and src[row + x + 1]
                and src[up + x]
                and src[dn + x]
                and src[up + x - 1]
                and src[up + x + 1]
                and src[dn + x - 1]
                and src[dn + x + 1]
            ):
                dst[row + x] = 1
    return dst


def _py_dilate_3x3(src: bytearray, w: int, h: int) -> bytearray:
    dst = bytearray(w * h)
    for y in range(1, h - 1):
        row = y * w
        up = row - w
        dn = row + w
        for x in range(1, w - 1):
            if (
                src[row + x]
                or src[row + x - 1]
                or src[row + x + 1]
                or src[up + x]
                or src[dn + x]
                or src[up + x - 1]
                or src[up + x + 1]
                or src[dn + x - 1]
                or src[dn + x + 1]
            ):
                dst[row + x] = 1
    return dst


def _py_morph_clean(mask: bytearray, w: int, h: int) -> bytearray:
    """Morphological Opening (removes speckles) + Closing (fills interior holes)."""
    if w < 3 or h < 3:
        return mask
    opened = _py_dilate_3x3(_py_erode_3x3(mask, w, h), w, h)
    closed = _py_erode_3x3(_py_dilate_3x3(opened, w, h), w, h)
    return closed


def _py_select_best_component(
    mask: bytearray,
    w: int,
    h: int,
    target_xy: Tuple[float, float],
    min_pixels: int,
) -> Tuple[bytearray, int]:
    """4-connected component labeling; selects the best component near target_xy."""
    visited = bytearray(w * h)
    best_pixels: List[int] = []
    best_score = -1.0
    tx, ty = target_xy
    diag = max(1.0, math.hypot(w, h))

    for idx in range(w * h):
        if mask[idx] == 0 or visited[idx]:
            continue
        stack = [idx]
        visited[idx] = 1
        comp: List[int] = []
        sx = 0
        sy = 0
        while stack:
            cur = stack.pop()
            comp.append(cur)
            cy, cx = divmod(cur, w)
            sx += cx
            sy += cy
            if cx > 0 and mask[cur - 1] and not visited[cur - 1]:
                visited[cur - 1] = 1
                stack.append(cur - 1)
            if cx + 1 < w and mask[cur + 1] and not visited[cur + 1]:
                visited[cur + 1] = 1
                stack.append(cur + 1)
            if cy > 0 and mask[cur - w] and not visited[cur - w]:
                visited[cur - w] = 1
                stack.append(cur - w)
            if cy + 1 < h and mask[cur + w] and not visited[cur + w]:
                visited[cur + w] = 1
                stack.append(cur + w)

        area = len(comp)
        if area < min_pixels:
            continue
        ccx = sx / area
        ccy = sy / area
        dist_norm = math.hypot(ccx - tx, ccy - ty) / diag
        score = area / (1.0 + 3.0 * dist_norm)
        if score > best_score:
            best_score = score
            best_pixels = comp

    out = bytearray(w * h)
    for p in best_pixels:
        out[p] = 1
    return out, len(best_pixels)


def extract_mask_geometry(roi_mask: RoiMask, frame_w: int, frame_h: int) -> MaskGeometry:
    """
    Compute exact centroid, area, tight AABB, principal-axis orientation angle (deg),
    and OBB corners directly from the cleaned binary mask via image moments.
    """
    scale = roi_mask.scale
    ox, oy = roi_mask.x0, roi_mask.y0
    mw, mh = roi_mask.width, roi_mask.height

    if roi_mask.is_numpy and HAS_CV2:
        m = roi_mask.data
        ys, xs = np.nonzero(m)
        count = int(xs.shape[0])
        if count == 0:
            return MaskGeometry(valid=False)
        fx = ox + (xs.astype(np.float64) + 0.5 * (scale - 1)) * scale
        fy = oy + (ys.astype(np.float64) + 0.5 * (scale - 1)) * scale

        area_px = count * (scale * scale)
        cx = float(np.mean(fx))
        cy = float(np.mean(fy))

        dx = fx - cx
        dy = fy - cy
        mu20 = float(np.sum(dx * dx))
        mu02 = float(np.sum(dy * dy))
        mu11 = float(np.sum(dx * dy))
        theta_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
        theta_deg = math.degrees(theta_rad)

        ct, st = math.cos(theta_rad), math.sin(theta_rad)
        u = dx * ct + dy * st
        v = -dx * st + dy * ct
        u_min, u_max = float(np.min(u)), float(np.max(u))
        v_min, v_max = float(np.min(v)), float(np.max(v))

        x_min = int(ox + int(np.min(xs)) * scale)
        y_min = int(oy + int(np.min(ys)) * scale)
        x_max = int(ox + (int(np.max(xs)) + 1) * scale)
        y_max = int(oy + (int(np.max(ys)) + 1) * scale)
    else:
        buf = roi_mask.data
        pts_x: List[float] = []
        pts_y: List[float] = []
        min_gx, max_gx = mw, -1
        min_gy, max_gy = mh, -1
        half_off = 0.5 * (scale - 1)
        for gy in range(mh):
            row = gy * mw
            wy = oy + (gy + half_off) * scale
            for gx in range(mw):
                if buf[row + gx]:
                    pts_x.append(ox + (gx + half_off) * scale)
                    pts_y.append(wy)
                    if gx < min_gx:
                        min_gx = gx
                    if gx > max_gx:
                        max_gx = gx
                    if gy < min_gy:
                        min_gy = gy
                    if gy > max_gy:
                        max_gy = gy

        count = len(pts_x)
        if count == 0:
            return MaskGeometry(valid=False)

        area_px = count * (scale * scale)
        cx = sum(pts_x) / count
        cy = sum(pts_y) / count

        mu20 = 0.0
        mu02 = 0.0
        mu11 = 0.0
        for px, py in zip(pts_x, pts_y):
            dx = px - cx
            dy = py - cy
            mu20 += dx * dx
            mu02 += dy * dy
            mu11 += dx * dy

        theta_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
        theta_deg = math.degrees(theta_rad)

        ct, st = math.cos(theta_rad), math.sin(theta_rad)
        u_min = v_min = float("inf")
        u_max = v_max = float("-inf")
        for px, py in zip(pts_x, pts_y):
            dx = px - cx
            dy = py - cy
            u = dx * ct + dy * st
            v = -dx * st + dy * ct
            if u < u_min:
                u_min = u
            if u > u_max:
                u_max = u
            if v < v_min:
                v_min = v
            if v > v_max:
                v_max = v

        x_min = ox + min_gx * scale
        y_min = oy + min_gy * scale
        x_max = ox + (max_gx + 1) * scale
        y_max = oy + (max_gy + 1) * scale

    ct, st = math.cos(theta_rad), math.sin(theta_rad)
    obb = [
        (cx + u_min * ct - v_min * st, cy + u_min * st + v_min * ct),
        (cx + u_max * ct - v_min * st, cy + u_max * st + v_min * ct),
        (cx + u_max * ct - v_max * st, cy + u_max * st + v_max * ct),
        (cx + u_min * ct - v_max * st, cy + u_min * st + v_max * ct),
    ]

    area_pct = (100.0 * area_px) / max(1, frame_w * frame_h)
    return MaskGeometry(
        valid=True,
        area_px=area_px,
        area_pct=area_pct,
        centroid_px=(cx, cy),
        centroid_norm=(cx / float(frame_w), cy / float(frame_h)),
        bbox=(x_min, y_min, max(1, x_max - x_min), max(1, y_max - y_min)),
        obb_corners=obb,
        orientation_deg=theta_deg,
    )


def clean_and_measure_binary_mask(
    raw_mask: Any,
    width: int,
    height: int,
    target_xy: Optional[Tuple[float, float]] = None,
    min_area_px: int = 25,
) -> Tuple[RoiMask, MaskGeometry]:
    """
    Standalone mask-cleaning & moment-geometry helper (used both by the tracker
    and by unit tests verifying synthetic rotated-shape geometry).
    """
    tx, ty = target_xy if target_xy is not None else (width * 0.5, height * 0.5)
    if HAS_CV2 and isinstance(raw_mask, np.ndarray):
        u8 = (raw_mask > 0).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opened = cv2.morphologyEx(u8, cv2.MORPH_OPEN, kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=4)
        best_lbl = -1
        best_score = -1.0
        diag = max(1.0, math.hypot(width, height))
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area_px:
                continue
            ccx, ccy = float(centroids[lbl][0]), float(centroids[lbl][1])
            dist_norm = math.hypot(ccx - tx, ccy - ty) / diag
            score = area / (1.0 + 3.0 * dist_norm)
            if score > best_score:
                best_score = score
                best_lbl = lbl

        clean = (labels == best_lbl).astype(np.uint8) if best_lbl > 0 else np.zeros_like(u8)
        roi = RoiMask(x0=0, y0=0, width=width, height=height, scale=1, data=clean, is_numpy=True)
        return roi, extract_mask_geometry(roi, width, height)

    buf = bytearray(raw_mask)
    cleaned = _py_morph_clean(buf, width, height)
    comp_mask, _ = _py_select_best_component(cleaned, width, height, (tx, ty), min_area_px)
    roi = RoiMask(x0=0, y0=0, width=width, height=height, scale=1, data=comp_mask, is_numpy=False)
    return roi, extract_mask_geometry(roi, width, height)


class LocalSegmenterTracker:
    """
    High-FPS local object segmenter & temporal tracker.
    Propagates and refines pixel-level binary masks between asynchronous VLM syncs,
    resists real webcam exposure shifts/shadows/clutter, rejects teleports/spikes,
    and manages TRACKING / REACQUIRING / LOST transitions with zero hallucination.
    """

    def __init__(
        self,
        min_area_px: int = 80,
        max_jump_diag_frac: float = 0.25,
        ema_alpha: float = 0.65,
        reacquire_grace_frames: int = 4,
    ) -> None:
        self.min_area_px = min_area_px
        self.max_jump_diag_frac = max_jump_diag_frac
        self.ema_alpha = ema_alpha
        self.reacquire_grace_frames = reacquire_grace_frames

        self.appearance = AppearanceModel()
        self.status: str = "REACQUIRING"
        self.last_centroid: Optional[Tuple[float, float]] = None
        self.velocity_px_s: Tuple[float, float] = (0.0, 0.0)
        self.last_bbox: Optional[Tuple[int, int, int, int]] = None
        self.last_area_px: int = 0
        self.last_timestamp_ms: Optional[float] = None
        self.miss_streak: int = 0
        self.last_mask: Optional[RoiMask] = None
        self._grounded_box_px: Optional[Tuple[int, int, int, int]] = None

    def apply_grounding(
        self,
        source_frame: FrameImage,
        grounding: GroundingResult,
        current_frame_idx: Optional[int] = None,
    ) -> bool:
        """
        Ingest a fresh asynchronous VLM grounding result.
        Extracts appearance strictly from `source_frame` (exact frame grounded by the VLM)
        so latency never corrupts color statistics, and avoids snapping an actively tracking
        centroid backward in time unless drift is detected.
        """
        if not grounding.present or grounding.bbox_norm is None:
            if self.status != "TRACKING" or self.miss_streak >= 1:
                self.status = "LOST"
                self.last_mask = None
            return False

        ok = self.appearance.update_from_box(source_frame, grounding.bbox_norm)
        if not ok:
            return False

        w, h = source_frame.width, source_frame.height
        x0 = int(round(grounding.bbox_norm[0] * w))
        y0 = int(round(grounding.bbox_norm[1] * h))
        x1 = int(round(grounding.bbox_norm[2] * w))
        y1 = int(round(grounding.bbox_norm[3] * h))
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        self._grounded_box_px = (x0, y0, max(4, x1 - x0), max(4, y1 - y0))

        frame_lag = 0 if current_frame_idx is None else max(0, current_frame_idx - grounding.frame_idx)
        should_reanchor = self.status != "TRACKING" or self.last_centroid is None or frame_lag <= 3
        if not should_reanchor and self.last_centroid is not None:
            diag = math.hypot(w, h)
            if math.hypot(cx - self.last_centroid[0], cy - self.last_centroid[1]) > diag * 0.30:
                should_reanchor = True

        if should_reanchor:
            self.last_bbox = (x0, y0, max(4, x1 - x0), max(4, y1 - y0))
            self.last_centroid = (cx, cy)
            self.velocity_px_s = (0.0, 0.0)
            self.miss_streak = 0
            if self.status == "LOST":
                self.status = "REACQUIRING"
            return True
        return False

    def _segment_roi(
        self,
        frame: FrameImage,
        roi_box: Tuple[int, int, int, int],
        target_center_full: Tuple[float, float],
        fresh_grounding_applied: bool = False,
    ) -> Tuple[RoiMask, MaskGeometry]:
        """Compute illumination-tolerant foreground mask inside roi_box, clean, and measure."""
        w, h = frame.width, frame.height
        rx0, ry0, rx1, ry1 = roi_box
        rw = max(4, rx1 - rx0)
        rh = max(4, ry1 - ry0)

        if frame.is_numpy and HAS_CV2 and self.appearance.ab_llr is not None and self.appearance.lab_llr is not None:
            patch_rgb = frame.data[ry0:ry1, rx0:rx1]
            lab = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2LAB)
            lf = lab.astype(np.float32)

            ml, ma, mb = self.appearance.lab_mean
            sl, sa, sb = self.appearance.lab_std
            dl = (lf[:, :, 0] - ml) / (sl * 2.8)
            da = (lf[:, :, 1] - ma) / (sa * 2.5)
            db = (lf[:, :, 2] - mb) / (sb * 2.5)
            # Low luminance weight on chromatic objects resists webcam auto-exposure shifts
            w_l = 0.14 if self.appearance.is_chromatic else 0.45
            w_ab = 0.86 if self.appearance.is_chromatic else 0.55
            dist2 = w_l * (dl * dl) + w_ab * (da * da + db * db)

            bl = lab[:, :, 0] >> 5
            ba = lab[:, :, 1] >> 4
            bb = lab[:, :, 2] >> 4
            ab_score = self.appearance.ab_llr[ba, bb]
            lab_score = self.appearance.lab_llr[bl, ba, bb]

            if self.appearance.is_chromatic:
                fg_score = 0.55 * ab_score + 0.45 * lab_score - 0.52 * dist2
            else:
                fg_score = 0.70 * lab_score + 0.30 * ab_score - 0.50 * dist2

            # Require positive foreground-over-background evidence (prevents background flood on real webcams)
            raw = ((fg_score > 0.10) & (dist2 < 2.6)).astype(np.uint8)

            # Area-leak guard: if mask floods past 1.85x the VLM box area, tighten threshold automatically
            if self._grounded_box_px is not None:
                g_area = max(1, self._grounded_box_px[2] * self._grounded_box_px[3])
                if int(np.count_nonzero(raw)) > int(g_area * 1.85):
                    strict = ((fg_score > 0.65) & (dist2 < 1.9)).astype(np.uint8)
                    if int(np.count_nonzero(strict)) >= self.min_area_px:
                        raw = strict

            # Anti-collapse recovery on fresh VLM grounding for textured/low-contrast real objects
            if fresh_grounding_applied and int(np.count_nonzero(raw)) < self.min_area_px and self._grounded_box_px:
                gx, gy, gw, gh = self._grounded_box_px
                bx0 = max(0, gx - rx0)
                by0 = max(0, gy - ry0)
                bx1 = min(rw, gx + gw - rx0)
                by1 = min(rh, gy + gh - ry0)
                box_gate = np.zeros((rh, rw), dtype=np.uint8)
                box_gate[by0:by1, bx0:bx1] = 1
                raw = ((fg_score > -0.65) & (dist2 < 3.0) & (box_gate > 0)).astype(np.uint8)

            is_thin = bool(self._grounded_box_px and min(self._grounded_box_px[2], self._grounded_box_px[3]) < 42)
            k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3) if is_thin else (5, 5))
            opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k_open)
            closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k_close)

            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=4)
            tx = target_center_full[0] - rx0
            ty = target_center_full[1] - ry0
            diag = max(1.0, math.hypot(rw, rh))
            best_lbl = -1
            best_score = -1.0
            for lbl in range(1, num_labels):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area < self.min_area_px:
                    continue
                ccx, ccy = float(centroids[lbl][0]), float(centroids[lbl][1])
                d_norm = math.hypot(ccx - tx, ccy - ty) / diag
                score = area / (1.0 + 3.0 * d_norm)
                if score > best_score:
                    best_score = score
                    best_lbl = lbl

            clean = (labels == best_lbl).astype(np.uint8) if best_lbl > 0 else np.zeros_like(raw)
            roi_mask = RoiMask(x0=rx0, y0=ry0, width=rw, height=rh, scale=1, data=clean, is_numpy=True)
            return roi_mask, extract_mask_geometry(roi_mask, w, h)

        # Pure-Python exposure-invariant normalized-chroma + luminance working grid
        area_roi = rw * rh
        if area_roi > 80000:
            scale = 4
        elif area_roi > 6400:
            scale = 2
        else:
            scale = 1
        sw = max(3, rw // scale)
        sh = max(3, rh // scale)
        raw = bytearray(sw * sh)
        buf = memoryview(frame.data)
        stride = w * 3

        mlum = self.appearance.fg_lum_mean
        inv_slum = 1.0 / (self.appearance.fg_lum_std * 2.8)
        mrn, mgn = self.appearance.fg_norm_rg
        inv_srn = 1.0 / (self.appearance.fg_norm_rg_std[0] * 2.5)
        inv_sgn = 1.0 / (self.appearance.fg_norm_rg_std[1] * 2.5)
        w_l = 0.14 if self.appearance.is_chromatic else 0.45
        w_c = 0.86 if self.appearance.is_chromatic else 0.55
        hist = self.appearance.fg_hist
        chroma_bin = AppearanceModel._py_chroma_bin

        fg_count_grid = 0
        for gy in range(sh):
            py = ry0 + gy * scale
            row_off = py * stride
            dst_row = gy * sw
            for gx in range(sw):
                idx = row_off + (rx0 + gx * scale) * 3
                bidx, lum, rn, gn = chroma_bin(buf[idx], buf[idx + 1], buf[idx + 2])
                llr = hist[bidx]
                if llr <= 0.05:
                    continue
                dl = (lum - mlum) * inv_slum
                drn = (rn - mrn) * inv_srn
                dgn = (gn - mgn) * inv_sgn
                dist2 = w_l * (dl * dl) + w_c * (drn * drn + dgn * dgn)
                if dist2 < 2.4 and (llr - 0.50 * dist2) > 0.05:
                    raw[dst_row + gx] = 1
                    fg_count_grid += 1

        # Area-leak guard in pure Python: re-threshold strictly if mask exceeds 1.85x VLM box area
        if self._grounded_box_px is not None:
            g_area = max(1, self._grounded_box_px[2] * self._grounded_box_px[3])
            if fg_count_grid * (scale * scale) > int(g_area * 1.85):
                strict = bytearray(sw * sh)
                strict_cnt = 0
                for gy in range(sh):
                    py = ry0 + gy * scale
                    row_off = py * stride
                    dst_row = gy * sw
                    for gx in range(sw):
                        if not raw[dst_row + gx]:
                            continue
                        idx = row_off + (rx0 + gx * scale) * 3
                        bidx, lum, rn, gn = chroma_bin(buf[idx], buf[idx + 1], buf[idx + 2])
                        llr = hist[bidx]
                        if llr <= 0.45:
                            continue
                        dl = (lum - mlum) * inv_slum
                        drn = (rn - mrn) * inv_srn
                        dgn = (gn - mgn) * inv_sgn
                        dist2 = w_l * (dl * dl) + w_c * (drn * drn + dgn * dgn)
                        if dist2 < 1.8 and (llr - 0.50 * dist2) > 0.40:
                            strict[dst_row + gx] = 1
                            strict_cnt += 1
                if strict_cnt * (scale * scale) >= self.min_area_px:
                    raw = strict

        cleaned = _py_morph_clean(raw, sw, sh)
        tx = (target_center_full[0] - rx0) / float(scale)
        ty = (target_center_full[1] - ry0) / float(scale)
        min_grid_px = max(6, self.min_area_px // (scale * scale))
        comp_mask, _ = _py_select_best_component(cleaned, sw, sh, (tx, ty), min_grid_px)
        roi_mask = RoiMask(x0=rx0, y0=ry0, width=sw, height=sh, scale=scale, data=comp_mask, is_numpy=False)
        return roi_mask, extract_mask_geometry(roi_mask, w, h)

    def update(
        self,
        frame: FrameImage,
        timestamp_ms: float,
        fresh_grounding_applied: bool = False,
    ) -> Tuple[str, MaskGeometry, Optional[RoiMask], float, Tuple[float, float]]:
        """
        Run one fast per-frame segmentation + tracking update.
        Returns (status, geometry, roi_mask, displacement_px, velocity_px_s).
        """
        w, h = frame.width, frame.height
        dt_sec = 0.0
        if self.last_timestamp_ms is not None and timestamp_ms > self.last_timestamp_ms:
            dt_sec = min(0.5, (timestamp_ms - self.last_timestamp_ms) / 1000.0)
        self.last_timestamp_ms = timestamp_ms

        if not self.appearance.initialized:
            self.status = "REACQUIRING" if self.miss_streak < self.reacquire_grace_frames else "LOST"
            self.miss_streak += 1
            self.last_mask = None
            return self.status, MaskGeometry(valid=False), None, 0.0, (0.0, 0.0)

        if self.last_centroid is not None:
            pred_cx = max(0.0, min(float(w - 1), self.last_centroid[0] + self.velocity_px_s[0] * dt_sec))
            pred_cy = max(0.0, min(float(h - 1), self.last_centroid[1] + self.velocity_px_s[1] * dt_sec))
        else:
            pred_cx, pred_cy = w * 0.5, h * 0.5

        if self.last_bbox is not None and fresh_grounding_applied:
            # On a fresh VLM grounding frame, keep ROI tight around the VLM box to prevent background bleed
            gx, gy, gw, gh = self.last_bbox
            pad_x = max(14, int(gw * 0.25))
            pad_y = max(14, int(gh * 0.30))
            roi_box = (
                max(0, gx - pad_x),
                max(0, gy - pad_y),
                min(w, gx + gw + pad_x),
                min(h, gy + gh + pad_y),
            )
        elif self.last_bbox is not None and self.status == "TRACKING":
            _, _, bw, bh = self.last_bbox
            half_w = max(48, int(bw * 1.15))
            half_h = max(48, int(bh * 1.15))
            roi_box = (
                max(0, int(pred_cx - half_w)),
                max(0, int(pred_cy - half_h)),
                min(w, int(pred_cx + half_w)),
                min(h, int(pred_cy + half_h)),
            )
        else:
            roi_box = (0, 0, w, h)

        roi_mask, geom = self._segment_roi(
            frame,
            roi_box,
            (pred_cx, pred_cy),
            fresh_grounding_applied=fresh_grounding_applied,
        )

        # Temporal sanity gating: reject impossible jumps or extreme area spikes (unless fresh VLM sync)
        accepted = geom.valid and geom.area_px >= self.min_area_px
        if accepted and self.status == "TRACKING" and self.last_centroid is not None and not fresh_grounding_applied:
            diag = math.hypot(w, h)
            jump = math.hypot(geom.centroid_px[0] - pred_cx, geom.centroid_px[1] - pred_cy)
            if jump > diag * self.max_jump_diag_frac:
                accepted = False
            elif self.last_area_px > 0:
                ratio = geom.area_px / float(self.last_area_px)
                if ratio > 5.5 or ratio < 0.14:
                    accepted = False

        if not accepted:
            self.miss_streak += 1
            self.velocity_px_s = (self.velocity_px_s[0] * 0.5, self.velocity_px_s[1] * 0.5)
            self.last_mask = None
            if self.miss_streak <= self.reacquire_grace_frames:
                self.status = "REACQUIRING"
            else:
                self.status = "LOST"
            return self.status, MaskGeometry(valid=False), None, 0.0, (0.0, 0.0)

        raw_cx, raw_cy = geom.centroid_px  # type: ignore[misc]
        if self.last_centroid is not None and self.status == "TRACKING" and not fresh_grounding_applied:
            sm_cx = self.ema_alpha * raw_cx + (1.0 - self.ema_alpha) * self.last_centroid[0]
            sm_cy = self.ema_alpha * raw_cy + (1.0 - self.ema_alpha) * self.last_centroid[1]
            disp = math.hypot(sm_cx - self.last_centroid[0], sm_cy - self.last_centroid[1])
            if dt_sec > 1e-4:
                vx = 0.5 * ((sm_cx - self.last_centroid[0]) / dt_sec) + 0.5 * self.velocity_px_s[0]
                vy = 0.5 * ((sm_cy - self.last_centroid[1]) / dt_sec) + 0.5 * self.velocity_px_s[1]
                self.velocity_px_s = (vx, vy)
        else:
            sm_cx, sm_cy = raw_cx, raw_cy
            disp = 0.0
            self.velocity_px_s = (0.0, 0.0)

        geom.centroid_px = (sm_cx, sm_cy)
        geom.centroid_norm = (sm_cx / float(w), sm_cy / float(h))

        prev_status = self.status
        self.last_centroid = (sm_cx, sm_cy)
        self.last_bbox = geom.bbox
        self.last_area_px = geom.area_px
        self.miss_streak = 0
        self.last_mask = roi_mask

        if prev_status == "LOST":
            self.status = "REACQUIRING"
        else:
            self.status = "TRACKING"

        return self.status, geom, roi_mask, disp, self.velocity_px_s
