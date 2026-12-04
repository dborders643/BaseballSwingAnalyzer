"""Pixel-to-real-world scale calibration.

Two ways to turn pixels into metres:

1. **Reference line** (most accurate): two image points a known distance apart,
   lying roughly in the batter's plane, such as a bat laid on the ground at the
   batter's feet, the 17 in front edge of home plate (face-on view only), or a
   measuring stick held where the batter stands. Pass ``--ref-line`` and
   ``--ref-length``, or ``--calibrate-interactive`` to click the two points.

2. **Batter height**: the batter's stature is spread over a pixel length
   measured on the skeleton. The batter is crouched in a stance, so we do not
   measure head-to-toe. We sum the shank, thigh and trunk segment lengths, which
   stay fixed whatever the posture, and divide by their known share of stature
   (Winter, *Biomechanics and Motor Control of Human Movement*, 4th ed.):

       ankle->knee 0.246 H, knee->hip 0.245 H, hip->shoulder 0.288 H  => 0.779 H

   Segments angled toward/away from the camera look shorter, so we take a high
   percentile over the clip (the frames where the segments are most
   parallel to the image plane). Expect about ±5-10% scale error.

The skeleton-based ``body_height_px`` is always computed, even without any
calibration, so stride can still be reported as a percentage of height.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np

from . import landmarks as L
from .errors import AnalysisError

log = logging.getLogger(__name__)

M_TO_IN = 39.3700787
MPS_TO_MPH = 2.23693629

# Segment lengths as a fraction of standing height (Winter 2009, Table 4.1 heights).
SEGMENT_CHAIN_FRACTION = 0.246 + 0.245 + 0.288
CHAIN_PERCENTILE = 75

_UNITS_M = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254, "inch": 0.0254, "inches": 0.0254,
            '"': 0.0254, "ft": 0.3048, "feet": 0.3048, "'": 0.3048}


def parse_length(text: str, default_unit: str = "in") -> float:
    """Parse a human length string into metres.

    Accepts ``73in``, ``73``, ``185cm``, ``1.85m``, ``6'1"``, ``6'1``, ``6ft1in``, ``6ft``.
    Bare numbers use ``default_unit``.
    """
    s = text.strip().lower().replace(" ", "").replace("’", "'").replace("”", '"')
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(?:'|ft|feet)(?:(\d+(?:\.\d+)?)(?:\"|''|in|inch|inches)?)?", s)
    if m:
        return float(m.group(1)) * 0.3048 + float(m.group(2) or 0) * 0.0254
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(m|cm|mm|in|inch|inches|\"|ft|feet)?", s)
    if m:
        value = float(m.group(1)) * _UNITS_M[m.group(2) or default_unit]
        if value <= 0:
            raise ValueError("length must be positive")
        return value
    raise ValueError(f"Could not parse length '{text}'. Examples: 73in, 185cm, 6'1\", 34in")


def estimate_body_height_px(image_xy: np.ndarray) -> tuple[float, dict]:
    """Estimate standing height in pixels from posture-independent segment lengths.

    ``image_xy`` is (N, 33, 2) with low-confidence landmarks already NaN.
    """
    chains = []
    for side in ("left", "right"):
        a, k = image_xy[:, L.side_index(side, "ankle")], image_xy[:, L.side_index(side, "knee")]
        h, s = image_xy[:, L.side_index(side, "hip")], image_xy[:, L.side_index(side, "shoulder")]
        chains.append(np.linalg.norm(a - k, axis=1) + np.linalg.norm(k - h, axis=1)
                      + np.linalg.norm(h - s, axis=1))
    chain = np.nanmean(np.stack(chains), axis=0) if np.isfinite(chains).any() else np.array([np.nan])
    valid = chain[np.isfinite(chain)]
    if len(valid) < 3:
        raise AnalysisError("Legs and trunk were not visible clearly enough to estimate body "
                            "scale. Make sure the batter's full body is in frame.")
    chain_px = float(np.percentile(valid, CHAIN_PERCENTILE))
    height_px = chain_px / SEGMENT_CHAIN_FRACTION
    return height_px, {"segment_chain_px": round(chain_px, 1), "frames_used": int(len(valid)),
                       "spread_pct": round(float(np.std(valid) / np.mean(valid) * 100), 1)}


@dataclass
class Calibration:
    """Image scale. ``meters_per_px`` is None when uncalibrated (pixel-only output)."""

    meters_per_px: float | None
    method: str
    body_height_px: float
    batter_height_m: float | None = None
    details: dict = field(default_factory=dict)

    @property
    def calibrated(self) -> bool:
        return self.meters_per_px is not None

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "meters_per_px": self.meters_per_px,
            "px_per_meter": None if not self.meters_per_px else 1.0 / self.meters_per_px,
            "estimated_body_height_px": round(self.body_height_px, 1),
            "batter_height_m": self.batter_height_m,
            **self.details,
        }


def build_calibration(
    image_xy: np.ndarray,
    batter_height_m: float | None = None,
    ref_line: tuple[float, float, float, float] | None = None,
    ref_length_m: float | None = None,
) -> Calibration:
    """Choose a calibration from what the user supplied (reference line wins over height)."""
    body_px, body_details = estimate_body_height_px(image_xy)

    if ref_line is not None:
        if not ref_length_m:
            raise AnalysisError("--ref-line needs --ref-length (e.g. --ref-length 34in).")
        x1, y1, x2, y2 = ref_line
        line_px = float(np.hypot(x2 - x1, y2 - y1))
        if line_px < 10:
            raise AnalysisError("Reference line is shorter than 10 px; pick points further apart.")
        mpp = ref_length_m / line_px
        details = {"reference_line_px": round(line_px, 1), "reference_length_m": ref_length_m,
                   "body_scale": body_details}
        if batter_height_m:
            implied = body_px * mpp
            details["height_check_pct_error"] = round((implied / batter_height_m - 1) * 100, 1)
        return Calibration(mpp, "reference_line", body_px, batter_height_m, details)

    if batter_height_m:
        return Calibration(batter_height_m / body_px, "batter_height", body_px, batter_height_m,
                           {"body_scale": body_details})

    log.warning("No calibration given (--height or --ref-line); distances and speeds are "
                "reported in pixels only.")
    return Calibration(None, "none", body_px, None, {"body_scale": body_details})


def pick_reference_line_interactive(frame_bgr: np.ndarray) -> tuple[float, float, float, float]:
    """Let the user click two points on a frame. Needs a display (not headless/WSL without GUI)."""
    import cv2

    points: list[tuple[int, int]] = []
    win = "Click 2 points of known distance - Enter to accept, r to reset, Esc to cancel"
    scale = min(1.0, 1280 / frame_bgr.shape[1], 800 / frame_bgr.shape[0])
    base = cv2.resize(frame_bgr, None, fx=scale, fy=scale) if scale < 1 else frame_bgr.copy()

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))

    try:
        cv2.namedWindow(win)
        cv2.setMouseCallback(win, on_mouse)
        while True:
            img = base.copy()
            for p in points:
                cv2.circle(img, p, 5, (0, 255, 255), -1)
            if len(points) == 2:
                cv2.line(img, points[0], points[1], (0, 255, 255), 2)
            cv2.imshow(win, img)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10) and len(points) == 2:
                break
            if key == ord("r"):
                points.clear()
            if key == 27:
                raise AnalysisError("Interactive calibration cancelled.")
    except cv2.error as exc:
        raise AnalysisError("No display available for interactive calibration. Use "
                            "--ref-line x1,y1,x2,y2 with pixel coordinates instead.") from exc
    finally:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    (x1, y1), (x2, y2) = points
    return x1 / scale, y1 / scale, x2 / scale, y2 / scale
