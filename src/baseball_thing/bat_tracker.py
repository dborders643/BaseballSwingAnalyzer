"""Optional bat-tip tracking extension.

MediaPipe tracks the body, not the bat. The hands midpoint is a reasonable
proxy for the knob, but bat-head speed and attack angle are better measured at
the barrel. This module follows a user-marked bat-tip region with OpenCV's
CSRT correlation tracker.

Practical limits: above roughly 40 mph the barrel smears across many pixels
per frame, even at 240 fps with a fast shutter, and the tracker will lose it.
Frames where the tracker reports failure are stored as NaN. Use a high-contrast
tip (white tape on a dark bat) and a fast shutter speed (1/1000 s or faster).
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from .errors import AnalysisError
from .video_io import iter_frames, read_frame

log = logging.getLogger(__name__)


def _create_tracker():
    for factory in (getattr(cv2, "TrackerCSRT_create", None),
                    getattr(getattr(cv2, "TrackerCSRT", None), "create", None),
                    getattr(getattr(cv2, "legacy", None), "TrackerCSRT_create", None)):
        if factory is not None:
            return factory()
    raise AnalysisError("OpenCV CSRT tracker unavailable; install opencv-contrib-python.")


def select_roi_interactive(video_path: str, frame_index: int) -> tuple[int, int, int, int]:
    """Let the user drag a box around the bat tip (needs a display)."""
    frame = read_frame(video_path, frame_index)
    try:
        roi = cv2.selectROI("Drag a box around the bat tip, then press Enter", frame, showCrosshair=True)
        cv2.destroyAllWindows()
    except cv2.error as exc:
        raise AnalysisError("No display available for ROI selection. Pass --bat-tip-roi x,y,w,h.") from exc
    if roi[2] <= 0 or roi[3] <= 0:
        raise AnalysisError("No bat-tip region selected.")
    return tuple(int(v) for v in roi)


def track_bat_tip(video_path: str, n_frames: int, init_frame: int,
                  roi: tuple[int, int, int, int], end_frame: int | None = None) -> np.ndarray:
    """Track the centre of ``roi`` from ``init_frame`` forward. Returns (N, 2) px with NaN gaps."""
    out = np.full((n_frames, 2), np.nan)
    end = n_frames if end_frame is None else min(n_frames, end_frame + 1)
    tracker = None
    lost = 0
    for i, frame in iter_frames(video_path, init_frame, end):
        if tracker is None:
            tracker = _create_tracker()
            tracker.init(frame, tuple(int(v) for v in roi))
            x, y, w, h = roi
            out[i] = (x + w / 2, y + h / 2)
            continue
        ok, box = tracker.update(frame)
        if ok:
            x, y, w, h = box
            out[i] = (x + w / 2, y + h / 2)
        else:
            lost += 1
    tracked = np.isfinite(out[init_frame:end, 0]).mean() if end > init_frame else 0
    log.info("Bat tip tracked in %.0f%% of frames %d-%d", 100 * tracked, init_frame, end - 1)
    if lost:
        log.warning("Bat-tip tracker lost the target in %d frame(s) (motion blur?).", lost)
    return out
