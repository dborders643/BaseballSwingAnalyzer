"""Annotated output video: skeleton overlay, bat-path trail and live HUD."""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from . import landmarks as L
from .calibration import MPS_TO_MPH, Calibration
from .pose_tracker import POSE_CONNECTIONS, PoseTrack
from .video_io import iter_frames

log = logging.getLogger(__name__)

# BGR colours (categorical slots from the chart palette, so video and charts match).
LEAD = (48, 114, 244)      # orange  #f47230
TRAIL = (224, 125, 37)     # blue    #257de0
CENTER = (210, 210, 210)
HANDS_TRAIL = (148, 184, 0)  # aqua  #00b894
TIP_TRAIL = (0, 166, 242)    # yellow #f2a600
WHITE = (255, 255, 255)
MUTED = (175, 175, 175)
PHASE_COLORS = {"STANCE": (120, 120, 120), "LOAD / STRIDE": (0, 166, 242), "SWING": (48, 114, 244),
                "FOLLOW-THROUGH": (148, 184, 0), "FINISH": (120, 120, 120)}

# MediaPipe landmark indices on the person's left / right side (the rest are midline).
_LEFT = {1, 2, 3, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31}
_RIGHT = {4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32}


def _side_color(idx: int, lead_side: str) -> tuple[int, int, int]:
    if idx in _LEFT:
        return LEAD if lead_side == "left" else TRAIL
    if idx in _RIGHT:
        return LEAD if lead_side == "right" else TRAIL
    return CENTER


class _SpeedFormatter:
    def __init__(self, calib: Calibration, units: str):
        self.mpp, self.units = calib.meters_per_px, units

    def __call__(self, px_s: float) -> str:
        if not np.isfinite(px_s):
            return "--"
        if self.mpp is None:
            return f"{px_s:,.0f} px/s"
        ms = px_s * self.mpp
        return f"{ms * MPS_TO_MPH:.1f} mph" if self.units == "imperial" else f"{ms:.2f} m/s"


def _text(img, s, org, scale, color=WHITE, thick=1, outline=True):
    """Text; ``outline`` adds a dark halo for legibility over video (not needed on the HUD panel)."""
    if outline:
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _draw_skeleton(img, xy, conf, threshold, lead_side, k):
    pts = {}
    for i in range(L.NUM_LANDMARKS):
        if conf[i] >= threshold and np.isfinite(xy[i]).all():
            pts[i] = (int(round(xy[i, 0])), int(round(xy[i, 1])))
    for a, b in POSE_CONNECTIONS:
        if a in pts and b in pts:
            same_side = (a in _LEFT and b in _LEFT) or (a in _RIGHT and b in _RIGHT)
            color = _side_color(a, lead_side) if same_side else CENTER
            cv2.line(img, pts[a], pts[b], color, max(2, int(3 * k)), cv2.LINE_AA)
    for i, p in pts.items():
        if i > 10 or i == 0:  # skip the small face points except the nose
            cv2.circle(img, p, max(3, int(4 * k)), _side_color(i, lead_side), -1, cv2.LINE_AA)
            cv2.circle(img, p, max(3, int(4 * k)), (30, 30, 30), 1, cv2.LINE_AA)


def _draw_trail(img, path: np.ndarray, i: int, start: int, trail_len: int, color, k):
    """Full swing path faintly, plus a bright fading trail over the last ``trail_len`` frames."""
    if i <= start:
        return
    full = path[start:i + 1]
    good = np.isfinite(full).all(axis=1)
    if good.sum() >= 2:
        overlay = img.copy()
        pts = full[good].round().astype(np.int32)
        cv2.polylines(overlay, [pts], False, color, max(1, int(2 * k)), cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.45, img, 0.55, 0, dst=img)
    a = max(start, i - trail_len)
    for j in range(a + 1, i + 1):
        p0, p1 = path[j - 1], path[j]
        if np.isfinite(p0).all() and np.isfinite(p1).all():
            frac = (j - a) / max(i - a, 1)
            cv2.line(img, tuple(p0.round().astype(int)), tuple(p1.round().astype(int)),
                     color, max(2, int((2 + 5 * frac) * k)), cv2.LINE_AA)
    if np.isfinite(path[i]).all():
        cv2.circle(img, tuple(path[i].round().astype(int)), max(4, int(7 * k)), color, -1, cv2.LINE_AA)


def _draw_hud(img, i, kin, window, fmt, k, peak_speed, peak_sep):
    h, w = img.shape[:2]
    pw, ph = int(380 * k), int(210 * k)
    x0, y0 = int(16 * k), int(16 * k)
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + pw, y0 + ph), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.62, img, 0.38, 0, dst=img)

    phase = window.phase(i)
    lx, ly = x0 + int(14 * k), y0 + int(30 * k)
    _text(img, f"t {kin.t[i]:6.3f} s   frame {i}", (lx, ly), 0.55 * k, MUTED, outline=False)
    chip_w = int(cv2.getTextSize(phase, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, 1)[0][0] + 16 * k)
    cx = x0 + pw - chip_w - int(12 * k)
    cv2.rectangle(img, (cx, ly - int(17 * k)), (cx + chip_w, ly + int(6 * k)), PHASE_COLORS[phase], -1)
    cv2.putText(img, phase, (cx + int(8 * k), ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, (20, 20, 20),
                max(1, int(k)), cv2.LINE_AA)

    # Hand speed with a bar relative to the swing's peak.
    sp = kin.hands_speed[i]
    _text(img, "HAND SPEED", (lx, ly + int(38 * k)), 0.5 * k, MUTED, outline=False)
    _text(img, fmt(sp), (lx, ly + int(72 * k)), 1.0 * k, WHITE, max(2, int(2 * k)), outline=False)
    _text(img, f"peak {fmt(peak_speed)}", (lx + int(200 * k), ly + int(72 * k)), 0.5 * k, MUTED,
          outline=False)
    bx0, by0, bw, bh = lx, ly + int(82 * k), pw - int(28 * k), int(8 * k)
    cv2.rectangle(img, (bx0, by0), (bx0 + bw, by0 + bh), (70, 70, 70), -1)
    if np.isfinite(sp) and peak_speed and np.isfinite(peak_speed):
        frac = float(np.clip(sp / peak_speed, 0, 1))
        cv2.rectangle(img, (bx0, by0), (bx0 + int(bw * frac), by0 + bh), HANDS_TRAIL, -1)

    sep = kin.separation[i]
    _text(img, "HIP-SHOULDER SEPARATION", (lx, ly + int(118 * k)), 0.5 * k, MUTED, outline=False)
    _text(img, "--" if not np.isfinite(sep) else f"{sep:4.1f} deg", (lx, ly + int(152 * k)),
          1.0 * k, WHITE, max(2, int(2 * k)), outline=False)
    if peak_sep is not None:
        _text(img, f"peak {peak_sep:.1f} deg", (lx + int(200 * k), ly + int(152 * k)), 0.5 * k, MUTED,
              outline=False)

    # Brief banner at key events.
    span = max(2, int(0.12 * kin.fps))
    for name, fr in (("FOOT PLANT", window.foot_plant), ("CONTACT (est.)", window.contact)):
        if fr is not None and 0 <= i - fr < span:
            size = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * k, 2)[0]
            _text(img, name, ((w - size[0]) // 2, h - int(40 * k)), 1.1 * k, WHITE, max(2, int(2 * k)))


def _legend(img, lead_side, has_tip, k):
    h = img.shape[0]
    items = [("lead side", LEAD), ("trail side", TRAIL), ("hand path", HANDS_TRAIL)]
    if has_tip:
        items.append(("bat tip", TIP_TRAIL))
    x, y = int(16 * k), h - int(20 * k)
    for label, color in items:
        cv2.rectangle(img, (x, y - int(12 * k)), (x + int(14 * k), y + int(2 * k)), color, -1)
        _text(img, label, (x + int(20 * k), y), 0.48 * k, WHITE)
        x += int((30 + 9 * len(label)) * k)


def render_annotated_video(
    video_path: str, out_path: str | Path, track: PoseTrack, kin, window, metrics: dict,
    calib: Calibration, *, units: str = "imperial", visibility_threshold: float = 0.5,
    trail_seconds: float = 0.25, transcode: bool = True, show_progress: bool = True,
) -> Path:
    out_path = Path(out_path)
    w, h, fps = track.width, track.height, track.fps
    k = max(h, w * 9 / 16) / 720.0  # UI scale relative to 720p
    fmt = _SpeedFormatter(calib, units)
    trail_len = max(4, int(trail_seconds * fps))
    conf = track.confidence()
    peak_speed = np.nanmax(kin.hands_speed[window.start:window.end + 1])
    peak_sep = metrics["hip_shoulder_separation"]["peak_deg"]
    path_start = window.foot_plant if window.foot_plant is not None else window.start

    raw_path = out_path.with_suffix(".raw.mp4") if transcode and shutil.which("ffmpeg") else out_path
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {raw_path}")
    try:
        for i, frame in iter_frames(video_path):
            if i >= track.n_frames:
                break
            if track.detected[i]:
                _draw_skeleton(frame, track.image_xy[i], conf[i], visibility_threshold, kin.lead_side, k)
            _draw_trail(frame, kin.hands, i, path_start, trail_len, HANDS_TRAIL, k)
            if kin.bat_tip is not None:
                _draw_trail(frame, kin.bat_tip, i, path_start, trail_len, TIP_TRAIL, k)
            _draw_hud(frame, i, kin, window, fmt, k, peak_speed, peak_sep)
            _legend(frame, kin.lead_side, kin.bat_tip is not None, k)
            writer.write(frame)
            if show_progress and (i % 15 == 0 or i == track.n_frames - 1):
                print(f"\r  rendering frame {i + 1}/{track.n_frames}", end="", file=sys.stderr, flush=True)
    finally:
        writer.release()
        if show_progress:
            print(file=sys.stderr)

    if raw_path != out_path:
        # mp4v is not playable in most browsers; re-encode to H.264 when ffmpeg is present.
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(raw_path), "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out_path)]
        try:
            subprocess.run(cmd, check=True)
            raw_path.unlink(missing_ok=True)
        except (subprocess.CalledProcessError, OSError) as exc:
            log.warning("ffmpeg re-encode failed (%s); keeping the mp4v file.", exc)
            raw_path.replace(out_path)
    return out_path
