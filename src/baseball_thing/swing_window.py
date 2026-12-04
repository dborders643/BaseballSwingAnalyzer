"""Swing window detection: from load/stride initiation to follow-through.

Averages are only meaningful over the swing itself: idle stance frames would
drag average hand speed toward zero. The window is found automatically from
two signals that are easy to track from a single camera:

* **hand speed relative to the pelvis, while the trunk rotates**: the swing is
  where hand speed x trunk rotation speed peaks, and contact is the hand-speed
  peak right around it (peak hand speed comes a few milliseconds before contact).
  Measuring relative to the pelvis ignores whole-body motion, such as running
  out of the box or a panning camera, and requiring trunk rotation rejects
  the hands wrapping over the shoulder in the follow-through. Walking back
  from the peak to where it drops below 15% of peak gives hand-load onset;
  walking forward to below 20% (+ a short pad) gives the end of the
  follow-through.
* **lead ankle speed**: the largest lead-foot movement in the 2 s before
  contact is the stride. Its onset is stride initiation and the moment it
  settles again is **foot plant**.

The window starts at whichever of stride onset or hand-load onset comes first.
All of this can be overridden with a manual window (``--start``/``--end``)
or narrowed with a search range (``--search``) for clips with several swings.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from . import landmarks as L
from .errors import AnalysisError

log = logging.getLogger(__name__)

HAND_ONSET_FRACTION = 0.15
HAND_END_FRACTION = 0.20
ROTATION_END_FRACTION = 0.15
ANKLE_FRACTION = 0.15
STRIDE_LOOKBACK_S = 2.0
MAX_FOLLOW_THROUGH_S = 0.6
MIN_STRIDE_SPEED_HEIGHTS = 0.4  # lead-ankle peak below this (heights/s) = no real stride (e.g. no-stride hitter)
# The foot is down once the stride (ankle-to-ankle distance) has reached this share
# of its widest point. Needed because the lead ankle keeps moving after landing
# (the foot pivots and the knee braces), so its speed alone can miss the plant.
STRIDE_PLATEAU_FRACTION = 0.95
EDGE_GUARD_S = 0.05  # contact is not searched for this close to the start or end of the clip
MIN_STRIDE_WIDENING_HEIGHTS = 0.05  # the plateau rule applies only if the stride widened this much


@dataclass
class SwingWindow:
    start: int
    end: int
    contact: int | None
    foot_plant: int | None
    stride_start: int | None
    method: str
    notes: list[str] = field(default_factory=list)

    def phase(self, frame: int) -> str:
        """Swing phase label for the HUD."""
        if frame < self.start:
            return "STANCE"
        if frame > self.end:
            return "FINISH"
        if self.contact is not None and frame > self.contact:
            return "FOLLOW-THROUGH"
        if self.foot_plant is not None and frame < self.foot_plant:
            return "LOAD / STRIDE"
        return "SWING"


def _walk(sig: np.ndarray, start: int, stop: int, step: int, threshold: float) -> int:
    """From ``start`` step toward ``stop`` and return the first index where sig < threshold.

    NaN counts as 'below' (unknown), so walks end at tracking gaps. Returns the
    last index visited if the signal never drops.
    """
    i = start
    while (step < 0 and i > stop) or (step > 0 and i < stop):
        nxt = i + step
        v = sig[nxt]
        if not np.isfinite(v) or v < threshold:
            return nxt
        i = nxt
    return i


def frame_at(t: np.ndarray, seconds: float) -> int:
    """Index of the frame nearest to ``seconds`` on the real time axis ``t``."""
    i = int(np.searchsorted(t, seconds))
    if i >= len(t):
        return len(t) - 1
    if i > 0 and (seconds - t[i - 1]) <= (t[i] - seconds):
        return i - 1
    return i


def _search_range(t: np.ndarray, search: tuple[float, float] | None) -> tuple[int, int]:
    n = len(t)
    if search is None:
        return 0, n - 1
    a = max(0, frame_at(t, search[0]))
    b = min(n - 1, frame_at(t, search[1]))
    if b <= a:
        raise AnalysisError("Swing search range is empty.")
    return a, b


def _normalized(x: np.ndarray, lo: int, hi: int) -> np.ndarray:
    peak = np.nanmax(x[lo:hi + 1]) if np.isfinite(x[lo:hi + 1]).any() else np.nan
    return x / peak if peak and np.isfinite(peak) else np.full_like(x, np.nan)


def find_contact(kin, lo: int, hi: int) -> int:
    """Estimated contact frame in [lo, hi].

    Hands also move fast in the follow-through, as they wrap over the shoulder,
    and when the batter runs. A real swing needs fast hands *while the trunk is
    rotating*. So:
      1. locate the swing at the peak of (relative hand speed x trunk rotation speed);
      2. refine to the peak relative hand speed in a short span around it
         (peak hand speed comes just before ball contact).
    Without usable rotation data it falls back to hand speed alone.
    """
    hands = kin.hands_rel_speed
    # Contact is never in the clip's first or last moments (a load and a follow-through
    # have to fit around it), and that is exactly where smoothed derivatives are least
    # reliable, so a spike there must not win.
    margin = max(1, int(round(EDGE_GUARD_S * kin.fps)))
    if min(hi, kin.n - 1 - margin) - max(lo, margin) >= 2:
        lo, hi = max(lo, margin), min(hi, kin.n - 1 - margin)
    if not np.isfinite(hands[lo:hi + 1]).any():
        raise AnalysisError("Wrists were not tracked in the swing region; cannot find the swing.")
    rot = _normalized(np.abs(kin.torso_ang_vel), lo, hi)
    rot = np.where(np.isfinite(rot), rot, 0.5)  # unknown rotation: neutral weight
    score = (_normalized(hands, lo, hi) * rot)[lo:hi + 1]
    if not np.isfinite(score).any():
        return lo + int(np.nanargmax(hands[lo:hi + 1]))
    swing = lo + int(np.nanargmax(score))
    a = max(lo, swing - int(round(0.05 * kin.fps)))
    b = min(hi, swing + int(round(0.10 * kin.fps)))
    return a + int(np.nanargmax(hands[a:b + 1]))


# --------------------------------------------------------------------------- #
# Handedness
# --------------------------------------------------------------------------- #

def _horizontal(v: np.ndarray) -> np.ndarray:
    """Keep the x and z (horizontal) components of world vectors."""
    return v[..., [0, 2]]


def infer_lead_side(kin, search=None) -> tuple[str, str]:
    """Infer the lead side ('left' or 'right'). Returns (side, explanation).

    Three cues, in order of reliability, all from 3D world landmarks so they
    work from any camera angle:

      1. Swing direction: during the swing the hands sweep toward the lead
         foot. Compare the hand movement (relative to the pelvis) over the 0.2 s
         before contact with the stance right-ankle -> left-ankle direction.
      2. Stride: the lead foot moves more than the back foot before contact.
      3. Stance: the hands are set nearer the trail shoulder.
    """
    fps, w = kin.fps, kin.world
    lo, hi = _search_range(kin.t, search)
    contact = find_contact(kin, lo, hi)
    a = max(lo, contact - int(STRIDE_LOOKBACK_S * fps))
    stance = slice(a, max(a + 3, contact - int(0.4 * fps)))
    votes: list[tuple[str, float, str]] = []  # (side, strength 0-1, description)

    with np.errstate(all="ignore"):
        # 1. swing direction
        foot_dir = np.nanmedian(_horizontal(w[stance, L.LEFT_ANKLE] - w[stance, L.RIGHT_ANKLE]), axis=0)
        hands = _horizontal(np.nanmean(w[:, [L.LEFT_WRIST, L.RIGHT_WRIST]], axis=1))
        # Hand travel from ~0.2 s before contact to just after it, using the first and
        # last frames with tracked wrists (blur often blanks the frames right at contact).
        b = max(lo, contact - int(round(0.2 * fps)))
        e = min(kin.n - 1, contact + max(2, int(round(0.05 * fps))))
        valid = [i for i in range(b, e + 1) if np.isfinite(hands[i]).all()]
        sweep = hands[valid[-1]] - hands[valid[0]] if len(valid) >= 2 else np.array([np.nan, np.nan])
        if np.isfinite(foot_dir).all() and np.isfinite(sweep).all() and np.linalg.norm(foot_dir) > 0.05:
            cos = float(np.dot(sweep, foot_dir) / (np.linalg.norm(sweep) * np.linalg.norm(foot_dir) + 1e-9))
            # Double weight: the most direct and view-independent cue.
            votes.append(("left" if cos > 0 else "right", 2 * abs(cos),
                          f"hands swept toward the {'left' if cos > 0 else 'right'} foot (cos {cos:+.2f})"))

        # 2. stride
        lmax = np.nanmax(np.r_[kin.lead_ankle_speed[a:contact + 1], 0])   # kin computed with lead='left'
        rmax = np.nanmax(np.r_[kin.trail_ankle_speed[a:contact + 1], 0])
        ratio = max(lmax, rmax) / max(min(lmax, rmax), 1e-9)
        if ratio >= 1.5:
            side = "left" if lmax > rmax else "right"
            votes.append((side, min(1.0, (ratio - 1) / 2), f"{side} ankle strided {ratio:.1f}x more"))

        # 3. hands set near the trail shoulder
        hs = np.nanmean(w[stance][:, [L.LEFT_WRIST, L.RIGHT_WRIST]], axis=1)
        dl = np.nanmedian(np.linalg.norm(hs - w[stance, L.LEFT_SHOULDER], axis=1))
        dr = np.nanmedian(np.linalg.norm(hs - w[stance, L.RIGHT_SHOULDER], axis=1))
        if np.isfinite(dl) and np.isfinite(dr):
            r = max(dl, dr) / max(min(dl, dr), 1e-9)
            if r >= 1.15:
                side = "left" if dr < dl else "right"  # lead is opposite the nearer (trail) shoulder
                votes.append((side, min(1.0, (r - 1) / 1.0), f"hands set {r:.1f}x nearer the "
                                                              f"{L.other_side(side)} shoulder"))

    if not votes:
        return "left", "lead side unknown (no usable cues), assuming bats R - pass --bats R or --bats L"
    score = sum(s if side == "left" else -s for side, s, _ in votes)
    side = "left" if score >= 0 else "right"
    agree = all(v[0] == side for v in votes)
    msg = (f"lead side auto-detected as {side} (bats {'R' if side == 'left' else 'L'}): "
           + "; ".join(d for _, _, d in votes))
    if abs(score) < 0.3 or not agree:
        msg += " - LOW CONFIDENCE, pass --bats R or --bats L"
    return side, msg


# --------------------------------------------------------------------------- #
# Window
# --------------------------------------------------------------------------- #

def _foot_plant(lead_ankle_speed: np.ndarray, stride_px: np.ndarray, contact: int, lo: int, fps: float,
                height_px: float) -> tuple[int | None, int | None, str | None]:
    """Locate (stride_start, foot_plant) from the lead-ankle speed and stride length before contact."""
    a = max(lo, contact - int(STRIDE_LOOKBACK_S * fps))
    seg = lead_ankle_speed[a:contact + 1]
    if not np.isfinite(seg).any():
        return None, None, "lead ankle not tracked before contact; foot plant unknown"
    k = a + int(np.nanargmax(seg))
    peak = lead_ankle_speed[k]
    if peak < MIN_STRIDE_SPEED_HEIGHTS * height_px:
        return None, None, "no distinct stride detected (minimal lead-foot movement)"
    thr = ANKLE_FRACTION * peak
    stride_start = _walk(lead_ankle_speed, k, a, -1, thr)
    plant = _walk(lead_ankle_speed, k, contact, +1, thr)
    seg = stride_px[stride_start:contact + 1]
    if np.isfinite(seg).any() and np.isfinite(stride_px[stride_start]):
        widest = np.nanmax(seg)
        if widest - stride_px[stride_start] >= MIN_STRIDE_WIDENING_HEIGHTS * height_px:
            reached = np.flatnonzero(seg >= STRIDE_PLATEAU_FRACTION * widest)
            if len(reached):
                plant = min(plant, stride_start + int(reached[0]))
    return stride_start, plant, None


def _finish(kin, start: int, contact: int, hi: int, peak: float) -> int:
    """End of the follow-through: when trunk rotation has died down after contact.

    Hand speed is a poor end marker because the hands keep whipping over the
    shoulder after the swing is done; the trunk, by contrast, decelerates
    sharply. Falls back to hand speed when rotation is unavailable.
    """
    fps = kin.fps
    rot = np.abs(kin.torso_ang_vel)
    rot_peak = np.nanmax(rot[start:contact + 1]) if np.isfinite(rot[start:contact + 1]).any() else np.nan
    if np.isfinite(rot_peak) and rot_peak > 0:
        end = _walk(rot, contact, hi, +1, ROTATION_END_FRACTION * rot_peak)
    else:
        end = _walk(kin.hands_rel_speed, contact, hi, +1, HAND_END_FRACTION * peak)
    return min(hi, end + int(round(0.1 * fps)), contact + int(round(MAX_FOLLOW_THROUGH_S * fps)))


def detect_swing_window(kin, body_height_px: float, search: tuple[float, float] | None = None) -> SwingWindow:
    """Automatic window from the kinematics (see module docstring)."""
    fps, n = kin.fps, kin.n
    lo, hi = _search_range(kin.t, search)
    s = kin.hands_rel_speed
    contact = find_contact(kin, lo, hi)
    peak = s[contact]
    notes = []

    hand_start = _walk(s, contact, lo, -1, HAND_ONSET_FRACTION * peak)
    stride_start, plant, why = _foot_plant(kin.lead_ankle_speed, kin.stride_px, contact, lo, fps, body_height_px)
    if why:
        notes.append(why)
    start = hand_start if stride_start is None else min(hand_start, stride_start)
    start = max(lo, start - int(round(0.1 * fps)))
    end = _finish(kin, start, contact, hi, peak)

    if contact - start < 3 or end - contact < 2:
        notes.append("swing window is very short; check frame rate and tracking quality")
    if (contact - lo) < 0.1 * fps or (hi - contact) < 0.1 * fps:
        notes.append("peak hand speed is at the edge of the clip; the swing may be cut off")
    return SwingWindow(start, end, contact, plant, stride_start, "auto", notes)


def manual_swing_window(kin, start_frame: int, end_frame: int, body_height_px: float) -> SwingWindow:
    """User-trimmed window; contact and foot plant are still located inside it."""
    n = kin.n
    start, end = max(0, start_frame), min(n - 1, end_frame)
    if end - start < 3:
        raise AnalysisError(f"Manual swing window [{start_frame}, {end_frame}] is too short "
                            f"(clip has {n} frames).")
    contact = find_contact(kin, start, end)
    stride_start, plant, why = _foot_plant(kin.lead_ankle_speed, kin.stride_px, contact, start, kin.fps,
                                          body_height_px)
    return SwingWindow(start, end, contact, plant, stride_start, "manual", [why] if why else [])
