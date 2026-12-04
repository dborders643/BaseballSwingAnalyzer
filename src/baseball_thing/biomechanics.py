"""Swing kinematics: time series and summary metrics.

Two stages:

* ``compute_kinematics`` turns the raw ``PoseTrack`` into smoothed per-frame
  signals: hand positions and speeds, head position, stride width, and
  hip / shoulder / torso rotation angles and angular velocities.
* ``summarize`` reduces those signals over the swing window to the reported
  metrics: averages and peaks for velocities, maxima for distances.

Coordinate conventions
----------------------
Image coordinates are pixels with +x right and +y **down**. Linear speeds and
distances are measured in the image plane, then scaled to real units by
``Calibration.meters_per_px``.

Rotation angles come from MediaPipe *world* landmarks (metres, 3D,
hip-centred), which estimate depth. A hip or shoulder "yaw" is the heading
of the left-to-right joint vector projected onto the horizontal (x-z)
plane. That is axial rotation about a vertical axis, as motion-capture
systems report pelvis and thorax rotation. Monocular depth is the
least reliable part of the estimate (see README limitations). ``rotation_source="2d"``
instead uses the in-image angle of the joint line, which is only meaningful
when filming from directly overhead.

* **hips**: pelvis line (left hip -> right hip)
* **shoulders**: shoulder line (left shoulder -> right shoulder)
* **torso**: the trunk as a whole. It is the heading of the normal to the
  plane spanned by the spine (mid-hip -> mid-shoulder) and the mean of the
  hip and shoulder lines, so it sits between the pelvis and the thorax and
  follows trunk tilt.
* **separation (X-factor)**: |shoulder yaw - hip yaw|, wrapped to [0, 180].
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from . import landmarks as L
from . import signal_processing as sp
from .calibration import M_TO_IN, MPS_TO_MPH, Calibration
from .pose_tracker import PoseTrack

log = logging.getLogger(__name__)

# Hand speeds above this many body-heights per second are tracking glitches
# (≈ 20+ m/s, roughly twice an elite hitter's peak hand speed).
MAX_PLAUSIBLE_HAND_SPEED_HEIGHTS = 11.0
# Rotation angles rely on monocular depth (z), which is noisier than image x/y,
# so they get a proportionally longer smoothing window.
ROTATION_SMOOTH_FACTOR = 1.4


@dataclass
class Kinematics:
    """Smoothed per-frame signals. Every array has length N (frames)."""

    fps: float
    t: np.ndarray
    lead_side: str
    rotation_source: str
    # positions (px, smoothed) and speeds (px/s)
    lead_wrist: np.ndarray
    trail_wrist: np.ndarray
    hands: np.ndarray          # wrist midpoint - proxy for the bat knob / hand path
    hands_vel: np.ndarray      # (N, 2) px/s
    lead_wrist_speed: np.ndarray
    trail_wrist_speed: np.ndarray
    hands_speed: np.ndarray
    hands_rel_speed: np.ndarray  # hands relative to pelvis (swing detection signal)
    head: np.ndarray
    lead_ankle: np.ndarray
    trail_ankle: np.ndarray
    lead_ankle_speed: np.ndarray
    trail_ankle_speed: np.ndarray
    stride_px: np.ndarray
    # rotations (deg, unwrapped) and angular velocities (deg/s)
    hip_angle: np.ndarray
    shoulder_angle: np.ndarray
    torso_angle: np.ndarray
    hip_ang_vel: np.ndarray
    shoulder_ang_vel: np.ndarray
    torso_ang_vel: np.ndarray
    separation: np.ndarray     # |shoulder - hip| in [0, 180]
    world: np.ndarray          # (N, 33, 3) gap-filled world landmarks (m, hip-centred)
    # optional bat-tip track
    bat_tip: np.ndarray | None = None
    bat_tip_vel: np.ndarray | None = None
    bat_tip_speed: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.t)


# --------------------------------------------------------------------------- #
# Stage 1: time series
# --------------------------------------------------------------------------- #

def _yaw_deg(vec: np.ndarray) -> np.ndarray:
    """Heading (deg) of 3D vectors projected onto the horizontal x-z plane."""
    return np.degrees(np.arctan2(vec[:, 2], vec[:, 0]))


def _image_angle_deg(vec: np.ndarray) -> np.ndarray:
    """In-image angle (deg) of 2D vectors, y flipped so counter-clockwise is positive."""
    return np.degrees(np.arctan2(-vec[:, 1], vec[:, 0]))


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _hands_signal(lw: np.ndarray, rw: np.ndarray, lv: np.ndarray, rv: np.ndarray):
    """Hands (bat-grip) position and velocity from the two wrists.

    Both hands hold the bat, so when one wrist is occluded (common for the
    far-side wrist at contact) the visible one still carries the motion.
    Velocity: mean of whichever wrist velocities exist. Position: the wrist
    midpoint, or the visible wrist shifted by the last known wrist-to-midpoint
    offset, so the path does not jump when a wrist drops out.
    """
    with np.errstate(all="ignore"):
        vel = np.nanmean(np.stack([lv, rv]), axis=0)
    pos = (lw + rw) / 2
    off_l = off_r = np.zeros(2)
    for i in range(len(pos)):
        lok, rok = np.isfinite(lw[i]).all(), np.isfinite(rw[i]).all()
        if lok and rok:
            off_l, off_r = pos[i] - lw[i], pos[i] - rw[i]
        elif lok:
            pos[i] = lw[i] + off_l
        elif rok:
            pos[i] = rw[i] + off_r
    return pos, vel


# Both hands hold the bat, so the wrists stay about a grip apart. How far apart they
# look depends on the camera angle, so the limit is set per clip: this many times the
# typical spacing in frames where both wrists are seen clearly (never below the floor).
WRIST_SPLIT_FACTOR = 2.0
WRIST_SPLIT_FLOOR_HEIGHTS = 0.12
WRIST_CLEAR_CONFIDENCE = 0.8


def _reject_split_wrists(xy: np.ndarray, world: np.ndarray, conf: np.ndarray, body_height_px: float) -> int:
    """Blank (in place) a less-confident wrist placed implausibly far from the other one.

    Near contact, motion blur often makes MediaPipe put one wrist on the shoulder or
    helmet while the other is right; the confidence of the wrong one can still pass
    the visibility threshold. Returns the number of frames changed.
    """
    lw, rw = L.LEFT_WRIST, L.RIGHT_WRIST
    d = np.linalg.norm(xy[:, lw] - xy[:, rw], axis=1) / body_height_px
    clear = np.isfinite(d) & (conf[:, lw] >= WRIST_CLEAR_CONFIDENCE) & (conf[:, rw] >= WRIST_CLEAR_CONFIDENCE)
    if clear.sum() < 5:
        return 0
    limit = max(WRIST_SPLIT_FACTOR * float(np.median(d[clear])), WRIST_SPLIT_FLOOR_HEIGHTS)
    changed = 0
    for i in np.flatnonzero(np.isfinite(d) & (d > limit)):
        weak = lw if conf[i, lw] < conf[i, rw] else rw
        if conf[i, weak] < WRIST_CLEAR_CONFIDENCE:  # two clear wrists apart = a real one-hand release
            xy[i, weak] = np.nan
            world[i, weak] = np.nan
            changed += 1
    return changed


def compute_kinematics(
    track: PoseTrack,
    lead_side: str,
    *,
    body_height_px: float,
    visibility_threshold: float = 0.5,
    smooth_seconds: float = 0.09,
    max_gap_seconds: float = 0.1,
    rotation_source: str = "3d",
    bat_tip_xy: np.ndarray | None = None,
) -> Kinematics:
    fps = track.fps
    n = track.n_frames
    t = track.t
    # Uneven frame spacing (variable frame rate): derivatives use the real timestamps.
    t_var = t if (track.timing is not None and track.timing.variable) else None
    window = sp.savgol_window(fps, smooth_seconds)
    max_gap = max(2, int(round(max_gap_seconds * fps)))
    warnings: list[str] = []

    # Occluded / low-confidence landmarks -> NaN. Repeated (duplicate) frames carry
    # no new information, so they become gaps too. Then bridge short dropouts.
    xy_raw = track.masked_image_xy(visibility_threshold)
    world_raw = track.masked_world_xyz(visibility_threshold)
    dup = track.duplicate
    if dup.any():
        xy_raw[dup] = np.nan
        world_raw[dup] = np.nan
        longest = max((e - s for s, e in sp.nan_runs(dup)), default=0)
        max_gap = max(max_gap, longest + 1)
    split = _reject_split_wrists(xy_raw, world_raw, track.confidence(), body_height_px)
    if split:
        warnings.append(f"In {split} frame(s) one wrist was placed far from the other hand on the bat "
                        "(motion blur); that wrist was ignored there.")
    xy = sp.fill_gaps_nd(xy_raw, max_gap)
    world = sp.fill_gaps_nd(world_raw, max_gap)
    xy_s = sp.smooth(xy, fps, window)
    vel = sp.derivative(xy, fps, window, t_var)

    trail_side = L.other_side(lead_side)
    li = {j: L.side_index(lead_side, j) for j in ("wrist", "ankle")}
    ti = {j: L.side_index(trail_side, j) for j in ("wrist", "ankle")}

    def speed(idx: int) -> np.ndarray:
        return np.linalg.norm(vel[:, idx], axis=1)

    lead_wrist_speed, trail_wrist_speed = speed(li["wrist"]), speed(ti["wrist"])
    hands, hands_vel = _hands_signal(xy_s[:, L.LEFT_WRIST], xy_s[:, L.RIGHT_WRIST],
                                     vel[:, L.LEFT_WRIST], vel[:, L.RIGHT_WRIST])
    hands_speed = np.linalg.norm(hands_vel, axis=1)

    # Reject physically impossible spikes (identity swaps, left/right flips).
    limit = MAX_PLAUSIBLE_HAND_SPEED_HEIGHTS * body_height_px
    for arr in (lead_wrist_speed, trail_wrist_speed, hands_speed):
        bad = arr > limit
        if bad.any():
            warnings.append(f"{int(bad.sum())} frame(s) with implausible hand speed were discarded "
                            "(likely a tracking glitch).")
            arr[bad] = np.nan
    hands_vel[np.isnan(hands_speed)] = np.nan
    # Hand speed relative to the pelvis: removes whole-body translation (running out
    # of the box, drift) and camera panning. Used to *find* the swing, not reported.
    pelvis_vel = (vel[:, L.LEFT_HIP] + vel[:, L.RIGHT_HIP]) / 2
    hands_rel_speed = np.linalg.norm(hands_vel - pelvis_vel, axis=1)
    hands_rel_speed[hands_rel_speed > limit] = np.nan

    # Head: mean of nose and both ears (whichever are visible), smoothed.
    with np.errstate(all="ignore"):
        head_raw = np.nanmean(xy[:, [L.NOSE, L.LEFT_EAR, L.RIGHT_EAR]], axis=1)
    head = sp.smooth(head_raw, fps, window)

    stride_px = np.linalg.norm(xy_s[:, li["ankle"]] - xy_s[:, ti["ankle"]], axis=1)

    # Rotation angles.
    if rotation_source == "3d":
        src = world
        hip_vec = src[:, L.RIGHT_HIP] - src[:, L.LEFT_HIP]
        sh_vec = src[:, L.RIGHT_SHOULDER] - src[:, L.LEFT_SHOULDER]
        spine = (src[:, [L.LEFT_SHOULDER, L.RIGHT_SHOULDER]].mean(axis=1)
                 - src[:, [L.LEFT_HIP, L.RIGHT_HIP]].mean(axis=1))
        across = _normalize(hip_vec) + _normalize(sh_vec)
        torso_normal = np.cross(across, spine)
        hip_raw, sh_raw = _yaw_deg(hip_vec), _yaw_deg(sh_vec)
        torso_raw = _yaw_deg(torso_normal)
    else:
        hip_vec = xy[:, L.RIGHT_HIP] - xy[:, L.LEFT_HIP]
        sh_vec = xy[:, L.RIGHT_SHOULDER] - xy[:, L.LEFT_SHOULDER]
        hip_raw, sh_raw = _image_angle_deg(hip_vec), _image_angle_deg(sh_vec)
        torso_raw = _image_angle_deg(_normalize(hip_vec) + _normalize(sh_vec))

    angles = {}
    rot_window = sp.savgol_window(fps, smooth_seconds * ROTATION_SMOOTH_FACTOR)
    for name, raw in (("hip", hip_raw), ("shoulder", sh_raw), ("torso", torso_raw)):
        unwrapped = sp.unwrap_deg(raw)
        angles[name] = (sp.smooth(unwrapped, fps, rot_window), sp.derivative(unwrapped, fps, rot_window, t_var))
    separation = np.abs(sp.wrap_deg(angles["shoulder"][0] - angles["hip"][0]))

    tip = tip_vel = tip_speed = None
    if bat_tip_xy is not None:
        tip_filled = sp.fill_gaps_nd(bat_tip_xy, max_gap)
        tip = sp.smooth(tip_filled, fps, window)
        tip_vel = sp.derivative(tip_filled, fps, window, t_var)
        tip_speed = np.linalg.norm(tip_vel, axis=1)

    return Kinematics(
        fps=fps, t=t, lead_side=lead_side, rotation_source=rotation_source,
        lead_wrist=xy_s[:, li["wrist"]], trail_wrist=xy_s[:, ti["wrist"]],
        hands=hands, hands_vel=hands_vel,
        lead_wrist_speed=lead_wrist_speed, trail_wrist_speed=trail_wrist_speed, hands_speed=hands_speed,
        hands_rel_speed=hands_rel_speed,
        head=head, lead_ankle=xy_s[:, li["ankle"]], trail_ankle=xy_s[:, ti["ankle"]],
        lead_ankle_speed=speed(li["ankle"]), trail_ankle_speed=speed(ti["ankle"]), stride_px=stride_px,
        hip_angle=angles["hip"][0], shoulder_angle=angles["shoulder"][0], torso_angle=angles["torso"][0],
        hip_ang_vel=angles["hip"][1], shoulder_ang_vel=angles["shoulder"][1],
        torso_ang_vel=angles["torso"][1], separation=separation, world=world,
        bat_tip=tip, bat_tip_vel=tip_vel, bat_tip_speed=tip_speed, warnings=warnings,
    )


# --------------------------------------------------------------------------- #
# Stage 2: summary metrics over the swing window
# --------------------------------------------------------------------------- #

def _f(x) -> float | None:
    """Float or None (for NaN), rounded for readable output."""
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else round(x, 4)


class _Units:
    """Converts pixel quantities to SI / US units when calibration is available."""

    def __init__(self, calib: Calibration):
        self.mpp = calib.meters_per_px

    def distance(self, px) -> dict:
        m = None if (self.mpp is None or px is None) else px * self.mpp
        return {"px": _f(px), "cm": _f(None if m is None else m * 100),
                "in": _f(None if m is None else m * M_TO_IN)}

    def speed(self, px_s) -> dict:
        ms = None if (self.mpp is None or px_s is None) else px_s * self.mpp
        return {"px_s": _f(px_s), "m_s": _f(ms), "mph": _f(None if ms is None else ms * MPS_TO_MPH)}


# Peaks are taken from the swing start to this long after contact. The swing's fastest
# moments are at and just after contact; later in the follow-through the wrists are
# often blurred or hidden behind the body, so speed spikes there are mostly tracking noise.
PEAK_AFTER_CONTACT_S = 0.1


def _window_stats(sig: np.ndarray, s: int, e: int, t: np.ndarray,
                  peak_end: int | None = None) -> tuple[float | None, float | None, int | None]:
    """(mean over [s, e], max over [s, peak_end], frame of max) of a non-negative signal."""
    seg = sig[s:e + 1]
    if not np.isfinite(seg).any():
        return None, None, None
    pseg = sig[s:(e if peak_end is None else min(e, peak_end)) + 1]
    if not np.isfinite(pseg).any():
        pseg = seg
    k = int(np.nanargmax(pseg))
    return float(np.nanmean(seg)), float(pseg[k]), s + k


def _event(frame: int | None, t: np.ndarray) -> dict | None:
    return None if frame is None else {"frame": int(frame), "time_s": _f(t[frame])}


def _attack_angle(vel: np.ndarray, frame: int) -> float | None:
    """Angle of the path velocity above horizontal at ``frame`` (± 1 frame mean). + = upward."""
    v = np.nanmean(vel[max(frame - 1, 0):frame + 2], axis=0)
    if not np.isfinite(v).all() or np.hypot(*v) == 0:
        return None
    return float(np.degrees(np.arctan2(-v[1], abs(v[0]))))


def _path_metrics(path: np.ndarray, vel: np.ndarray, s: int, e: int, contact: int, units: _Units) -> dict:
    seg = path[s:e + 1]
    seg = seg[np.isfinite(seg).all(axis=1)]
    if len(seg) < 2:
        return {"arc_length": units.distance(None), "max_displacement": units.distance(None),
                "attack_angle_deg": None}
    arc = float(np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=1)))
    chord = float(np.max(np.linalg.norm(seg - seg[0], axis=1)))
    return {"arc_length": units.distance(arc), "max_displacement": units.distance(chord),
            "attack_angle_deg": _f(_attack_angle(vel, contact))}


def summarize(kin: Kinematics, window, calib: Calibration) -> dict:
    """Reduce kinematics to the metrics report over ``window`` (a ``SwingWindow``)."""
    t, s, e = kin.t, window.start, window.end
    units = _Units(calib)
    contact = window.contact
    launch = window.foot_plant if window.foot_plant is not None else s
    peak_end = None
    if contact is not None:
        peak_end = int(np.searchsorted(t, t[contact] + PEAK_AFTER_CONTACT_S + 1e-9, side="right")) - 1

    # Hand speed -----------------------------------------------------------
    hand_speed = {}
    for name, sig in (("lead_wrist", kin.lead_wrist_speed), ("trail_wrist", kin.trail_wrist_speed),
                      ("hands_midpoint", kin.hands_speed)):
        avg, peak, k = _window_stats(sig, s, e, t, peak_end)
        hand_speed[name] = {"average": units.speed(avg), "peak": units.speed(peak),
                            "peak_event": _event(k, t)}

    # Frames inside the swing where the hands could not be seen (not interpolated).
    gaps = [(a, b - 1) for a, b in sp.nan_runs(~np.isfinite(kin.hands_speed[s:e + 1]))]
    gaps = [(s + a, s + b) for a, b in gaps]
    hand_gaps = [{"start": _event(a, t), "end": _event(b, t), "frames": int(b - a + 1)} for a, b in gaps]
    hp_frame = (hand_speed["hands_midpoint"]["peak_event"] or {}).get("frame")
    peak_at_gap_edge = hp_frame is not None and any(a - 1 <= hp_frame <= b + 1 for a, b in gaps)

    # Angular velocity -----------------------------------------------------
    angular = {}
    for name, sig in (("hips", kin.hip_ang_vel), ("shoulders", kin.shoulder_ang_vel),
                      ("torso", kin.torso_ang_vel)):
        avg, peak, k = _window_stats(np.abs(sig), s, e, t, peak_end)
        angular[name] = {"average_deg_s": _f(avg), "peak_deg_s": _f(peak), "peak_event": _event(k, t)}
    # Kinematic sequence: proximal-to-distal order of peak timing.
    peaks = {n: angular[n]["peak_event"]["time_s"] for n in ("hips", "torso", "shoulders")
             if angular[n]["peak_event"]}
    hp = hand_speed["hands_midpoint"]["peak_event"]
    if hp:
        peaks["hands"] = hp["time_s"]
    sequence = [k for k, _ in sorted(peaks.items(), key=lambda kv: kv[1])]

    # Head displacement ----------------------------------------------------
    n0 = max(3, int(round(0.1 * kin.fps)))
    with np.errstate(all="ignore"):
        base = np.nanmedian(kin.head[s:s + n0], axis=0)
    disp = kin.head[s:e + 1] - base
    if np.isfinite(disp).any():
        total = float(np.nanmax(np.linalg.norm(disp, axis=1)))
        horiz = float(np.nanmax(np.abs(disp[:, 0])))
        vert = float(np.nanmax(np.abs(disp[:, 1])))
        # Positive drop = head moved down in the image.
        drop = float(np.nanmax(disp[:, 1]))
    else:
        total = horiz = vert = drop = None
    head = {"max_total": units.distance(total), "max_horizontal": units.distance(horiz),
            "max_vertical": units.distance(vert), "max_drop": units.distance(drop),
            "reference": "median head position over the first 0.1 s of the swing window"}

    # Separation (X-factor) --------------------------------------------------
    sep_end = contact if contact is not None else e
    seg = kin.separation[s:sep_end + 1]
    if np.isfinite(seg).any():
        k = int(np.nanargmax(seg))
        sep_peak, sep_peak_frame = float(seg[k]), s + k
    else:
        sep_peak, sep_peak_frame = None, None
    at = {}
    for label, fr in (("stance", s), ("foot_plant", window.foot_plant), ("contact_est", contact)):
        at[label] = None if fr is None else {"deg": _f(kin.separation[fr]), **_event(fr, t)}
    separation = {"peak_deg": _f(sep_peak), "peak_event": _event(sep_peak_frame, t), "at_key_frames": at}

    # Stride ------------------------------------------------------------------
    stride_end = window.foot_plant if window.foot_plant is not None else (contact or e)
    stride_end = min(e, stride_end + max(1, int(round(0.1 * kin.fps))))
    with np.errstate(all="ignore"):
        stance_width = float(np.nanmedian(kin.stride_px[s:s + n0]))
    st = kin.stride_px[s:stride_end + 1]
    max_stride = float(np.nanmax(st)) if np.isfinite(st).any() else None
    height_px = calib.body_height_px

    def pct(px):
        return None if px is None or not np.isfinite(px) else _f(100 * px / height_px)

    stride = {"stance_width": units.distance(stance_width), "max_stride_length": units.distance(max_stride),
              "stride_increase": units.distance(None if max_stride is None else max_stride - stance_width),
              "max_stride_pct_height": pct(max_stride),
              "stride_increase_pct_height": pct(None if max_stride is None else max_stride - stance_width),
              "height_basis": "batter height" if calib.batter_height_m else "skeleton-estimated height"}

    # Bat path ---------------------------------------------------------------
    bat_path = {"source": "hands midpoint (wrist landmarks) from launch to finish",
                "launch_event": _event(launch, t),
                "hands": _path_metrics(kin.hands, kin.hands_vel, launch, e, contact, units)}
    if kin.bat_tip is not None:
        avg, peak, k = _window_stats(kin.bat_tip_speed, launch, e, t)
        bat_path["bat_tip"] = {**_path_metrics(kin.bat_tip, kin.bat_tip_vel, launch, e, contact, units),
                               "average_speed": units.speed(avg), "peak_speed": units.speed(peak),
                               "peak_event": _event(k, t)}

    return {
        "swing_window": {"method": window.method, "start": _event(s, t), "end": _event(e, t),
                         "duration_s": _f(kin.t[e] - kin.t[s]), "notes": window.notes},
        "events": {"stance": _event(s, t), "stride_start": _event(window.stride_start, t),
                   "foot_plant": _event(window.foot_plant, t), "peak_separation": _event(sep_peak_frame, t),
                   "contact_est": _event(contact, t), "finish": _event(e, t)},
        "hand_speed": hand_speed,
        "hand_tracking_gaps": {"gaps": hand_gaps, "peak_next_to_gap": bool(peak_at_gap_edge)},
        "angular_velocity": {**angular, "rotation_source": kin.rotation_source,
                             "peak_sequence": sequence},
        "head_displacement": head,
        "hip_shoulder_separation": separation,
        "stride": stride,
        "bat_path": bat_path,
    }
