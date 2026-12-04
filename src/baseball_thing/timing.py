"""Frame timing: turn the decoded frame timestamps into real (wall-clock) times.

Every velocity is distance / time, so the time between frames has to be right
for any input:

* **Constant frame rate** (most cameras, 24-960 fps): frames are evenly spaced.
  Times are ``i / fps`` exactly, using the container's rate when it agrees with
  the timestamps (so 29.97 stays 29.97) and the measured rate otherwise.
* **Variable frame rate** (many phone recordings, screen captures, dropped
  frames): the real per-frame timestamps are used and derivatives account for
  the uneven spacing (see ``signal_processing.derivative``).
* **Slow motion**: a slowed-down file plays back slower than it was filmed.
  When the true capture rate is known (``--fps`` or capture-rate metadata in the
  file), all times are scaled by playback rate / capture rate, so a 240 fps clip
  stored as 30 fps playback gives real speeds, not 8x too slow ones.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

# A frame interval this far from the typical one (as a fraction) counts as irregular.
IRREGULAR_TOLERANCE = 0.25
# More than this share of irregular intervals => treat the clip as variable frame rate.
VARIABLE_SHARE = 0.01
# The container's nominal rate is used when it is within this of the measured rate.
NOMINAL_AGREEMENT = 0.005


@dataclass
class FrameTiming:
    t: np.ndarray          # (N,) real seconds since the first frame
    fps: float             # average real frame rate (frames per second of real time)
    playback_fps: float    # average rate of the file's own timestamps
    variable: bool         # frame spacing is uneven (use ``t``, not i / fps)
    slowdown: float        # playback time / real time (1 = real time, 8 = 240 fps played at 30)
    min_fps: float         # slowest local rate (real), from the longest frame interval
    max_fps: float         # fastest local rate (real), from the shortest frame interval
    source: str            # where the rate came from
    timestamps_ok: bool    # False if the decoder gave unusable timestamps

    def to_dict(self) -> dict:
        return {"fps": round(self.fps, 3), "playback_fps": round(self.playback_fps, 3),
                "variable_frame_rate": self.variable, "slowdown": round(self.slowdown, 3),
                "min_fps": round(self.min_fps, 2), "max_fps": round(self.max_fps, 2),
                "source": self.source, "timestamps_ok": self.timestamps_ok}

    def describe(self) -> str:
        kind = "variable" if self.variable else "constant"
        s = f"{self.fps:.2f} fps ({kind} frame rate, {self.source})"
        if self.variable:
            s += f", local rate {self.min_fps:.1f}-{self.max_fps:.1f} fps"
        if abs(self.slowdown - 1) > 0.01:
            s += (f"; file plays back {self.slowdown:.1f}x slower than real time" if self.slowdown > 1
                  else f"; file plays back {1 / self.slowdown:.1f}x faster than real time")
        return s


def _usable(stamps: np.ndarray) -> bool:
    if len(stamps) < 2 or not np.isfinite(stamps).all():
        return False
    d = np.diff(stamps)
    return bool((d > 0).all())


def resolve_timing(stamps_s: np.ndarray | None, nominal_fps: float, *, n_frames: int | None = None,
                   true_fps: float | None = None, source: str = "container") -> FrameTiming:
    """Build the real time axis for N frames.

    ``stamps_s`` are the decoded presentation timestamps (seconds, file time).
    ``nominal_fps`` is the container's frame rate. ``true_fps`` is the real
    capture rate when it is known to differ from playback (``--fps`` or slow-motion
    metadata); it rescales time so speeds are real-world. ``n_frames`` is needed
    only when there are no timestamps at all (all NaN or ``None``).
    """
    stamps = None if stamps_s is None else np.asarray(stamps_s, dtype=float)
    if stamps is not None and not np.isfinite(stamps).any():
        n_frames, stamps = len(stamps), None  # decoder gave no timestamps: nothing to warn about
    n = len(stamps) if stamps is not None else int(n_frames or 1)
    ok = stamps is not None and _usable(stamps)
    if stamps is not None and n >= 2 and not ok:
        log.warning("The video's frame timestamps are missing or out of order; assuming a constant "
                    "%.2f fps. Pass --fps if that is wrong.", true_fps or nominal_fps)

    if not ok:
        fps = float(true_fps or nominal_fps)
        n = max(n, 1)
        if stamps is None:
            source += ", no per-frame timestamps"
        return FrameTiming(np.arange(n) / fps, fps, float(nominal_fps), False,
                           fps / float(nominal_fps) if true_fps else 1.0, fps, fps, source, False)

    rel = stamps - stamps[0]
    dt = np.diff(rel)
    playback = (n - 1) / rel[-1]
    typical = float(np.median(dt))
    irregular = np.abs(dt / typical - 1) > IRREGULAR_TOLERANCE
    variable = bool(irregular.mean() > VARIABLE_SHARE)

    if not variable and nominal_fps > 0 and abs(nominal_fps / playback - 1) <= NOMINAL_AGREEMENT:
        playback = float(nominal_fps)  # keep exact nominal rates such as 30000/1001

    # Real time = file time / slowdown. The capture rate describes the normal frame
    # interval, so compare it with the typical interval, not the average rate (which
    # dropped frames pull down).
    slowdown = true_fps * typical if true_fps else 1.0
    if true_fps and not variable:
        slowdown = true_fps / playback
    if variable:
        t = rel / slowdown
        fps = (n - 1) / t[-1]
        src = source + ", per-frame timestamps"
    else:
        fps = float(true_fps) if true_fps else playback
        t = np.arange(n) / fps
        src = source
    min_fps = slowdown / dt.max()
    max_fps = slowdown / dt.min()
    if not variable:
        min_fps = max_fps = fps
    return FrameTiming(t, float(fps), float(playback), variable, float(slowdown),
                       float(min_fps), float(max_fps), src, True)
