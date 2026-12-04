"""Gap filling, Savitzky-Golay smoothing and differentiation of landmark signals.

Single-camera pose estimates jitter by a few pixels frame to frame. Taking a
finite difference of jittery positions amplifies that noise by the frame rate
(at 240 fps a 2 px wobble becomes 480 px/s), so derivatives are taken with a
Savitzky-Golay filter: a local polynomial fit whose analytic derivative is
the velocity. It smooths without the phase lag of a causal moving average,
which matters for locating *when* peaks happen.

All functions accept NaN gaps. Short gaps (brief occlusions) are interpolated;
long gaps are left as NaN, and each contiguous valid run is filtered on its own
so values never leak across a gap.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

# Polynomial order. A quadratic Savitzky-Golay derivative is just a local
# straight-line slope and clips sharp peaks (~5% at 240 fps for a typical
# hand-speed peak); a cubic keeps peaks within ~1%. A cubic only smooths when the
# window has enough frames, though: with 5-7 frames it nearly interpolates the
# noise. So cubics are used from CUBIC_MIN_WINDOW frames up (>= ~100 fps at default
# settings) and quadratics below, where under-read peaks are the lesser evil.
POLYORDER = 3
CUBIC_MIN_WINDOW = 9


def polyorder_for(window: int) -> int:
    return POLYORDER if window >= CUBIC_MIN_WINDOW else 2


def savgol_window(fps: float, seconds: float) -> int:
    """Odd window length (frames) covering about ``seconds`` of video (at least 5)."""
    w = max(int(round(fps * seconds)), 5)
    return w + 1 if w % 2 == 0 else w


def nan_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open ``[start, end)`` runs where ``mask`` is True."""
    padded = np.concatenate([[False], mask.astype(bool), [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return list(zip(edges[::2], edges[1::2]))


def fill_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly interpolate interior NaN gaps no longer than ``max_gap`` frames (1-D)."""
    x = np.asarray(x, dtype=float).copy()
    bad = np.isnan(x)
    if not bad.any() or bad.all():
        return x
    idx = np.arange(len(x))
    interp = np.interp(idx, idx[~bad], x[~bad])
    for s, e in nan_runs(bad):
        if s > 0 and e < len(x) and (e - s) <= max_gap:
            x[s:e] = interp[s:e]
    return x


def _filter_runs(x: np.ndarray, window: int, fps: float, deriv: int,
                 t: np.ndarray | None = None) -> np.ndarray:
    """Filter each NaN-free run of ``x``.

    With ``t`` (per-frame times, for variable frame rate) the derivative uses the
    chain rule, dx/dt = (dx/di) / (dt/di), both taken with the same filter. That
    is exact for constant velocity however unevenly the frames are spaced, and
    equals the ordinary derivative when they are evenly spaced.
    """
    out = np.full_like(x, np.nan, dtype=float)
    for s, e in nan_runs(~np.isnan(x)):
        seg = x[s:e]
        n = len(seg)
        w = min(window, n if n % 2 else n - 1)
        order = polyorder_for(w)
        if deriv and t is not None:
            ts = t[s:e]
            if w > order:
                num = savgol_filter(seg, w, order, deriv=1)
                den = savgol_filter(ts, w, order, deriv=1)
            elif n >= 2:
                num, den = np.gradient(seg), np.gradient(ts)
            else:
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                out[s:e] = np.where(den > 0, num / den, np.nan)
        elif w > order:
            out[s:e] = savgol_filter(seg, w, order, deriv=deriv, delta=1.0 / fps)
        elif deriv == 0:
            out[s:e] = seg
        elif n >= 2:
            out[s:e] = np.gradient(seg) * fps
    return out


def _apply_columns(x: np.ndarray, fn) -> np.ndarray:
    """Apply a 1-D function to every column of an (N, ...) array along axis 0."""
    x = np.asarray(x, dtype=float)
    flat = x.reshape(x.shape[0], -1)
    out = np.column_stack([fn(flat[:, j]) for j in range(flat.shape[1])])
    return out.reshape(x.shape)


def fill_gaps_nd(x: np.ndarray, max_gap: int) -> np.ndarray:
    return _apply_columns(x, lambda c: fill_gaps(c, max_gap))


def smooth(x: np.ndarray, fps: float, window: int) -> np.ndarray:
    """Savitzky-Golay smoothed copy of ``x`` (N, ...) along time."""
    return _apply_columns(x, lambda c: _filter_runs(c, window, fps, 0))


def derivative(x: np.ndarray, fps: float, window: int, t: np.ndarray | None = None) -> np.ndarray:
    """Savitzky-Golay first derivative of ``x`` (N, ...) in units per second.

    Pass ``t`` (seconds per frame) when frames are unevenly spaced; otherwise
    frames are taken to be exactly 1 / ``fps`` apart.
    """
    tt = None if t is None else np.asarray(t, dtype=float)
    return _apply_columns(x, lambda c: _filter_runs(c, window, fps, 1, tt))


def unwrap_deg(angle_deg: np.ndarray) -> np.ndarray:
    """Unwrap an angle series (degrees) run by run, so ±180° crossings don't look like spins."""
    out = np.full_like(angle_deg, np.nan, dtype=float)
    for s, e in nan_runs(~np.isnan(angle_deg)):
        out[s:e] = np.degrees(np.unwrap(np.radians(angle_deg[s:e])))
    return out


def wrap_deg(angle_deg: np.ndarray | float) -> np.ndarray | float:
    """Wrap angles into [-180, 180)."""
    return (np.asarray(angle_deg) + 180.0) % 360.0 - 180.0
