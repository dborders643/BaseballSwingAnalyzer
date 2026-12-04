"""Matplotlib charts: hand speed, angular velocity, separation, head movement and hand path.

Styling: one y-axis per panel (no dual axes), thin 2 px lines, recessive grid,
legend plus direct end-of-line labels, and the swing window shaded. Series
colours are the first three slots of a CVD-validated categorical palette
(blue, orange, aqua), always assigned in that fixed order.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .calibration import M_TO_IN, MPS_TO_MPH, Calibration  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT_2, GRID, WINDOW = "#191919", "#666666", "#e6e6e6", "#f3f3f3"


def _style(ax, ylabel: str):
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_2, labelsize=9)


def _plot_series(ax, t, series: list[tuple[str, np.ndarray]]):
    ends = []
    for (label, y), color in zip(series, SERIES):
        ax.plot(t, y, color=color, linewidth=2, label=label)
        good = np.flatnonzero(np.isfinite(y))
        if len(good):
            ends.append((label, t[good[-1]], float(y[good[-1]])))
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=TEXT)
    ax._end_labels = ends  # placed by _place_end_labels once the axis limits are final


def _place_end_labels(ax, min_gap_frac: float = 0.06):
    """Direct labels at line ends, nudged apart vertically so they never overlap."""
    ends = getattr(ax, "_end_labels", [])
    if not ends:
        return
    y0, y1 = ax.get_ylim()
    gap = (y1 - y0) * min_gap_frac
    order = sorted(ends, key=lambda e: e[2])
    placed: list[float] = []
    for _, _, y in order:
        placed.append(max(y, placed[-1] + gap) if placed else y)
    overflow = placed[-1] - (y1 - gap / 2)  # keep the top label inside the axes
    if overflow > 0:
        placed = [p - overflow for p in placed]
    x_end = max(e[1] for e in ends)
    for (label, x, y), ly in zip(order, placed):
        ax.annotate(label, (x, y), xytext=(x_end, ly), textcoords="data", fontsize=8, color=TEXT,
                    va="center", ha="left", annotation_clip=False,
                    arrowprops=None if abs(ly - y) < gap / 3 and x == x_end else
                    dict(arrowstyle="-", color="#bbbbbb", linewidth=0.6))


def _decorate_window(ax, kin, window, label_events: bool):
    t = kin.t
    ax.axvspan(t[window.start], t[window.end], color=WINDOW, zorder=0)
    events = [(n, fr) for n, fr in (("foot plant", window.foot_plant), ("contact (est.)", window.contact))
              if fr is not None]
    for k, (name, fr) in enumerate(events):
        ax.axvline(t[fr], color="#999999", linestyle="--", linewidth=1)
        if label_events:  # stagger so adjacent events never collide
            ax.annotate(name, (t[fr], 1.0), xycoords=("data", "axes fraction"), xytext=(3, -10 - 11 * k),
                        textcoords="offset points", fontsize=8, color=TEXT_2,
                        bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none"))


def _speed_series(kin, calib: Calibration, units: str):
    if calib.meters_per_px is None:
        return 1.0, "px/s"
    if units == "imperial":
        return calib.meters_per_px * MPS_TO_MPH, "mph"
    return calib.meters_per_px, "m/s"


def plot_kinematics(kin, window, calib: Calibration, out_path: str | Path, *, units: str = "imperial",
                    title: str = "") -> Path:
    """Hand speed, angular velocity and hip-shoulder separation versus time."""
    # Zoom to the swing window plus a little context.
    pad = int(0.5 * kin.fps)
    a, b = max(0, window.start - pad), min(kin.n - 1, window.end + pad)
    t = kin.t[a:b + 1]
    scale, unit = _speed_series(kin, calib, units)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.2, 1.2, 0.9]})
    _plot_series(axes[0], t, [("lead wrist", kin.lead_wrist_speed[a:b + 1] * scale),
                              ("trail wrist", kin.trail_wrist_speed[a:b + 1] * scale),
                              ("hands (midpoint)", kin.hands_speed[a:b + 1] * scale)])
    _style(axes[0], f"Hand speed ({unit})")
    axes[0].set_title("Hand speed", loc="left", color=TEXT, fontsize=11)

    _plot_series(axes[1], t, [("hips", np.abs(kin.hip_ang_vel[a:b + 1])),
                              ("shoulders", np.abs(kin.shoulder_ang_vel[a:b + 1])),
                              ("torso", np.abs(kin.torso_ang_vel[a:b + 1]))])
    _style(axes[1], "Angular velocity (deg/s)")
    axes[1].set_title(f"Rotational speed (|angular velocity|, {kin.rotation_source.upper()} landmarks)",
                      loc="left", color=TEXT, fontsize=11)

    axes[2].plot(t, kin.separation[a:b + 1], color=SERIES[0], linewidth=2)
    _style(axes[2], "Separation (deg)")
    axes[2].set_title("Hip-to-shoulder separation (X-factor)", loc="left", color=TEXT, fontsize=11)
    axes[2].set_xlabel("Time (s)", color=TEXT_2)

    for i, ax in enumerate(axes):
        _decorate_window(ax, kin, window, label_events=(i == 0))
        ax.set_xlim(t[0], t[-1] + 0.1 * (t[-1] - t[0]))  # room for end labels
        _place_end_labels(ax)
    if title:
        fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=12)
    fig.text(0.99, 0.005, "shaded = detected swing window", ha="right", fontsize=8, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    return Path(out_path)


def plot_path_and_head(kin, window, calib: Calibration, out_path: str | Path, *,
                       units: str = "imperial") -> Path:
    """Hand (and bat-tip) path in the image plane, and head displacement over time."""
    s, e = window.start, window.end
    launch = window.foot_plant if window.foot_plant is not None else s
    if calib.meters_per_px is None:
        dscale, dunit = 1.0, "px"
    elif units == "imperial":
        dscale, dunit = calib.meters_per_px * M_TO_IN, "in"
    else:
        dscale, dunit = calib.meters_per_px * 100, "cm"

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5.2))
    paths = [("hands (midpoint)", kin.hands)]
    if kin.bat_tip is not None:
        paths.append(("bat tip", kin.bat_tip))
    origin = kin.hands[launch]
    for (label, p), color in zip(paths, SERIES):
        seg = (p[launch:e + 1] - origin) * dscale
        ax0.plot(seg[:, 0], -seg[:, 1], color=color, linewidth=2, label=label)
        if window.contact is not None and launch <= window.contact <= e:
            c = (p[window.contact] - origin) * dscale
            ax0.plot(c[0], -c[1], "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2)
    ax0.set_aspect("equal", adjustable="datalim")
    _style(ax0, f"Up ({dunit})")
    ax0.set_xlabel(f"Image horizontal ({dunit}), relative to launch", color=TEXT_2)
    ax0.set_title("Swing path, launch to finish (dot = est. contact)", loc="left", color=TEXT, fontsize=11)
    ax0.legend(loc="best", frameon=False, fontsize=8, labelcolor=TEXT)

    n0 = max(3, int(round(0.1 * kin.fps)))
    with np.errstate(all="ignore"):
        base = np.nanmedian(kin.head[s:s + n0], axis=0)
    d = (kin.head[s:e + 1] - base) * dscale
    tt = kin.t[s:e + 1]
    _plot_series(ax1, tt, [("horizontal", d[:, 0]), ("vertical (+ down)", d[:, 1]),
                           ("total", np.linalg.norm(d, axis=1))])
    _style(ax1, f"Displacement ({dunit})")
    ax1.set_xlabel("Time (s)", color=TEXT_2)
    ax1.set_title("Head displacement from stance", loc="left", color=TEXT, fontsize=11)
    ax1.set_xlim(tt[0], tt[-1] + 0.25 * (tt[-1] - tt[0]))
    _place_end_labels(ax1)
    for name, fr in (("foot plant", window.foot_plant), ("contact (est.)", window.contact)):
        if fr is not None:
            ax1.axvline(kin.t[fr], color="#999999", linestyle="--", linewidth=1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    return Path(out_path)
