"""Summary report: console table, CSV and JSON exports, plus a per-frame time series CSV."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Row:
    category: str
    metric: str
    value_si: float | None = None
    unit_si: str = ""
    value_us: float | None = None
    unit_us: str = ""
    value_px: float | None = None
    unit_px: str = ""
    time_s: float | None = None
    frame: int | None = None


def _speed_row(cat, name, q, ev=None) -> Row:
    return Row(cat, name, q["m_s"], "m/s", q["mph"], "mph", q["px_s"], "px/s",
               ev and ev["time_s"], ev and ev["frame"])


def _dist_row(cat, name, q, ev=None) -> Row:
    return Row(cat, name, q["cm"], "cm", q["in"], "in", q["px"], "px",
               ev and ev["time_s"], ev and ev["frame"])


def _angle_row(cat, name, deg, unit="deg", ev=None) -> Row:
    return Row(cat, name, deg, unit, time_s=ev and ev["time_s"], frame=ev and ev["frame"])


def flatten(metrics: dict) -> list[Row]:
    """Turn the nested metrics dict into report rows (one quantity per row)."""
    rows: list[Row] = []
    for name, d in metrics["hand_speed"].items():
        label = name.replace("_", " ")
        rows.append(_speed_row("Hand speed", f"{label} - average", d["average"]))
        rows.append(_speed_row("Hand speed", f"{label} - peak", d["peak"], d["peak_event"]))

    av = metrics["angular_velocity"]
    for name in ("hips", "shoulders", "torso"):
        rows.append(_angle_row("Angular velocity", f"{name} - average", av[name]["average_deg_s"], "deg/s"))
        rows.append(_angle_row("Angular velocity", f"{name} - peak", av[name]["peak_deg_s"], "deg/s",
                               av[name]["peak_event"]))

    sep = metrics["hip_shoulder_separation"]
    rows.append(_angle_row("Hip-shoulder separation", "peak", sep["peak_deg"], ev=sep["peak_event"]))
    for label, d in sep["at_key_frames"].items():
        if d:
            rows.append(_angle_row("Hip-shoulder separation", f"at {label.replace('_', ' ')}", d["deg"], ev=d))

    hd = metrics["head_displacement"]
    for key in ("max_total", "max_horizontal", "max_vertical", "max_drop"):
        rows.append(_dist_row("Head displacement", key.replace("_", " "), hd[key]))

    st = metrics["stride"]
    rows.append(_dist_row("Stride", "stance width", st["stance_width"]))
    rows.append(_dist_row("Stride", "max stride length", st["max_stride_length"]))
    rows.append(_dist_row("Stride", "stride increase", st["stride_increase"]))
    rows.append(_angle_row("Stride", "max stride (% height)", st["max_stride_pct_height"], "%"))

    bp = metrics["bat_path"]
    for src in ("hands", "bat_tip"):
        if src not in bp:
            continue
        d, label = bp[src], src.replace("_", " ")
        rows.append(_dist_row("Bat path", f"{label} arc length", d["arc_length"]))
        rows.append(_dist_row("Bat path", f"{label} max displacement", d["max_displacement"]))
        rows.append(_angle_row("Bat path", f"{label} attack angle", d["attack_angle_deg"],
                               ev=metrics["events"]["contact_est"]))
        if src == "bat_tip":
            rows.append(_speed_row("Bat path", "bat tip speed - average", d["average_speed"]))
            rows.append(_speed_row("Bat path", "bat tip speed - peak", d["peak_speed"], d["peak_event"]))
    return rows


def _fmt(v, nd=1) -> str:
    return "-" if v is None else f"{v:,.{nd}f}"


def format_table(rows: list[Row], units: str = "imperial") -> str:
    """Fixed-width console table. Shows the chosen unit system plus raw pixels."""
    head = ["Category", "Metric", "Value", "Unit", "Pixels", "t (s)"]
    body = []
    for r in rows:
        if units == "imperial" and r.unit_us:
            val, unit = r.value_us, r.unit_us
        else:
            val, unit = r.value_si, r.unit_si
        px = f"{_fmt(r.value_px, 0)} {r.unit_px}" if r.unit_px else ""
        body.append([r.category, r.metric, _fmt(val), unit, px, _fmt(r.time_s, 3) if r.time_s is not None else ""])
    widths = [max(len(str(x)) for x in col) for col in zip(head, *body)]
    line = "  ".join("-" * w for w in widths)
    out = ["  ".join(h.ljust(w) for h, w in zip(head, widths)), line]
    prev = None
    for b in body:
        cat = b[0] if b[0] != prev else ""
        prev = b[0]
        cells = [cat, b[1], b[2].rjust(widths[2]), b[3], b[4].rjust(widths[4]), b[5].rjust(widths[5])]
        out.append("  ".join(c.ljust(w) for c, w in zip(cells, widths)))
    return "\n".join(out)


def write_csv(rows: list[Row], path: str | Path) -> Path:
    fields = list(Row.__dataclass_fields__)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if getattr(r, k) is None else getattr(r, k)) for k in fields})
    return Path(path)


def _clean(obj):
    """Make the metrics dict JSON-safe (NaN -> null, numpy -> python)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_json(report: dict, path: str | Path) -> Path:
    with open(path, "w") as f:
        json.dump(_clean(report), f, indent=2)
    return Path(path)


def write_timeseries_csv(kin, calib, window, path: str | Path) -> Path:
    """Per-frame signals, for anyone who wants to re-plot or compare against mocap."""
    mpp = calib.meters_per_px
    cols = {
        "frame": np.arange(kin.n), "time_s": kin.t,
        "in_swing_window": [(window.start <= i <= window.end) for i in range(kin.n)],
        "phase": [window.phase(i) for i in range(kin.n)],
        "hands_x_px": kin.hands[:, 0], "hands_y_px": kin.hands[:, 1],
        "lead_wrist_speed_px_s": kin.lead_wrist_speed, "trail_wrist_speed_px_s": kin.trail_wrist_speed,
        "hands_speed_px_s": kin.hands_speed,
    }
    if mpp:
        cols["hands_speed_m_s"] = kin.hands_speed * mpp
    cols.update({
        "hip_angle_deg": kin.hip_angle, "shoulder_angle_deg": kin.shoulder_angle,
        "torso_angle_deg": kin.torso_angle, "hip_ang_vel_deg_s": kin.hip_ang_vel,
        "shoulder_ang_vel_deg_s": kin.shoulder_ang_vel, "torso_ang_vel_deg_s": kin.torso_ang_vel,
        "separation_deg": kin.separation, "head_x_px": kin.head[:, 0], "head_y_px": kin.head[:, 1],
        "ankle_distance_px": kin.stride_px,
    })
    if kin.bat_tip is not None:
        cols.update({"bat_tip_x_px": kin.bat_tip[:, 0], "bat_tip_y_px": kin.bat_tip[:, 1],
                     "bat_tip_speed_px_s": kin.bat_tip_speed})
    names = list(cols)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(names)
        for i in range(kin.n):
            row = []
            for n in names:
                v = cols[n][i]
                if isinstance(v, (float, np.floating)):
                    row.append("" if not np.isfinite(v) else f"{v:.4f}")
                else:
                    row.append(v)
            w.writerow(row)
    return Path(path)
