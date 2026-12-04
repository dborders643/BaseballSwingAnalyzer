"""Self-contained HTML swing report (double-click to open in any browser).

The page shows summary tiles (averages and peaks), the annotated video with
frame stepping and slow-motion, interactive charts synced to the video, the
kinematic sequence, the hand path, the full metrics table and data-quality
notes. Everything is inlined, including the annotated video (up to 150 MB), so the
report is a single file that works offline and can be shared on its own.
"""

from __future__ import annotations

import base64
import json
import math
from importlib import resources
from pathlib import Path

import numpy as np

from .report import Row


def _series(x: np.ndarray, nd: int = 2) -> list:
    """JSON-friendly list: NaN -> None, rounded."""
    return [None if not math.isfinite(v) else round(float(v), nd) for v in np.asarray(x, dtype=float)]


def _quality_flags(report: dict, kin) -> list[dict]:
    """Status flags shown at the top of the report: {level: good|warning|serious, text}."""
    flags = []
    fps = report["video"]["fps"]
    q = report["tracking_quality"]
    eff = q.get("effective_fps", fps)
    timing = report["video"].get("timing") or {}
    if timing.get("slowdown", 1) > 1.05:
        flags.append({"level": "good", "text": f"Slow-motion clip: captured at {timing['fps']:.0f} fps, played back "
                                               f"{timing['slowdown']:.0f}x slower. Times and speeds are real-world."})
    if timing.get("variable_frame_rate"):
        flags.append({"level": "good", "text": f"Variable frame rate ({timing['min_fps']:.0f}-{timing['max_fps']:.0f} fps): "
                                               "speeds use each frame's real timestamp."})
    if eff < 100:
        flags.append({"level": "warning", "text": f"Effective frame rate {eff:.0f} fps: peaks are under-read. "
                                                  "Film at 120-240 fps for reliable speeds."})
    else:
        flags.append({"level": "good", "text": f"{eff:.0f} fps: adequate for swing speeds."})
    if q.get("duplicate_frames", 0) > 0.1 * q["frames"]:
        flags.append({"level": "warning", "text": f"{q['duplicate_frames']} repeated frames were interpolated "
                                                  "(slow-motion replay or frame-rate conversion)."})
    det = q["detection_rate"]
    flags.append({"level": "good" if det >= 0.9 else "serious",
                  "text": f"Batter tracked in {det * 100:.0f}% of frames."})
    if report["calibration"]["method"] == "none":
        flags.append({"level": "serious", "text": "No calibration: values are in pixels. Re-run with --height."})
    for note in report.get("notes", []):
        if "LOW CONFIDENCE" in note or "lost the bat" in note or "cut off" in note or "slowed down" in note \
                or "Hands hidden" in note or "next to a stretch" in note:
            flags.append({"level": "warning", "text": note})
    return flags


def build_payload(report: dict, rows: list[Row], kin, window, calib, video_file: str | None,
                  units: str) -> dict:
    s, e = window.start, window.end
    n0 = max(3, int(round(0.1 * kin.fps)))
    with np.errstate(all="ignore"):
        head0 = np.nanmedian(kin.head[s:s + n0], axis=0)
    launch = window.foot_plant if window.foot_plant is not None else s
    path0 = kin.hands[launch]

    def t(frame):
        return None if frame is None else round(float(kin.t[frame]), 4)

    ts = {
        "t": _series(kin.t, 4),
        "hands": _series(kin.hands_speed, 1),
        "lead": _series(kin.lead_wrist_speed, 1),
        "trail": _series(kin.trail_wrist_speed, 1),
        "hip": _series(np.abs(kin.hip_ang_vel), 1),
        "sh": _series(np.abs(kin.shoulder_ang_vel), 1),
        "torso": _series(np.abs(kin.torso_ang_vel), 1),
        "sep": _series(kin.separation, 2),
        "head_dx": _series(kin.head[:, 0] - head0[0], 2),
        "head_dy": _series(kin.head[:, 1] - head0[1], 2),
        "path_x": _series(kin.hands[:, 0] - path0[0], 2),
        "path_y": _series(kin.hands[:, 1] - path0[1], 2),
        "stride": _series(kin.stride_px, 2),
    }
    if kin.bat_tip is not None:
        ts["tip_x"] = _series(kin.bat_tip[:, 0] - path0[0], 2)
        ts["tip_y"] = _series(kin.bat_tip[:, 1] - path0[1], 2)

    return {
        "title": Path(report["video"]["path"]).name,
        "generated_at": report["generated_at"],
        "video_file": video_file,
        "video": report["video"],
        "batter": report["batter"],
        "calibration": report["calibration"],
        "quality": report["tracking_quality"],
        "processing": report["processing"],
        "metrics": report["metrics"],
        "rows": [r.__dict__ for r in rows],
        "notes": report.get("notes", []),
        "flags": _quality_flags(report, kin),
        "window": {"start": t(s), "end": t(e), "contact": t(window.contact), "foot_plant": t(window.foot_plant),
                   "stride_start": t(window.stride_start), "launch": t(launch), "method": window.method},
        "fps": kin.fps,
        "video_fps": kin.fps,  # the annotated video is written at the average real frame rate
        "default_units": units if calib.calibrated else "px",
        "ts": ts,
    }


# Videos up to this size are embedded in the report (base64 adds a third). Larger ones
# are linked by file name instead, so the report must stay next to the video.
MAX_EMBED_BYTES = 150 * 1024 * 1024


def write_html_report(report: dict, rows: list[Row], kin, window, calib, out_path: str | Path,
                      video_file: str | None, units: str = "imperial") -> Path:
    """Write the report. ``video_file`` is the annotated video's name, in the same folder as ``out_path``.

    The video is embedded in the page so the report is one self-contained file. A
    separate file is unreliable: browsers on Windows read WSL files over a network
    path, a copied or moved report loses it, and re-running rewrites it under an open page.
    """
    out_path = Path(out_path)
    video_b64 = ""
    embedded = False
    if video_file:
        vpath = out_path.parent / video_file
        if vpath.exists() and vpath.stat().st_size <= MAX_EMBED_BYTES:
            video_b64 = base64.b64encode(vpath.read_bytes()).decode("ascii")
            embedded = True
    payload = build_payload(report, rows, kin, window, calib, video_file, units)
    payload["video_embedded"] = embedded
    data = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    data = data.replace("</", "<\\/")  # never let data close the <script> element
    template = resources.files(__package__).joinpath("report_template.html").read_text(encoding="utf-8")
    html = template.replace("/*__REPORT_DATA__*/null", data, 1)
    html = html.replace("__TITLE__", _html_escape(payload["title"]), 1)
    html = html.replace("/*__VIDEO_BASE64__*/", video_b64, 1)  # base64 alphabet can't close a <script>
    out_path.write_text(html, encoding="utf-8")
    return out_path


def _html_escape(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;").replace("'", "&#39;"))
