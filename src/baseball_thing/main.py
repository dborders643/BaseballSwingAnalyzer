"""Command-line entry point: video in, metrics + annotated video + charts out.

Pipeline
    probe video -> track pose (MediaPipe) -> calibrate scale -> smooth & differentiate
    -> detect swing window -> summarize metrics -> report / charts / annotated video

Example
    baseball-thing swing.mp4 --height 6'1\\" --bats R
    baseball-thing swing.mov --ref-line 812,1020,1190,1022 --ref-length 34in --fps 240
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .biomechanics import compute_kinematics, summarize
from .calibration import build_calibration, parse_length, pick_reference_line_interactive
from .errors import AnalysisError
from .pose_tracker import PoseTrack, ensure_model, track_video
from .signal_processing import polyorder_for, savgol_window
from .report import flatten, format_table, write_csv, write_json, write_timeseries_csv
from .swing_window import detect_swing_window, frame_at, infer_lead_side, manual_swing_window
from .timing import resolve_timing
from .video_io import probe_video, read_frame, warn_if_low_fps

log = logging.getLogger("baseball_thing")
_REPO_ROOT = Path(__file__).resolve().parents[2]
# Models live in the repo when running from a checkout, else in the user cache.
DEFAULT_MODELS_DIR = (_REPO_ROOT / "models" if (_REPO_ROOT / "pyproject.toml").exists()
                      else Path.home() / ".cache" / "baseball-thing" / "models")


def _floats(text: str, n: int, what: str) -> tuple[float, ...]:
    try:
        vals = tuple(float(v) for v in text.split(","))
    except ValueError:
        vals = ()
    if len(vals) != n:
        raise argparse.ArgumentTypeError(f"{what} needs {n} comma-separated numbers, got '{text}'")
    return vals


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="baseball-thing",
        description="Single-camera baseball swing analysis with MediaPipe Pose.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("video", help="input video (.mp4, .mov, ...)")
    p.add_argument("-o", "--out-dir", help="output folder (default: output/<video name>)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    g = p.add_argument_group("calibration (real-world units)")
    g.add_argument("--height", help="batter height, e.g. 73in, 185cm, 6'1\"")
    g.add_argument("--ref-line", type=lambda s: _floats(s, 4, "--ref-line"), metavar="X1,Y1,X2,Y2",
                   help="pixel endpoints of a reference of known length in the batter's plane")
    g.add_argument("--ref-length", help="real length of the reference line, e.g. 34in, 43.2cm")
    g.add_argument("--calibrate-interactive", action="store_true",
                   help="click the reference line endpoints on the first frame (needs a display)")
    g.add_argument("--units", choices=["imperial", "metric"], default="imperial",
                   help="units for the console table, HUD and charts (CSV/JSON contain both)")

    g = p.add_argument_group("video")
    g.add_argument("--fps", type=float, help="override frame rate (e.g. true capture rate of slow-mo)")

    g = p.add_argument_group("batter & swing window")
    g.add_argument("--bats", choices=["R", "L", "auto"], default="auto", help="batter handedness")
    g.add_argument("--start", type=float, help="manual swing window start (seconds)")
    g.add_argument("--end", type=float, help="manual swing window end (seconds)")
    g.add_argument("--search", type=lambda s: _floats(s, 2, "--search"), metavar="T0,T1",
                   help="only look for the swing between these times (seconds)")

    g = p.add_argument_group("pose tracking")
    g.add_argument("--model", choices=["lite", "full", "heavy"], default="full",
                   help="MediaPipe pose model (heavy = most accurate, slowest)")
    g.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    g.add_argument("--num-poses", type=int, default=3, help="people to detect per frame")
    g.add_argument("--target-point", type=lambda s: _floats(s, 2, "--target-point"), metavar="X,Y",
                   help="normalised (0-1) image point near the batter's hips, to pick them out of a crowd")
    g.add_argument("--min-detection-confidence", type=float, default=0.5)
    g.add_argument("--min-tracking-confidence", type=float, default=0.5)
    g.add_argument("--visibility-threshold", type=float, default=0.5,
                   help="landmarks below this visibility/presence are treated as occluded")
    g.add_argument("--reuse-tracking", action="store_true",
                   help="reuse pose_track.npz from a previous run in the output folder")

    g = p.add_argument_group("signal processing")
    g.add_argument("--smooth-seconds", type=float, default=0.09,
                   help="Savitzky-Golay window length in seconds (min 5 frames)")
    g.add_argument("--rotation-source", choices=["3d", "2d"], default="3d",
                   help="3d = MediaPipe world landmarks (any view); 2d = image angle (overhead camera only)")

    g = p.add_argument_group("bat-tip tracking (optional)")
    g.add_argument("--bat-tip-roi", metavar="X,Y,W,H|select",
                   help="box around the bat tip at --bat-tip-frame (or 'select' to drag one)")
    g.add_argument("--bat-tip-frame", type=int, help="frame to start bat-tip tracking (default: swing start)")

    g = p.add_argument_group("outputs")
    g.add_argument("--no-video", action="store_true", help="skip the annotated video")
    g.add_argument("--no-charts", action="store_true", help="skip the charts")
    g.add_argument("--trail-seconds", type=float, default=0.25, help="length of the bright bat-path trail")
    g.add_argument("--open", action="store_true", help="open the HTML report in your browser when done")
    g.add_argument("-q", "--quiet", action="store_true", help="less console output")
    return p


# Real swings peak at roughly 3-7 batter heights per second at the hands (even when
# under-read at 30 fps). Far below that, the clip is almost certainly slowed down.
SLOW_MOTION_HAND_SPEED_HEIGHTS = 2.0


def _hand_gap_notes(metrics: dict) -> list[str]:
    """Explain blank stretches in the hand data (hands hidden or blurred, not dropped frames)."""
    info = metrics.get("hand_tracking_gaps") or {}
    gaps = info.get("gaps") or []
    if not gaps:
        return []
    spans = ", ".join(f"{g['start']['time_s']:.2f}-{g['end']['time_s']:.2f} s" for g in gaps)
    total = sum(g["frames"] for g in gaps)
    out = [f"Hands hidden from the camera in {total} frame(s) of the swing ({spans}): MediaPipe could not "
           "see the wrists (behind the body or blurred), so speed is left blank there rather than guessed. "
           "A camera facing the batter's chest, a faster shutter and a higher frame rate reduce this."]
    if info.get("peak_next_to_gap"):
        out.append("Peak hand speed falls right next to a stretch where the hands are hidden, so the "
                   "peak may be slightly under- or over-read.")
    return out


def _looks_slowed_down(metrics: dict, body_height_px: float, timing) -> str | None:
    """A warning when the swing is implausibly slow for real time (unflagged slow motion)."""
    if not body_height_px or abs(timing.slowdown - 1) > 0.01:
        return None  # already corrected for slow motion
    hs = metrics.get("hand_speed", {})
    peaks = [(hs.get(k) or {}).get("peak", {}).get("px_s") for k in ("lead_wrist", "trail_wrist", "hands_midpoint")]
    peaks = [p for p in peaks if p is not None]
    if not peaks:
        return None
    rate = max(peaks) / body_height_px
    if rate >= SLOW_MOTION_HAND_SPEED_HEIGHTS:
        return None
    return (f"The hands peak at only {rate:.1f} body heights/s (real swings: ~3-7), so this clip looks "
            "slowed down. If it is slow motion, re-run with --fps set to the capture rate "
            "(e.g. --fps 240) so times and speeds are real-world.")


def run(args: argparse.Namespace) -> dict:
    video = Path(args.video)
    progress = not args.quiet

    # 0. Validate cheap inputs before the slow tracking pass ------------------
    height_m = parse_length(args.height) if args.height else None
    ref_len = parse_length(args.ref_length) if args.ref_length else None
    if (args.ref_line or args.calibrate_interactive) and not ref_len:
        raise AnalysisError("A reference line needs --ref-length (e.g. --ref-length 34in).")
    if args.end is not None and args.start is not None and args.end <= args.start:
        raise AnalysisError("--end must be after --start.")

    # 1. Video -------------------------------------------------------------
    info = probe_video(video, args.fps)
    out_dir = Path(args.out_dir) if args.out_dir else Path.cwd() / "output" / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("Video: %dx%d, %.2f fps (%s), ~%d frames", info.width, info.height, info.playback_fps,
             "container" if info.fps_source == "slow-motion metadata" else info.fps_source, info.frame_count)

    # 2. Pose tracking (cached) -------------------------------------------
    cache = out_dir / "pose_track.npz"
    if args.reuse_tracking and cache.exists():
        track = PoseTrack.load(cache)
        log.info("Reusing pose tracking from %s", cache)
    else:
        model = ensure_model(args.model, args.models_dir)
        log.info("Tracking pose with the '%s' model...", args.model)
        track = track_video(info, model, num_poses=args.num_poses,
                            min_detection_confidence=args.min_detection_confidence,
                            min_tracking_confidence=args.min_tracking_confidence,
                            target_point=args.target_point, show_progress=progress)
        track.save(cache)
    # Real time of every frame, from the decoded timestamps (re-done on reuse so a new --fps applies).
    timing = resolve_timing(track.frame_times, info.playback_fps, n_frames=track.n_frames,
                            true_fps=info.true_fps, source=info.fps_source)
    track.apply_timing(timing)
    info.fps = timing.fps
    log.info("Timing: %s", timing.describe())
    if timing.variable:
        log.info("Variable frame rate: speeds use each frame's real timestamp.")
    warn_if_low_fps(timing.fps)
    quality = track.quality_report(args.visibility_threshold)
    log.info("Batter detected in %.0f%% of %d frames", 100 * quality["detection_rate"], track.n_frames)
    for name, rate in quality["landmark_confident_rate"].items():
        if rate < 0.6:
            log.warning("Landmark '%s' is confidently tracked in only %.0f%% of frames (occluded?).",
                        name, 100 * rate)

    # 3. Calibration ---------------------------------------------------------
    ref_line = args.ref_line
    if args.calibrate_interactive:
        ref_line = pick_reference_line_interactive(read_frame(info.path, 0))
        log.info("Reference line: %s", ", ".join(f"{v:.0f}" for v in ref_line))
    calib = build_calibration(track.masked_image_xy(args.visibility_threshold), height_m, ref_line, ref_len)
    if calib.calibrated:
        log.info("Calibration (%s): %.3f mm/px; skeleton height %.0f px", calib.method,
                 calib.meters_per_px * 1000, calib.body_height_px)

    # 4. Kinematics + lead side -------------------------------------------
    kin_kwargs = dict(body_height_px=calib.body_height_px, visibility_threshold=args.visibility_threshold,
                      smooth_seconds=args.smooth_seconds, rotation_source=args.rotation_source)
    kin = compute_kinematics(track, "left", **kin_kwargs)
    notes = []
    if args.bats == "auto":
        lead_side, msg = infer_lead_side(kin, args.search)  # kin was computed with lead='left'
        log.info(msg[0].upper() + msg[1:])
        notes.append(msg)
    else:
        lead_side = "left" if args.bats == "R" else "right"
    if lead_side != "left":
        kin = compute_kinematics(track, lead_side, **kin_kwargs)

    # 5. Swing window --------------------------------------------------------
    if args.start is not None or args.end is not None:
        s = frame_at(kin.t, args.start or 0.0)
        e = frame_at(kin.t, args.end) if args.end is not None else kin.n - 1
        window = manual_swing_window(kin, s, e, calib.body_height_px)
    else:
        window = detect_swing_window(kin, calib.body_height_px, args.search)
    log.info("Swing window (%s): %.3f-%.3f s, est. contact %.3f s", window.method,
             kin.t[window.start], kin.t[window.end], kin.t[window.contact])
    for n in window.notes:
        log.warning("Swing window: %s", n)

    # 6. Optional bat-tip tracking (needs the window, so kinematics are recomputed)
    if args.bat_tip_roi:
        from .bat_tracker import select_roi_interactive, track_bat_tip
        f0 = args.bat_tip_frame if args.bat_tip_frame is not None else window.start
        roi = (select_roi_interactive(info.path, f0) if args.bat_tip_roi == "select"
               else tuple(int(v) for v in _floats(args.bat_tip_roi, 4, "--bat-tip-roi")))
        tip = track_bat_tip(info.path, track.n_frames, f0, roi, window.end)
        kin = compute_kinematics(track, lead_side, bat_tip_xy=tip, **kin_kwargs)

    for w in kin.warnings:
        log.warning(w)

    # 7. Metrics and report ----------------------------------------------------
    metrics = summarize(kin, window, calib)
    if "bat_tip" in metrics["bat_path"]:
        tip_arc = metrics["bat_path"]["bat_tip"]["arc_length"]["px"] or 0.0
        hand_arc = metrics["bat_path"]["hands"]["arc_length"]["px"] or 0.0
        if hand_arc and tip_arc < 0.5 * hand_arc:
            # The barrel always travels further than the hands; a short tip path means the
            # correlation tracker latched onto the background (usually motion blur).
            msg = (f"Bat-tip path ({tip_arc:.0f} px) is shorter than the hand path ({hand_arc:.0f} px): "
                   "the tracker most likely lost the bat. Ignore bat-tip metrics for this clip.")
            log.warning(msg)
            kin.warnings.append(msg)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool_version": __version__,
        "video": {**info.to_dict(), "timing": timing.to_dict()},
        "batter": {"lead_side": lead_side, "bats": "R" if lead_side == "left" else "L",
                   "handedness_source": args.bats if args.bats != "auto" else "auto-detected"},
        "calibration": calib.to_dict(),
        "tracking_quality": quality,
        "processing": {"model": args.model, "visibility_threshold": args.visibility_threshold,
                       "smoothing": (f"Savitzky-Golay, {args.smooth_seconds:.3f} s window "
                                     f"({savgol_window(info.fps, args.smooth_seconds)} frames, polyorder "
                                     f"{polyorder_for(savgol_window(info.fps, args.smooth_seconds))})"),
                       "rotation_source": args.rotation_source},
        "metrics": metrics,
        "notes": notes + window.notes + kin.warnings,
    }
    for gap_note in _hand_gap_notes(metrics):
        log.warning(gap_note)
        notes.append(gap_note)
    slow = _looks_slowed_down(metrics, calib.body_height_px, timing)
    if slow:
        log.warning(slow)
        notes.append(slow)
    rows = flatten(metrics)
    paths = {
        "json": write_json(report, out_dir / "swing_metrics.json"),
        "csv": write_csv(rows, out_dir / "swing_metrics.csv"),
        "timeseries": write_timeseries_csv(kin, calib, window, out_dir / "swing_timeseries.csv"),
    }

    print()
    rate = f"{info.fps:.0f} fps" + (" VFR" if timing.variable else "") + (
        f", {timing.slowdown:.0f}x slow-mo" if timing.slowdown > 1.05 else "")
    print(f"SWING SUMMARY - {video.name}  ({rate}, window {kin.t[window.start]:.2f}-"
          f"{kin.t[window.end]:.2f} s, bats {report['batter']['bats']}, calibration: {calib.method})")
    print(format_table(rows, args.units))
    seq = metrics["angular_velocity"]["peak_sequence"]
    if seq:
        av, hs = metrics["angular_velocity"], metrics["hand_speed"]["hands_midpoint"]
        times = {n: (av[n]["peak_event"] or {}).get("time_s") for n in ("hips", "torso", "shoulders")}
        times["hands"] = (hs["peak_event"] or {}).get("time_s")
        # Peaks within one frame of each other cannot be ordered; show them as ties.
        text = seq[0]
        for prev, cur in zip(seq, seq[1:]):
            tie = abs(times[cur] - times[prev]) <= 1.0 / kin.fps + 1e-9
            text += (" ≈ " if tie else " -> ") + cur
        print(f"\nPeak timing order: {text}  (≈ = within one frame; "
              f"ideal kinematic sequence: hips -> torso -> shoulders -> hands)")
    print()

    # 8. Charts and video -----------------------------------------------------
    if not args.no_charts:
        from .charts import plot_kinematics, plot_path_and_head
        paths["chart_kinematics"] = plot_kinematics(kin, window, calib, out_dir / "swing_kinematics.png",
                                                    units=args.units, title=f"{video.name} - swing kinematics")
        paths["chart_path_head"] = plot_path_and_head(kin, window, calib, out_dir / "swing_path_head.png",
                                                      units=args.units)
    if not args.no_video:
        from .visualizer import render_annotated_video
        log.info("Rendering annotated video...")
        paths["video"] = render_annotated_video(
            info.path, out_dir / f"{video.stem}_annotated.mp4", track, kin, window, metrics, calib,
            units=args.units, visibility_threshold=args.visibility_threshold,
            trail_seconds=args.trail_seconds, show_progress=progress)

    # 9. Interactive HTML report (double-click to open) ------------------------
    from .html_report import write_html_report
    video_file = out_dir / f"{video.stem}_annotated.mp4"
    paths["report"] = write_html_report(report, rows, kin, window, calib, out_dir / f"{video.stem}_report.html",
                                        video_file.name if video_file.exists() else None, args.units)

    print("Outputs:")
    for k, v in paths.items():
        print(f"  {k:17s} {v}")
    print(f"\nOpen the report: double-click {paths['report'].name} in {out_dir}"
          + ("" if args.open else "  (or re-run with --open)"))
    if args.open:
        open_in_browser(paths["report"])
    return report


def open_in_browser(path: Path) -> None:
    """Open a file in the default browser; on WSL, use the Windows browser."""
    import platform
    import shutil
    import subprocess
    import webbrowser
    try:
        if "microsoft" in platform.release().lower() and shutil.which("wslpath"):
            win = subprocess.run(["wslpath", "-w", str(path.resolve())], capture_output=True, text=True,
                                 check=True).stdout.strip()
            subprocess.run(["explorer.exe", win], check=False)  # explorer returns 1 even on success
        else:
            webbrowser.open(path.resolve().as_uri())
    except (OSError, subprocess.CalledProcessError) as exc:
        log.warning("Could not open the report automatically (%s); open %s by hand.", exc, path)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(levelname)s: %(message)s")
    # NaN-heavy slices are expected (occlusions); the code handles them explicitly.
    warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*(empty slice|All-NaN).*")
    np.seterr(invalid="ignore")
    try:
        run(args)
    except AnalysisError as exc:
        log.error("%s", exc)
        return 1
    except ValueError as exc:  # e.g. unparseable --height
        log.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
