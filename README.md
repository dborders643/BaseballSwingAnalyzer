# baseball-thing: single-camera swing analysis

Analyzes a recorded baseball swing from one ordinary camera with
[MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
and OpenCV, and reports swing mechanics: hand speed, rotational velocities, hip–shoulder separation,
head movement, stride and hand path. The question it is built to test is how close low-cost pose estimation
gets to marker-based motion capture, so every number comes with its raw pixel value, a tracking-quality
report and the per-frame time series behind it.

## Install

Requires Python ≥ 3.14 and [uv](https://docs.astral.sh/uv/) (or pip).

```bash
uv sync                      # creates .venv from uv.lock
# or: pip install -r requirements.txt && pip install -e .
```

The pose model (`pose_landmarker_full.task`, ~9 MB) downloads to `models/` on first run.
`ffmpeg` is optional; if present, the annotated video is re-encoded to H.264 so it plays in browsers.

## Usage

```bash
# Auto-detect everything; calibrate from the batter's height
uv run baseball-thing swing.mp4 --height 6\'1\"

# 240 fps phone slow-mo, left-handed batter, metric output
uv run baseball-thing swing.mov --fps 240 --bats L --height 185cm --units metric

# Calibrate from a 34" bat laid on the ground in the batter's plane (pixel endpoints)
uv run baseball-thing swing.mp4 --ref-line 812,1020,1190,1022 --ref-length 34in

# Trim the swing window by hand, re-using the pose tracking from a previous run
uv run baseball-thing swing.mp4 --height 73in --start 1.20 --end 2.05 --reuse-tracking

# Clip with several swings or people: search one time range, point at the batter
uv run baseball-thing practice.mp4 --search 12,16 --target-point 0.45,0.6
```

Run `uv run baseball-thing --help` for all options. These are the useful ones:

| Option | Purpose |
| --- | --- |
| `--height` / `--ref-line` + `--ref-length` / `--calibrate-interactive` | pixel → real-world scale |
| `--fps` | true capture rate of slow-motion footage that doesn't record it (see *Frame rate and timing*) |
| `--bats R\|L\|auto` | handedness (auto-detection explains its reasoning in the log) |
| `--start` / `--end` / `--search` | manual swing window, or restrict auto-detection |
| `--model lite\|full\|heavy` | accuracy vs speed (full ≈ 30–40 fps on a laptop CPU) |
| `--visibility-threshold` | below this, landmarks are treated as occluded |
| `--smooth-seconds` | Savitzky–Golay window (default 0.09 s) |
| `--rotation-source 3d\|2d` | 3D world landmarks (any view) or image-plane angles (overhead camera only) |
| `--bat-tip-roi X,Y,W,H\|select` | optional bat-tip tracking extension |
| `--open` | open the HTML report in your browser when the analysis finishes |

## Outputs

Written to `output/<video name>/` (or `-o DIR`):

| File | Contents |
| --- | --- |
| **`<name>_report.html`** | **the interactive report: double-click to open in a browser** (see below) |
| `<name>_annotated.mp4` | skeleton (lead side orange, trail side blue), hand-path trail, HUD with live hand speed, hip–shoulder separation and swing phase |
| `swing_metrics.csv` | one row per metric: SI value, US value, raw pixels, frame and time of peaks |
| `swing_metrics.json` | the same, nested, plus video info, calibration, tracking quality, swing events and notes |
| `swing_timeseries.csv` | per-frame smoothed signals (speeds, angles, angular velocities, separation, head, stride) |
| `swing_kinematics.png` | hand speed, angular velocity and separation vs time; swing window shaded |
| `swing_path_head.png` | hand (and bat-tip) path in the image plane; head displacement vs time |
| `pose_track.npz` | cached raw landmarks (`--reuse-tracking` skips re-tracking) |

A summary table is also printed to the console.

### The HTML report

`<name>_report.html` is a single file that works offline. From Windows, open the `output\<name>` folder in
Explorer (`explorer.exe output/<name>` from WSL) and double-click it, or add `--open` to the command. It shows:

- summary tiles: peak hand speed (with lead/trail wrist and swing average), peak and average hip, torso and
  shoulder rotation, peak hip–shoulder separation, max stride, max head movement, load-to-contact time and
  hand-path length with attack angle;
- the annotated video with slow-motion (0.1×–1×) and frame stepping (`,` and `.` keys), synced to the charts.
  Click any chart to jump the video to that moment;
- the kinematic sequence (when hips, torso, shoulders and hands peak relative to contact) with a verdict;
- interactive charts: hand speed, rotational speed, separation, head movement, foot spread and hand path. Hover
  for values, or use the "Show table" toggle;
- every metric in one table, a units switch (mph/in, m/s/cm, pixels), light/dark theme, and data-quality flags.

Keep the report in the same folder as `<name>_annotated.mp4`; it plays the video from there.

## Pipeline

```text
video ─▶ pose tracking ─▶ calibration ─▶ gap-fill + smoothing ─▶ swing window ─▶ metrics ─▶ report / charts / video
         (MediaPipe,      (height or     (Savitzky–Golay,       (auto or
          batter picked    ref. line)     derivatives)           manual)
          by continuity)
```

| Module | Responsibility |
| --- | --- |
| `video_io.py` | open/validate video, FPS (with override), frame iteration |
| `pose_tracker.py` | MediaPipe Tasks API in VIDEO mode, batter selection among several people, duplicate-frame detection, model download, cache |
| `calibration.py` | length parsing, skeleton-based body scale, height or reference-line calibration |
| `signal_processing.py` | gap filling, Savitzky–Golay smoothing/derivatives, angle unwrapping |
| `biomechanics.py` | per-frame kinematics and the summary metrics |
| `swing_window.py` | contact / foot-plant / window detection, handedness inference |
| `bat_tracker.py` | optional CSRT bat-tip tracking |
| `visualizer.py`, `charts.py`, `report.py` | annotated video, matplotlib charts, table/CSV/JSON |
| `main.py` | CLI |

## Metric definitions

All velocity metrics report an **average over the swing window** and a **peak**, taken from the start of the
window to 0.1 s after estimated contact (later in the follow-through the wrists are often blurred or hidden, so
speed spikes there are mostly tracking noise). All distance metrics report a **maximum**. Linear quantities are measured in the image plane and then scaled.

| Metric | Definition |
| --- | --- |
| **Hand speed** | Speed of the lead wrist, trail wrist and their midpoint ("hands"). When one wrist is occluded, the hands signal falls back to the visible wrist, since both hold the bat. |
| **Angular velocity** | Rate of change of segment heading about the vertical axis, from MediaPipe 3D world landmarks. *Hips*: left→right hip line. *Shoulders*: shoulder line. *Torso*: normal of the plane spanned by the spine (mid-hip→mid-shoulder) and the mean of the hip and shoulder lines, so it describes the trunk as a whole. Average and peak of \|ω\|. |
| **Peak timing order** | Order of the hip, torso, shoulder and hand peaks, compared with the ideal proximal-to-distal kinematic sequence. |
| **Head displacement** | Head = mean of nose and ears. Displacement from its median position over the first 0.1 s of the window: max total, max horizontal, max vertical and max drop. |
| **Hip–shoulder separation (X-factor)** | \|shoulder heading − hip heading\|. Reports the peak between window start and contact, plus values at stance, foot plant and estimated contact. |
| **Stride** | Lead-to-trail ankle distance. Stance width (start of window), max stride length up to just after foot plant, stride increase, and max stride as % of height. |
| **Bat path** | Hand path from launch (foot plant) to finish: arc length, max displacement from launch, and **attack angle**, the direction of hand travel above horizontal at estimated contact (+ = upward). With `--bat-tip-roi` the same metrics are computed for the bat tip, plus bat-tip speed. |

**Swing events.** *Contact (est.)* is the peak of hand speed measured relative to the pelvis. Measuring relative
to the pelvis ignores running out of the box and camera panning. Peak hand speed comes a few milliseconds before
true ball contact. Contact is never placed in the first or last 0.05 s of the clip. *Foot plant* is the earlier of
two moments: the lead ankle settling after its stride, or the stride length reaching 95% of its widest. The
second catches hitters whose lead foot keeps pivoting after it lands. The window runs from the earlier
of stride onset or hand-load onset to the end of the follow-through.

**Handedness (`--bats auto`).** The tool combines three 3D cues and logs which ones it used. In order of weight:

1. The direction the hands sweep before contact, compared with the stance foot line.
2. Which foot strides.
3. Which shoulder the hands are set near.

If it reports `LOW CONFIDENCE`, pass `--bats`.

## Frame rate and timing

Any frame rate works, from about 10 fps up to high-speed cameras at 1000+ fps. Every speed is distance divided
by the real time between frames, and that time is worked out per clip:

- **Constant frame rate** (most cameras). Frames are `1 / fps` apart. The container's rate is used when it
  agrees with the frame timestamps, so 29.97 stays 29.97. The measured rate is used when it doesn't.
- **Variable frame rate** (many phone recordings, screen captures, clips with dropped frames). The tool reads
  every frame's own timestamp while tracking. Velocities use the chain rule, *dx/dt = (dx/dframe) / (dt/dframe)*,
  with the same Savitzky–Golay filter on both parts. This is exact for steady motion however uneven the
  spacing. The log, the JSON (`video.timing`) and the report say when a clip is variable-rate.
- **Slow motion.** A slowed-down file plays back slower than it was filmed. If you don't correct for that, every
  speed comes out several times too low. The capture rate is read from the file's metadata when the camera
  writes it (Android's `com.android.capture.fps`). Otherwise pass `--fps 240` (or whatever the capture rate
  was). Times are then rescaled to real time, including the timestamps given to MediaPipe. If neither is
  available and the swing is implausibly slow (hands under 2 body-heights/s), the tool warns that the clip
  looks slowed down.
- **Repeated frames** are detected relative to the motion in nearby frames, not with a fixed threshold. That
  way a batter standing still at 240 fps is not mistaken for a frozen replay.

The smoothing window is set in seconds (`--smooth-seconds`, default 0.09 s), so it covers the same stretch of
the swing at every frame rate. The annotated video is written at the clip's average real frame rate, and the
report links it to the charts by frame number. That keeps them in step for variable-rate and slow-motion clips,
where video time and real time differ.

## Robustness

- **Occlusion and low confidence.** Landmarks below `--visibility-threshold` (visibility and presence) become
  gaps. Gaps of up to 0.1 s are interpolated, and longer gaps stay empty. Filtering runs separately on each
  continuous segment, so values never bleed across a gap. Per-landmark tracking rates appear in the JSON, and
  the log warns about landmarks tracked in less than 60% of frames.
- **Tracking glitches.** Hand speeds above 11 body-heights/s (twice an elite hitter's peak) are discarded as
  identity or left/right swaps.
- **Other people in frame.** Up to 3 poses are detected per frame. The batter is picked as the tallest person
  (or the one nearest `--target-point`) and then followed by hip-centre continuity. Jumps are rejected.
- **Repeated frames.** Slow-motion replays and frame-rate-converted uploads repeat frames, which produces
  zero-then-double velocities. Repeats are detected inside the batter's bounding box (a frame that barely
  changes while its neighbours do) and interpolated over. The effective frame rate is reported.
- **Native log noise.** MediaPipe's C++ layer prints model-loading messages straight to the terminal. They
  are hidden; set `BASEBALL_THING_NATIVE_LOGS=1` to see them when debugging.
- **Filtering.** The Savitzky–Golay derivative is cubic when the window has ≥ 9 frames, which keeps peaks
  within ~1%. Below that it is quadratic, which is more stable but reads peaks low.
- **Bat-tip tracker.** If the bat-tip path comes out shorter than the hand path, the tracker has lost the bat,
  and the tool says so.

## Tests

```bash
uv run pytest
```

Synthetic swings with known answers check the smoothing and derivatives, gap handling, unit parsing,
body-scale calibration, the recovered rotation-rate profile and separation, peak hand speed, swing-window and
contact detection, handedness inference, and duplicate-frame handling.

The full pipeline has been run end to end on a public-domain 30 fps broadcast clip only. It has **not** yet
been validated against motion-capture ground truth. That comparison is the next step for the research question.

---

## Limitations of single-camera analysis and recommended filming setup

**Projection (2D) error.** Speeds, distances, stride, head movement and attack angle are measured in the image
plane. Any motion toward or away from the camera is invisible to them, so they read **low** by the cosine of
the out-of-plane angle. Movement at 30° off the image plane reads 13% low, and at 45° it reads 29% low. Scale
calibration only holds for objects at the batter's distance from the camera. A reference placed nearer or
farther than the batter, and wide-angle lens distortion near the frame edges, both bias every distance.

**Monocular depth (3D) error.** Rotation angles, angular velocities, X-factor and handedness use MediaPipe's
*world* landmarks. These estimate depth from one image using a learned human-body prior. Depth is the
least accurate axis, typically several centimetres off, and worse when the body occludes itself (the far
hip and shoulder during rotation). Expect separation and angular velocity to be correct in trend and timing,
but off by roughly 10–20° and 20–30% in absolute terms compared with marker-based mocap. Treat them as
within-athlete measures (same setup, session to session) rather than numbers to compare with lab norms.

**Camera angle sensitivity.** No single view captures everything:

| View | Good for | Poor for |
| --- | --- | --- |
| **Face-on** (perpendicular to the pitch line, facing the batter's chest; open side) | stride, head drift toward the pitcher, hand path, attack angle, hand speed | hip/shoulder rotation (depth) |
| **Down the line** (behind the catcher or pitcher) | bat path plane, head lateral movement | stride length (along depth), hand speed |
| **Overhead** | true rotation angles (`--rotation-source 2d`) | everything vertical |

**Motion blur and frame rate.** At contact, elite hands move ~9–11 m/s and the barrel 30+ m/s. At 30 fps the
hands travel 30+ cm between frames. Peaks are missed or smeared, the wrists blur, and their confidence drops.
In this tool's own 30 fps test, peak hand speed read ~12 mph, against roughly 20–25 mph typical of good
hitters. Blur at the bat tip defeats correlation tracking at almost any consumer frame rate unless the shutter
is very fast.

### Recommended filming setup

- **Frame rate:** 240 fps if possible (iPhone/Android slo-mo), 120 fps minimum. Check that the file
  stores the capture rate; if not, pass `--fps 240`.
- **Shutter:** 1/1000 s or faster. That needs bright light, ideally outdoors in daylight or a well-lit
  cage, to freeze the hands and bat.
- **Angle:** face-on, perpendicular to the pitcher–catcher line, lens at about hip height, 4–6 m from the batter.
  Use a second down-the-line camera only if you need the bat plane.
- **Framing:** the whole body plus the stride and follow-through in frame, with the batter filling ~60% of the
  frame height. No zoom, pan or digital stabilization during the swing. Use a **tripod**: camera motion is
  read as body motion.
- **Calibration:** put an object of known length (bat on the ground, measuring stick) in the batter's plane
  for one frame and use `--ref-line`. Pass `--height` as well, and the JSON will report the % disagreement
  between the two as a sanity check.
- **Scene:** plain background, contrasting clothing, no one standing near the batter. Optionally put
  bright tape on the bat end for `--bat-tip-roi`.
