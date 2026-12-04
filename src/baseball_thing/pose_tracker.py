"""Pose tracking with the MediaPipe Pose Landmarker (Tasks API).

For each frame we store, for the *batter only*:
  * image landmarks in pixels (x, y) - used for speeds/distances in the image plane,
  * world landmarks in metres (x, y, z, hip-centred) - used for 3D rotation angles,
  * per-landmark visibility and presence scores - used to reject occluded points.

Frames with no detection hold NaN. Broadcast and practice footage often
contains other people (catcher, umpire, coach), so the landmarker is asked
for several poses and the batter is followed by spatial continuity.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Quiet MediaPipe / LiteRT C++ logging before the library is imported.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
from mediapipe.tasks.python import BaseOptions  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402

from . import landmarks as L  # noqa: E402
from .errors import AnalysisError  # noqa: E402
from .timing import FrameTiming  # noqa: E402
from .video_io import VideoInfo, iter_frames_timed  # noqa: E402

log = logging.getLogger(__name__)


@contextlib.contextmanager
def _quiet_native_stderr():
    """Silence C++ log lines (LiteRT / XNNPACK / glog) written straight to file descriptor 2.

    MediaPipe's native layer ignores Python logging and prints a screenful of INFO
    and "Sparsity tensors" lines when a model loads or unloads. Python's own stderr
    is flushed first and restored after. Set BASEBALL_THING_NATIVE_LOGS=1 to see them.
    """
    if os.environ.get("BASEBALL_THING_NATIVE_LOGS"):
        yield
        return
    try:
        sys.stderr.flush()
        saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        yield
        return
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        try:
            sys.stderr.flush()
        except (OSError, ValueError):
            pass
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task")
MODEL_VARIANTS = ("lite", "full", "heavy")

# Skeleton edges for drawing (pairs of landmark indices).
POSE_CONNECTIONS = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]


def ensure_model(variant: str, models_dir: str | Path) -> Path:
    """Return the local path of a pose model, downloading it on first use."""
    if variant not in MODEL_VARIANTS:
        raise AnalysisError(f"Unknown model variant '{variant}'. Choose from {MODEL_VARIANTS}.")
    models_dir = Path(models_dir)
    path = models_dir / f"pose_landmarker_{variant}.task"
    if path.exists() and path.stat().st_size > 0:
        return path
    models_dir.mkdir(parents=True, exist_ok=True)
    url = MODEL_URL.format(v=variant)
    log.info("Downloading MediaPipe pose model (%s) to %s", variant, path)
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise AnalysisError(f"Could not download the pose model from {url}: {exc}. "
                            f"Download it manually to {path}.") from exc
    return path


@dataclass
class PoseTrack:
    """Per-frame landmarks for the tracked batter. N = number of frames."""

    fps: float
    width: int
    height: int
    image_xy: np.ndarray    # (N, 33, 2) pixels, NaN where no detection
    world_xyz: np.ndarray   # (N, 33, 3) metres, hip-centred, NaN where no detection
    visibility: np.ndarray  # (N, 33) 0..1 (likelihood landmark is visible / not occluded)
    presence: np.ndarray    # (N, 33) 0..1 (likelihood landmark is in frame)
    detected: np.ndarray    # (N,) bool - batter found in this frame
    candidates: np.ndarray  # (N,) int - number of people the model found
    duplicate: np.ndarray | None = None  # (N,) bool - frame repeats the previous one (see below)
    frame_times: np.ndarray | None = None  # (N,) decoded timestamps, seconds of file time (NaN if unknown)
    # Real time axis; set by ``apply_timing`` (not saved: it depends on --fps).
    timing: FrameTiming | None = field(default=None, repr=False)

    def __post_init__(self):
        if self.duplicate is None:
            self.duplicate = np.zeros(len(self.detected), dtype=bool)
        if self.frame_times is None:
            self.frame_times = np.full(len(self.detected), np.nan)

    def apply_timing(self, timing: FrameTiming) -> None:
        self.timing = timing
        self.fps = timing.fps

    @property
    def t(self) -> np.ndarray:
        """Real seconds of each frame since the first."""
        return self.timing.t if self.timing is not None else np.arange(self.n_frames) / self.fps

    @property
    def n_frames(self) -> int:
        return len(self.detected)

    def confidence(self) -> np.ndarray:
        """Combined per-landmark confidence (min of visibility and presence)."""
        return np.minimum(self.visibility, self.presence)

    def masked_image_xy(self, threshold: float) -> np.ndarray:
        """Image landmarks with low-confidence / occluded points replaced by NaN."""
        xy = self.image_xy.copy()
        xy[self.confidence() < threshold] = np.nan
        return xy

    def masked_world_xyz(self, threshold: float) -> np.ndarray:
        xyz = self.world_xyz.copy()
        xyz[self.confidence() < threshold] = np.nan
        return xyz

    def quality_report(self, threshold: float) -> dict:
        """Fraction of frames in which each key landmark was confidently tracked."""
        conf = self.confidence()
        n = max(self.n_frames, 1)
        dup_rate = float(self.duplicate.mean()) if n else 0.0
        return {
            "frames": int(self.n_frames),
            "detection_rate": round(float(self.detected.mean()) if n else 0.0, 3),
            "multi_person_frames": int((self.candidates > 1).sum()),
            "duplicate_frames": int(self.duplicate.sum()),
            "effective_fps": round(self.fps * (1 - dup_rate), 2),
            "landmark_confident_rate": {
                name: round(float((conf[:, idx] >= threshold).mean()), 3)
                for name, idx in L.KEY_LANDMARKS.items()
            },
        }

    # --- caching so re-analysis (new window, new calibration) skips tracking ---
    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, fps=self.fps, width=self.width, height=self.height,
                            image_xy=self.image_xy, world_xyz=self.world_xyz,
                            visibility=self.visibility, presence=self.presence,
                            detected=self.detected, candidates=self.candidates,
                            duplicate=self.duplicate, frame_times=self.frame_times)

    @classmethod
    def load(cls, path: str | Path) -> "PoseTrack":
        d = np.load(path)
        return cls(float(d["fps"]), int(d["width"]), int(d["height"]), d["image_xy"],
                   d["world_xyz"], d["visibility"], d["presence"], d["detected"], d["candidates"],
                   d["duplicate"] if "duplicate" in d.files else None,
                   d["frame_times"] if "frame_times" in d.files else None)


# A frame is a duplicate when the batter's region changed by less than this
# (mean absolute grey-level difference, 0-255) ...
DUPLICATE_DIFF_THRESHOLD = 0.5
# ... and by less than this fraction of the largest change among nearby frames.
# The relative test is what makes the rule work at any frame rate: at 240 fps a
# batter standing still also changes very little between frames, but so do all
# the neighbouring frames, whereas a repeated frame sits next to real changes.
DUPLICATE_RELATIVE = 0.25
DUPLICATE_NEIGHBOURS = 4


class _FrameDifference:
    """Measures how much the batter's region changed since the previous frame.

    Slow-motion replays, frame-rate-converted uploads and some screen recordings
    repeat frames. A repeat looks like zero velocity followed by a double-size
    jump, which wrecks derivatives. Repeated frames are later treated as gaps and
    interpolated. Only the batter's bounding box is compared, so a still
    stance in an otherwise busy scene is judged on the batter alone.
    """

    WORK_WIDTH = 480  # compare at reduced resolution; enough to see real motion, ignores fine noise

    def __init__(self):
        self.prev: np.ndarray | None = None

    def __call__(self, frame_bgr: np.ndarray, box: tuple[int, int, int, int] | None) -> float:
        h, w = frame_bgr.shape[:2]
        f = self.WORK_WIDTH / w
        grey = cv2.cvtColor(cv2.resize(frame_bgr, (self.WORK_WIDTH, max(1, int(h * f)))),
                            cv2.COLOR_BGR2GRAY).astype(np.float32)
        prev, self.prev = self.prev, grey
        if prev is None:
            return float("nan")
        # Crop both frames with the same box so only the batter's region is compared.
        if box:
            x0, y0, x1, y1 = (int(v * f) for v in box)
            a, b = grey[y0:y1, x0:x1], prev[y0:y1, x0:x1]
            if a.size >= 64:
                grey, prev = a, b
        return float(np.abs(grey - prev).mean())


def classify_duplicates(diffs: np.ndarray) -> np.ndarray:
    """Repeated frames: (almost) no change, while nearby frames do change."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    out = np.zeros(n, dtype=bool)
    k = DUPLICATE_NEIGHBOURS
    for i in range(n):
        if not np.isfinite(d[i]) or d[i] >= DUPLICATE_DIFF_THRESHOLD:
            continue
        nb = np.concatenate([d[max(0, i - k):i], d[i + 1:i + 1 + k]])
        nb = nb[np.isfinite(nb)]
        if len(nb) and d[i] < DUPLICATE_RELATIVE * nb.max():
            out[i] = True
    return out


def _bbox(xy: np.ndarray, width: int, height: int, pad: float = 0.25) -> tuple[int, int, int, int] | None:
    good = xy[np.isfinite(xy).all(axis=1)]
    if len(good) < 4:
        return None
    (x0, y0), (x1, y1) = good.min(axis=0), good.max(axis=0)
    px, py = (x1 - x0) * pad + 10, (y1 - y0) * pad + 10
    return int(max(0, x0 - px)), int(max(0, y0 - py)), int(min(width, x1 + px)), int(min(height, y1 + py))


@dataclass
class _PoseShape:
    center: np.ndarray  # hip centre, px
    height: float       # vertical extent of confident landmarks, px
    torso: float        # mid-hip to mid-shoulder, px


def _describe(pose, width: int, height: int) -> _PoseShape:
    pts = np.array([[lm.x * width, lm.y * height] for lm in pose])
    vis = np.array([lm.visibility or 0.0 for lm in pose])
    good = pts[vis > 0.5] if (vis > 0.5).sum() >= 4 else pts
    hip = pts[[L.LEFT_HIP, L.RIGHT_HIP]].mean(axis=0)
    sh = pts[[L.LEFT_SHOULDER, L.RIGHT_SHOULDER]].mean(axis=0)
    return _PoseShape(hip, float(np.ptp(good[:, 1])), float(np.linalg.norm(sh - hip)))


class _BatterSelector:
    """Pick the batter among the detected people and keep following them.

    Acquisition: the person nearest ``target_point`` if given, otherwise the
    tallest person (the batter stands; the catcher crouches).

    Following: a detection is only accepted as the batter if it
      * is the batter's size and shape: torso length and standing extent within
        a range of the batter's recent median. This rejects the "ghost" poses the
        model sometimes returns when the real batter is motion-blurred, for example
        a flat skeleton smeared between the catcher and the batter's feet;
      * is close to where the batter was. The hip centre may move at most
        ~0.1 body heights plus 1.5 body heights/s since the last accepted frame.
    Distances are in body heights, so the rules hold at any zoom or resolution.
    After ``reacquire_after`` frames with no acceptable match (e.g. a camera
    cut), the batter is acquired afresh.
    """

    TORSO_RANGE = (0.6, 1.6)
    MIN_HEIGHT_RATIO = 0.55

    def __init__(self, fps: float, width: int, height: int, target_point: tuple[float, float] | None):
        self.fps, self.width, self.height = fps, width, height
        self.target = None if target_point is None else np.asarray(target_point, float) * [width, height]
        self.last: _PoseShape | None = None
        self.frames_lost = 0
        self.reacquire_after = max(int(0.5 * fps), 3)
        self.heights: deque[float] = deque(maxlen=max(int(fps), 10))
        self.torsos: deque[float] = deque(maxlen=max(int(fps), 10))
        self.rejected = 0

    def _plausible(self, d: _PoseShape) -> bool:
        if len(self.heights) < 3:
            return True
        ref_h, ref_t = float(np.median(self.heights)), float(np.median(self.torsos))
        return (self.TORSO_RANGE[0] * ref_t <= d.torso <= self.TORSO_RANGE[1] * ref_t
                and d.height >= self.MIN_HEIGHT_RATIO * ref_h)

    def choose(self, poses) -> tuple[int, _PoseShape] | None:
        """Index (and shape) of the batter among ``poses``, or None. Does not change state."""
        if not poses:
            return None
        shapes = [_describe(p, self.width, self.height) for p in poses]
        ok = [k for k, d in enumerate(shapes) if self._plausible(d)]
        if not ok:
            return None
        if self.last is None:
            if self.target is not None:
                idx = min(ok, key=lambda k: np.linalg.norm(shapes[k].center - self.target))
            else:
                idx = max(ok, key=lambda k: shapes[k].height)
            return idx, shapes[idx]
        idx = min(ok, key=lambda k: np.linalg.norm(shapes[k].center - self.last.center))
        body = float(np.median(self.heights)) if self.heights else shapes[idx].height
        allowed = body * (0.1 + 1.5 * (1 + self.frames_lost) / self.fps)
        if np.linalg.norm(shapes[idx].center - self.last.center) > allowed:
            return None
        return idx, shapes[idx]

    def commit(self, shape: _PoseShape) -> None:
        """Record that ``shape`` was accepted as the batter in this frame."""
        self.last, self.frames_lost = shape, 0
        self.heights.append(shape.height)
        self.torsos.append(shape.torso)

    def miss(self, had_candidates: bool) -> None:
        """Record a frame with no acceptable batter."""
        self.rejected += int(had_candidates)
        self.frames_lost += 1
        if self.last is not None and self.frames_lost >= self.reacquire_after:
            self.last = None  # lost for too long (camera cut?): start over
            self.heights.clear()
            self.torsos.clear()


# Left/right landmark pairs of the lower body, swapped together when the model
# mixes up which leg is which.
_LEG_PAIRS = [(L.LEFT_KNEE, L.RIGHT_KNEE), (L.LEFT_ANKLE, L.RIGHT_ANKLE),
              (L.LEFT_HEEL, L.RIGHT_HEEL), (31, 32)]  # 31/32 = foot index (toes)


def fix_leg_swaps(track: "PoseTrack") -> int:
    """Undo frames where the model labels the left leg as the right and vice versa.

    A swap shows up as both knees and ankles each sitting where the *other* side
    was in the previous frame. Batters' legs never cross, so whenever the swapped
    labelling fits the previous frame much better, the labels are swapped back
    (image, world, visibility and presence together). Returns the number of fixes.
    """
    fixes, prev = 0, None
    li = [a for a, _ in _LEG_PAIRS[:2]]
    ri = [b for _, b in _LEG_PAIRS[:2]]
    for i in range(track.n_frames):
        if not track.detected[i]:
            continue
        xy = track.image_xy[i]
        if prev is not None:
            p = track.image_xy[prev]
            same = np.linalg.norm(xy[li] - p[li], axis=1).sum() + np.linalg.norm(xy[ri] - p[ri], axis=1).sum()
            swap = np.linalg.norm(xy[li] - p[ri], axis=1).sum() + np.linalg.norm(xy[ri] - p[li], axis=1).sum()
            if swap < 0.5 * same:
                for a, b in _LEG_PAIRS:
                    for arr in (track.image_xy, track.world_xyz, track.visibility, track.presence):
                        arr[i, [a, b]] = arr[i, [b, a]]
                fixes += 1
        prev = i
    return fixes


def _progress(done: int, total: int, t0: float) -> None:
    pct = min(100.0, 100.0 * done / max(total, 1))
    rate = done / max(time.time() - t0, 1e-6)
    print(f"\r  tracking frame {done}/{total} ({pct:5.1f}%, {rate:4.1f} fps)",
          end="", file=sys.stderr, flush=True)


def track_video(
    info: VideoInfo,
    model_path: str | Path,
    *,
    num_poses: int = 3,
    min_detection_confidence: float = 0.5,
    min_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    target_point: tuple[float, float] | None = None,
    show_progress: bool = True,
) -> PoseTrack:
    """Run the Pose Landmarker over every frame of the video."""
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=num_poses,
        min_pose_detection_confidence=min_detection_confidence,
        min_pose_presence_confidence=min_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    selector = _BatterSelector(info.fps, info.width, info.height, target_point)
    frame_diff = _FrameDifference()
    last_box = None
    rows_xy, rows_world, rows_vis, rows_pres, rows_det, rows_cand, rows_diff = [], [], [], [], [], [], []
    stamps: list[float] = []
    nan_xy = np.full((L.NUM_LANDMARKS, 2), np.nan)
    nan_world = np.full((L.NUM_LANDMARKS, 3), np.nan)
    zeros = np.zeros(L.NUM_LANDMARKS)

    total = max(info.frame_count, 1)
    t0 = time.time()
    last_ts = -1
    redetect_options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=num_poses,
        min_pose_detection_confidence=min_detection_confidence,
        min_pose_presence_confidence=min_presence_confidence,
    )
    redetected = 0
    slow_factor = info.playback_fps / info.true_fps if info.true_fps else 1.0  # file time -> real time
    stack = contextlib.ExitStack()
    try:
        with _quiet_native_stderr():  # model loading prints a screenful of C++ log lines
            landmarker = stack.enter_context(vision.PoseLandmarker.create_from_options(options))
            redetector = stack.enter_context(vision.PoseLandmarker.create_from_options(redetect_options))
    except BaseException:
        stack.close()
        raise
    i = -1
    with stack:
        for i, frame, stamp in iter_frames_timed(info.path):
            stamps.append(stamp)
            # VIDEO mode needs strictly increasing integer-millisecond timestamps. Use the
            # file's own timestamp when there is one (variable frame rate), else i / fps;
            # above 1000 fps the +1 ms floor keeps them increasing.
            # Real time, not file time: MediaPipe's landmark smoothing is tuned in real
            # seconds, so a slow-motion file must not look 8x slower than it was.
            ms = (stamp * 1000.0 * slow_factor if np.isfinite(stamp)
                  else i * 1000.0 / info.fps)
            ts = max(int(round(ms)), last_ts + 1)
            last_ts = ts
            rows_diff.append(frame_diff(frame, last_box))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            try:
                if i == 0:
                    with _quiet_native_stderr():  # first inference logs a harmless projection warning
                        result = landmarker.detect_for_video(image, ts)
                else:
                    result = landmarker.detect_for_video(image, ts)
                poses, worlds = result.pose_landmarks, result.pose_world_landmarks
            except Exception as exc:  # a corrupt frame should not end the run
                log.warning("Pose detection failed on frame %d: %s", i, exc)
                poses, worlds = [], []

            choice = selector.choose(poses)
            had_candidates = bool(poses)
            if choice is None:
                # VIDEO mode follows the region where it last saw a person, so once it
                # latches onto something else (a ghost, the catcher) it stops looking for
                # the batter. Retry the frame with a fresh full-frame detection.
                try:
                    fresh = redetector.detect(image)
                    choice = selector.choose(fresh.pose_landmarks)
                    if choice is not None:
                        poses, worlds = fresh.pose_landmarks, fresh.pose_world_landmarks
                        redetected += 1
                    had_candidates = had_candidates or bool(fresh.pose_landmarks)
                except Exception as exc:
                    log.warning("Re-detection failed on frame %d: %s", i, exc)
            rows_cand.append(len(poses))
            if choice is None:
                selector.miss(had_candidates)
            else:
                selector.commit(choice[1])
            idx = None if choice is None else choice[0]
            if idx is None:
                rows_xy.append(nan_xy); rows_world.append(nan_world)
                rows_vis.append(zeros); rows_pres.append(zeros); rows_det.append(False)
            else:
                pose, world = poses[idx], worlds[idx]
                rows_xy.append(np.array([[lm.x * info.width, lm.y * info.height] for lm in pose]))
                rows_world.append(np.array([[lm.x, lm.y, lm.z] for lm in world]))
                rows_vis.append(np.array([lm.visibility or 0.0 for lm in pose]))
                rows_pres.append(np.array([lm.presence or 0.0 for lm in pose]))
                rows_det.append(True)
                last_box = _bbox(rows_xy[-1], info.width, info.height)

            if show_progress and (i % 15 == 0):
                _progress(i + 1, total, t0)
        with _quiet_native_stderr():  # unloading the models logs too
            stack.close()
    if show_progress and i >= 0:
        _progress(i + 1, i + 1, t0)  # the container's frame count is only an estimate
        print(file=sys.stderr)

    if not rows_det:
        raise AnalysisError("No frames could be decoded from the video.")
    track = PoseTrack(info.fps, info.width, info.height, np.stack(rows_xy), np.stack(rows_world),
                      np.stack(rows_vis), np.stack(rows_pres), np.array(rows_det), np.array(rows_cand),
                      classify_duplicates(np.array(rows_diff)), np.array(stamps, dtype=float))
    if redetected:
        log.info("Recovered the batter in %d frame(s) by re-detecting from scratch.", redetected)
    if selector.rejected:
        log.info("Rejected %d implausible or out-of-place detection(s) (not the batter).", selector.rejected)
    swaps = fix_leg_swaps(track)
    if swaps:
        log.info("Corrected left/right leg labels in %d frame(s).", swaps)
    rate = track.detected.mean()
    if rate == 0:
        raise AnalysisError("No person was detected in any frame. Check that the batter is fully "
                            "in frame and well lit, or lower --min-detection-confidence.")
    if rate < 0.5:
        log.warning("Batter detected in only %.0f%% of frames; metrics may be unreliable.", 100 * rate)
    dup_rate = track.duplicate.mean()
    if dup_rate > 0.1:
        log.warning("%.0f%% of frames repeat the previous frame (slow-motion replay or frame-rate "
                    "conversion?). Effective frame rate is ~%.1f fps; repeats are interpolated over. "
                    "If this is slowed-down footage, pass the true capture rate with --fps.",
                    100 * dup_rate, info.fps * (1 - dup_rate))
    return track
