"""Video ingestion: probing metadata (FPS, size, length) and iterating frames.

Frame rate matters more than anything else in this project: every velocity is
distance / time. The container's nominal rate is only a starting point: the
tracker records every frame's real timestamp (see ``timing.py``), which handles
variable-frame-rate phone video. Slow-motion clips often report the *playback*
rate (e.g. 30 fps) rather than the *capture* rate (e.g. 240 fps); Android writes
the capture rate into the file's metadata, which is read here, and ``--fps``
overrides it for anything else.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .errors import AnalysisError

log = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
FALLBACK_FPS = 30.0


@dataclass
class VideoInfo:
    path: str
    fps: float          # best estimate of the real capture rate (refined after decoding, see timing.py)
    fps_source: str     # "container", "user override", "slow-motion metadata" or "fallback"
    playback_fps: float  # the container's nominal (playback) rate
    true_fps: float | None  # capture rate when known to differ from playback (--fps / metadata)
    frame_count: int  # container estimate; the tracker counts the frames it actually decodes
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else float("nan")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["duration_s"] = round(self.duration_s, 3)
        return d


def probe_video(path: str | Path, fps_override: float | None = None) -> VideoInfo:
    """Open a video and read its metadata, validating the file on the way."""
    path = Path(path)
    if not path.exists():
        raise AnalysisError(f"Video file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise AnalysisError(
            f"Unsupported video extension '{path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise AnalysisError(f"OpenCV could not open the video: {path}")
        container_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise AnalysisError(f"Video contains no decodable frames: {path}")
        # Trust the decoded frame size (it reflects auto-rotation of phone video).
        height, width = frame.shape[:2]
    finally:
        cap.release()

    playback = container_fps if 1.0 <= container_fps <= 10000.0 else None
    capture = _capture_fps_metadata(path)
    true_fps = None
    if fps_override:
        fps, source, true_fps = float(fps_override), "user override", float(fps_override)
    elif capture and playback and capture > 1.2 * playback:
        fps, source, true_fps = capture, "slow-motion metadata", capture
        log.info("Slow-motion clip: captured at %.0f fps, stored for %.0f fps playback. "
                 "Using the capture rate.", capture, playback)
    elif playback:
        fps, source = playback, "container"
    else:
        log.warning("Container FPS (%.2f) is missing or implausible; using frame timestamps or %.0f fps. "
                    "Pass --fps to set the true capture rate.", container_fps, FALLBACK_FPS)
        fps, source = FALLBACK_FPS, "fallback"

    return VideoInfo(str(path), fps, source, playback or fps, true_fps, frame_count, width, height)


# Tags where cameras record the real capture rate of slow-motion video.
_CAPTURE_FPS_TAGS = ("com.android.capture.fps", "com.apple.quicktime.capture.fps", "capture_fps")


def _capture_fps_metadata(path: Path) -> float | None:
    """Capture frame rate stored in the file's metadata (slow-motion phone video), if any."""
    exe = shutil.which("ffprobe")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "-v", "error", "-show_entries", "format_tags:stream_tags",
                              "-of", "json", str(path)], capture_output=True, text=True, timeout=30)
        data = json.loads(out.stdout or "{}")
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    tags = dict((data.get("format") or {}).get("tags") or {})
    for st in data.get("streams") or []:
        tags.update(st.get("tags") or {})
    for key in _CAPTURE_FPS_TAGS:
        for k, v in tags.items():
            if k.lower() == key:
                try:
                    fps = float(v)
                except ValueError:
                    continue
                if 1.0 <= fps <= 10000.0:
                    return fps
    return None


def warn_if_low_fps(fps: float) -> None:
    if fps < 60:
        cm = 1000.0 / fps  # hands move ~10 m/s near contact
        log.warning("Video is %.0f fps. The hands move ~%.0f cm between frames near contact at this rate, "
                    "so peak speeds will be under-estimated; 120-240 fps is recommended.", fps, cm)
    if fps < 20:
        log.warning("Below 20 fps the swing spans only a few frames; treat every speed and timing "
                    "number as a rough estimate.")


def iter_frames(path: str | Path, start: int = 0, stop: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(frame_index, bgr_frame)`` for frames in ``[start, stop)``.

    Frames are read sequentially (seeking is unreliable for many codecs), so
    frames before ``start`` are decoded and discarded.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise AnalysisError(f"OpenCV could not open the video: {path}")
    try:
        idx = 0
        while True:
            if stop is not None and idx >= stop:
                break
            ok, frame = cap.read()
            if not ok:
                break
            if idx >= start:
                yield idx, frame
            idx += 1
    finally:
        cap.release()


def iter_frames_timed(path: str | Path) -> Iterator[tuple[int, np.ndarray, float]]:
    """Yield ``(frame_index, bgr_frame, timestamp_s)`` for every frame.

    The timestamp is the decoder's presentation time for that frame (file time,
    so a slow-motion file reports playback time). NaN when the backend has none.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise AnalysisError(f"OpenCV could not open the video: {path}")
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            yield idx, frame, (ms / 1000.0 if ms is not None and np.isfinite(ms) else float("nan"))
            idx += 1
    finally:
        cap.release()


def read_frame(path: str | Path, index: int) -> np.ndarray:
    """Return a single frame (BGR)."""
    for _, frame in iter_frames(path, index, index + 1):
        return frame
    raise AnalysisError(f"Frame {index} could not be read from {path}")
