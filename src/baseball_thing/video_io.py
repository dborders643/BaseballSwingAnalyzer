"""Video ingestion: probing metadata (FPS, size, length) and iterating frames.

Frame rate matters more than anything else in this project: every velocity is
``displacement * fps``. Phone slow-motion clips sometimes report the *playback*
rate (e.g. 30 fps) rather than the *capture* rate (e.g. 240 fps), so the probed
value can be overridden from the command line.
"""

from __future__ import annotations

import logging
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
    fps: float
    fps_source: str  # "container" or "user override" or "fallback"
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

    if fps_override:
        fps, source = float(fps_override), "user override"
    elif 1.0 <= container_fps <= 2000.0:
        fps, source = container_fps, "container"
    else:
        log.warning("Container FPS (%.2f) is missing or implausible; assuming %.0f fps. "
                    "Pass --fps to set the true capture rate.", container_fps, FALLBACK_FPS)
        fps, source = FALLBACK_FPS, "fallback"

    if fps < 60:
        log.warning("Video is %.0f fps. Wrists move ~25-35 cm per frame at contact at this rate, "
                    "so peak speeds will be under-estimated; 120-240 fps is recommended.", fps)

    return VideoInfo(str(path), fps, source, frame_count, width, height)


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


def read_frame(path: str | Path, index: int) -> np.ndarray:
    """Return a single frame (BGR)."""
    for _, frame in iter_frames(path, index, index + 1):
        return frame
    raise AnalysisError(f"Frame {index} could not be read from {path}")
