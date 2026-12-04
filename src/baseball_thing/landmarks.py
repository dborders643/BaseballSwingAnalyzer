"""MediaPipe Pose landmark indices and lead/trail side mapping.

MediaPipe names landmarks by the *person's* anatomical side (LEFT_WRIST is the
batter's left wrist, regardless of which side of the image it appears on).
For a right-handed batter the lead side (toward the pitcher) is the left side.
"""

from __future__ import annotations

NOSE = 0
LEFT_EAR, RIGHT_EAR = 7, 8
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
LEFT_HEEL, RIGHT_HEEL = 29, 30

NUM_LANDMARKS = 33

# Landmarks the metrics depend on; used for data-quality reporting.
KEY_LANDMARKS = {
    "nose": NOSE, "left_ear": LEFT_EAR, "right_ear": RIGHT_EAR,
    "left_shoulder": LEFT_SHOULDER, "right_shoulder": RIGHT_SHOULDER,
    "left_elbow": LEFT_ELBOW, "right_elbow": RIGHT_ELBOW,
    "left_wrist": LEFT_WRIST, "right_wrist": RIGHT_WRIST,
    "left_hip": LEFT_HIP, "right_hip": RIGHT_HIP,
    "left_knee": LEFT_KNEE, "right_knee": RIGHT_KNEE,
    "left_ankle": LEFT_ANKLE, "right_ankle": RIGHT_ANKLE,
}

_SIDE = {
    "left": {"shoulder": LEFT_SHOULDER, "elbow": LEFT_ELBOW, "wrist": LEFT_WRIST,
             "hip": LEFT_HIP, "knee": LEFT_KNEE, "ankle": LEFT_ANKLE},
    "right": {"shoulder": RIGHT_SHOULDER, "elbow": RIGHT_ELBOW, "wrist": RIGHT_WRIST,
              "hip": RIGHT_HIP, "knee": RIGHT_KNEE, "ankle": RIGHT_ANKLE},
}


def side_index(side: str, joint: str) -> int:
    """Landmark index of ``joint`` ('wrist', 'ankle', ...) on anatomical ``side`` ('left'/'right')."""
    return _SIDE[side][joint]


def other_side(side: str) -> str:
    return "right" if side == "left" else "left"


def lead_side_for_batter(bats: str) -> str:
    """'R' (right-handed batter) -> lead side 'left'; 'L' -> 'right'."""
    return "left" if bats.upper() == "R" else "right"
