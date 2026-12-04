"""Tests on synthetic data with known answers (no video or model download needed)."""

import numpy as np
import pytest

from baseball_thing import landmarks as L
from baseball_thing import signal_processing as sp
from baseball_thing.biomechanics import compute_kinematics, summarize
from baseball_thing.calibration import (SEGMENT_CHAIN_FRACTION, build_calibration,
                                        estimate_body_height_px, parse_length)
from baseball_thing.pose_tracker import PoseTrack
from baseball_thing.swing_window import detect_swing_window, infer_lead_side

FPS = 240.0
N = 480
HEIGHT_PX = 800.0


# --------------------------------------------------------------------------- #
# Units and signal processing
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("text, metres", [
    ("73in", 73 * 0.0254), ("73", 73 * 0.0254), ("185cm", 1.85), ("1.85m", 1.85),
    ("6'1\"", 73 * 0.0254), ("6'1", 73 * 0.0254), ("6ft1in", 73 * 0.0254), ("6ft", 72 * 0.0254),
    ("34 in", 34 * 0.0254),
])
def test_parse_length(text, metres):
    assert parse_length(text) == pytest.approx(metres)


def test_parse_length_rejects_garbage():
    with pytest.raises(ValueError):
        parse_length("tall")


def test_fill_gaps_only_bridges_short_interior_gaps():
    x = np.arange(20, dtype=float)
    x[3:5] = np.nan      # short gap -> filled
    x[10:16] = np.nan    # long gap -> stays NaN
    x[0] = np.nan        # edge -> stays NaN
    out = sp.fill_gaps(x, max_gap=3)
    assert out[3] == pytest.approx(3) and out[4] == pytest.approx(4)
    assert np.isnan(out[10:16]).all() and np.isnan(out[0])


def test_savgol_derivative_recovers_velocity_and_respects_gaps():
    t = np.arange(200) / FPS
    x = 3.0 * t + np.random.default_rng(0).normal(0, 0.001, t.size)
    x[90:110] = np.nan
    v = sp.derivative(x, FPS, sp.savgol_window(FPS, 0.07))
    good = np.isfinite(v)
    assert np.isnan(v[90:110]).all()
    assert np.allclose(v[good], 3.0, atol=0.3)


def test_unwrap_handles_180_crossing():
    a = sp.wrap_deg(np.linspace(150, 210, 50))  # crosses +180 -> -180
    assert np.allclose(np.diff(sp.unwrap_deg(a)), 60 / 49)


# --------------------------------------------------------------------------- #
# Synthetic swing
# --------------------------------------------------------------------------- #

HIP_OMEGA = 400.0       # deg/s, peak of a smooth (Gaussian) rotation-rate profile
HIP_PEAK_T, HIP_SIGMA = 1.16, 0.06  # trunk peaks just before the hands
SEP_DEG = 30.0          # shoulders lead hips by this much
CONTACT_T = 1.2         # s
PEAK_HAND_PX_S = 4000.0


def _hip_omega(t):
    return HIP_OMEGA * np.exp(-0.5 * ((t - HIP_PEAK_T) / HIP_SIGMA) ** 2)


def _synthetic_track(lead="left") -> PoseTrack:
    """A batter facing the camera: fixed legs, rotating trunk (world), hands with a speed peak."""
    t = np.arange(N) / FPS
    xy = np.zeros((N, 33, 2))
    world = np.zeros((N, 33, 3))
    cx, foot_y = 960.0, 1000.0
    H = HEIGHT_PX
    # Upright legs/trunk using the anthropometric fractions used by the calibration.
    for side, dx in (("left", 120.0), ("right", -120.0)):
        xy[:, L.side_index(side, "ankle")] = (cx + dx, foot_y - 0.039 * H)
        xy[:, L.side_index(side, "knee")] = (cx + dx, foot_y - 0.285 * H)
        xy[:, L.side_index(side, "hip")] = (cx + dx, foot_y - 0.530 * H)
        xy[:, L.side_index(side, "shoulder")] = (cx + dx, foot_y - 0.818 * H)
    xy[:, L.NOSE] = (cx, foot_y - 0.92 * H)
    xy[:, [L.LEFT_EAR, L.RIGHT_EAR]] = xy[:, [L.NOSE]]

    # Hands: move horizontally with a Gaussian speed profile peaking at CONTACT_T.
    sigma = 0.05
    speed = PEAK_HAND_PX_S * np.exp(-0.5 * ((t - CONTACT_T) / sigma) ** 2)
    hx = cx + np.cumsum(speed) / FPS * (1 if lead == "left" else -1)
    for w in (L.LEFT_WRIST, L.RIGHT_WRIST):
        xy[:, w, 0], xy[:, w, 1] = hx, foot_y - 0.6 * H

    # World: hips rotate with a bell-shaped rate profile; shoulders lead by SEP_DEG.
    yaw = np.cumsum(_hip_omega(t)) / FPS
    for name, (li, ri), half, off, y in (("hip", (L.LEFT_HIP, L.RIGHT_HIP), 0.15, 0.0, 0.0),
                                          ("sh", (L.LEFT_SHOULDER, L.RIGHT_SHOULDER), 0.2, SEP_DEG, -0.5)):
        a = np.radians(yaw + off)
        right = np.stack([half * np.cos(a), np.full(N, y), half * np.sin(a)], axis=1)
        world[:, ri], world[:, li] = right, -right * [1, -1, 1] + [0, 2 * y, 0]
    # Ankles spread along x (left ankle at +x) and hands sweep toward the lead foot.
    world[:, L.LEFT_ANKLE] = (0.35, 0.9, 0.0)
    world[:, L.RIGHT_ANKLE] = (-0.35, 0.9, 0.0)
    for w in (L.LEFT_WRIST, L.RIGHT_WRIST):
        world[:, w, 0] = (hx - cx) / H * 1.8
        world[:, w, 1] = -0.2
    vis = np.ones((N, 33))
    return PoseTrack(FPS, 1920, 1080, xy, world, vis, vis.copy(), np.ones(N, bool), np.ones(N, int))


def test_body_height_from_segments():
    track = _synthetic_track()
    h, _ = estimate_body_height_px(track.image_xy)
    assert h == pytest.approx(HEIGHT_PX, rel=0.01)
    calib = build_calibration(track.image_xy, batter_height_m=1.80)
    assert calib.meters_per_px == pytest.approx(1.80 / HEIGHT_PX, rel=0.01)
    assert SEGMENT_CHAIN_FRACTION == pytest.approx(0.779)


def test_kinematics_window_and_metrics():
    track = _synthetic_track()
    calib = build_calibration(track.image_xy, batter_height_m=1.80)
    kin = compute_kinematics(track, "left", body_height_px=calib.body_height_px)

    # The rotation-rate profile and the constant separation are recovered.
    assert np.nanmax(np.abs(kin.hip_ang_vel - _hip_omega(kin.t))) < 0.03 * HIP_OMEGA  # cumsum adds a half-frame lag
    assert np.allclose(kin.separation, SEP_DEG, atol=0.5)

    window = detect_swing_window(kin, calib.body_height_px)
    assert abs(window.contact / FPS - CONTACT_T) < 0.01
    assert window.start < window.contact < window.end

    m = summarize(kin, window, calib)
    peak = m["hand_speed"]["hands_midpoint"]["peak"]
    assert peak["px_s"] == pytest.approx(PEAK_HAND_PX_S, rel=0.03)
    assert peak["m_s"] == pytest.approx(PEAK_HAND_PX_S * 1.80 / HEIGHT_PX, rel=0.04)
    assert m["angular_velocity"]["hips"]["peak_deg_s"] == pytest.approx(HIP_OMEGA, rel=0.02)
    assert m["angular_velocity"]["hips"]["peak_event"]["time_s"] == pytest.approx(HIP_PEAK_T, abs=0.005)
    # Head never moves in the synthetic clip.
    assert m["head_displacement"]["max_total"]["px"] == pytest.approx(0, abs=1e-6)
    # Hands move horizontally: attack angle ~0.
    assert abs(m["bat_path"]["hands"]["attack_angle_deg"]) < 1.0


@pytest.mark.parametrize("lead", ["left", "right"])
def test_lead_side_inference_from_swing_direction(lead):
    track = _synthetic_track(lead)
    kin = compute_kinematics(track, "left", body_height_px=HEIGHT_PX)
    side, msg = infer_lead_side(kin)
    assert side == lead, msg


def test_occluded_frames_are_bridged_and_duplicates_ignored():
    track = _synthetic_track()
    # Short occlusion of the wrists, and a run of duplicated frames.
    track.visibility[280:284, [L.LEFT_WRIST, L.RIGHT_WRIST]] = 0.1
    track.duplicate = np.zeros(N, bool)
    track.duplicate[200:203] = True
    track.image_xy[200:203] = track.image_xy[199]  # what a repeated frame looks like
    kin = compute_kinematics(track, "left", body_height_px=HEIGHT_PX)
    assert np.isfinite(kin.hands_speed[280:284]).all()
    # No artificial zero-speed dip at the duplicated frames.
    assert kin.hands_speed[201] > 0.5 * kin.hands_speed[198]


def test_follow_through_hand_burst_is_not_mistaken_for_contact():
    """Hands whipping over the shoulder after contact (no trunk rotation) must not win."""
    track = _synthetic_track()
    t = np.arange(N) / FPS
    burst = 1.3 * PEAK_HAND_PX_S * np.exp(-0.5 * ((t - 1.6) / 0.04) ** 2)  # faster, but trunk is still
    for w in (L.LEFT_WRIST, L.RIGHT_WRIST):
        track.image_xy[:, w, 1] -= np.cumsum(burst) / FPS
    kin = compute_kinematics(track, "left", body_height_px=HEIGHT_PX)
    window = detect_swing_window(kin, HEIGHT_PX)
    assert abs(window.contact / FPS - CONTACT_T) < 0.02


def test_html_report_is_self_contained(tmp_path):
    import json
    import re

    from baseball_thing.html_report import write_html_report
    from baseball_thing.report import flatten

    track = _synthetic_track()
    calib = build_calibration(track.image_xy, batter_height_m=1.80)
    kin = compute_kinematics(track, "left", body_height_px=calib.body_height_px)
    window = detect_swing_window(kin, calib.body_height_px)
    metrics = summarize(kin, window, calib)
    report = {"generated_at": "2026-01-01T00:00:00+00:00",
              "video": {"path": "clips/a<b>&\"c.mp4", "fps": FPS, "width": 1920, "height": 1080},
              "batter": {"bats": "R", "handedness_source": "R"}, "calibration": calib.to_dict(),
              "tracking_quality": track.quality_report(0.5), "processing": {"model": "full", "smoothing": "x"},
              "metrics": metrics, "notes": ["x</script><script>alert(1)</script>"]}
    out = write_html_report(report, flatten(metrics), kin, window, calib, tmp_path / "r.html", None)
    html = out.read_text()
    data = re.search(r'<script id="report-data" type="application/json">(.*?)</script>', html, re.S).group(1)
    payload = json.loads(data)  # data block is valid JSON and wasn't cut short by the file name
    assert payload["title"] == 'a<b>&"c.mp4'
    assert payload["notes"] == ["x</script><script>alert(1)</script>"]
    assert payload["metrics"]["hand_speed"]["hands_midpoint"]["peak"]["px_s"] > 0
    assert "a&lt;b&gt;&amp;&quot;c.mp4</title>" in html  # title is escaped
    assert html.count("</script>") == 3  # only the three real script tags close


def _fake_pose(cx, cy, height, width=60.0, img=(1920, 1080)):
    """A standing figure (normalised landmarks) centred at hip (cx, cy) px, or a flat 'ghost'."""
    from types import SimpleNamespace
    pts = np.zeros((33, 2))
    pts[:, 0] = cx + np.linspace(-width / 2, width / 2, 33)
    pts[:, 1] = cy + np.linspace(-0.55 * height, 0.45 * height, 33)
    pts[[L.LEFT_HIP, L.RIGHT_HIP]] = [(cx - 15, cy), (cx + 15, cy)]
    pts[[L.LEFT_SHOULDER, L.RIGHT_SHOULDER]] = [(cx - 25, cy - 0.29 * height), (cx + 25, cy - 0.29 * height)]
    return [SimpleNamespace(x=x / img[0], y=y / img[1], visibility=0.9, presence=0.9) for x, y in pts]


def test_selector_rejects_ghost_pose_and_far_jumps():
    from baseball_thing.pose_tracker import _BatterSelector
    sel = _BatterSelector(30.0, 1920, 1080, None)
    for _ in range(10):  # the batter, standing still
        choice = sel.choose([_fake_pose(1050, 600, 650)])
        assert choice is not None
        sel.commit(choice[1])
    # A flat, wide "skeleton" smeared across the scene (what blur produced) is not the batter...
    ghost = _fake_pose(900, 850, 150, width=1000)
    assert sel.choose([ghost]) is None
    # ...nor is a correctly shaped person far away (the umpire).
    assert sel.choose([_fake_pose(300, 600, 640)]) is None
    # The batter is still picked out when they appear alongside both.
    choice = sel.choose([ghost, _fake_pose(300, 600, 640), _fake_pose(1060, 605, 640)])
    assert choice is not None and choice[0] == 2


# --------------------------------------------------------------------------- #
# Frame timing: any frame rate, variable frame rate, slow motion
# --------------------------------------------------------------------------- #

from baseball_thing.pose_tracker import classify_duplicates  # noqa: E402
from baseball_thing.timing import resolve_timing  # noqa: E402


def test_timing_constant_rate_keeps_exact_nominal_fps():
    nominal = 30000 / 1001  # 29.97
    stamps = np.round(np.arange(300) / nominal, 3)  # millisecond-rounded, as decoders report
    tm = resolve_timing(stamps, nominal)
    assert not tm.variable and tm.fps == nominal and tm.slowdown == 1
    assert np.allclose(tm.t, np.arange(300) / nominal)


@pytest.mark.parametrize("fps", [10.0, 60.0, 240.0, 960.0, 2000.0])
def test_timing_any_constant_rate(fps):
    tm = resolve_timing(np.arange(200) / fps, fps)
    assert tm.fps == pytest.approx(fps) and not tm.variable


def test_timing_variable_rate_uses_timestamps_and_slow_motion_rescales():
    stamps = np.delete(np.arange(100) / 30.0, [10, 11, 40, 70])  # dropped frames
    tm = resolve_timing(stamps, 30.0)
    assert tm.variable and np.allclose(tm.t, stamps)
    assert tm.min_fps == pytest.approx(10.0) and tm.max_fps == pytest.approx(30.0)
    slow = resolve_timing(stamps, 30.0, true_fps=240.0)  # 240 fps capture played at 30
    assert slow.slowdown == pytest.approx(8.0) and np.allclose(slow.t, stamps / 8)
    cfr_slow = resolve_timing(np.arange(50) / 30.0, 30.0, true_fps=240.0)
    assert cfr_slow.fps == 240.0 and np.allclose(cfr_slow.t, np.arange(50) / 240.0)


def test_timing_without_timestamps_falls_back_to_nominal_rate():
    tm = resolve_timing(np.full(40, np.nan), 25.0, n_frames=40)
    assert len(tm.t) == 40 and tm.fps == 25.0 and not tm.timestamps_ok


def test_derivative_with_uneven_frame_spacing():
    t = np.delete(np.arange(200) / 60.0, [50, 51, 52, 120])  # a 4-frame and a 2-frame gap
    window = sp.savgol_window(60.0, 0.09)
    # Constant velocity: exact, however unevenly the frames are spaced.
    assert np.allclose(sp.derivative(3.0 * t, 60.0, window, t), 3.0, atol=1e-9)
    # Accelerating: close everywhere, including across the gaps.
    v = sp.derivative(3.0 * t + 2.0 * t ** 2, 60.0, window, t)  # v = 3 + 4 t
    assert np.allclose(v, 3.0 + 4.0 * t, rtol=0.02)
    # Without the timestamps the gaps would be read as single frames: far too fast.
    naive = sp.derivative(3.0 * t, 60.0, window)
    assert naive.max() > 1.5 * 3.0


def _subset(track: PoseTrack, keep: np.ndarray) -> PoseTrack:
    return PoseTrack(track.fps, track.width, track.height, track.image_xy[keep], track.world_xyz[keep],
                     track.visibility[keep], track.presence[keep], track.detected[keep],
                     track.candidates[keep], track.duplicate[keep], track.frame_times[keep])


def test_variable_frame_rate_swing_gives_the_same_speeds():
    full = _synthetic_track()
    full.frame_times = np.arange(N) / FPS
    keep = np.ones(N, bool)
    keep[::7] = False  # drop every 7th frame, as a struggling phone encoder does
    track = _subset(full, keep)
    track.apply_timing(resolve_timing(track.frame_times, FPS))
    assert track.timing.variable
    kin = compute_kinematics(track, "left", body_height_px=HEIGHT_PX)
    window = detect_swing_window(kin, HEIGHT_PX)
    assert abs(kin.t[window.contact] - CONTACT_T) < 0.01
    calib = build_calibration(track.image_xy, batter_height_m=1.80)
    m = summarize(kin, window, calib)
    assert m["hand_speed"]["hands_midpoint"]["peak"]["px_s"] == pytest.approx(PEAK_HAND_PX_S, rel=0.03)
    assert m["angular_velocity"]["hips"]["peak_deg_s"] == pytest.approx(HIP_OMEGA, rel=0.03)


def test_duplicate_rule_works_at_any_frame_rate():
    rng = np.random.default_rng(0)
    still = 0.15 + 0.1 * rng.random(200)  # 240 fps, batter standing still: tiny changes everywhere
    assert not classify_duplicates(still).any()
    replay = np.tile([0.05, 6.0, 0.02, 7.0], 50)  # every other frame repeated
    dup = classify_duplicates(replay)
    assert dup[::2].all() and not dup[1::2].any()


def test_misplaced_wrist_far_from_the_other_hand_is_ignored():
    from baseball_thing.biomechanics import _reject_split_wrists
    n = 40
    xy = np.zeros((n, 33, 2)); world = np.zeros((n, 33, 3)); conf = np.ones((n, 33))
    xy[:, L.LEFT_WRIST] = (500.0, 500.0)
    xy[:, L.RIGHT_WRIST] = (560.0, 500.0)           # a grip apart: 0.075 body heights
    xy[10, L.LEFT_WRIST] = (500.0, 300.0)           # blurred: put on the shoulder ...
    conf[10, L.LEFT_WRIST] = 0.6                     # ... with middling confidence
    xy[20, L.RIGHT_WRIST] = (800.0, 500.0)          # clearly seen one-hand release: kept
    assert _reject_split_wrists(xy, world, conf, body_height_px=800.0) == 1
    assert np.isnan(xy[10, L.LEFT_WRIST]).all() and np.isfinite(xy[10, L.RIGHT_WRIST]).all()
    assert np.isfinite(xy[20]).all()
