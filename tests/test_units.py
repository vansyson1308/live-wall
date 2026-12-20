"""Unit tests of the harness itself: if these fail, no bench number can be trusted."""
import numpy as np
import pytest

from livewall import kinematics
from livewall.floor import FloorMapper
from livewall.geometry import estimate_homography, make_wall_camera, reprojection_error_px
from livewall.inject import DelayLine, ErrorInjector, ErrorSpec
from livewall.latency import glass2glass as g2g
from livewall.metrics.tracking import FrameRecord, tracking_metrics
from livewall.study.staircase import SimulatedObserver, Staircase, TARGET_P_1UP3DOWN
from livewall.synth.keypoints import PinholeCamera, floor_marks
from livewall.synth.render import render_clip, Nuisance
from livewall.synth.scenes import G, FreeFall, Pendulum, Projectile, default_scenes


# ---------- geometry ----------
def test_wall_camera_roundtrip():
    cam = make_wall_camera()
    p = np.random.default_rng(0).uniform([0, 0], [4, 2.25], (50, 2))
    assert np.abs(cam.to_world(cam.to_img(p)) - p).max() < 1e-9


def test_homography_estimation_recovers_projector_mapping():
    cam = make_wall_camera()
    src = np.array([[0, 0], [4, 0], [4, 2.25], [0, 2.25], [2, 1.1]])
    H = estimate_homography(src, cam.to_img(src))
    assert reprojection_error_px(H, src, cam.to_img(src)).max() < 1e-4  # float32 in OpenCV


# ---------- scenes: ground truth must obey the physics it claims ----------
@pytest.mark.parametrize("name", list(default_scenes()))
def test_scene_vectorised_equals_single_sample(name):
    sc = default_scenes()[name]
    t = np.linspace(0, sc.duration, 97)
    v = sc.pos(t)
    s = np.array([sc.pos(np.array([ti]))[0] for ti in t])
    assert np.abs(v - s).max() < 1e-12


def test_free_fall_acceleration_is_g():
    sc = FreeFall("f", duration=1.0)
    t = np.linspace(sc.hold + 0.05, sc.physics()["land_t"] - 0.05, 30)
    acc = np.polyfit(t, sc.pos(t)[:, 1], 2)[0] * 2
    assert acc == pytest.approx(-G, rel=1e-9)


def test_projectile_lands_and_stays():
    sc = Projectile("p", duration=2.0)
    p = sc.pos(np.array([sc.t_land() + 0.1, sc.t_land() + 0.5]))
    assert np.allclose(p[0], p[1]) and p[0, 1] == pytest.approx(sc.floor)


def test_pendulum_small_angle_period():
    sc = Pendulum("pd", duration=8.0, theta0_deg=2.0, damping=0.0)
    t = np.linspace(0, 8, 8001)
    x = sc.pos(t)[:, 0] - sc.px
    zc = t[np.where(np.diff(np.sign(x)) != 0)[0]]
    assert 2 * np.mean(np.diff(zc)) == pytest.approx(sc.physics()["period_small_angle"], rel=2e-3)


# ---------- renderer ----------
def test_render_is_deterministic_and_gt_inside_ball():
    cam = make_wall_camera()
    sc = default_scenes()["projectile"]
    a = list(render_clip(sc, cam, 60, Nuisance(), seed=3))
    b = list(render_clip(sc, cam, 60, Nuisance(), seed=3))
    assert all(np.array_equal(x.image, y.image) for x, y in zip(a, b))
    fr = a[30]
    u, v = np.round(fr.gt_px).astype(int)
    b_, g_, r_ = fr.image[v, u].astype(int)
    assert r_ > 150 and r_ - b_ > 80  # orange at the GT centre


# ---------- metrics definitions ----------
def test_tracking_metrics_definitions():
    gt = np.array([1.0, 1.0])
    recs = [FrameRecord(0, True, gt, gt + [0.01, 0]),          # hit, 1 cm
            FrameRecord(1, True, gt, gt + [0.2, 0]),           # false lock (20 cm)
            FrameRecord(2, True, gt, None),                    # miss
            FrameRecord(3, False, gt, None),                   # invisible, no output: fine
            FrameRecord(4, True, gt, gt + [0.3, 0], real=False)]  # bad coast: still scored
    m = tracking_metrics(recs)
    assert m.visible_frames == 4
    assert m.availability == pytest.approx(0.25)
    assert m.false_lock_rate == pytest.approx(2 / 3)
    assert m.max_loss_run == 3
    assert m.p95_err_cm == float("inf")      # the miss counts as an infinite error


def test_velocity_handles_gaps_without_inventing_numbers():
    t = np.r_[np.arange(0, 0.5, 1 / 60), np.arange(0.8, 1.3, 1 / 60)]
    xy = np.stack([2 * t, np.zeros_like(t)], 1)
    v = kinematics.velocity(t, xy)
    assert np.nanmax(np.abs(v[:, 0] - 2)) < 1e-9


# ---------- injectors: the study's independent variables must be exact ----------
def test_delay_line_exact():
    # D-017 contract: the frame shown is the captured frame nearest to t - delay (at most half a
    # frame off), never one captured after t; the old "latest at or before t - delay" rule was
    # up to a whole frame off.
    d = DelayLine(0.1)
    fps = 60.0
    for i in range(120):
        d.push(i / fps, i)
        t = i / fps
        shown = d.read_with_t(t)
        if t >= 0.1:
            tc = shown[0]
            assert abs(tc - (t - 0.1)) <= 0.5 / fps + 1e-9 and tc <= t
            assert d.actual_delay_s == pytest.approx(t - tc)
    # unsynchronised display (59.94 Hz) reading a 60 fps line: still within half a frame
    d = DelayLine(0.1)
    cam = iter(np.arange(0, 3, 1 / fps))
    tc_next = next(cam)
    for t in 0.004 + np.arange(0, 2.9, 1 / 59.94):
        while tc_next is not None and tc_next <= t:
            d.push(tc_next, tc_next)
            tc_next = next(cam, None)
        shown = d.read_with_t(t)
        if t >= 0.1 + 1 / fps:
            assert abs(shown[0] - (t - 0.1)) <= 0.5 / fps + 1e-9 and shown[0] <= t


def test_error_injector_statistics():
    inj = ErrorInjector(ErrorSpec(offset_m=(0.02, 0), jitter_sd_m=0.01), seed=1)
    out = np.array([inj.apply(i / 60, [0, 0]) for i in range(20000)])
    assert out[:, 0].mean() == pytest.approx(0.02, abs=5e-4)
    assert out[:, 1].std() == pytest.approx(0.01, rel=0.03)


def test_error_injector_drift_sd():
    inj = ErrorInjector(ErrorSpec(drift_sd_m=0.03, drift_tau_s=0.2), seed=2)
    out = np.array([inj.apply(i / 60, [0, 0]) for i in range(60000)])
    assert out[:, 0].std() == pytest.approx(0.03, rel=0.1)


# ---------- staircase ----------
def test_staircase_moves_correctly():
    s = Staircase(start=100, step_factor=2.0)
    for _ in range(3):
        s.update(True)
    assert s.level == pytest.approx(50)
    s.update(False)
    assert s.level == pytest.approx(100) and s.reversals == [50]


def test_observer_inverse():
    o = SimulatedObserver(alpha=80, beta=2.5)
    x = o.level_at(TARGET_P_1UP3DOWN)
    assert o.p_correct(x) == pytest.approx(TARGET_P_1UP3DOWN, abs=1e-9)


# ---------- glass-to-glass ----------
@pytest.mark.parametrize("code", [0, 1, 12345, 65535])
def test_barcode_roundtrip(code):
    assert g2g.decode_barcode(g2g.render_barcode(code), locate=False) == code


def test_barcode_rejects_garbage():
    assert g2g.decode_barcode(np.zeros((24, 300), np.uint8)) is None


def test_paired_latency_exact_on_clean_signal():
    t = np.arange(0, 5, 1 / 1000)
    ev, rs = np.zeros_like(t), np.zeros_like(t)
    for e in (1.0, 2.0, 3.0):
        ev[(t >= e) & (t < e + 0.2)] = 1
        rs[(t >= e + 0.08) & (t < e + 0.28)] = 1
    lat = g2g.paired_latencies(t, ev, rs)
    assert len(lat) == 3 and np.allclose(lat, 0.08, atol=2e-3)


# ---------- floor mapping ----------
def test_floor_mapper_exact_on_floor_points():
    cam = PinholeCamera()
    img, flo = floor_marks(cam)
    fm = FloorMapper.from_marks(img, flo)
    kp = np.zeros((17, 2))
    kp[15] = kp[16] = cam.project(np.array([[1.7, 0.0, 0.0]]))[0]
    assert fm.feet_position(kp) == pytest.approx([1.7, 0.0], abs=1e-6)
