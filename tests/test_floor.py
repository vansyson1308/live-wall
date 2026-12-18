"""Unit tests of livewall.floor: homography Jacobian, fusion, and WalkEstimator (heel midpoint + Kalman)."""
import numpy as np
import pytest

from livewall.floor import (FOOT_GROUPS, L_ANKLE, L_BIGTOE, L_HEEL, L_SMALLTOE, R_ANKLE, R_BIGTOE, R_HEEL,
                            R_SMALLTOE, FloorMapper, WalkEstimator, fuse)
from livewall.synth.keypoints import PinholeCamera, floor_marks, walker_keypoints
from livewall.synth.scenes import Walker

CAM = PinholeCamera()


def mapper():
    return FloorMapper.from_marks(*floor_marks(CAM))


def feet_kp(xl, xr, y=0.11, big=(-0.21, -0.02), small=(-0.18, 0.03), mirror=False, ankle_h=0.08):
    """Noiseless Halpe26 keypoints of two feet whose heels touch the floor at (xl, y) and (xr, -y).
    mirror=True gives the right foot mirrored lateral toe offsets (real left/right feet)."""
    kp = np.zeros((26, 2))
    for x, yy, side in ((xl, y, 0), (xr, -y, 1)):
        sgn = -1.0 if (mirror and side == 1) else 1.0
        A = (L_ANKLE, R_ANKLE)[side]
        H, B, S = FOOT_GROUPS[side]
        pts = np.array([[x + 0.06 * -1, yy, ankle_h], [x, yy, 0.0],
                        [x + big[0], yy + sgn * big[1], 0.0], [x + small[0], yy + sgn * small[1], 0.0]])
        kp[[A, H, B, S]] = CAM.project(pts)
    return kp


def swap(kp):
    out = kp.copy()
    L = [L_ANKLE, L_HEEL, L_BIGTOE, L_SMALLTOE]
    R = [R_ANKLE, R_HEEL, R_BIGTOE, R_SMALLTOE]
    out[L + R] = kp[R + L]
    return out


# ---------- FloorMapper ----------
def test_jacobian_matches_finite_differences():
    fm = mapper()
    p = CAM.project(np.array([[1.3, 0.2, 0.0]]))[0]
    J = fm.jacobian(p)
    e = 1e-3
    num = np.stack([(fm.to_floor(p + d) - fm.to_floor(p - d))[0] / (2 * e)
                    for d in (np.array([e, 0]), np.array([0, e]))], 1)
    assert np.allclose(J, num, rtol=1e-5, atol=1e-9)


def test_floor_cov_grows_with_depth_along_walk_axis():
    fm = mapper()
    near = fm.floor_cov(CAM.project(np.array([[2.5, 0.0, 0.0]]))[0], 2.0)
    far = fm.floor_cov(CAM.project(np.array([[0.5, 0.0, 0.0]]))[0], 2.0)
    assert np.all(np.linalg.eigvalsh(near) > 0)
    assert far[0, 0] > near[0, 0] > near[1, 1]      # depth (x) noise dominates and grows with distance


def test_to_floor_is_exact_for_floor_points():
    fm = mapper()
    P = np.array([[0.4, -0.3, 0.0], [2.2, 0.5, 0.0]])
    assert np.allclose(fm.to_floor(CAM.project(P)), P[:, :2], atol=1e-9)


# ---------- fuse ----------
def test_fuse_inverse_covariance_weighting():
    m, C = fuse([(np.array([0.0, 0.0]), np.eye(2) * 1.0), (np.array([3.0, 0.0]), np.eye(2) * 2.0)])
    assert m == pytest.approx([1.0, 0.0])
    assert C == pytest.approx(np.eye(2) * 2 / 3)
    assert fuse([]) is None


# ---------- WalkEstimator.measure ----------
def test_measure_is_heel_midpoint_not_ankles():
    est = WalkEstimator(mapper())
    z, R = est.measure(feet_kp(1.0, 1.4, ankle_h=0.11))
    assert z == pytest.approx([1.2, 0.0], abs=1e-6)
    ank = mapper().feet_position(feet_kp(1.0, 1.4, ankle_h=0.11))
    assert abs(ank[0] - 1.2) > 0.05          # the ankle midpoint would be several cm off


def test_low_confidence_heel_is_replaced_by_its_toes():
    est = WalkEstimator(mapper())
    for i in range(10):                        # learn heel - toe offsets
        est.measure(feet_kp(1.0 + 0.01 * i, 1.2))
    sc = np.full(26, 0.9)
    sc[L_HEEL] = 0.1
    z, _ = est.measure(feet_kp(1.3, 1.5), sc)
    assert z == pytest.approx([1.4, 0.0], abs=1e-6)


def test_toe_borrows_other_foot_offset_before_learning():
    est = WalkEstimator(mapper())
    sc = np.full(26, 0.9)
    sc[L_HEEL] = 0.1                           # first frame: left heel unusable, no history at all
    z, _ = est.measure(feet_kp(1.0, 1.2), sc)
    assert z == pytest.approx([1.1, 0.0], abs=1e-6)


def test_swap_keeps_per_foot_offsets_with_physical_feet():
    """Mirrored feet: each foot has its own lateral toe offset. A label swap on a frame where one foot is
    seen only through its big toe must still apply the PHYSICAL foot's offset (trusting the labels would
    apply the other foot's mirrored offset: that heel 4 cm off laterally, the midpoint 2 cm)."""
    est = WalkEstimator(mapper())
    for i in range(10):
        est.measure(feet_kp(1.0 + 0.01 * i, 1.2, mirror=True))
    sc = np.full(26, 0.9)
    sc[[R_HEEL, R_SMALLTOE]] = 0.1             # after the swap these are the physical LEFT foot's
    z, _ = est.measure(swap(feet_kp(1.1, 1.2, mirror=True)), sc)
    assert z == pytest.approx([1.15, 0.0], abs=1e-6)
    assert est.feet[0].last[1][1] > 0 > est.feet[1].last[1][1]   # foot 0 is still the left (+y) foot


RIGHT_FOOT = [R_HEEL, R_BIGTOE, R_SMALLTOE]
ALL_CONTACTS = [L_HEEL, L_BIGTOE, L_SMALLTOE, R_HEEL, R_BIGTOE, R_SMALLTOE]


def scores_without(idx):
    sc = np.full(26, 0.9)
    sc[idx] = 0.1
    return sc


def test_one_foot_only_is_not_a_measurement():
    est = WalkEstimator(mapper())
    est.measure(feet_kp(1.0, 1.2))
    assert est.measure(feet_kp(1.0, 1.2), scores_without(RIGHT_FOOT)) is None
    assert est.measure_reason == "one foot only"


def test_no_floor_contact_gives_none():
    est = WalkEstimator(mapper())
    assert est.measure(feet_kp(1.0, 1.2), scores_without(ALL_CONTACTS)) is None
    assert est.push(0.0, feet_kp(1.0, 1.2), scores_without(ALL_CONTACTS)) == (None, None)
    assert est.reason == "no confident heel/toe keypoint"


def test_hidden_heels_before_any_offset_give_none_with_reason():
    est = WalkEstimator(mapper())
    assert est.push(0.0, feet_kp(1.0, 1.2), scores_without([L_HEEL, R_HEEL])) == (None, None)
    assert est.reason == "heel hidden and no heel-toe offset learned yet"


# ---------- WalkEstimator.push ----------
def test_first_frame_shows_measurement_and_no_velocity():
    est = WalkEstimator(mapper())
    p, v = est.push(0.0, feet_kp(1.0, 1.0))
    assert p == pytest.approx([1.0, 0.0], abs=1e-6) and v is None


def test_constant_velocity_converges():
    est = WalkEstimator(mapper())
    for i in range(60):
        t = i / 30
        x = 0.8 + 1.0 * t
        p, v = est.push(t, feet_kp(x, x))
    assert p == pytest.approx([x, 0.0], abs=2e-3)
    assert v == pytest.approx([1.0, 0.0], abs=1e-2)


def test_first_frame_with_one_foot_does_not_start_the_filter():
    est = WalkEstimator(mapper())
    assert est.push(0.0, feet_kp(1.0, 1.6), scores_without(RIGHT_FOOT)) == (None, None)
    assert est.reason == "one foot only" and est.x is None
    p, v = est.push(1 / 30, feet_kp(1.0, 1.6))
    assert p == pytest.approx([1.3, 0.0], abs=1e-6) and v is None and est.reason is None


def _walker_with_one_foot_hidden(seed, t0, t1):
    w = Walker("walk", duration=0)
    for t, kp, sc, gx in walker_keypoints(w, CAM, seed=seed):
        if t0 <= t < t1:
            sc = sc.copy()
            sc[RIGHT_FOOT] = 0.1          # one labelled foot gone (heel and both toes)
        yield t, kp, sc, gx, w


def test_one_foot_hidden_while_walking_coasts_then_shows_nothing():
    """One foot hidden for 1 s from t = 4.0 s, at the walker's peak acceleration (reversal to -1.2 m/s):
    only a short coast is shown, then nothing. Bounds: the CV filter's own velocity lag at peak
    acceleration is ~0.35 m/s, plus ~0.08 m/s per coasted frame."""
    max_coast = 0.1
    for seed in range(20, 26):
        est = WalkEstimator(mapper(), max_coast_s=max_coast)
        for t, kp, sc, gx, w in _walker_with_one_foot_hidden(seed, 4.0, 5.0):
            p, v = est.push(t, kp, sc)
            if not 4.0 <= t < 5.0:
                continue
            if p is None:
                assert v is None and "one foot only" in est.reason
                continue
            assert t < 4.0 + max_coast + 1e-9 and est.reason == "coasting (one foot only)"
            assert abs(p[0] - gx) < 0.06
            vgt = (w.pos(np.array([t + 1e-3]))[0, 0] - w.pos(np.array([t - 1e-3]))[0, 0]) / 2e-3
            assert v is None or abs(v[0] - vgt) < 0.6


def test_standing_with_one_foot_hidden_never_shows_motion():
    est = WalkEstimator(mapper())
    for i in range(30):
        est.push(i / 30, feet_kp(1.0, 1.2))
    shown = []
    for i in range(30, 120):                                    # 3 s with the right foot hidden
        p, v = est.push(i / 30, feet_kp(1.0, 1.2), scores_without(RIGHT_FOOT))
        shown.append(p is not None)
        assert v is None or abs(v[0]) < 0.05
        assert p is None or abs(p[0] - 1.1) < 0.01
    assert sum(shown) <= 5 and not any(shown[10:])


def test_coast_then_reset_never_bridges_a_gap():
    est = WalkEstimator(mapper(), max_coast_s=0.1)
    for i in range(30):
        est.push(i / 30, feet_kp(1.0, 1.0))
    blind = np.full(26, 0.1)
    p, _ = est.push(30 / 30, feet_kp(1.0, 1.0), blind)          # coasting, 33 ms
    assert p is not None and est.reason == "coasting (no confident heel/toe keypoint)"
    for i in range(31, 35):
        p, v = est.push(i / 30, feet_kp(1.0, 1.0), blind)
    assert (p, v) == (None, None)                               # > max_coast_s without floor contact
    p, v = est.push(35 / 30, feet_kp(2.0, 2.0))                 # re-init from the new measurement only
    assert p == pytest.approx([2.0, 0.0], abs=1e-6) and v is None


def test_time_gap_resets_filter():
    est = WalkEstimator(mapper(), max_gap_s=0.2)
    for i in range(30):
        est.push(i / 30, feet_kp(1.0 + i / 30, 1.0 + i / 30))
    p, v = est.push(3.0, feet_kp(0.5, 0.5))
    assert p == pytest.approx([0.5, 0.0], abs=1e-6) and v is None


@pytest.mark.parametrize("how", ["gap", "coast"])
def test_reset_forgets_the_previous_persons_feet(how):
    """Person A (heel-toe 0.21 m) leaves; person B (heel-toe 0.26 m) stands at 1.5 m and B's left heel is
    hidden after B's first frame. B's toes must be moved by B's offset, not A's (A's would be 2.5 cm off)."""
    est = WalkEstimator(mapper())
    for i in range(60):
        est.push(i / 30, feet_kp(1.0, 1.0))
    t = 2.0
    if how == "gap":
        t += 1.0
    else:
        reasons = []
        for i in range(1, 15):                                  # nobody on the floor for ~0.5 s
            est.push(t + i / 30, feet_kp(1.0, 1.0), scores_without(ALL_CONTACTS))
            reasons.append(est.reason)
        assert any(r.startswith("no heel midpoint for longer than max_coast_s") for r in reasons)
        t += 15 / 30
    b = dict(big=(-0.26, -0.02), small=(-0.23, 0.03))
    p, _ = est.push(t, feet_kp(1.5, 1.5, **b))
    assert p == pytest.approx([1.5, 0.0], abs=1e-6)
    for i in range(1, 30):
        p, _ = est.push(t + i / 30, feet_kp(1.5, 1.5, **b), scores_without([L_HEEL]))
        assert p == pytest.approx([1.5, 0.0], abs=1e-6) and est.reason is None


@pytest.mark.parametrize("dt", [0.0, -0.5])
def test_non_increasing_timestamp_resets(dt):
    est = WalkEstimator(mapper())
    for i in range(30):
        est.push(i / 30, feet_kp(1.0 + i / 30, 1.0 + i / 30))
    t = 29 / 30 + dt
    assert est.push(t, feet_kp(2.0, 2.0)) == (None, None)
    assert "timestamp" in est.reason
    p, v = est.push(t + 1 / 30, feet_kp(0.7, 0.7))
    assert p == pytest.approx([0.7, 0.0], abs=1e-6) and v is None


def test_outlier_rejected_then_restart_after_repeats():
    est = WalkEstimator(mapper(), max_rejects=3)
    for i in range(30):
        est.push(i / 30, feet_kp(1.0, 1.0))
    p, _ = est.push(1.0, feet_kp(2.5, 2.5))                     # 1.5 m jump in one frame: rejected
    assert p[0] == pytest.approx(1.0, abs=0.02)
    est.push(31 / 30, feet_kp(2.5, 2.5))
    p, v = est.push(32 / 30, feet_kp(2.5, 2.5))                 # third in a row: the filter restarts
    assert p[0] == pytest.approx(2.5, abs=1e-6) and v is None


def test_synthetic_walker_accuracy_off_bench_seed():
    """Regression guard on a walker seed the bench does not use (bench uses range(5))."""
    fm = mapper()
    w = Walker("walk", duration=0)
    pe, ve = [], []
    for s in (11, 12):
        est = WalkEstimator(fm)
        for t, kp, sc, gx in walker_keypoints(w, CAM, seed=s):
            p, v = est.push(t, kp, sc)
            pe.append(1.0 if p is None else p[0] - gx)          # as the bench scores: nothing shown = 1 m
            if t >= 0.3:
                vgt = (w.pos(np.array([t + 1e-3]))[0, 0] - w.pos(np.array([t - 1e-3]))[0, 0]) / 2e-3
                ve.append(abs(vgt) if v is None else v[0] - vgt)
    assert np.sqrt(np.mean(np.square(pe))) < 0.025
    assert np.sqrt(np.mean(np.square(ve))) < 0.14
