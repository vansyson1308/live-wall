"""Unit tests of livewall.depth: the end-of-clip planarity test from depth-from-size (AC-2.19)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from livewall.depth import (BALL_RADIUS_M, LINEARITY_ALPHA, PLANAR_ALPHA, PLANAR_SD_M, OffPlaneEstimator,
                            PlanarityTest, _linearity_p, planarity_test)

F_PX, CAM_Z = 800.0, 3.5
CAM = SimpleNamespace(f_px=F_PX, cx=480.0, cy=270.0, pos=(2.0, 1.2, CAM_Z))
FPS = 60.0


def _radii(z, rng, sd_px=0.2, bias=1.0):
    """Apparent radius of the ball at distance z (m) from the wall, camera on the wall normal."""
    z = np.asarray(z, float)
    return F_PX * BALL_RADIUS_M / (CAM_Z - z) * bias + rng.normal(0, sd_px, z.shape)


def _pendulum_toward_camera(rng, dur):
    """A pendulum swinging in a plane perpendicular to the wall (the generator's L, angle, distance)."""
    L, th0, z0 = rng.uniform(0.6, 1.2), np.radians(rng.uniform(15, 30)), rng.uniform(0.15, 0.6)
    t = np.arange(int(dur * FPS)) / FPS
    th = th0 * np.cos(np.sqrt(9.81 / L) * t + rng.uniform(0, 2 * np.pi))
    return t, z0 + L * np.sin(th)


def _out_and_back(amp, dur):
    """Ball leaves the wall and comes back (toss and catch, bounce): depth goes out and back."""
    t = np.arange(int(dur * FPS)) / FPS
    return t, amp * np.sin(np.pi * t / t[-1])


def _line(n, z_mean, z_sd):
    """Distance from the wall moving linearly in time with population SD z_sd over n frames."""
    t = np.arange(n) / FPS
    u = (t - t.mean()) / np.std(t)
    return t, z_mean + z_sd * u


# ---------- decisions ----------
def test_ball_at_one_distance_is_planar():
    rng = np.random.default_rng(0)
    out = []
    for z0 in (0.0, 0.3, 0.8):
        for _ in range(100):
            t, z = _line(33, z0, 0.0)
            out.append(planarity_test(t, _radii(z, rng), F_PX, CAM_Z).planar)
    assert np.mean([o is True for o in out]) >= 0.97 and np.mean([o is False for o in out]) <= 0.01


def test_throw_toward_camera_is_not_planar():
    rng = np.random.default_rng(1)
    out = []
    for _ in range(200):
        t, z = _line(33, 0.3, 0.10)          # 10 cm SD over 0.55 s, as a slow throw toward the camera
        out.append(planarity_test(t, _radii(z, rng), F_PX, CAM_Z).planar)
    assert np.mean([o is False for o in out]) >= 0.98


def test_false_not_planar_rate_at_the_bound_is_at_most_alpha():
    """Size of the trend test: a depth SD of exactly the bound is called 'not planar' at most alpha of
    the time, for short and long clips and for tiny to large radius noise."""
    rng = np.random.default_rng(2)
    for n, z0, sd_px in ((33, 0.0, 0.2), (96, 0.5, 0.2), (12, 0.0, 0.2), (12, 0.3, 0.02), (33, 0.3, 1.0)):
        rej = [planarity_test(*(lambda t, z: (t, _radii(z, rng, sd_px)))(*_line(n, z0, PLANAR_SD_M)),
                              F_PX, CAM_Z).planar is False for _ in range(1500)]
        assert np.mean(rej) <= PLANAR_ALPHA + 0.015, (n, z0, sd_px, np.mean(rej))


def test_power_does_not_vanish_when_the_noise_is_small():
    """With 0.02 px noise and 12 frames a 4 cm linear depth SD is clearly above the 3 cm bound."""
    rng = np.random.default_rng(14)
    out = [planarity_test(t, _radii(z, rng, 0.02), F_PX, CAM_Z).planar
           for t, z in (_line(12, 0.3, 0.04) for _ in range(300))]
    assert np.mean([o is False for o in out]) >= 0.95


def test_detection_power_rises_with_depth_variation():
    rng = np.random.default_rng(3)
    rates = []
    for sd in (0.0, 0.03, 0.06, 0.12):
        rates.append(np.mean([planarity_test(t, _radii(z, rng), F_PX, CAM_Z).planar is False
                              for t, z in (_line(33, 0.0, sd) for _ in range(400))]))
    assert rates == sorted(rates) and rates[0] < 0.01 and rates[-1] > 0.99


def test_constant_radius_bias_does_not_change_the_decision():
    """(1 + b) on every radius scales depths by 1/(1 + b): SD moves by b, the mean distance by b * Z."""
    t, z = _line(33, 0.2, 0.08)
    noise = np.random.default_rng(4).normal(0, 0.2, 33)
    r = F_PX * BALL_RADIUS_M / (CAM_Z - z) + noise
    a = planarity_test(t, r, F_PX, CAM_Z)
    b = planarity_test(t, r * 1.01, F_PX, CAM_Z)
    assert a.planar is False and b.planar is False
    assert b.depth_sd_m == pytest.approx(a.depth_sd_m / 1.01, rel=1e-9)
    assert b.wall_distance_m - a.wall_distance_m == pytest.approx((CAM_Z - a.wall_distance_m) * (1 - 1 / 1.01), rel=1e-6)


def test_zero_residual_gives_no_noise_estimate():
    """Constant or quantised radii have no residual: nothing to judge the bound with -> None, unless the
    exact linear trend already exceeds the bound."""
    t, z = _line(20, 0.4, 0.0)
    res = planarity_test(t, F_PX * BALL_RADIUS_M / (CAM_Z - z), F_PX, CAM_Z)
    assert res.planar is None and "no noise estimate" in res.reason
    assert res.wall_distance_m == pytest.approx(0.4)
    t, z = _line(20, 0.4, 0.02)
    assert planarity_test(t, F_PX * BALL_RADIUS_M / (CAM_Z - z), F_PX, CAM_Z).planar is None
    t, z = _line(20, 0.4, 0.05)
    res = planarity_test(t, F_PX * BALL_RADIUS_M / (CAM_Z - z), F_PX, CAM_Z)
    assert res.planar is False and res.depth_sd_m == pytest.approx(0.05, rel=0.02)


def test_quantised_radii_of_a_throw_are_not_called_planar():
    """A throw with a 7 cm depth SD whose radii all round to 8 px must not read as planar."""
    t = np.arange(33) / FPS
    z = np.linspace(0.0, 0.25, 33)
    r = np.round(F_PX * BALL_RADIUS_M / (CAM_Z - z))
    assert len(np.unique(r)) == 1 and planarity_test(t, r, F_PX, CAM_Z).planar is None


def test_report_fields_are_consistent():
    rng = np.random.default_rng(5)
    t, z = _line(60, 0.5, 0.12)
    res = planarity_test(t, _radii(z, rng), F_PX, CAM_Z)
    assert isinstance(res, PlanarityTest) and res.n == 60 and res.planar is False
    assert res.depth_sd_m == pytest.approx(0.12, abs=0.02)
    assert res.wall_distance_m == pytest.approx(0.5, abs=0.03)
    assert res.radius_noise_px == pytest.approx(0.2, rel=0.35)
    assert 0 < res.depth_se_m < PLANAR_SD_M and res.resolution > 1 and 0 <= res.p_value < PLANAR_ALPHA
    assert res.detectable_sd_m == pytest.approx(PLANAR_SD_M + 2.5 * res.depth_se_m, rel=0.05)
    assert 0 <= res.linearity_p <= 1 and "significant linear depth trend" in res.reason


def test_planar_reason_states_what_was_tested():
    rng = np.random.default_rng(15)
    t, z = _line(96, 0.3, 0.0)
    res = planarity_test(t, _radii(z, rng), F_PX, CAM_Z)
    assert res.planar is True
    assert "no significant linear depth trend" in res.reason and "departure from a linear trend" in res.reason
    assert f"{res.detectable_sd_m * 100:.1f} cm" in res.reason
    assert res.p_value >= PLANAR_ALPHA and res.linearity_p >= LINEARITY_ALPHA and res.resolution >= 1


# ---------- depth curves that are not linear ----------
@pytest.mark.parametrize("dur", [1.6, 3.0, 6.0])
def test_pendulum_swinging_toward_the_camera_is_never_called_planar(dur):
    rng = np.random.default_rng(16)
    out = []
    for _ in range(150):
        t, z = _pendulum_toward_camera(rng, dur)
        assert np.std(z) >= PLANAR_SD_M
        out.append(planarity_test(t, _radii(z, rng), F_PX, CAM_Z).planar)
    assert np.mean([o is True for o in out]) <= 0.02


@pytest.mark.parametrize("amp, dur", [(0.3, 0.55), (0.3, 1.0), (0.15, 2.0), (0.6, 2.0)])
def test_out_and_back_depth_is_never_called_planar(amp, dur):
    rng = np.random.default_rng(17)
    t, z = _out_and_back(amp, dur)
    assert np.std(z) >= PLANAR_SD_M
    out = [planarity_test(t, _radii(z, rng), F_PX, CAM_Z) for _ in range(150)]
    assert np.mean([o.planar is True for o in out]) <= 0.02
    assert any("linear trend" in o.reason for o in out if o.planar is None)


def test_linearity_check_size_on_white_noise():
    """False lack-of-fit alarms on a straight-line depth with white noise stay near LINEARITY_ALPHA."""
    rng = np.random.default_rng(18)
    for n in (8, 33, 96):
        t = np.arange(n) / FPS
        tau = (t - t.mean()) / (np.ptp(t) / 2)
        Q, _ = np.linalg.qr(np.column_stack([np.ones(n), tau]))
        ps = []
        for _ in range(4000):
            y = rng.normal(0, 1, n)
            ps.append(_linearity_p(y - Q @ (Q.T @ y), Q, tau))
        assert np.mean(np.array(ps) < LINEARITY_ALPHA) <= LINEARITY_ALPHA + 0.006, n


def test_linearity_check_needs_enough_frames():
    t = np.arange(3) / FPS
    tau = (t - t.mean()) / (np.ptp(t) / 2)
    Q, _ = np.linalg.qr(np.column_stack([np.ones(3), tau]))
    assert math.isnan(_linearity_p(np.array([0.1, -0.2, 0.1]), Q, tau))
    assert math.isnan(_linearity_p(np.zeros(3), Q, tau))


# ---------- refusals ----------
def test_too_noisy_to_resolve_the_bound_is_none_not_planar():
    rng = np.random.default_rng(6)
    t, z = _line(33, 0.0, 0.0)
    res = planarity_test(t, _radii(z, rng, sd_px=1.0), F_PX, CAM_Z)
    assert res.planar is None and res.resolution < 1 and "noisy" in res.reason


def test_large_depth_change_is_flagged_even_when_noisy():
    rng = np.random.default_rng(7)
    t, z = _line(33, 0.5, 0.3)
    res = planarity_test(t, _radii(z, rng, sd_px=1.0), F_PX, CAM_Z)
    assert res.planar is False and res.resolution < 1


@pytest.mark.parametrize("n", [0, 1, 2])
def test_too_few_frames_is_none_with_reason(n):
    res = planarity_test(np.arange(n) / FPS, np.full(n, 7.5), F_PX, CAM_Z)
    assert res.planar is None and "too few" in res.reason and res.n == n and math.isnan(res.p_value)


def test_short_clip_with_little_data_refuses_rather_than_claims_planar():
    rng = np.random.default_rng(8)
    out = [planarity_test(*(lambda t, z: (t, _radii(z, rng)))(*_line(4, 0.0, 0.0)), F_PX, CAM_Z).planar
           for _ in range(200)]
    assert np.mean([o is None for o in out]) >= 0.95


def test_no_time_span_is_none():
    res = planarity_test(np.zeros(10), np.full(10, 7.5), F_PX, CAM_Z)
    assert res.planar is None and "time span" in res.reason


def test_invalid_radii_and_times_are_dropped_not_filled():
    rng = np.random.default_rng(9)
    t, z = _line(40, 0.2, 0.1)
    r = _radii(z, rng).astype(object)
    t = t.astype(object)
    bad = [3, 7, 11, 20, 33]
    for i, v in zip(bad, (None, np.nan, 0.0, -2.0, np.inf)):
        r[i] = v
    t[25] = np.nan
    keep = [i for i in range(40) if i not in bad + [25]]
    a = planarity_test(t, r, F_PX, CAM_Z)
    b = planarity_test(np.array(t[keep], float), np.array(r[keep], float), F_PX, CAM_Z)
    assert a == b and a.n == 34


def test_all_radii_missing_is_none():
    res = planarity_test(np.arange(30) / FPS, [None] * 30, F_PX, CAM_Z)
    assert res.planar is None and res.n == 0


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        planarity_test([0.0, 1.0], [7.0], F_PX, CAM_Z)
    with pytest.raises(ValueError):
        planarity_test([0.0, 1.0, 2.0], [7.0, 7.1, 7.2], F_PX, CAM_Z, bound_m=-0.01)


def test_zero_bound_flags_any_trend_and_never_claims_planar():
    rng = np.random.default_rng(19)
    t, z = _line(33, 0.3, 0.0)
    flat = [planarity_test(t, _radii(z, rng), F_PX, CAM_Z, bound_m=0.0) for _ in range(300)]
    assert all(o.planar is not True for o in flat)
    assert np.mean([o.planar is False for o in flat]) <= PLANAR_ALPHA + 0.03     # a plain t test of the trend
    t, z = _line(33, 0.3, 0.1)
    assert planarity_test(t, _radii(z, rng), F_PX, CAM_Z, bound_m=0.0).planar is False


def test_times_out_of_order_give_the_same_answer():
    rng = np.random.default_rng(20)
    t, z = _line(40, 0.2, 0.0)
    r = _radii(z, rng)
    perm = rng.permutation(40)
    assert planarity_test(t[perm], r[perm], F_PX, CAM_Z) == planarity_test(t, r, F_PX, CAM_Z)


def test_radii_outside_float_range_do_not_raise():
    t = np.arange(10) / FPS
    for r in ([1e200] * 10, [1e308] * 10, [10 ** 400] * 10):
        res = planarity_test(t, r, F_PX, CAM_Z)
        assert res.planar is None
    est = OffPlaneEstimator(CAM)
    assert est.push(0.0, (480.0, 270.0), 10 ** 400) == _plane_only(480.0, 270.0)
    assert est.push(10 ** 400, (480.0, 270.0), 7.5) == _plane_only(480.0, 270.0)


# ---------- the estimator ----------
def _plane_only(u, v):
    d = CAM.pos[2]
    return (CAM.pos[0] + (u - CAM.cx) * d / CAM.f_px, CAM.pos[1] - (v - CAM.cy) * d / CAM.f_px, 0.0)


def test_push_positions_are_the_plane_only_baseline_whatever_the_radius():
    est = OffPlaneEstimator(CAM)
    rng = np.random.default_rng(11)
    for i, r in enumerate([7.5, None, np.nan, 0.0, -1.0, np.inf, "x", 9.0]):
        c = rng.uniform([0, 0], [960, 540])
        assert est.push(i / FPS, c, r) == _plane_only(*c)
    assert len(est.track) == 8


def test_estimator_planar_matches_planarity_test():
    rng = np.random.default_rng(12)
    for z_sd, expect in ((0.0, True), (0.15, False)):
        est = OffPlaneEstimator(CAM)
        t, z = _line(33, 0.3, z_sd)
        r = _radii(z, rng)
        for ti, ri in zip(t, r):
            est.push(float(ti), (480.0, 270.0), float(ri))
        assert est.planar() is expect
        assert est.planarity() == planarity_test(t, r, F_PX, CAM_Z)


def test_estimator_without_data_or_radius_says_none():
    assert OffPlaneEstimator(CAM).planar() is None
    est = OffPlaneEstimator(CAM)
    for i in range(30):
        est.push(i / FPS, (480.0, 270.0), None)
    assert est.planar() is None and est.planarity().n == 0


def test_uncomputable_statistic_is_none(monkeypatch):
    from livewall import depth
    monkeypatch.setattr(depth.special, "stdtr", lambda *a, **k: float("nan"))
    rng = np.random.default_rng(13)
    t, z = _line(33, 0.0, 0.0)
    res = planarity_test(t, _radii(z, rng), F_PX, CAM_Z)
    assert res.planar is None and "not computable" in res.reason
