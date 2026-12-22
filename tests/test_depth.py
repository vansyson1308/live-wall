"""Unit tests of livewall.depth: the end-of-clip planarity test (AC-2.19) and the live 3D position
(AC-2.16..2.18, 2.20, 2.23), both from the apparent size of the ball."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from livewall.depth import (BALL_RADIUS_M, GAP_S, LINEARITY_ALPHA, NEAR_FRAC, PLANAR_ALPHA, PLANAR_S,
                            PLANAR_SD_M, RADIUS_BIAS_SD, RADIUS_SD_PX, SETTLE_S, VZ_SD_MPS, OffPlaneEstimator,
                            PlanarityTest, _between, _linearity_p, depth_posterior, fit_depth_line,
                            planarity_test)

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
    est = OffPlaneEstimator(CAM)                      # no depth without a radius: nothing is shown
    assert est.push(0.0, (480.0, 270.0), 10 ** 400) is None and "radius" in est.reason
    assert est.push(10 ** 400, (480.0, 270.0), 7.5) is None and "time" in est.reason


# ---------- the estimator ----------
def _plane_only(u, v):
    d = CAM.pos[2]
    return (CAM.pos[0] + (u - CAM.cx) * d / CAM.f_px, CAM.pos[1] - (v - CAM.cy) * d / CAM.f_px, 0.0)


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


def _push(est, t, z, rng):
    r = _radii(np.broadcast_to(np.asarray(z, float), np.shape(t)), rng)
    for ti, ri in zip(t, r):
        est.push(float(ti), (600.0, 200.0), float(ri))
    return r


def test_nothing_grows_in_an_hour(monkeypatch):
    rng, fps = np.random.default_rng(60), 59.9            # no frame exactly PLANAR_S old: no rounding
    est = OffPlaneEstimator(CAM)

    def count(v):                                         # items in v and in everything in it
        return len(v) + sum(count(x) for x in v if hasattr(x, "__len__"))

    def stored():
        return {k: count(v) for k, v in vars(est).items() if hasattr(v, "__len__") and k != "reason"}

    n = int((PLANAR_S + 1) * fps)
    _push(est, np.arange(n) / fps, 0.3, rng)
    after_seconds, hour = stored(), int(3600 * fps)
    with monkeypatch.context() as m:                      # an hour of frames, without the depth fits
        m.setattr(est, "_lift", lambda t, c, r: None)
        for i, r in enumerate(_radii(np.full(hour, 0.3), rng).tolist()):
            est.push((n + i) / fps, (600.0, 200.0), r)
            if i == hour // 2:
                est.push(float("nan"), (600.0, 200.0), r)  # one bad time must not stop the forgetting
        assert stored() == after_seconds
    _push(est, (n + hour + np.arange(n)) / fps, 0.3, rng)
    assert stored() == after_seconds and est.planarity().n == int(PLANAR_S * fps) + 1
    for _ in range(1000):                                 # a clock that stands still or shakes
        est.push(3700.0, (600.0, 200.0), 7.5)
        est.push(3699.95, (600.0, 200.0), 7.5)
    assert max(stored().values()) <= after_seconds["_runs"]
    with monkeypatch.context() as m:                      # a ball that is found in one frame out of ten
        m.setattr(est, "_lift", lambda t, c, r: None)
        for i in range(20000):
            est.push(4000 + i / 6, (600.0, 200.0), 7.5)
        assert est.planarity().n <= PLANAR_S / GAP_S + 2   # first and last frame, rounding


def test_planarity_speaks_about_the_last_seconds():
    """A hand takes the ball off the wall; afterwards it rolls on the wall again."""
    rng = np.random.default_rng(61)
    t = np.arange(int(9 * FPS)) / FPS
    z = np.interp(t, [0, 1, 2, 3], [0, 0, 0.5, 0])
    est = OffPlaneEstimator(CAM)
    r = _push(est, t[t < 3], z[t < 3], rng)
    assert est.planar() is not True and est.planarity().t_from == 0.0
    r = np.append(r, _push(est, t[t >= 3], 0.0, rng))
    res, last = est.planarity(), t >= t[-1] - PLANAR_S
    assert res.planar is True and (res.t_from, res.t_to) == (t[last][0], t[-1])
    assert res == planarity_test(t[last], r[last], F_PX, CAM_Z)
    assert planarity_test(t, r, F_PX, CAM_Z).planar is not True      # all frames since the start


def test_planarity_spans_a_gap():
    rng = np.random.default_rng(62)
    est = OffPlaneEstimator(CAM)
    t = np.concatenate([np.arange(60), np.arange(90, 150)]) / FPS    # half a second without the ball
    r = _push(est, t, np.where(t < 1, 0.0, 0.4), rng)                 # it comes back 40 cm off the wall
    res = est.planarity()
    assert res.planar is False and (res.n, res.t_from, res.t_to) == (120, 0.0, t[-1])
    assert res == planarity_test(t, r, F_PX, CAM_Z)


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_answer_about_a_throw_stays_while_the_ball_is_gone(fps):
    """0.5 m/s off the wall for 1 s. Its last frames alone would look planar: they must never be all that
    is left, neither while nothing is seen nor when the ball is glimpsed again."""
    rng = np.random.default_rng(64)
    for back in np.arange(3.2, PLANAR_S, 0.1):
        est = OffPlaneEstimator(CAM)
        t = np.arange(fps) / fps
        t = t[(t < 0.5) | (t > 0.65)]                                  # not found for 0.15 s in between
        _push(est, t, 0.05 + 0.5 * t, rng)
        end = est.planarity()
        assert end.planar is False and end.n == len(t)
        for i in range(1, int(back * fps)):
            est.push(t[-1] + i / fps, None, None)
            assert i % (fps // 5) or est.planarity() == end
        for i in range(3):
            _push(est, [t[-1] + back + i / fps], 0.3, rng)
            res = est.planarity()
            assert res.planar is not True and res.t_from == 0.0
    _push(est, [res.t_to + PLANAR_S + 0.1], 0.3, rng)                   # not seen for longer: a new clip
    assert est.planarity().n == 1


def test_a_finished_throw_is_forgotten_as_a_whole():
    rng = np.random.default_rng(65)
    est = OffPlaneEstimator(CAM)
    throw, wall = np.arange(60) / FPS, 1.5 + np.arange(int(5 * FPS)) / FPS
    _push(est, throw, 0.05 + 0.5 * throw, rng)
    kept, after = 0, []
    for ti in wall:
        _push(est, [ti], 0.0, rng)
        res = est.planarity()
        if res.t_from == 0.0:
            kept += 1
            assert res.planar is not True
        else:
            assert res.t_from >= wall[0]                               # nothing of the throw is left
            after.append(res.planar)
    assert kept == pytest.approx(PLANAR_S * FPS, abs=2)
    assert np.mean([p is True for p in after]) > 0.5 and False not in after


def test_clock_that_jumps_back_starts_a_new_clip():
    rng = np.random.default_rng(63)
    t = 100 + np.arange(60) / FPS
    est = OffPlaneEstimator(CAM)
    _push(est, t, 0.5, rng)
    r = _push(est, t - 0.5, 0.0, rng)                                 # the same second, played again
    res = est.planarity()
    assert (res.n, res.t_from, res.t_to) == (60, t[0] - 0.5, t[-1] - 0.5)
    assert res == planarity_test(t - 0.5, r, F_PX, CAM_Z)
    est.push(res.t_to, (600.0, 200.0), 7.5)                           # a repeated or a late frame is left out
    est.push(res.t_to - GAP_S / 2, (600.0, 200.0), 7.5)
    est.push(float("nan"), (600.0, 200.0), 7.5)
    assert est.planarity() == res


def test_uncomputable_statistic_is_none(monkeypatch):
    from livewall import depth
    monkeypatch.setattr(depth.special, "stdtr", lambda *a, **k: float("nan"))
    rng = np.random.default_rng(13)
    t, z = _line(33, 0.0, 0.0)
    res = planarity_test(t, _radii(z, rng), F_PX, CAM_Z)
    assert res.planar is None and "not computable" in res.reason


# ---------- the live position: parts ----------
FR = F_PX * BALL_RADIUS_M


def test_depth_line_recovers_a_noiseless_throw():
    x = np.arange(-20, 1) / FPS
    line = fit_depth_line(x, FR / (2.6 - 1.5 * x), FR, 0.01, NEAR_FRAC * CAM_Z, CAM_Z)
    assert line.z == pytest.approx(2.6, abs=1e-3) and line.slope == pytest.approx(-1.5, abs=0.01)
    assert line.ssr < 1e-6 and np.allclose(line.radius(x, FR), FR / (2.6 - 1.5 * x), atol=1e-3)


def test_depth_line_information_matches_the_scatter_of_the_fit():
    rng = np.random.default_rng(30)
    x = np.arange(-24, 1) / FPS
    ahead = np.array([0.05, 0.1])
    fits = [fit_depth_line(x, FR / (3.0 - 1.0 * x) + rng.normal(0, 0.2, len(x)), FR, 0.2, 0.9, CAM_Z)
            for _ in range(600)]
    sd_z = math.sqrt(fits[0].h22 / (fits[0].h11 * fits[0].h22 - fits[0].h12 ** 2))
    assert np.std([f.z for f in fits]) == pytest.approx(sd_z, rel=0.12)
    sd_r = math.sqrt(np.mean([f.radius_mean_var(ahead, FR) for f in fits]))
    assert np.std([f.radius(ahead, FR).mean() for f in fits]) == pytest.approx(sd_r, rel=0.12)


def test_between_matches_sampling():
    rng = np.random.default_rng(31)
    x = np.arange(-9, 1) / FPS
    line = fit_depth_line(x, FR / (3.45 - 0.5 * x), FR, 0.2, 0.9, CAM_Z)      # near the wall: cut matters
    H = np.array([[line.h11, line.h12], [line.h12, line.h22]])
    s = rng.multivariate_normal([line.z, line.slope], np.linalg.inv(H), 200_000)
    old = s[:, 0] + s[:, 1] * x[0]
    ok = (s[:, 0] > 0.9) & (s[:, 0] < CAM_Z) & (old > 0.9) & (old < CAM_Z)
    z, slope, mass = _between(line, -x[0], 0.9, CAM_Z)
    assert mass == pytest.approx(ok.mean(), abs=0.01)
    assert z == pytest.approx(s[ok, 0].mean(), abs=0.003)
    assert slope == pytest.approx(s[ok, 1].mean(), abs=0.02)
    far = fit_depth_line(x, np.full(10, 5.0), FR, 0.001, 0.9, CAM_Z)          # 1.8 m behind the wall
    assert _between(far, -x[0], 0.9, CAM_Z)[2] == 0.0
    assert depth_posterior(x, np.full(10, 5.0), FR, CAM_Z).z <= CAM_Z


def test_posterior_matches_brute_force_bayes():
    """The closed form against a plain sum over (depth now, slope) and over the radius bias."""
    rng = np.random.default_rng(32)
    x = np.arange(-11, 1) / FPS
    near = NEAR_FRAC * CAM_Z
    zz, vv = np.meshgrid(np.linspace(near, CAM_Z, 500), np.linspace(-9, 9, 501), indexing="ij")
    inside = (zz + vv * x[0] > near) & (zz + vv * x[0] < CAM_Z)
    for z0 in (0.0, 0.1, 0.3):
        r = _radii(np.full(12, z0), rng)
        post = depth_posterior(x, r, FR, CAM_Z)
        s2 = post.noise_px ** 2
        ssr = sum((ri - FR / np.maximum(zz + vv * xi, 0.1)) ** 2 for xi, ri in zip(x, r))
        w = np.exp(-0.5 * ssr / s2 - 0.5 * (vv / VZ_SD_MPS) ** 2) * inside
        cell = (zz[1, 0] - zz[0, 0]) * (vv[0, 1] - vv[0, 0])
        line = w.sum() * cell / ((CAM_Z - near) * VZ_SD_MPS * math.sqrt(2 * math.pi))
        b = np.linspace(-0.05, 0.05, 2001)
        lik = np.exp(-0.5 * ((r[:, None] - FR / CAM_Z * (1 + b)) ** 2).sum(0) / s2)
        wall = (lik * np.exp(-0.5 * (b / RADIUS_BIAS_SD) ** 2)).sum() * (b[1] - b[0]) / (
            RADIUS_BIAS_SD * math.sqrt(2 * math.pi))
        p = 0.75 * wall / (0.75 * wall + 0.25 * line)
        assert post.p_wall == pytest.approx(p, abs=0.02)
        assert post.z == pytest.approx(p * CAM_Z + (1 - p) * (w * zz).sum() / w.sum(), abs=0.004)


def test_noise_level_is_learned_from_the_residuals():
    rng = np.random.default_rng(33)
    x = np.arange(-59, 1) / FPS
    noise = [depth_posterior(x, _radii(np.zeros(60), rng, sd_px=0.5), FR, CAM_Z).noise_px for _ in range(50)]
    assert 0.42 < np.median(noise) < 0.5                 # pulled a little toward the nominal 0.2 px
    assert depth_posterior(x[-1:], np.array([7.5]), FR, CAM_Z).noise_px == RADIUS_SD_PX


# ---------- the live position: flights ----------
def _image(P, rng, sd_px=0.2, bias=1.0, centre_sd=0.3):
    d = CAM_Z - P[:, 2]
    c = np.stack([CAM.cx + F_PX * (P[:, 0] - CAM.pos[0]) / d, CAM.cy - F_PX * (P[:, 1] - CAM.pos[1]) / d], 1)
    return c + rng.normal(0, centre_sd, c.shape), _radii(P[:, 2], rng, sd_px, bias)


def _show(t, c, r):
    est = OffPlaneEstimator(CAM)
    shown = [est.push(float(a), b, float(q)) for a, b, q in zip(t, c, r)]
    return np.array([[np.nan] * 3 if p is None else p for p in shown], float), est


def _throw(z0, vz, dur=0.55, g=9.81, fps=FPS):
    t = np.arange(int(dur * fps)) / fps
    return t, np.stack([1.0 + 2.2 * t, 1.1 + 2.2 * t - 0.5 * g * t ** 2, z0 + vz * t], 1)


def _rms(e):
    return float(np.sqrt(np.nanmean(np.square(e))))


def _runs(path, n, seed, **kw):
    """n noisy runs (radius bias uniform within 1%): 3D errors after the settling time, shown tracks."""
    rng = np.random.default_rng(seed)
    t, P = path
    out = [_show(t, *_image(P, rng, bias=1 + rng.uniform(-0.01, 0.01), **kw))[0] for _ in range(n)]
    return np.array([np.linalg.norm(S - P, axis=1)[t >= SETTLE_S - 1e-9] for S in out]), out


@pytest.mark.parametrize("z0,vz,bound", [(0.3, 0.0, 0.07), (0.8, 0.0, 0.05), (0.2, 1.2, 0.07),
                                         (0.0, 1.0, 0.13)])    # the last one has to be told from the wall
def test_ball_off_the_wall_is_lifted_to_3d(z0, vz, bound):
    t, P = _throw(z0, vz)
    err, shown = _runs((t, P), 25, 40)
    c, _ = _image(P, np.random.default_rng(0), centre_sd=0.0)
    plane = np.array([_plane_only(*q) for q in c])
    assert _rms(err) < bound and _rms(err) < 0.35 * _rms(np.linalg.norm(plane - P, axis=1))
    g = [-2 * np.polyfit(t, S[:, 1], 2)[0] for S in shown]
    assert np.median(np.abs(np.array(g) / 9.81 - 1)) < 0.04


def test_ball_on_the_wall_stays_in_the_wall_plane():
    t, P = _throw(0.0, 0.0)
    err, shown = _runs((t, P), 60, 41)
    assert _rms(err) < 0.02 and np.median(err) < 0.004
    g = np.array([-2 * np.polyfit(t, S[:, 1], 2)[0] for S in shown])
    assert np.percentile(np.abs(g / 9.81 - 1), 95) < 0.015


def test_g_is_measured_not_assumed():
    """Same throw under lunar gravity: the shown track must say 1.62, not something pulled to 9.81."""
    t, P = _throw(0.4, 0.8, g=1.62)
    _, shown = _runs((t, P), 20, 42)
    g = [-2 * np.polyfit(t, S[:, 1], 2)[0] for S in shown]
    assert np.median(g) == pytest.approx(1.62, abs=0.15)


def test_push_is_causal():
    rng = np.random.default_rng(43)
    t, P = _throw(0.1, 1.2)
    c, r = _image(P, rng)
    whole, _ = _show(t, c, r)
    c2, r2 = c.copy(), r.copy()
    c2[20:] += 50
    r2[20:] *= 1.3
    changed, _ = _show(t, c2, r2)
    assert np.array_equal(whole[:20], changed[:20]) and not np.allclose(whole[25], changed[25])


def test_change_of_decision_is_not_a_jump(monkeypatch):
    """A ball that rests on the wall and is thrown off: the shown distance glides to the new answer."""
    from livewall import depth
    t = np.arange(90) / FPS
    P = np.stack([1.0 + 0.3 * t, np.full(90, 1.4), np.maximum(0.0, 1.5 * (t - 1.0))], 1)

    def biggest_step():
        rng = np.random.default_rng(44)
        steps = []
        for _ in range(6):
            S, est = _show(t, *_image(P, rng))
            assert est.p_wall < 0.01 and np.linalg.norm(S[-1] - P[-1]) < 0.2
            steps.append(np.nanmax(np.abs(np.diff(S[:, 2]))))
        return np.max(steps)

    assert biggest_step() < 0.12
    monkeypatch.setattr(depth, "SETTLE_S", 1e-9)
    assert biggest_step() > 0.2                           # what the glide removes


# ---------- the live position: when the straight line is wrong ----------
def _bounce():
    t = np.arange(54) / FPS                               # hits the wall at 0.4 s, comes back at 60%
    z = np.where(t < 0.4, 3.0 * (0.4 - t), 1.8 * (t - 0.4))
    return t, np.stack([1.2 + t, 1.0 + 3 * t - 4.9 * t ** 2, z], 1)


def _held():
    t = np.arange(150) / FPS                              # moved by a hand, up to 1.3 m/s along the axis
    z = 0.6 + 0.15 * np.sin(2 * np.pi * 0.4 * t) + 0.15 * np.sin(2 * np.pi * 1.0 * t + 1)
    return t, np.stack([1.5 + 0.3 * np.sin(3 * t), 1.3 + 0.2 * np.cos(4 * t), z], 1)


def _swing_toward_camera():
    t = np.arange(150) / FPS
    th = np.radians(25) * np.cos(np.sqrt(9.81 / 0.8) * t)
    return t, np.stack([np.full(150, 1.5), 2.1 - 0.8 * np.cos(th), 0.6 + 0.8 * np.sin(th)], 1)


@pytest.mark.parametrize("path", [_bounce, _held, _swing_toward_camera])
def test_motion_that_is_not_a_straight_line_is_followed(path, monkeypatch):
    from livewall import depth
    t, P = path()
    err, _ = _runs((t, P), 8, 45)
    c, _ = _image(P, np.random.default_rng(0), centre_sd=0.0)
    plane = np.array([_plane_only(*q) for q in c])
    assert _rms(err) < 0.12 and _rms(err) < 0.25 * _rms(np.linalg.norm(plane - P, axis=1))
    monkeypatch.setattr(depth, "BREAK_FRAMES", ())        # without the restart the old line runs on
    old, _ = _runs((t, P), 8, 45)
    assert _rms(old) > 1.3 * _rms(err)


def test_depth_after_a_bounce_is_right_again_within_a_third_of_a_second():
    t, P = _bounce()
    err, _ = _runs((t, P), 20, 46)
    since = t[t >= SETTLE_S - 1e-9] - 0.4
    assert _rms(err[:, since > 0.33]) < 0.06
    assert np.nanmax(err) < 0.45                          # the wrong extrapolation in between is bounded


def test_random_noise_rarely_restarts_the_line():
    rng = np.random.default_rng(47)
    lost = kept = 0
    for _ in range(40):
        t = np.arange(60) / FPS
        S, est = _show(t, np.tile([600.0, 200.0], (60, 1)), _radii(np.full(60, 0.4), rng))
        lost += int(np.isnan(S[:, 0]).sum())
        kept += len(est._ft) == 60
    assert lost <= 1 and kept >= 38


# ---------- the live position: bad input ----------
def test_bad_frames_show_nothing_and_do_not_disturb_the_others():
    rng = np.random.default_rng(48)
    t, P = _throw(0.4, 0.8)
    c, r = _image(P, rng)
    clean, _ = _show(np.delete(t, [12, 15, 18]), np.delete(c, [12, 15, 18], 0), np.delete(r, [12, 15, 18]))
    bad = [None, float("nan"), 0.0, -1.0, float("inf"), "x"]
    for k, value in enumerate(bad):
        est = OffPlaneEstimator(CAM)
        out = []
        for i in range(len(t)):
            if i == 12:
                p = est.push(t[i], c[i], value)
                assert p is None and "radius" in est.reason
            elif i == 15:
                p = est.push(t[i], [None, (float("nan"), 3.0), (1.0,), 7, "ab", (None, None)][k], r[i])
                assert p is None and "centre" in est.reason
            elif i == 18:
                p = est.push([None, float("nan"), float("inf"), "x", t[17], t[16]][k], c[i], r[i])
                assert p is None and "time" in est.reason
            else:
                out.append(est.push(t[i], c[i], r[i]))
                assert est.reason == ""
        assert np.array_equal(np.array(out), clean)


def test_radius_that_cannot_be_the_ball_is_refused():
    for r, word in ((5.0, "smaller"), (1e-300, "smaller"), (45.0, "large"), (1e200, "large")):
        est = OffPlaneEstimator(CAM)
        assert est.push(0.0, (480.0, 270.0), r) is None and word in est.reason
        assert est.push(1 / FPS, (480.0, 270.0), FR / 3.0) is not None and est.reason == ""
    est = OffPlaneEstimator(CAM)
    assert est.push(0.0, (1e308, 270.0), 7.5) is None and "range" in est.reason


def test_single_glitch_is_held_back_and_a_lasting_change_is_believed():
    rng = np.random.default_rng(49)
    t = np.arange(40) / FPS
    c = np.tile([600.0, 200.0], (40, 1))
    r = _radii(np.full(40, 0.3), rng)
    clean, _ = _show(t, c, r)
    r1 = r.copy()
    r1[25] += 3.0
    S, est = _show(t, c, r1)
    assert np.flatnonzero(np.isnan(S[:, 0])).tolist() == [25]
    assert np.abs(S[26:] - clean[26:]).max() < 0.03
    est = OffPlaneEstimator(CAM)
    for i in range(26):
        est.push(t[i], c[i], r1[i])
    assert "glitch" in est.reason
    r2 = r.copy()
    r2[25:] = _radii(np.full(15, 1.3), rng)               # another distance from now on
    S, _ = _show(t, c, r2)
    assert np.flatnonzero(np.isnan(S[:, 0])).tolist() == [25, 26]
    assert abs(S[-1, 2] - 1.3) < 0.15


def test_gap_and_clock_reset_start_a_new_track():
    rng = np.random.default_rng(50)
    t = np.arange(20) / FPS
    c = np.tile([600.0, 200.0], (20, 1))
    far, wall = _radii(np.full(20, 0.6), rng), _radii(np.zeros(20), rng)
    fresh, _ = _show(t, c, wall)
    for start in (t[-1] + GAP_S + 0.05, -5.0):            # ball lost for a while; a new clip
        est = OffPlaneEstimator(CAM)
        for i in range(20):
            est.push(t[i], c[i], far[i])
        assert est.p_wall < 0.01
        after = [est.push(start + t[i], c[i], wall[i]) for i in range(20)]
        assert np.allclose(np.array(after), fresh, atol=1e-6)


def test_other_frame_rates_and_noise():
    for fps, sd, bound in ((30, 0.2, 0.09), (120, 0.2, 0.06), (60, 0.5, 0.15)):
        err, _ = _runs(_throw(0.4, 1.0, fps=fps), 15, 51, sd_px=sd)
        assert _rms(err) < bound
        err, _ = _runs(_throw(0.0, 0.0, fps=fps), 15, 52, sd_px=sd)
        assert _rms(err) < 0.05
