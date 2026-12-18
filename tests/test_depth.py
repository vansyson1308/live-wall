"""Unit tests of livewall.depth: the end-of-clip planarity test from depth-from-size (AC-2.19)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from livewall.depth import (BALL_RADIUS_M, PLANAR_ALPHA, PLANAR_SD_M, OffPlaneEstimator, PlanarityTest,
                            planarity_test)

F_PX, CAM_Z = 800.0, 3.5
CAM = SimpleNamespace(f_px=F_PX, cx=480.0, cy=270.0, pos=(2.0, 1.2, CAM_Z))
FPS = 60.0


def _radii(z, rng, sd_px=0.2, bias=1.0):
    """Apparent radius of the ball at distance z (m) from the wall, camera on the wall normal."""
    z = np.asarray(z, float)
    return F_PX * BALL_RADIUS_M / (CAM_Z - z) * bias + rng.normal(0, sd_px, z.shape)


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
    assert np.mean([o is True for o in out]) >= 0.98


def test_throw_toward_camera_is_not_planar():
    rng = np.random.default_rng(1)
    out = []
    for _ in range(200):
        t, z = _line(33, 0.3, 0.10)          # 10 cm SD over 0.55 s, as a slow throw toward the camera
        out.append(planarity_test(t, _radii(z, rng), F_PX, CAM_Z).planar)
    assert np.mean([o is False for o in out]) >= 0.98


def test_false_not_planar_rate_at_the_bound_is_at_most_alpha():
    """Size of the test: a depth SD of exactly the bound is called 'not planar' at most alpha of the time."""
    rng = np.random.default_rng(2)
    for n, z0 in ((33, 0.0), (96, 0.5), (12, 0.0)):
        rej = [planarity_test(*(lambda t, z: (t, _radii(z, rng)))(*_line(n, z0, PLANAR_SD_M)),
                              F_PX, CAM_Z).planar is False for _ in range(1500)]
        assert np.mean(rej) <= PLANAR_ALPHA + 0.015, (n, z0, np.mean(rej))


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


def test_noise_free_radii_are_judged_exactly():
    t, z = _line(20, 0.4, 0.0)
    r = F_PX * BALL_RADIUS_M / (CAM_Z - z)
    res = planarity_test(t, r, F_PX, CAM_Z)
    assert res.planar is True and res.p_value == 1.0 and res.wall_distance_m == pytest.approx(0.4)
    t, z = _line(20, 0.4, 0.05)
    res = planarity_test(t, F_PX * BALL_RADIUS_M / (CAM_Z - z), F_PX, CAM_Z)
    assert res.planar is False and res.depth_sd_m == pytest.approx(0.05, rel=0.02)


def test_report_fields_are_consistent():
    rng = np.random.default_rng(5)
    t, z = _line(60, 0.5, 0.12)
    res = planarity_test(t, _radii(z, rng), F_PX, CAM_Z)
    assert isinstance(res, PlanarityTest) and res.n == 60 and res.planar is False
    assert res.depth_sd_m == pytest.approx(0.12, abs=0.02)
    assert res.wall_distance_m == pytest.approx(0.5, abs=0.03)
    assert res.radius_noise_px == pytest.approx(0.2, rel=0.35)
    assert 0 < res.depth_se_m < PLANAR_SD_M and res.resolution > 1 and 0 <= res.p_value < PLANAR_ALPHA
    assert "significantly" in res.reason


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
        planarity_test([0.0, 1.0, 2.0], [7.0, 7.1, 7.2], F_PX, CAM_Z, degree=0)


def test_quadratic_depth_model_also_runs():
    rng = np.random.default_rng(10)
    t, z = _line(60, 0.3, 0.15)
    assert planarity_test(t, _radii(z, rng), F_PX, CAM_Z, degree=2).planar is False
    t, z = _line(60, 0.3, 0.0)
    assert planarity_test(t, _radii(z, rng), F_PX, CAM_Z, degree=2).planar is True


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
    monkeypatch.setattr(depth.stats.ncf, "sf", lambda *a, **k: float("nan"))
    rng = np.random.default_rng(13)
    t, z = _line(33, 0.0, 0.0)
    res = planarity_test(t, _radii(z, rng), F_PX, CAM_Z)
    assert res.planar is None and "not computable" in res.reason
