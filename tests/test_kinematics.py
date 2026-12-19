"""Unit tests of the live (causal) displayed velocity, livewall/kinematics.py: LiveKinematics."""
import numpy as np
import pytest

from livewall.kinematics import (CUBIC_REF_SAMPLES, LiveKinematics, cubic_min_span, cubic_span,
                                 cubic_term_z2, endpoint_slope_weights, extrapolation_residual,
                                 quadratic_rss, robust_sigma)

H = 1 / 60
SIG = 1.05e-3          # the wall camera's tracking noise (module docstring)


def stream(k, t, xy):
    """Push every sample; returns the list of outputs (None or array)."""
    return [k.push(ti, p) for ti, p in zip(t, xy)]


def quad9(t, xy, i):
    """The previous estimator: endpoint slope of the 9-sample quadratic ending at sample i."""
    return endpoint_slope_weights(t[i - 8:i + 1] - t[i], 2) @ xy[i - 8:i + 1]


def pendulum(t, length=1.2, theta0=0.47):
    """Small-angle pendulum path in metres and its exact velocity."""
    w = np.sqrt(9.81 / length)
    th, thd = theta0 * np.cos(w * t), -theta0 * w * np.sin(w * t)
    xy = np.stack([2 + length * np.sin(th), 2.15 - length * np.cos(th)], 1)
    v = np.stack([length * np.cos(th) * thd, length * np.sin(th) * thd], 1)
    return xy, v


# ---------- contracts ----------
def test_none_until_window_then_reset_after_gap():
    k = LiveKinematics()
    t = np.arange(30) * H
    out = stream(k, t, np.stack([t, 0 * t], 1))
    assert all(v is None for v in out[:8]) and all(v is not None for v in out[8:])
    t2 = t[-1] + 0.2 + np.arange(12) * H                       # gap of 0.2 s > max_gap_s
    out2 = stream(k, t2, np.stack([t2, 0 * t2], 1))
    assert all(v is None for v in out2[:8]) and all(v is not None for v in out2[8:])


def test_nothing_from_before_a_gap_is_used():
    """Before the gap the target moves at 3 m/s, after it it moves at 0.5 m/s: the first values
    after the gap are exactly the new velocity (no forward-fill, no mixing)."""
    k = LiveKinematics()
    t1 = np.arange(40) * H
    stream(k, t1, np.stack([3 * t1, 0 * t1], 1))
    t2 = t1[-1] + 0.1 + np.arange(15) * H
    out = stream(k, t2, np.stack([10 + 0.5 * t2, 1 + 0 * t2], 1))
    for v in out[8:]:
        assert np.allclose(v, [0.5, 0.0], atol=1e-6)
    assert k.last_window <= 15


def test_causal_prefix():
    """The value shown at frame k depends on samples up to k only."""
    rng = np.random.default_rng(1)
    t = np.arange(120) * H
    xy, _ = pendulum(t)
    a = xy + rng.normal(0, SIG, xy.shape)
    b = a.copy()
    b[60:] += rng.normal(0, 0.05, b[60:].shape)                # different future
    va, vb = stream(LiveKinematics(), t, a), stream(LiveKinematics(), t, b)
    for x, y in zip(va[:60], vb[:60]):
        assert (x is None and y is None) or np.array_equal(x, y)


def test_exact_for_constant_acceleration_with_irregular_sampling():
    rng = np.random.default_rng(2)
    t = np.cumsum(rng.uniform(0.012, 0.022, 80))               # jittered, all gaps < max_gap_s
    xy = np.stack([0.3 + 2.5 * t, 0.5 + 3.8 * t - 4.905 * t ** 2], 1)
    for ti, v in zip(t[8:], stream(LiveKinematics(), t, xy)[8:]):
        assert np.allclose(v, [2.5, 3.8 - 9.81 * ti], atol=1e-6)


# ---------- noise and bias ----------
def test_less_error_than_the_9_sample_quadratic_on_a_noisy_pendulum():
    """Over the whole swing (bias + noise), at the wall camera's noise."""
    t = np.arange(240) * H
    xy0, v0 = pendulum(t)
    e_new, e_q9 = [], []
    for seed in range(6):
        xy = xy0 + np.random.default_rng(seed).normal(0, SIG, xy0.shape)
        out = stream(LiveKinematics(), t, xy)
        for i in range(60, len(t)):
            if np.linalg.norm(v0[i]) > 0.3:
                e_new.append(np.sum((out[i] - v0[i]) ** 2))
                e_q9.append(np.sum((quad9(t, xy, i) - v0[i]) ** 2))
    assert np.sqrt(np.mean(e_new)) < 0.8 * np.sqrt(np.mean(e_q9))


def test_window_follows_the_measured_noise():
    """Noisier tracking -> longer cubic span (cubic_span), measured online."""
    t = np.arange(240) * H
    xy0, _ = pendulum(t)
    spans = []
    for sig in (0.5e-3, 2.1e-3):
        k = LiveKinematics()
        w = [k.push(ti, p) is not None and k.last_window
             for ti, p in zip(t, xy0 + np.random.default_rng(8).normal(0, sig, xy0.shape))]
        spans.append(np.median(w[120:]))
        assert spans[-1] == cubic_span(k.sigma(), H)
    assert spans[0] < 21 < spans[1]


def test_noise_estimate():
    rng = np.random.default_rng(3)
    t = np.cumsum(rng.uniform(0.014, 0.019, 400))
    xy, _ = pendulum(t)
    k = LiveKinematics()
    stream(k, t, xy + rng.normal(0, SIG, xy.shape))
    assert abs(k.sigma() / SIG - 1) < 0.1


# ---------- kinks ----------
@pytest.mark.parametrize("kind", ["throw", "drop"])
def test_kink_is_not_smoothed_over(kind):
    """A throw (jump in velocity) and a drop from rest (jump in acceleration): after the kink the
    error must be no worse than the 9-sample quadratic's, which never reaches across it once
    9 samples have passed, and the window must not keep more than 2 samples from before it."""
    e_new, e_q9, extra = [], [], []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        tr = 0.5 + rng.uniform(0, H)
        t = np.arange(0, 1.0, H)
        d = np.clip(t - tr, 0, None)
        if kind == "throw":
            vx, vy = rng.uniform(2, 3), rng.uniform(3, 4.4)
            xy = np.stack([1 + vx * d, 1 + vy * d - 4.905 * d ** 2], 1)
            v_true = np.stack([vx + 0 * d, vy - 9.81 * d], 1)
        else:
            xy = np.stack([1 + 0 * d, 2.5 - 4.905 * d ** 2], 1)
            v_true = np.stack([0 * d, -9.81 * d], 1)
        xy = xy + rng.normal(0, SIG, xy.shape)
        k, i0 = LiveKinematics(), int(np.searchsorted(t, tr))
        for i, (ti, p) in enumerate(zip(t, xy)):
            v = k.push(ti, p)
            npost = i - i0 + 1
            if 9 <= npost <= 30:
                e_new.append(np.sum((v - v_true[i]) ** 2))
                e_q9.append(np.sum((quad9(t, xy, i) - v_true[i]) ** 2))
                if npost <= 15:
                    extra.append(k.last_window - npost)
    assert np.sqrt(np.mean(e_new)) < np.sqrt(np.mean(e_q9))
    assert np.percentile(extra, 95) <= 2


def test_rare_false_stops_on_smooth_motion():
    t = np.arange(300) * H
    xy0, _ = pendulum(t)
    k = LiveKinematics()
    full = []
    for ti, p in zip(t, xy0 + np.random.default_rng(4).normal(0, SIG, xy0.shape)):
        k.push(ti, p)
        full.append(k.sigma() is not None and k.last_window >= cubic_span(k.sigma(), H))
    assert np.mean(full[60:]) > 0.9


# ---------- helpers ----------
def test_cubic_span_follows_noise_and_frame_rate():
    assert cubic_span(SIG, H) == CUBIC_REF_SAMPLES == 21
    assert cubic_span(2 * SIG, H) > 21 > cubic_span(SIG / 2, H)
    assert cubic_span(SIG, 1 / 30) == 13                       # clamped at lo
    assert cubic_span(SIG, 1 / 30, lo=5) == 11
    assert cubic_span(1.0, H) == 41


def test_cubic_min_span():
    assert cubic_min_span(SIG, H) == 14
    assert cubic_min_span(2 * SIG, H) > 14 > cubic_min_span(SIG, 1 / 30)
    for s in (0.5e-3, SIG, 3e-3):
        assert cubic_min_span(s, H) < cubic_span(s, H)


def test_extrapolation_residual_is_zero_on_a_quadratic_and_unit_scaled_on_noise():
    rng = np.random.default_rng(5)
    t = np.array([0.0, 0.015, 0.034, 0.05])
    x = np.stack([1 + 2 * t - 3 * t ** 2, 0 * t], 1)
    assert np.allclose(extrapolation_residual(t, x), 0, atol=1e-12)
    r = [extrapolation_residual(t, rng.normal(0, 2.0, (4, 1)))[0] for _ in range(4000)]
    assert abs(np.std(r) / 2.0 - 1) < 0.05


def test_robust_sigma_ignores_kinks():
    rng = np.random.default_rng(6)
    r = rng.normal(0, 1.0, 300)
    r[::50] += 40                                              # six kinks
    assert abs(robust_sigma(r) - 1) < 0.1
    assert robust_sigma(r[:5]) is None


def test_cubic_term_z2():
    rng = np.random.default_rng(7)
    tau = -np.arange(21) * H
    z_par = [cubic_term_z2(tau, 1 + tau - 4.9 * tau ** 2 + rng.normal(0, SIG, 21), SIG)[0]
             for _ in range(2000)]
    assert abs(np.mean(z_par) - 1) < 0.1                      # chi-square(1) under no cubic term
    assert cubic_term_z2(tau, 200 * tau ** 3, SIG)[0] > 100


def test_endpoint_slope_weights_and_quadratic_rss():
    tau = -np.array([0, 0.016, 0.035, 0.05, 0.068, 0.081])
    for order in (2, 3):
        assert np.isclose(endpoint_slope_weights(tau, order) @ (2 - 1.5 * tau + 0.7 * tau ** order), -1.5)
    assert quadratic_rss(tau, 1 + tau + tau ** 2) < 1e-20
    assert quadratic_rss(tau, tau ** 3) > 0


def test_locate_kink_finds_the_start_of_a_fall():
    """Noise-free drop from rest between samples 12 and 13 (newest first): growth that stopped 3
    samples too late is cut back to the 12 samples after the release."""
    k = LiveKinematics()
    tt = -np.arange(30) * H
    tr = tt[12] + 0.4 * H                                      # released 0.4 h after sample 12
    d = np.clip(tt - tr, 0, None)
    P = np.stack([1 + 0 * d, 2 - 4.905 * d ** 2], 1)
    assert k._locate_kink(tt, P, 15) == 12
    assert k._locate_kink(tt[:17], P[:17], 15) == 15           # too few older samples: keep
