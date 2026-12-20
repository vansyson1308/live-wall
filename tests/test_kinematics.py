"""Unit tests of the live (causal) displayed velocity, livewall/kinematics.py: LiveKinematics."""
import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view
from scipy.integrate import solve_ivp

from livewall.kinematics import (CURVATURE_REF_F3, LiveKinematics, cubic_min_span, cubic_span,
                                 cubic_term_z2, endpoint_slope_weights, extrapolation_residual,
                                 onset_fit, polynomial_rss, robust_sigma)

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


def same_outputs(a, b):
    return len(a) == len(b) and all((x is None and y is None) or
                                    (x is not None and y is not None and np.array_equal(x, y))
                                    for x, y in zip(a, b))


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
    assert same_outputs(va[:60], vb[:60])


def test_exact_for_constant_acceleration_with_irregular_sampling():
    rng = np.random.default_rng(2)
    t = np.cumsum(rng.uniform(0.012, 0.022, 80))               # jittered, all gaps < max_gap_s
    xy = np.stack([0.3 + 2.5 * t, 0.5 + 3.8 * t - 4.905 * t ** 2], 1)
    for ti, v in zip(t[8:], stream(LiveKinematics(), t, xy)[8:]):
        assert np.allclose(v, [2.5, 3.8 - 9.81 * ti], atol=1e-6)


# ---------- invalid input: ignored, never a crash, never poisons later values ----------
@pytest.mark.parametrize("bad", ["repeated time", "time goes back", "nan position", "inf position",
                                 "nan time", "inf time", "sub-picosecond step"])
def test_an_invalid_sample_is_ignored(bad):
    """One bad sample at frame 30 of a noisy track: that push returns None with a reason, and every
    other output is exactly what the track without that sample gives (the state is not poisoned)."""
    t = np.arange(240) * H
    xy = np.stack([1 + 0.5 * t, 1 + 0 * t], 1) + np.random.default_rng(0).normal(0, SIG, (240, 2))
    clean = stream(LiveKinematics(), np.delete(t, 30), np.delete(xy, 30, 0))
    if bad == "repeated time":
        t[30] = t[29]
    elif bad == "time goes back":
        t[30] = t[29] - 0.005
    elif bad == "nan position":
        xy[30, 1] = np.nan
    elif bad == "inf position":
        xy[30, 0] = np.inf
    elif bad == "nan time":
        t[30] = np.nan
    elif bad == "sub-picosecond step":
        t[30] = t[29] + 4e-13                  # equal to it once rounded to 1 ps (PR #14 review)
    else:
        t[30] = np.inf
    k = LiveKinematics()
    out, reason = [], None
    for i, (ti, p) in enumerate(zip(t, xy)):
        out.append(k.push(ti, p))
        if i == 30:
            reason = getattr(k, "reason", None)
    assert out[30] is None
    assert same_outputs(out[:30] + out[31:], clean)
    assert np.isfinite(k.sigma())
    assert reason


def test_clock_jumping_back_restarts_the_window():
    t = np.arange(120) * H
    xy = np.stack([1 + 0.5 * t, 1 + 0 * t], 1) + np.random.default_rng(0).normal(0, SIG, (120, 2))
    t[60:] -= 1.0                                              # the time base jumps back by 1 s
    out = stream(LiveKinematics(), t, xy)
    assert all(v is None for v in out[60:68]) and all(v is not None for v in out[68:])
    assert np.allclose(out[-1], [0.5, 0.0], atol=0.1)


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
    """Noisier tracking -> longer windows (more averaging), cleaner tracking -> shorter ones; the
    noise is measured online, not configured."""
    t = np.arange(240) * H
    xy0, _ = pendulum(t)
    spans = []
    for sig in (0.5e-3, 2.1e-3):
        k = LiveKinematics()
        w = [k.push(ti, p) is not None and k.last_window
             for ti, p in zip(t, xy0 + np.random.default_rng(8).normal(0, sig, xy0.shape))]
        spans.append(np.median(w[120:]))
    assert spans[0] < 21 < spans[1]


def test_noise_estimate():
    rng = np.random.default_rng(3)
    t = np.cumsum(rng.uniform(0.014, 0.019, 400))
    xy, _ = pendulum(t)
    k = LiveKinematics()
    stream(k, t, xy + rng.normal(0, SIG, xy.shape))
    assert abs(k.sigma() / SIG - 1) < 0.1


def test_noise_alone_rarely_shortens_the_window():
    """On a smooth, noisy pendulum the window stays long: it is almost never cut back to the
    short windows used just after a kink."""
    t = np.arange(300) * H
    xy0, _ = pendulum(t)
    k = LiveKinematics()
    w = []
    for ti, p in zip(t, xy0 + np.random.default_rng(4).normal(0, SIG, xy0.shape)):
        k.push(ti, p)
        w.append(k.last_window)
    w = np.array(w[60:])
    assert np.median(w) >= 19 and np.mean(w < 13) < 0.03


# ---------- kinks ----------
def _release(kind, seed):
    """Released at tr (from rest, unless thrown), noisy. Returns t, xy, the true velocity and the
    index of the first sample after the release."""
    rng = np.random.default_rng(seed)
    tr = 0.6 + rng.uniform(0, H)
    t = np.arange(0, tr + 0.55, H)
    d = np.clip(t - tr, 0, None)
    if kind == "throw":
        vx, vy = rng.uniform(2, 3), rng.uniform(3, 4.4)
        xy = np.stack([1 + vx * d, 1 + vy * d - 4.905 * d ** 2], 1)
        v = np.stack([vx + 0 * d, vy - 9.81 * d], 1)
    else:                                       # a drop (a = g), or a roll down a 20 deg incline
        a = {"drop": 9.81, "slope a=3.3": 3.3, "slope a=1.5": 1.5}[kind]
        th = np.radians(90 if kind == "drop" else 20)
        s = 0.5 * a * d ** 2
        xy = np.stack([1 + s * np.cos(th), 2 - s * np.sin(th)], 1)
        v = np.stack([a * d * np.cos(th), -a * d * np.sin(th)], 1)
    return t, xy + rng.normal(0, SIG, xy.shape), v, int(np.searchsorted(t, tr))


@pytest.mark.parametrize("kind", ["throw", "drop", "slope a=3.3", "slope a=1.5"])
def test_release_is_not_smoothed_over(kind):
    """From the 9th to the 30th sample after a throw, a drop or a gentle roll from rest, the RMS
    error at each sample count is at most 10% above the 9-sample quadratic's (which no longer
    reaches across the release from the 9th sample on). 60 releases per case."""
    e_new, e_q9 = np.zeros(22), np.zeros(22)
    for seed in range(60):
        t, xy, v, i0 = _release(kind, seed)
        k = LiveKinematics()
        for i, (ti, p) in enumerate(zip(t, xy)):
            out = k.push(ti, p)
            j = i - i0 - 8                                     # 0 at the 9th sample after
            if 0 <= j < 22:
                e_new[j] += np.sum((out - v[i]) ** 2)
                e_q9[j] += np.sum((quad9(t, xy, i) - v[i]) ** 2)
    assert np.sqrt(e_new / e_q9).max() <= 1.1


def test_a_drop_window_keeps_no_samples_from_before_the_release():
    """A drop from rest bends the path only slowly, yet from the 9th to the 30th sample after the
    release the window rarely keeps more than one sample from before it."""
    extra = []
    for seed in range(60):
        t, xy, v, i0 = _release("drop", seed)
        k = LiveKinematics()
        for i, (ti, p) in enumerate(zip(t, xy)):
            k.push(ti, p)
            if 9 <= i - i0 + 1 <= 30:
                extra.append(k.last_window - (i - i0 + 1))
    assert np.mean(np.array(extra) > 1) < 0.05


def test_locate_kink_finds_the_start_of_a_fall():
    """Noise-free drop from rest between samples 12 and 13 (newest first): growth that stopped 3
    samples too late is cut back to the 12 samples after the release."""
    k = LiveKinematics()
    tt = -np.arange(30) * H
    tr = tt[12] + 0.4 * H                                      # released 0.4 h after sample 12
    d = np.clip(tt - tr, 0, None)
    P = np.stack([1 + 0 * d, 2 - 4.905 * d ** 2], 1)
    assert k._locate_kink(tt, P, 15, SIG) == 12
    assert k._locate_kink(tt[:17], P[:17], 15, SIG) is None    # too few older samples


def test_onset_cut_on_a_gentle_roll_and_not_on_a_pendulum():
    k = LiveKinematics()
    tt = -np.arange(30) * H
    rng = np.random.default_rng(9)
    d = np.clip(tt - (tt[12] + 0.3 * H), 0, None)             # 12 samples after the start
    s = 0.5 * 2.0 * d ** 2
    P = np.stack([1 + s * np.cos(0.35), 2 - s * np.sin(0.35)], 1) + rng.normal(0, SIG, (30, 2))
    assert abs(k._onset_cut(tt, P, 21, SIG) - 12) <= 1
    assert k._onset_cut(tt[:23], P[:23], 21, SIG) == 21        # too few older samples: keep
    xy, _ = pendulum(np.arange(240) * H)                       # curvature is not an onset
    xy = xy + rng.normal(0, SIG, xy.shape)
    assert all(k._onset_cut(tt, xy[i::-1][:30], 21, SIG) == 21 for i in range(30, 240, 3))


# ---------- walk mode (floor.WalkEstimator: 30 fps, ~17 mm noise, the same constants) ----------
def test_walk_mode_error_below_the_9_sample_quadratic():
    """A walker: constant speeds joined by 0.8 s raised-cosine ramps (people change speed smoothly)."""
    h = 1 / 30

    def speed(t, segments=((0.8, 0.0), (1.8, 0.9), (1.0, 0.0), (1.6, -1.2)), ramp=0.8):
        v, start, prev = np.zeros_like(t), 0.0, 0.0
        for dur, target in segments:
            m = t >= start
            ramp_in = 0.5 - 0.5 * np.cos(np.pi * np.clip((t[m] - start) / ramp, 0, 1))
            v[m] = prev + (target - prev) * ramp_in
            prev, start = target, start + dur
        return v
    tf = np.arange(0, 5.2, 1e-3)
    vf = speed(tf)
    xf = np.concatenate([[0], np.cumsum((vf[1:] + vf[:-1]) / 2 * 1e-3)])
    t = np.arange(0, 5.2, h)
    x, v = np.interp(t, tf, xf), speed(t)
    e_new, e_q9 = [], []
    for seed in range(6):
        xy = np.stack([0.8 + x, 0 * x], 1) + np.random.default_rng(seed).normal(0, 17e-3, (len(t), 2))
        out = stream(LiveKinematics(max_gap_s=0.1), t, xy)
        for i in range(9, len(t)):
            e_new.append(np.sum((out[i] - [v[i], 0]) ** 2))
            e_q9.append(np.sum((quad9(t, xy, i) - [v[i], 0]) ** 2))
    assert np.sqrt(np.mean(e_new)) < np.sqrt(np.mean(e_q9))


# ---------- the spans are the optimum of the stated reference family (module docstring) ----------
def _reference_family(h, n=12, seed=123):
    """Classroom pendulums: 1.0-1.5 m, released from 20-35 deg, damping 0.02-0.1 /s, nonlinear;
    frames scored where |v| > 0.3 m/s over the last 150 ms (as the referee does)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        L, th0, damp = rng.uniform(1.0, 1.5), np.radians(rng.uniform(20, 35)), rng.uniform(0.02, 0.1)
        sol = solve_ivp(lambda t, s: [s[1], -9.81 / L * np.sin(s[0]) - damp * s[1]], (0, 3.2),
                        [th0, 0.0], dense_output=True, rtol=1e-11, atol=1e-12)
        t = np.arange(0, 3.0, h)
        th, thd = sol.sol(t)
        ok = t >= 0.15
        for back in np.linspace(0, 0.15, 7):
            ok &= np.abs(L * sol.sol(np.clip(t - back, 0, None))[1]) > 0.3
        out.append((np.stack([L * np.sin(th), -L * np.cos(th)], 1),
                    np.stack([L * np.cos(th) * thd, L * np.sin(th) * thd], 1), ok))
    return out


def _rel_rms(family, m, order, sigma, h):
    """Relative RMS error (bias over the scored frames, plus white-noise variance) of the endpoint
    slope of the order-`order` fit over the last m samples."""
    w = endpoint_slope_weights(-np.arange(m) * h, order)
    b2, sp = [], []
    for xy, v, ok in family:
        est = sliding_window_view(xy, m, axis=0)[..., ::-1] @ w   # window ending at sample m-1+k
        sel = ok[m - 1:]
        b2.append(np.sum((est[sel] - v[m - 1:][sel]) ** 2, 1))
        sp.append(np.linalg.norm(v[m - 1:][sel], axis=1))
    return np.sqrt(np.mean(np.concatenate(b2)) + 2 * sigma ** 2 * (w @ w)) / np.mean(np.concatenate(sp))


@pytest.mark.parametrize("sigma,fps", [(1.05e-3, 60), (0.5e-3, 60), (2.1e-3, 60), (1.05e-3, 30)])
def test_spans_are_the_optimum_of_the_reference_family(sigma, fps):
    """cubic_span: the cubic window with the lowest error; cubic_min_span: the first window where the
    cubic beats the quadratic. Both against a numerical evaluation, within one sample."""
    h = 1 / fps
    fam = _reference_family(h)
    cubic = {m: _rel_rms(fam, m, 3, sigma, h) for m in range(6, 40)}
    assert abs(cubic_span(sigma, h, lo=5) - min(cubic, key=cubic.get)) <= 1
    n_c = next(m for m in cubic if cubic[m] < _rel_rms(fam, m, 2, sigma, h))
    assert abs(cubic_min_span(sigma, h) - n_c) <= 1


# ---------- curvature: spans follow the motion (module docstring, points 2 and 3(b)) ----------
def _swing(length, deg, h=H, T=3.0, damp=0.05):
    """Nonlinear damped pendulum released from rest at `deg`: t, path, velocity."""
    sol = solve_ivp(lambda t, s: [s[1], -9.81 / length * np.sin(s[0]) - damp * s[1]], (0, T + 0.2),
                    [np.radians(deg), 0.0], dense_output=True, rtol=1e-11, atol=1e-12)
    t = np.arange(0, T, h)
    th, thd = sol.sol(t)
    return (t, np.stack([2 + length * np.sin(th), 2.5 - length * np.cos(th)], 1),
            np.stack([length * np.cos(th) * thd, length * np.sin(th) * thd], 1))


def _oscillation(f, amp, h=H, T=3.0):
    """Sinusoid of `amp` m at f Hz along x while drifting at 0.4 m/s along y."""
    t = np.arange(0, T, h)
    w = 2 * np.pi * f
    return (t, np.stack([2 + amp * np.sin(w * t), 1 + 0.4 * t], 1),
            np.stack([amp * w * np.cos(w * t), 0.4 + 0 * t], 1))


def _scored(t, v):
    """Frames the referee scores: |v| > 0.3 m/s over the last 150 ms."""
    ok = t >= 0.15
    for back in np.linspace(0, 0.15, 7):
        ok &= np.linalg.norm(v[np.clip(np.searchsorted(t, t - back), 0, len(t) - 1)], axis=1) > 0.3
    return ok


@pytest.mark.parametrize("motion", ["60 deg swing", "1 Hz oscillation"])
def test_fast_curved_motion_no_worse_than_the_9_sample_quadratic(motion):
    """Outside the reference family (a 1 m pendulum from 60 deg; a 0.2 m, 1 Hz oscillation), over 3 s
    clips at the wall camera's noise, the RMS error on the referee's frames is at most 10% above the
    9-sample quadratic's. A fixed 21-sample span, with every early stop taken for a kink, was 27-28%
    above it there."""
    t, xy0, v = _swing(1.0, 60) if motion == "60 deg swing" else _oscillation(1.0, 0.2)
    ok = _scored(t, v)
    ok[:8] = False
    e_new, e_q9 = [], []
    for seed in range(6):
        xy = xy0 + np.random.default_rng(seed).normal(0, SIG, xy0.shape)
        out = stream(LiveKinematics(), t, xy)
        for i in np.flatnonzero(ok):
            e_new.append(np.sum((out[i] - v[i]) ** 2))
            e_q9.append(np.sum((quad9(t, xy, i) - v[i]) ** 2))
    assert np.sqrt(np.mean(e_new)) <= 1.1 * np.sqrt(np.mean(e_q9))


@pytest.mark.parametrize("length,deg", [(1.0, 60), (0.25, 35), (0.5, 35), (1.2, 27)])
def test_spans_follow_the_measured_curvature(length, deg):
    """The span the code uses once its curvature measurement has settled (from 2 s on), and the n_c
    that follows from that measurement (median over the same pushes: the measurement follows the
    phase of the swing), against this pendulum's own numerical optimum (scored as
    _reference_family): within one sample. Three are outside the family (optimum 13-15), one
    inside (21)."""
    t, xy0, v = _swing(length, deg, T=4.0)
    member = [(xy0, v, _scored(t, v))]
    cubic = {m: _rel_rms(member, m, 3, SIG, H) for m in range(6, 40)}
    m_opt = min(cubic, key=cubic.get)
    n_c = next(m for m in cubic if cubic[m] < _rel_rms(member, m, 2, SIG, H))
    for seed in range(3):
        k = LiveKinematics()
        spans, n_cs = [], []
        noisy = xy0 + np.random.default_rng(seed).normal(0, SIG, xy0.shape)
        for i, (ti, p) in enumerate(zip(t, noisy)):
            k.push(ti, p)
            if i >= 120:
                spans.append(k.last_span)
                k3 = max(1.0, k.curvature()[0] / CURVATURE_REF_F3)
                n_cs.append(cubic_min_span(k.sigma(), H, curvature=k3))
        assert abs(np.median(spans) - m_opt) <= 1
        assert abs(np.median(n_cs) - n_c) <= 1


@pytest.mark.parametrize("radius,f", [(0.5, 0.4), (0.3, 0.6), (0.2, 1.0)])
def test_curvature_measurement_on_circular_motion(radius, f):
    """Uniform circular motion: the third derivative has norm R w^3 and the fourth R w^4, exactly;
    both measured within 15%."""
    t = np.arange(0, 4.0, H)
    w = 2 * np.pi * f
    xy = np.stack([2 + radius * np.cos(w * t), 1.5 + radius * np.sin(w * t)], 1)
    k = LiveKinematics()
    stream(k, t, xy + np.random.default_rng(11).normal(0, SIG, xy.shape))
    f3, f4 = k.curvature()
    assert abs(f3 / (radius * w ** 3) - 1) < 0.15 and abs(f4 / (radius * w ** 4) - 1) < 0.15


@pytest.mark.parametrize("motion", ["rest", "uniform", "constant acceleration"])
def test_no_curvature_leaves_the_spans_unchanged(motion):
    t = np.arange(0, 4.0, H)
    xy = {"rest": np.stack([1 + 0 * t, 1 + 0 * t], 1),
          "uniform": np.stack([1 + 0.8 * t, 1 + 0.3 * t], 1),
          "constant acceleration": np.stack([0.3 + 2.5 * t, 0.5 + 3.8 * t - 4.905 * t ** 2], 1)}[motion]
    k = LiveKinematics()
    assert k.curvature() is None
    spans = []
    for ti, p in zip(t, xy + np.random.default_rng(12).normal(0, SIG, xy.shape)):
        k.push(ti, p)
        spans.append(k.last_span)
    c = k.curvature()
    if motion == "rest":
        assert c is None                    # restarted after a span's worth of rest (docstring, point 2)
    else:
        assert c[0] < 0.2 * CURVATURE_REF_F3
    assert set(spans[100:]) == {cubic_span(k.sigma(), H, lo=k.window + 4, hi=k.max_window)}


def test_a_gap_restarts_the_curvature_measurement():
    """Module docstring, point 2: nothing measured before a gap shapes the spans after it."""
    t, xy, _ = _swing(0.5, 60)
    k = LiveKinematics()
    stream(k, t, xy + np.random.default_rng(0).normal(0, SIG, xy.shape))
    assert k.curvature() is not None
    k.push(t[-1] + 0.5, xy[-1])
    assert k.curvature() is None


def _throw_after_swing(kind):
    """A 0.5 m pendulum swung from 60 deg for 3 s (its curvature is 2-3x the reference family's),
    then a gap, a hold or a release, then free flight: t, path, velocity, index the flight starts."""
    t, xy, v = _swing(0.5, 60)
    p, g = xy[-1], np.array([0.0, -9.81])
    if kind == "released mid-swing":
        p, v0, t0, hold = xy[-1], v[-1], t[-1], 0.0
        tf = np.arange(1, 55) * H
    else:
        v0, hold = np.array([2.5, 4.0]), {"0.5 s gap": 0.0, "held 0.3 s": 0.3, "held 1 s": 1.0}[kind]
        t0, tf = t[-1] + (0.5 if kind == "0.5 s gap" else hold + H), np.arange(0, 54) * H
    th = np.arange(1, round(hold / H) + 1) * H
    segs = [(t, xy, v), (t[-1] + th, np.tile(p, (len(th), 1)), np.zeros((len(th), 2))),
            (t0 + tf, p + np.outer(tf, v0) + 0.5 * np.outer(tf ** 2, g), v0 + np.outer(tf, g))]
    return (*(np.concatenate([s[i] for s in segs]) for i in range(3)), len(t) + len(th))


@pytest.mark.parametrize("kind", ["0.5 s gap", "held 1 s", "held 0.3 s", "released mid-swing"])
def test_a_throw_after_fast_swinging_no_worse_than_the_9_sample_quadratic(kind):
    """PR #14 review, round 3: curvature measured on a fast swing must not shorten the spans of the
    throw that follows a gap, a hold or a release (it did: 1.33-1.37x the 9-sample quadratic). From
    the flight's 9th sample, over 0.9 s, 6 seeds: at most 10% above the 9-sample quadratic."""
    t, xy0, v, start = _throw_after_swing(kind)
    e_new, e_q9 = [], []
    for seed in range(6):
        xy = xy0 + np.random.default_rng(seed).normal(0, SIG, xy0.shape)
        out = stream(LiveKinematics(), t, xy)
        for i in range(start + 8, len(t)):
            if np.linalg.norm(v[i]) > 0.3:
                e_new.append(np.sum((out[i] - v[i]) ** 2))
                e_q9.append(np.sum((quad9(t, xy, i) - v[i]) ** 2))
    assert np.sqrt(np.mean(e_new)) <= 1.1 * np.sqrt(np.mean(e_q9))


def test_an_early_stop_on_a_curved_swing_is_not_taken_for_a_kink():
    """On a 1 m, 60 deg swing the growth often stops before m* from curvature alone. Placing a kink
    there (10-20 samples back, then a quadratic) caused most of the excess error over the 9-sample
    quadratic, so _locate_kink must reject almost all of those stops (it still finds a real fall,
    test_locate_kink_finds_the_start_of_a_fall)."""
    t, xy0, _ = _swing(1.0, 60)
    k = LiveKinematics()
    stops = kept = 0
    for seed in range(4):
        xy = xy0 + np.random.default_rng(seed).normal(0, SIG, xy0.shape)
        for i in range(40, len(t)):
            tt, P = t[i::-1][:30] - t[i], xy[i::-1][:30]
            n = k._valid_window(tt[:21], P[:21], SIG)
            if n < 21:
                stops += 1
                kept += k._locate_kink(tt, P, n, SIG) is not None
    assert stops > 100 and kept < 0.1 * stops

# ---------- helpers ----------
def test_extrapolation_residual_is_zero_on_a_quadratic_and_unit_scaled_on_noise():
    rng = np.random.default_rng(5)
    t = np.array([0.0, 0.015, 0.034, 0.05])
    x = np.stack([1 + 2 * t - 3 * t ** 2, 0 * t], 1)
    assert np.allclose(extrapolation_residual(t, x), 0, atol=1e-12)
    r = [extrapolation_residual(t, rng.normal(0, 2.0, (4, 1)))[0] for _ in range(4000)]
    assert abs(np.std(r) / 2.0 - 1) < 0.05


def test_extrapolation_residual_with_a_repeated_node_is_nan_not_an_error():
    x = np.stack([np.array([1.0, 1.2, 1.3, 1.5]), np.zeros(4)], 1)
    for t in ([0.0, 0.015, 0.015, 0.05], [0.0, 0.015, 0.015 + 1e-13, 0.05], [0.02, 0.02, 0.04, 0.05]):
        assert not np.isfinite(extrapolation_residual(np.array(t), x)).any()


def test_robust_sigma_ignores_kinks_and_non_finite_values():
    rng = np.random.default_rng(6)
    r = rng.normal(0, 1.0, 300)
    r[::50] += 40                                              # six kinks
    assert abs(robust_sigma(r) - 1) < 0.1
    assert robust_sigma(np.concatenate([r, [np.nan, np.inf, -np.inf]])) == robust_sigma(r)
    assert robust_sigma(r[:5]) is None
    assert robust_sigma([np.nan] * 10) is None


def test_spans_survive_a_non_finite_noise_value():
    assert cubic_span(np.nan, H) == cubic_span(SIG, H)
    assert cubic_min_span(np.inf, np.nan) == cubic_min_span(SIG, H)


def test_cubic_term_z2():
    rng = np.random.default_rng(7)
    tau = -np.arange(21) * H
    z_par = [cubic_term_z2(tau, 1 + tau - 4.9 * tau ** 2 + rng.normal(0, SIG, 21), SIG)[0]
             for _ in range(2000)]
    assert abs(np.mean(z_par) - 1) < 0.1                      # chi-square(1) under no cubic term
    assert cubic_term_z2(tau, 200 * tau ** 3, SIG)[0] > 100


def test_endpoint_slope_weights_and_polynomial_rss():
    tau = -np.array([0, 0.016, 0.035, 0.05, 0.068, 0.081])
    for order in (2, 3):
        assert np.isclose(endpoint_slope_weights(tau, order) @ (2 - 1.5 * tau + 0.7 * tau ** order), -1.5)
    assert polynomial_rss(tau, 1 + tau + tau ** 2, 2) < 1e-20
    assert polynomial_rss(tau, tau ** 3, 2) > 0
    assert polynomial_rss(tau, tau ** 3, 3) < 1e-20


def test_onset_fit_is_exact_on_an_onset_and_unit_scaled_on_noise():
    tau = -np.arange(25) * H
    d = np.clip(tau - (tau[10] + 0.5 * H), 0, None)            # 10 samples after the onset
    x = np.stack([0.3 + 0.2 * tau + 1.2 * d ** 2, 1 + 0 * tau], 1)   # uniform motion, then a = 2.4
    cuts = np.arange(9, 20)
    rss, z = onset_fit(tau, x, cuts)
    j = int(np.argmin(rss))
    assert cuts[j] == 10 and rss[j] < 1e-20 and abs(z[j, 0]) > 1e3 * abs(z[j, 1])
    rng = np.random.default_rng(10)
    zs = [onset_fit(tau, rng.normal(0, 1.0, (25, 1)), [15])[1][0, 0] for _ in range(3000)]
    assert abs(np.std(zs) - 1) < 0.05                          # z per unit noise SD
