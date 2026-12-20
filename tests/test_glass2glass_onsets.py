"""Start-of-rise onset analysis of glass-to-glass recordings (livewall.latency.glass2glass).

Recordings are simulated here independently of the analyser's model: an emitter response shape
(linear ramp by default) averaged over the exposure on a fine grid, sampled at the camera frame
rate, plus white noise."""
import time
import tracemalloc

import numpy as np
import pytest

from livewall.latency import glass2glass as g2g

FPS = 240.0


def _linear(rise):
    return lambda u: np.clip(u / max(rise, 1e-12), 0, 1)


def _record(t, onsets, rise, amp, expo=1 / FPS, width=0.2, n_sub=201, shape=None):
    shape = shape or _linear(rise)
    s = np.zeros_like(t)
    sub = np.linspace(-expo / 2, expo / 2, n_sub)
    for o in onsets:
        near = np.abs(t - o) < width + expo + 0.01                  # only frames near this pulse
        x = t[near, None] + sub[None, :]
        s[near] += amp * shape(x - o).mean(1) * (t[near] < o + width)
    return s


def _scene(seed, n=12, r_ev=0.001, a_ev=1.0, r_rs=0.008, a_rs=0.6, noise=0.02, expo=1 / FPS,
           rs_shape=None):
    rng = np.random.default_rng(seed)
    ev = 0.5 + np.arange(n) * 0.7 + rng.uniform(0, 0.05, n)
    rs = ev + rng.uniform(0.04, 0.12, n)                      # random sub-frame phase
    t = np.arange(0, ev[-1] + 1.0, 1 / FPS)
    e = _record(t, ev, r_ev, a_ev, expo) + rng.normal(0, noise, t.size)
    r = _record(t, rs, r_rs, a_rs, expo, shape=rs_shape) + rng.normal(0, noise, t.size)
    return t, e, r, ev, rs


@pytest.mark.parametrize("onset,rise,expo", [(0.0, 0.008, 1 / FPS), (0.001, 0.001, 1 / FPS),
                                             (0.0, 0.0, 1 / FPS), (0.0, 0.004, 0.0), (0.002, 0.02, 0.001)])
def test_exposed_ramp_matches_numeric_exposure_average(onset, rise, expo):
    t = np.linspace(-0.02, 0.04, 97)
    got = g2g.exposed_ramp(t, onset, rise, expo)
    if expo > 0:
        want = _record(t, [onset], rise, 1.0, expo, width=1.0, n_sub=20001)
    else:
        want = np.clip((t - onset) / rise, 0, 1)
    assert np.allclose(got, want, atol=2e-3)


def test_two_levels_and_noise_sd_ignore_non_finite_samples():
    rng = np.random.default_rng(1)
    s = np.where(np.arange(5000) % 700 < 200, 0.7, 0.1) + rng.normal(0, 0.02, 5000)
    s[[10, 300, 4000]] = [np.nan, np.inf, -np.inf]
    lo, hi = g2g.two_levels(s)
    assert lo == pytest.approx(0.1, abs=0.005) and hi == pytest.approx(0.7, abs=0.005)
    assert g2g.noise_sd(s) == pytest.approx(0.02, rel=0.1)
    assert np.isnan(g2g.two_levels(np.full(5, np.nan))[0]) and np.isnan(g2g.noise_sd([np.nan]))


@pytest.mark.parametrize("rise,amp", [(0.001, 1.0), (0.008, 0.6), (0.0, 0.3), (0.016, 1.0)])
def test_rise_onsets_find_start_of_fast_and_slow_rises(rise, amp):
    # a fast rise hides inside one exposure: its rise time is learnt from many edges with
    # different sub-frame phases (the protocol asks for >= 50 events per condition)
    t, e, _, ev, _ = _scene(3, n=30, r_ev=rise, a_ev=amp)
    got = g2g.rise_onsets(t, e)
    assert len(got) == len(ev) and np.all(np.isfinite(got))
    assert np.abs(got - ev).max() < 1.0e-3


def test_threshold_crossing_is_late_on_slow_dim_rise_but_start_of_rise_is_not():
    t, _, r, _, rs = _scene(4)
    late = g2g.onsets(t, r, 0.5, 0.3) - rs              # old method: fixed absolute threshold
    start = g2g.rise_onsets(t, r) - rs
    assert np.median(late) > 4e-3
    assert abs(np.median(start)) < 0.5e-3


@pytest.mark.parametrize("swap", [False, True])
def test_paired_latencies_unbiased_whichever_signal_is_slow(swap):
    kw = dict(r_ev=0.008, a_ev=0.6, r_rs=0.001, a_rs=1.0) if swap else {}
    t, e, r, ev, rs = _scene(5, n=30, **kw)
    lat = g2g.paired_latencies(t, e, r)
    assert len(lat) == len(ev)
    err = lat - (rs - ev)
    assert np.percentile(np.abs(err), 95) < 1.5e-3 and abs(err.mean()) < 0.5e-3


def test_onsets_do_not_depend_on_brightness_or_offset():
    t, e, _, _, _ = _scene(6, noise=0.0)
    a = g2g.rise_onsets(t, e)
    b = g2g.rise_onsets(t, 0.25 * e + 0.4)
    assert np.allclose(a, b, atol=1e-6)


def test_rise_time_of_each_emitter_is_learnt():
    t, e, r, _, _ = _scene(7)
    assert g2g.analyse_rises(t, r)["rise_s"] == pytest.approx(0.008, abs=1e-3)
    assert g2g.analyse_rises(t, e)["rise_s"] < 2.5e-3


def test_noise_only_gives_no_onsets():
    rng = np.random.default_rng(8)
    t = np.arange(0, 10, 1 / FPS)
    res = g2g.analyse_rises(t, rng.normal(0, 0.02, t.size))
    assert len(res["onsets"]) == 0 and res["reason"] == "low_snr"


def test_hysteresis_wobble_at_threshold_gives_one_onset_per_pulse():
    t = np.arange(0, 10, 1 / FPS)
    s = np.zeros_like(t)
    for k in range(10):                                  # rise wobbles across the 0.5 threshold
        i = 100 + 230 * k
        s[i:i + 5] = [0.2, 0.55, 0.45, 0.8, 1.0]
        s[i + 5:i + 60] = 1.0
    assert len(g2g.rise_onsets(t, s)) == 10
    assert len(g2g.rise_onsets(t, s, thresholds=(0.5, 0.5))) == 20   # without hysteresis: extra onsets


def test_rise_without_baseline_or_plateau_is_refused():
    t = np.arange(0, 3, 1 / FPS)
    s = _record(t, [-0.002, 1.0, 2.0], 0.008, 1.0)       # first rise starts before the recording
    s[t > 2.004] = 1.0                                    # last rise: recording ends mid-rise
    s = s[: np.searchsorted(t, 2.006)]
    tt = t[: len(s)]
    res = g2g.analyse_rises(tt, s + np.random.default_rng(10).normal(0, 0.01, s.size))
    reasons = res["reasons"]
    ok = [k for k, why in enumerate(reasons) if why is None]
    assert len(ok) == 1 and abs(res["onsets"][ok[0]] - 1.0) < 1e-3
    assert all(np.isnan(res["onsets"][k]) for k, why in enumerate(reasons) if why is not None)
    assert set(why for why in reasons if why) <= {"no_baseline", "no_plateau"} and len(reasons) >= 2


def test_refused_response_is_not_replaced_by_a_later_one():
    t = np.arange(0, 5, 1 / 1000)
    ev, rs = np.zeros_like(t), np.zeros_like(t)
    for e0 in (1.0, 2.0, 3.0):
        ev[(t >= e0) & (t < e0 + 0.2)] = 1
    rs[(t >= 1.08) & (t < 1.081)] = 1                     # one-sample flash: no plateau, refused
    for e0 in (2.0, 3.0):
        rs[(t >= e0 + 0.08) & (t < e0 + 0.28)] = 1
    lat = g2g.paired_latencies(t, ev, rs, max_latency_s=1.5)
    assert len(lat) == 2 and np.allclose(lat, 0.08, atol=2e-3)
    pairs = g2g.pair_events(t, ev, rs, max_latency_s=1.5)["pairs"]
    assert [p["reason"] for p in pairs] == ["response_no_plateau", None, None]
    assert pairs[0]["event"] is not None and pairs[0]["latency"] is None


def test_single_non_finite_sample_far_from_edges_changes_nothing():
    t, _, r, _, rs = _scene(12)
    clean = g2g.rise_onsets(t, r)
    for bad in (np.nan, np.inf):
        r1 = r.copy()
        r1[np.searchsorted(t, 0.1)] = bad
        res = g2g.analyse_rises(t, r1)
        assert res["reason"] is None and all(why is None for why in res["reasons"])
        assert len(res["onsets"]) == len(rs) and np.allclose(res["onsets"], clean, atol=1e-4)


def test_non_finite_sample_on_a_rise_refuses_only_that_pair():
    t, e, r, ev, rs = _scene(13)
    r1, t1 = r.copy(), t.copy()
    r1[np.searchsorted(t, rs[3]) + 1] = np.nan            # dropped frame inside response rise 3
    t1[np.searchsorted(t, ev[7]) + 1] = np.nan            # broken timestamp inside event rise 7
    pairs = g2g.pair_events(t1, e, r1)["pairs"]
    why = {k: p["reason"] for k, p in enumerate(pairs) if p["reason"]}
    assert why == {3: "response_non_finite", 7: "event_non_finite"}
    ok = [k for k, p in enumerate(pairs) if p["latency"] is not None]
    lat = np.array([pairs[k]["latency"] for k in ok])
    assert np.abs(lat - (rs - ev)[ok]).max() < 1.5e-3
    assert g2g.analyse_rises(t, np.full_like(t, np.nan))["reason"] == "non_finite"


def test_slow_rise_is_timed_and_fade_is_refused_with_bounded_memory():
    t = np.arange(0, 8, 1 / FPS)
    rng = np.random.default_rng(14)
    on = np.array([1.0, 3.0, 5.0]) + rng.uniform(0, 1 / FPS, 3)
    slow = _record(t, on, 0.1, 1.0, width=1.0) + rng.normal(0, 0.02, t.size)   # 24-frame rise
    tracemalloc.start()
    got = g2g.rise_onsets(t, slow)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert np.abs(got - on).max() < 4e-3 and peak < 200 * 2 ** 20
    fade = _record(t, on, 0.6, 1.0, width=1.5) + rng.normal(0, 0.02, t.size)   # 144-frame fade
    t0 = time.perf_counter()
    res = g2g.analyse_rises(t, fade)
    assert time.perf_counter() - t0 < 5.0
    assert res["reasons"] == ["rise_too_slow"] * 3 and np.all(np.isnan(res["onsets"]))


def test_exposure_s_sets_the_exposure_of_the_model():
    # 3 ms rises filmed with a 0.5 ms shutter at 240 fps: assuming a full-frame (4.2 ms) exposure
    # explains the whole blur by the exposure (rise ~0), so the start comes out ~rise/2 late
    t, e, _, ev, _ = _scene(11, n=30, r_ev=0.003, expo=0.0005)
    assumed = np.median(g2g.rise_onsets(t, e) - ev)
    known = np.median(g2g.rise_onsets(t, e, exposure_s=0.0005) - ev)
    assert assumed > 1.0e-3 and abs(known) < 0.5e-3


def test_exponential_response_model_mismatch_stays_within_a_frame():
    # LCD-like response: 1 - exp(-u / 3 ms), not a linear ramp; truth is still the start of the rise
    shape = lambda u: np.where(u > 0, 1 - np.exp(-np.maximum(u, 0) / 0.003), 0.0)  # noqa: E731
    t, e, r, ev, rs = _scene(15, rs_shape=shape)
    lat = g2g.paired_latencies(t, e, r)
    assert len(lat) == len(ev)
    assert np.abs(lat - (rs - ev)).max() < 3e-3
