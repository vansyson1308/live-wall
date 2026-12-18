"""Start-of-rise onset analysis of glass-to-glass recordings (livewall.latency.glass2glass).

Recordings are simulated here independently of the analyser's model: a linear ramp averaged over
the exposure on a fine grid, sampled at the camera frame rate, plus white noise."""
import numpy as np
import pytest

from livewall.latency import glass2glass as g2g

FPS = 240.0


def _record(t, onsets, rise, amp, expo=1 / FPS, width=0.2, n_sub=401):
    s = np.zeros_like(t)
    sub = np.linspace(-expo / 2, expo / 2, n_sub)
    for o in onsets:
        x = t[:, None] + sub[None, :]
        ramp = np.clip((x - o) / max(rise, 1e-12), 0, 1).mean(1)
        s += amp * ramp * (t < o + width)
    return s


def _scene(seed, n=30, r_ev=0.001, a_ev=1.0, r_rs=0.008, a_rs=0.6, noise=0.02, expo=1 / FPS):
    rng = np.random.default_rng(seed)
    ev = 0.5 + np.arange(n) * 0.7 + rng.uniform(0, 0.05, n)
    rs = ev + rng.uniform(0.04, 0.12, n)                      # random sub-frame phase
    t = np.arange(0, ev[-1] + 1.0, 1 / FPS)
    e = _record(t, ev, r_ev, a_ev, expo) + rng.normal(0, noise, t.size)
    r = _record(t, rs, r_rs, a_rs, expo) + rng.normal(0, noise, t.size)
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


def test_two_levels_and_noise_sd():
    rng = np.random.default_rng(1)
    s = np.where(np.arange(5000) % 700 < 200, 0.7, 0.1) + rng.normal(0, 0.02, 5000)
    lo, hi = g2g.two_levels(s)
    assert lo == pytest.approx(0.1, abs=0.005) and hi == pytest.approx(0.7, abs=0.005)
    assert g2g.noise_sd(s) == pytest.approx(0.02, rel=0.1)


@pytest.mark.parametrize("rise,amp", [(0.001, 1.0), (0.008, 0.6), (0.0, 0.3), (0.016, 1.0)])
def test_rise_onsets_find_start_of_fast_and_slow_rises(rise, amp):
    t, e, _, ev, _ = _scene(3, r_ev=rise, a_ev=amp)
    got = g2g.rise_onsets(t, e)
    assert len(got) == len(ev) and np.all(np.isfinite(got))
    assert np.percentile(np.abs(got - ev), 95) < 1.0e-3


def test_threshold_crossing_is_late_on_slow_dim_rise_but_start_of_rise_is_not():
    t, _, r, _, rs = _scene(4)
    late = g2g.onsets(t, r, 0.5, 0.3) - rs              # old method: fixed absolute threshold
    start = g2g.rise_onsets(t, r) - rs
    assert np.median(late) > 4e-3
    assert abs(np.median(start)) < 0.5e-3


@pytest.mark.parametrize("swap", [False, True])
def test_paired_latencies_unbiased_whichever_signal_is_slow(swap):
    kw = dict(r_ev=0.008, a_ev=0.6, r_rs=0.001, a_rs=1.0) if swap else {}
    t, e, r, ev, rs = _scene(5, **kw)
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


def test_known_short_exposure_is_used():
    # 1 ms exposure at 240 fps: a fast edge falling between two frames is only known to within a
    # frame, so the per-event error stays well inside one frame (4.2 ms) rather than sub-ms.
    t, e, r, ev, rs = _scene(11, expo=0.001)
    lat = g2g.paired_latencies(t, e, r, exposure_s=0.001)
    assert len(lat) == len(ev)
    err = lat - (rs - ev)
    assert np.percentile(np.abs(err), 95) < 2.5e-3 and abs(err.mean()) < 1e-3
