"""DelayLine contract (D-017): nearest captured frame to t_now - delay, causal, actual delay exposed."""
import math

import numpy as np
import pytest

from livewall.inject import DelayLine


def _brute_nearest(frames, t_now, delay):
    """Reference: among frames captured at or before t_now, the one nearest to t_now - delay
    (ties to the older), or None if no frame is at or before the target."""
    target = t_now - delay
    causal = [f for f in frames if f[0] <= t_now + 1e-12]
    if not any(f[0] <= target + 1e-12 for f in causal):
        return None
    return min(causal, key=lambda f: (abs(f[0] - target), f[0]))


def _unsynced(seed, cam_fps=60.0, disp_hz=59.94, jitter=0.0, dur=4.0):
    rng = np.random.default_rng(seed)
    n = int(dur * cam_fps)
    cam = np.arange(n) / cam_fps + rng.normal(0, jitter, n) if jitter else np.arange(n) / cam_fps
    disp = rng.uniform(0, 1 / cam_fps) + np.arange(0, dur - 0.2, 1 / disp_hz)
    return cam, disp


def _play(dl, cam, disp):
    """Push camera frames and read at display times in time order; yields (t_disp, shown)."""
    ev = sorted([(t, 0, i) for i, t in enumerate(cam)] + [(t, 1, i) for i, t in enumerate(disp)])
    for t, kind, i in ev:
        if kind == 0:
            dl.push(float(t), i)
        else:
            yield float(t), dl.read_with_t(float(t))


@pytest.mark.parametrize("delay_ms", [0.0, 33.3, 100.0, 300.0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_brute_force_nearest_causal_frame(delay_ms, seed):
    cam, disp = _unsynced(seed, jitter=0.0004)
    dl = DelayLine(delay_ms / 1000)
    pushed = []
    ev = sorted([(t, 0, i) for i, t in enumerate(cam)] + [(t, 1, i) for i, t in enumerate(disp)])
    for t, kind, i in ev:
        if kind == 0:
            dl.push(float(t), i)
            pushed.append((float(t), i))
        else:
            got = dl.read_with_t(float(t))
            want = _brute_nearest(pushed, float(t), delay_ms / 1000)
            assert got == want


@pytest.mark.parametrize("cam_fps", [30.0, 60.0, 120.0])
def test_error_at_most_half_a_frame_when_unsynchronised(cam_fps):
    cam, disp = _unsynced(3, cam_fps=cam_fps)
    for delay_ms in (33.3, 66.7, 200.0):
        dl = DelayLine(delay_ms / 1000)
        n = 0
        for t, r in _play(dl, cam, disp):
            if r is None:
                continue
            n += 1
            assert r[0] <= t + 1e-12                                     # causal
            assert abs((t - r[0]) - delay_ms / 1000) <= 0.5 / cam_fps + 1e-9
            assert dl.actual_delay_s == pytest.approx(t - r[0], abs=1e-15)
        assert n > 100


def test_picks_nearer_younger_frame_not_latest_before():
    dl = DelayLine(0.100)
    for k in range(20):
        dl.push(k * 0.010, k)            # frames every 10 ms
    # target = 0.192 - 0.100 = 0.092: frame 9 (0.090) is 2 ms off, frame 10 (0.100) 8 ms -> 9
    assert dl.read(0.192) == 9
    # target = 0.198 - 0.100 = 0.098: frame 10 (0.100) is 2 ms off, frame 9 is 8 ms -> 10
    assert dl.read(0.198) == 10
    assert dl.current == (0.100, 10)
    assert dl.actual_delay_s == pytest.approx(0.098)


def test_never_shows_a_frame_captured_after_t_now():
    dl = DelayLine(0.0)
    dl.push(0.000, "a")
    dl.push(0.0101, "future")            # captured after the read time below
    assert dl.read(0.010) == "a"          # "future" is nearer to the target but not causal
    assert dl.read(0.0101) == "future"


def test_tie_goes_to_the_older_frame():
    dl = DelayLine(0.5)
    dl.push(1.0, "old")
    dl.push(2.0, "new")
    assert dl.read(2.0) == "old"          # target 1.5, both 0.5 s away -> older (delay >= requested)


def test_shown_frames_never_go_back_in_time():
    cam, disp = _unsynced(4, jitter=0.0004)
    dl = DelayLine(0.0667)
    last = -math.inf
    for _, r in _play(dl, cam, disp):
        if r is not None:
            assert r[0] >= last
            last = r[0]


def test_refusals_and_reasons():
    with pytest.raises(ValueError):
        DelayLine(-0.001)
    with pytest.raises(ValueError):
        DelayLine(float("nan"))
    dl = DelayLine(0.1)
    assert dl.read(1.0) is None and dl.reason == "no frame captured yet"
    assert dl.actual_delay_s is None and dl.current is None
    dl.push(1.0, "x")
    assert dl.read(1.05) is None and "at or before" in dl.reason   # history shorter than the delay
    assert dl.read(1.1) == "x" and dl.reason == ""
    with pytest.raises(ValueError):
        dl.read(1.09)                     # time went backwards
    with pytest.raises(ValueError):
        dl.push(float("inf"), "y")
    with pytest.raises(ValueError):
        dl.read(float("nan"))


def test_out_of_order_push_and_stale_frames():
    dl = DelayLine(0.0)
    dl.push(0.00, 0)
    dl.push(0.03, 3)
    dl.push(0.02, 2)                      # late arrival, inserted in time order
    dl.push(0.01, 1)
    assert [f[1] for f in dl.buf] == [0, 1, 2, 3]
    assert dl.read(0.021) == 2
    dl.push(0.015, "stale")               # older than the frame already used: can never be nearest
    assert all(f[1] != "stale" for f in dl.buf)
    assert dl.read(0.031) == 3


def test_shown_stats_per_trial():
    dl = DelayLine(0.100)
    s = dl.shown_stats()
    assert s["n_frames"] == 0 and s["mean_ms"] is None and s["reason"] == "no frame shown"
    for k in range(40):
        dl.push(k / 60, k)
    shown = []
    for t in (0.20, 0.21, 0.22):
        dl.read(t)
        shown.append(dl.actual_delay_s * 1000)
    s = dl.shown_stats()
    assert s["requested_ms"] == pytest.approx(100.0) and s["n_frames"] == 3 and s["reason"] is None
    assert s["mean_ms"] == pytest.approx(np.mean(shown)) and s["sd_ms"] == pytest.approx(np.std(shown))
    assert s["min_ms"] == pytest.approx(min(shown)) and s["max_ms"] == pytest.approx(max(shown))
    assert s["max_abs_err_ms"] == pytest.approx(max(abs(x - 100.0) for x in shown))
    assert s["max_abs_err_ms"] <= 500 / 60 + 1e-9
    assert dl.shown_stats()["n_frames"] == 0          # reset by the previous call
    dl.read(0.30)
    assert dl.shown_stats(reset=False)["n_frames"] == 1
    assert dl.shown_stats()["n_frames"] == 1


def test_legacy_read_returns_value_and_read_with_t_pair():
    dl = DelayLine(0.0)
    dl.push(0.5, {"xy": (1, 2)})
    assert dl.read(0.5) == {"xy": (1, 2)}
    assert dl.read_with_t(0.6) == (0.5, {"xy": (1, 2)})
