"""DelayLine contract (D-017, rule 7): nearest captured frame to t_now - delay, causal, actual delay
exposed, refused (None + reason) in capture gaps and stalls instead of a stale or undelayed frame."""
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
            if len(pushed) < 2:      # frame interval not known yet (see test_one_frame_...)
                continue
            want = _brute_nearest(pushed, float(t), delay_ms / 1000)
            assert got == want       # gap-free stream: never refused once the history covers it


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
    assert dl.shown_stats()["n_refused"] == 2
    with pytest.raises(ValueError):
        dl.read(1.09)                     # time went backwards
    with pytest.raises(ValueError):
        dl.push(float("inf"), "y")
    with pytest.raises(ValueError):
        dl.read(float("nan"))


def test_display_never_goes_back_when_a_late_frame_arrives():
    dl = DelayLine(0.05)
    for k in range(11):
        if k != 7:                                            # frame 7 arrives late
            dl.push(k * 0.01, f"f{k}")
    assert dl.read_with_t(0.122) == (0.08, "f8")              # target 0.072: f8 (8 ms) beats f6 (12 ms)
    dl.push(0.07, "late f7")                                  # older than what is on screen
    # target 0.073: f7 would be 3 ms off, but showing it would step the display back in time
    assert dl.read_with_t(0.123) == (0.08, "f8")
    assert all(f[1] != "late f7" for f in dl.buf)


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
    assert s["n_frames"] == 0 and s["n_refused"] == 0 and s["mean_ms"] is None and s["reason"] == "no frame shown"
    for k in range(40):
        dl.push(k / 60, k)
    shown = []
    for t in (0.20, 0.21, 0.22):
        dl.read(t)
        shown.append(dl.actual_delay_s * 1000)
    s = dl.shown_stats()
    assert s["requested_ms"] == pytest.approx(100.0) and s["n_frames"] == 3 and s["n_refused"] == 0
    assert s["reason"] is None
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
    dl.push(0.6, {"xy": (3, 4)})
    assert dl.read_with_t(0.6) == (0.6, {"xy": (3, 4)})


# ---------- capture gaps and stalls (rule 7: no forward-fill, no undelayed frame) ----------
def _stream(delay, drop=lambda t: False, fps=60.0, hz=59.94, dur=3.0, phase=0.003, jitter=0.0, seed=0):
    """Reads of a camera stream with frames removed by `drop`; returns [(t, (tc, v) | None, reason)]."""
    rng = np.random.default_rng(seed)
    cam = np.arange(0, dur, 1 / fps)
    cam = cam + rng.normal(0, jitter, cam.size) if jitter else cam
    cam = [float(t) for t in cam if not drop(t)]
    disp = phase + np.arange(0, dur - 0.1, 1 / hz)
    dl = DelayLine(delay)
    out = []
    ev = sorted([(t, 0) for t in cam] + [(float(t), 1) for t in disp])
    for t, kind in ev:
        if kind == 0:
            dl.push(t, t)
        else:
            out.append((t, dl.read_with_t(t), dl.reason))
    return dl, out


@pytest.mark.parametrize("delay", [0.0, 0.0333, 0.3])
def test_stall_is_refused_not_forward_filled(delay):
    dl, out = _stream(delay, drop=lambda t: t > 1.0)             # camera stops at 1.0 s
    for t, r, reason in out:
        if r is not None:
            assert abs((t - r[0]) - delay) <= 1 / 60 + 1e-9         # never a stale frame
        elif t - delay > 1.0 + 1 / 60 + 1e-9:
            assert reason.startswith("capture gap")
    late = [r for t, r, _ in out if t - delay > 1.0 + 1 / 60 + 1e-9]
    assert late and all(r is None for r in late)
    s = dl.shown_stats()
    assert s["n_refused"] >= len(late) and s["max_abs_err_ms"] <= 1000 / 60 + 1e-6


@pytest.mark.parametrize("delay, gap", [(0.3, (1.0, 1.7)), (0.1, (1.0, 1.3)), (0.0333, (1.0, 1.1))])
def test_gap_longer_than_twice_the_delay_is_refused(delay, gap):
    """After a gap > 2x delay the first frame after it must not be shown almost undelayed."""
    dl, out = _stream(delay, drop=lambda t: gap[0] < t < gap[1])
    shown = [(t, r) for t, r, _ in out if r is not None]
    assert all(abs((t - r[0]) - delay) <= 1 / 60 + 1e-9 for t, r in shown)
    in_gap = [r for t, r, _ in out if gap[0] + 1 / 60 + 1e-9 < t - delay < gap[1] - 1 / 60 - 1e-9]
    assert in_gap and all(r is None for r in in_gap)
    assert any(r is not None and r[0] >= gap[1] for _, r in shown)  # resumes after the gap
    assert dl.shown_stats()["n_refused"] >= len(in_gap)


@pytest.mark.parametrize("delay", [0.0333, 0.1, 0.3])
def test_single_dropped_frame_is_still_shown(delay):
    lost = 1.5
    _, out = _stream(delay, drop=lambda t: abs(t - lost) < 1e-6, phase=0.0071)
    near = [(t, r) for t, r, _ in out if 1.0 < t - delay < 2.0]
    assert near and all(r is not None for _, r in near)               # no refusal for one drop
    for t, r in near:
        assert abs(r[0] - (t - delay)) <= 0.5 * (2 / 60) + 1e-9      # <= half the gap (2 frames)


@pytest.mark.parametrize("cam_fps, hz, jitter", [(60.0, 59.94, 0.0004), (60.0, 59.94, 0.001),
                                                 (30.0, 59.94, 0.0004), (120.0, 59.94, 0.0004),
                                                 (60.0, 60.0, 0.0004), (60.0, 144.0, 0.0004)])
@pytest.mark.parametrize("seed", [0, 1])
def test_gap_free_stream_has_no_refusals(cam_fps, hz, jitter, seed):
    """Anti-gaming: the gap rule must not drop hard reads of an ordinary stream (AC-5.5)."""
    for delay in (0.0333, 0.0667, 0.1, 0.1333, 0.2, 0.3):
        dl, out = _stream(delay, fps=cam_fps, hz=hz, jitter=jitter, seed=seed, dur=4.0,
                          phase=float(np.random.default_rng(seed).uniform(0, 1 / cam_fps)))
        after = [r for t, r, _ in out if t > 0.5]
        assert after and all(r is not None for r in after)


def test_frame_interval_estimate_is_robust_to_drops():
    dl = DelayLine(0.0)
    t = 0.0
    for k in range(60):
        dl.push(t, k)
        t += 2 / 60 if k % 4 == 0 else 1 / 60                      # every 4th interval: a dropped frame
    assert dl.frame_interval_s == pytest.approx(1 / 60)
    assert dl.gap_limit_s == pytest.approx(1 / 60, abs=1e-9)        # no jitter: limit = one interval
    assert DelayLine(0.1).frame_interval_s is None and DelayLine(0.1).gap_limit_s is None


def test_one_frame_only_is_shown_only_at_the_target():
    dl = DelayLine(0.0)
    dl.push(1.0, "a")
    assert dl.read(1.0) == "a"
    assert dl.read(1.01) is None and "interval unknown" in dl.reason
    dl.push(1.0167, "b")
    assert dl.read(1.0167) == "b"
