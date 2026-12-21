"""Unit tests of the latency-test mode (livewall/app.py: G2GResponder), with a small closed-loop camera:
light on the wall -> gamma -> noise -> grey levels, and our own patch seen again some frames later."""
import time

import numpy as np
import pytest

from livewall import app
from livewall.latency.glass2glass import decode_barcode

ROI = (36, 24, 24, 24)
IN_ROI = np.s_[24:48, 36:60]
W, H = 96, 72
GAMMA = 2.2


def _lin(v):
    return (np.asarray(v, np.float32) / 255.0) ** GAMMA


def _presses(n, r, first=25):
    on, t = np.zeros(n, bool), first
    while t < n - 15:
        d = int(r.integers(6, 12))
        on[t:t + d] = True
        t += d + int(r.integers(22, 40))
    return on


def _lit(out):
    return out is not None and float(out.mean()) > 20                 # the bench's criterion


def _simulate(resp, on, seed=0, bg=60, led=(230, 240, 255), led_px=24, noise=3.0, light=None, wb=None,
              leak=0.0, glare=0.0, lat=4, halo=0.0, first=1.0, hand=None):
    """Feed frames to resp.render; returns lit (per frame). light(t), wb(t): factors on the light; leak:
    our patch lights the scene with this much x the ambient light, `lat` frames later; glare: the same patch
    mirrored by the LED (linear units, unexplained by the surroundings); halo: the LED's glow around
    itself; first: exposure share of a press's first frame; hand(i): (rows, columns) under a dark hand, or
    None."""
    r = np.random.default_rng(seed)
    x, y, w, h = ROI
    alb = _lin(bg) * (1 + 0.2 * np.sin(np.arange(W) / 9)[None, :, None] * np.ones((H, W, 3), np.float32))
    yy, xx = np.mgrid[:H, :W]
    c = max(abs(led_px) // 2, 1)
    spot = ((abs(xx - x - w // 2 + 0.5) < c) & (abs(yy - y - h // 2 + 0.5) < c))[:, :, None]
    glow = np.exp(-((xx - x - w / 2) ** 2 + (yy - y - h / 2) ** 2) / (2 * w ** 2))[:, :, None]
    lit = np.zeros(len(on), bool)
    for i in range(len(on)):
        own = 1.0 if i >= lat and lit[i - lat] else 0.0
        amp = 0.0 if not on[i] else first if i and not on[i - 1] else 1.0
        v = alb * ((1.0 if light is None else light(i / 60)) + leak * own) + glare * own * spot
        v = v + amp * _lin(led) * (spot + halo * glow)
        if hand is not None and hand(i) is not None:
            v[hand(i)] = _lin(15)
        if wb is not None:
            v = v * np.array(wb(i / 60), np.float32)
        img = 255 * np.clip(v, 0, 1) ** (1 / GAMMA) + r.normal(0, noise, v.shape)
        lit[i] = _lit(resp.render(i / 60, np.clip(img, 0, 255).astype(np.uint8)))
    return lit


def _assert_exact(lit, on, skip=0):
    """Lit on every frame with the LED on (so on the first one too) and on no other."""
    bad = np.flatnonzero(lit[skip:] != on[skip:]) + skip
    assert bad.size == 0, f"wrong at frames {bad[:10]}: lit {lit[bad][:10]}"


def _run(seed=0, n=260, **k):
    on = _presses(n, np.random.default_rng(seed + 100))
    resp = app.G2GResponder(ROI)
    _assert_exact(_simulate(resp, on, seed=seed, **k), on)
    return resp


# ---------------------------------------------------------------- the decision
@pytest.mark.parametrize("k", [
    {}, {"bg": 5}, {"bg": 120}, {"bg": 200}, {"noise": 8.0}, {"led_px": 6}, {"led": (20, 20, 255)},
    {"led": (20, 20, 255), "bg": 150}, {"halo": 0.2}, {"first": 0.2}],
    ids=["plain", "dark_wall", "grey_wall", "light_wall", "noisy", "led_6pct_of_roi", "red_led",
         "red_led_grey_wall", "glow", "first_frame_partly_exposed"])
def test_g2g_same_frame_on_and_off(k):
    assert _run(**k).reason is None


@pytest.mark.parametrize("k", [
    {"light": lambda t: 2.0 if t > 2 else 1.0}, {"light": lambda t: 0.4 if t > 2 else 1.0},
    {"light": lambda t: 1 + 0.5 * t}, {"light": lambda t: 1 + 0.3 * np.sin(2 * np.pi * 20 * t)},
    {"wb": lambda t: (1.4, 1.0, 0.7) if t > 2 else (1, 1, 1)}],
    ids=["light_doubles", "light_drops", "slow_drift_x3", "mains_flicker", "white_balance_step"])
def test_g2g_light_changes_are_not_the_led(k):
    _run(**k)


@pytest.mark.parametrize("k", [
    {"leak": 0.5}, {"leak": 3.0}, {"leak": 1.0, "bg": 5}, {"glare": 0.08}, {"leak": 1.0, "glare": 0.08, "lat": 12},
    {"glare": 0.25, "led": (150, 150, 150)}],
    ids=["leak_half_ambient", "leak_3x_ambient", "leak_dark_wall", "glare", "leak_and_glare_200ms",
         "glare_as_strong_as_the_led"])
def test_g2g_own_light_does_not_hold_the_response_on(k):
    _run(**k)


def test_g2g_glare_control_would_latch_without_the_own_light_rule(monkeypatch):
    """The simulated glare is strong enough to matter: a plain threshold stays on after the LED."""
    on = _presses(260, np.random.default_rng(100))
    monkeypatch.setattr(app, "OWN_LIGHT_S", -1.0)
    lit = _simulate(app.G2GResponder(ROI), on, glare=0.08)
    assert (lit & ~on).sum() > 50


def test_g2g_led_on_at_the_start():
    """The first press cannot be known; it is said so, never shown, and the next press is answered."""
    on = _presses(260, np.random.default_rng(3), first=60)
    on[:20] = True
    resp = app.G2GResponder(ROI)
    lit = _simulate(resp, on)
    assert not lit[:20].any()
    _assert_exact(lit, on, skip=20)
    resp = app.G2GResponder(ROI)
    _simulate(resp, on[:22])
    assert resp.led_on is False and "darker than its dark level" in resp.reason


def test_g2g_first_frame_is_not_judged():
    resp = app.G2GResponder(ROI)
    assert resp.led_on is None and resp.reason == "no camera frame yet"
    assert resp.render(0.0, np.full((H, W, 3), 60, np.uint8)).max() == 0
    assert resp.led_on is None and "first frame" in resp.reason and resp.signal is None
    f = np.full((H, W, 3), 60, np.uint8)
    f[IN_ROI] = 250
    assert _lit(resp.render(1 / 60, f)) and resp.led_on is True and resp.reason is None and resp.signal > 150


@pytest.mark.parametrize("a, b, where", [
    (5, 15, np.s_[:, :54]), (5, 60, np.s_[:, :54]), (150, 200, np.s_[:, :54]), (5, 60, np.s_[:, :44]),
    (150, 200, np.s_[:, :44]), (150, 200, np.s_[20:52, 32:64])],
    ids=["brief", "before_first_press", "later", "edge_before_first_press", "edge_later", "finger_on_led_later"])
def test_g2g_hand_near_the_led(a, b, where):
    """A dark hand (frames a to b) neither lights the wall nor becomes the dark level the LED is judged by."""
    on = _presses(260, np.random.default_rng(5), first=100)
    on[a:b] = False                                                  # the hand hides the LED
    lit = _simulate(app.G2GResponder(ROI), on, hand=lambda i: where if a <= i < b else None)
    _assert_exact(lit, on)


def test_g2g_refuses_a_roi_that_is_already_white():
    resp = app.G2GResponder(ROI)
    on = _presses(80, np.random.default_rng(0))
    assert not _simulate(resp, on, bg=255).any()
    assert resp.led_on is None and "nearly white" in resp.reason


def test_g2g_weak_contrast_is_not_an_led():
    on = _presses(200, np.random.default_rng(0))
    assert not _simulate(app.G2GResponder(ROI), on, led=(40, 40, 40), bg=90).any()


def test_g2g_relearn_and_long_press_warning():
    resp = app.G2GResponder(ROI)
    f = np.full((H, W, 3), 60, np.uint8)
    g = f.copy()
    g[IN_ROI] = 200                                            # something bright stays in the ROI
    resp.render(0.0, f)
    for i in range(1, 240):
        assert _lit(resp.render(i / 60, g))
        assert (resp.reason is None) == (i / 60 - 1 / 60 <= app.LONG_ON_S)
    assert "relearn" in resp.reason
    resp.relearn()
    assert not _lit(resp.render(4.0, g)) and not _lit(resp.render(4.02, g)) and resp.led_on is False


def test_g2g_bad_frames_and_clocks():
    resp = app.G2GResponder(ROI)
    f = np.full((H, W, 3), 60, np.uint8)
    g = f.copy()
    g[IN_ROI] = 250
    resp.render(0.0, f)
    for bad in (None, f[:, :, 0], f.astype(np.float32), np.zeros((0, 0, 3), np.uint8)):
        assert resp.render(0.01, bad).max() == 0
        assert resp.led_on is None and "no usable camera frame" in resp.reason
    assert resp.render(0.02, np.zeros((H + 2, W, 3), np.uint8)).max() == 0
    assert resp.led_on is None and "changed size" in resp.reason
    for t in (0.03, 0.03, -5.0, float("nan"), None, "abc", 10 ** 400, 1e6):       # the frame decides, not the clock
        assert _lit(resp.render(t, g)) and not _lit(resp.render(t, f))
    assert resp.counter == 5 + 16                                     # every call counts one camera frame


# ---------------------------------------------------------------- set-up errors
@pytest.mark.parametrize("roi", [(1, 2, 3), "12", None, (0, 0, 10, float("nan")), (0, 0, 10, 10 ** 400),
                                 (0, 0, 10.5, 10), (0, 0, 0, 10), (0, 0, -5, 10), (0, 0, 5, 40)])
def test_g2g_malformed_roi_raises_at_once(roi):
    with pytest.raises(ValueError, match="led_roi"):
        app.G2GResponder(roi)


@pytest.mark.parametrize("roi, why", [((80, 24, 24, 24), "not inside"), ((-1, 0, 24, 24), "not inside"),
                                      ((36, 60, 24, 24), "not inside"), ((0, 0, W, H), "surroundings")])
def test_g2g_roi_that_does_not_fit_raises_on_the_first_frame(roi, why):
    with pytest.raises(ValueError, match=why):
        app.G2GResponder(roi).render(0.0, np.zeros((H, W, 3), np.uint8))


@pytest.mark.parametrize("roi", [(0, 0, 24, 24), (W - 6, H - 6, 6, 6), (10, 10, 60, 45)])
def test_g2g_roi_at_the_border_tiny_or_large(roi):
    resp = app.G2GResponder(roi)
    f = np.full((H, W, 3), 60, np.uint8)
    g = f.copy()
    x, y, w, h = roi
    g[y:y + h, x:x + w] = 250
    for i in range(30):
        assert _lit(resp.render(i / 60, g if i % 10 == 5 else f)) == (i % 10 == 5)


# ---------------------------------------------------------------- the projected frame
def _press(resp, f):
    resp.render(0.0, f)
    g = f.copy()
    x, y, w, h = resp.led_roi
    g[y:y + h, x:x + w] = 250
    return resp.render(1 / 60, f), resp.render(2 / 60, g)


def test_g2g_frame_format_and_patch_away_from_the_led():
    f = np.full((H, W, 3), 60, np.uint8)
    for roi, side in (((4, 24, 24, 24), "right"), ((66, 24, 24, 24), "left")):
        dark, lit = _press(app.G2GResponder(roi), f)
        assert dark.shape == lit.shape == (720, 1280, 3) and dark.dtype == lit.dtype == np.uint8
        assert dark.max() == 0 and set(np.unique(lit)) == {0, 255}
        cols = np.flatnonzero(lit.any((0, 2)))
        assert (cols.min() > 640) == (side == "right") and (cols.max() < 640) == (side == "left")
    dark, lit = _press(app.G2GResponder(ROI, patch=(100, 50, 300, 300)), f)
    assert lit[50:350, 100:400].min() == 255 and np.count_nonzero(lit) == 300 * 300 * 3


def test_g2g_returned_frame_belongs_to_the_caller():
    resp = app.G2GResponder(ROI, barcode=True)
    f = np.full((H, W, 3), 60, np.uint8)
    a = resp.render(0.0, f)
    keep = a.copy()
    b = resp.render(1 / 60, f)
    assert np.array_equal(a, keep) and not np.shares_memory(a, b)
    a[:] = 99
    assert resp.render(2 / 60, f).max() == 255 and _lit(b) is False


def test_g2g_barcode_names_the_camera_frame_and_stays_dark():
    resp = app.G2GResponder(ROI, barcode=True)
    f = np.full((H, W, 3), 60, np.uint8)
    g = f.copy()
    g[IN_ROI] = 250
    means = []
    for i in range(40):
        out = resp.render(i / 60, g if i % 10 == 9 else f)
        assert resp.counter == i
        if i % 5 == 4:
            assert decode_barcode(out) == i                           # on dark and on lit frames
        if i % 10 != 9:
            means.append(out.mean())
    assert 0 < max(means) < 10                                        # half the bench's "lit" level (20)


@pytest.mark.parametrize("patch, barcode, why", [((1200, 0, 400, 400), False, "not inside"),
                                                 ((0, 0, 0, 5), False, "patch"),
                                                 ((400, 400, 400, 300), True, "barcode")])
def test_g2g_bad_patch_raises_at_once(patch, barcode, why):
    with pytest.raises(ValueError, match=why):
        app.G2GResponder(ROI, patch=patch, barcode=barcode)


def test_g2g_is_cheap():
    """It is part of the latency being measured (about 0.5 ms per frame on the run machine)."""
    f = np.random.default_rng(0).integers(50, 70, (720, 1280, 3)).astype(np.uint8)
    for roi in ((300, 200, 30, 30), (300, 200, 300, 300)):
        resp, cost = app.G2GResponder(roi, barcode=True), []
        for i in range(120):
            a = time.thread_time_ns()
            resp.render(i / 60, f)
            cost.append((time.thread_time_ns() - a) / 1e6)
        assert np.median(cost) < 3.0
