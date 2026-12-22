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
              leak=0.0, glare=0.0, lat=4, halo=0.0, first=1.0, hand=None, scene=None, log=None):
    """Feed frames to resp.render; returns lit (per frame). light(t), wb(t): factors on the light; leak:
    our patch lights the scene with this much x the ambient light, `lat` frames later; glare: the same patch
    mirrored by the LED (linear units, unexplained by the surroundings); halo: the LED's glow around
    itself; first: exposure share of a press's first frame; hand(i): (rows, columns) under a dark hand, or
    None; scene(i, v): changes the picture in linear light; log: gets (state, led_on, reason) per frame."""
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
        if scene is not None:
            v = scene(i, v)
        if wb is not None:
            v = v * np.array(wb(i / 60), np.float32)
        img = 255 * np.clip(v, 0, 1) ** (1 / GAMMA) + r.normal(0, noise, v.shape)
        lit[i] = _lit(resp.render(i / 60, np.clip(img, 0, 255).astype(np.uint8)))
        if log is not None:
            log.append((resp.state, resp.led_on, resp.reason or ""))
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


def _frame(roi=None, v=60, size=(H, W)):
    f = np.full((*size, 3), v, np.uint8)
    if roi is not None:
        f[IN_ROI] = roi
    return f


def _learnt(roi=ROI, f=None, **k):
    """A responder that has learnt the dark frame `f`, and the time of its next frame."""
    resp, i = app.G2GResponder(roi, **k), 0
    while i == 0 or resp.state == "learn":
        assert not resp.render(i / 60, _frame() if f is None else f)[:600].any() and resp.led_on is None
        i += 1
    return resp, i / 60


# ---------------------------------------------------------------- the decision
@pytest.mark.parametrize("k", [
    {}, {"bg": 5}, {"bg": 120}, {"bg": 200}, {"noise": 8.0}, {"led_px": 6}, {"led": (20, 20, 255)},
    {"led": (20, 20, 255), "bg": 150}, {"halo": 0.2}, {"first": 0.2}, {"led_px": 2, "noise": 6.0},
    {"led_px": 2, "bg": 5, "leak": 3.0}, {"first": 0.08, "leak": 3.0}],
    ids=["plain", "dark_wall", "grey_wall", "light_wall", "noisy", "led_6px", "red_led", "red_led_grey_wall",
         "glow", "first_frame_partly_exposed", "led_2px_noisy", "led_2px_dark_room", "weak_first_frame_own_light"])
def test_g2g_same_frame_on_and_off(k):
    assert _run(**k).reason is None


@pytest.mark.parametrize("k", [
    {"light": lambda t: 2.0 if t > 2 else 1.0}, {"light": lambda t: 0.4 if t > 2 else 1.0},
    {"light": lambda t: 1 + 0.5 * t}, {"light": lambda t: 1 + 0.3 * np.sin(2 * np.pi * 20 * t)},
    {"wb": lambda t: (2.0, 1.0, 0.5) if t > 2 else (1, 1, 1), "bg": 150}],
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
    monkeypatch.setattr(app.G2GResponder, "_off_level", lambda self: app.MIN_CONTRAST)
    lit = _simulate(app.G2GResponder(ROI), on, glare=0.08)
    assert (lit & ~on).sum() > 50


def test_g2g_led_on_at_the_start():
    """The dark level cannot be known: that is said and nothing is shown, whatever the LED does, until
    relearn(). The next press is then answered."""
    on = _presses(260, np.random.default_rng(3), first=60)
    on[:20] = True
    resp, log = app.G2GResponder(ROI), []
    assert not _simulate(resp, on, log=log).any()
    assert log[-1][0] == "stale" and all("relearn()" in m or "learning" in m for _, _, m in log[20:])
    resp.relearn()
    on[:20] = False
    _assert_exact(_simulate(resp, on), on)


def test_g2g_learns_before_it_answers():
    resp = app.G2GResponder(ROI)
    assert resp.led_on is None and resp.reason == "no camera frame yet"
    assert resp.render(0.0, _frame()).max() == 0
    assert resp.led_on is None and "learning the dark level" in resp.reason and resp.signal is None
    resp, t = _learnt()
    assert app.LEARN_S <= t < app.LEARN_S + 0.05
    assert _lit(resp.render(t, _frame(250))) and resp.led_on is True and resp.reason is None and resp.signal > 150


@pytest.mark.parametrize("size", [24, 40, 60])
@pytest.mark.parametrize("px", [2, 3, 4])
def test_g2g_small_led_counts_the_same_in_a_large_roi(size, px):
    """A 5 mm LED at 3 mm/px is about 2 px. The signal does not depend on how large the ROI was drawn."""
    r = np.random.default_rng(size + px)
    shape = (180, 320, 3)
    roi = (100, 60, size, size)
    for level, answered in ((255, True), (140, True), (85, False)):
        resp = app.G2GResponder(roi)
        for i in range(40):
            f = 60 + r.integers(0, 6, shape).astype(np.uint8)
            if i % 20 >= 17:
                f[70:70 + px, 110:110 + px] = level
            assert _lit(resp.render(i / 60, f)) == (answered and i % 20 >= 17)
        assert (level == 85) == (resp.signal < app.MIN_CONTRAST)


def test_g2g_late_answer_is_said():
    """The LED came on so late in the first frame's exposure that this frame does not show enough of it."""
    for first, late in ((62, False), (75, True), (85, True), (110, False)):
        resp, t = _learnt()
        assert _lit(resp.render(t, _frame(first))) == (first == 110)
        assert _lit(resp.render(t + 1 / 60, _frame(250)))
        assert ("one frame late" in (resp.reason or "")) == late
        for i in range(2, 40):
            resp.render(t + i / 60, _frame())
        assert ("one frame late" in (resp.reason or "")) == late      # stays readable until the next press
        assert _lit(resp.render(t + 40 / 60, _frame(250))) and resp.reason is None
        resp.render(t + 41 / 60, _frame())
    resp, t = _learnt()
    resp.render(t, None)
    assert _lit(resp.render(t + 1 / 60, _frame(250))) and "was lost" in resp.reason


@pytest.mark.parametrize("gap, said", [(5, True), (12, True), (18, False)])
def test_g2g_press_right_after_the_last_is_said(gap, said):
    resp, t = _learnt()
    for i in range(9 + gap):
        resp.render(t + i / 60, _frame(250 if i < 9 else None))
    assert _lit(resp.render(t + (9 + gap) / 60, _frame(250)))
    assert ("less than 0.3 s" in (resp.reason or "")) == said


def _finger(led=None, thing=None):
    """The LED's 12 px in the middle of the ROI, a thing over its left third."""
    f = _frame()
    if thing is not None:
        f[24:48, 36:44] = thing
    if led is not None:
        f[30:42, 44:56] = led
    return f


@pytest.mark.parametrize("thing", [95, 130, 200])
def test_g2g_finger_that_comes_and_goes_with_the_press_is_said(thing):
    """It lights the wall before the LED does; the phone would time a press that has no onset on the wall."""
    resp, t = _learnt()
    seq = [_finger(None, thing)] * 6 + [_finger(250, thing)] * 8 + [_frame()] * 30
    log = []
    for i, f in enumerate(seq):
        lit = _lit(resp.render(t + i / 60, f))
        log.append((lit, resp.reason or ""))
    assert all(lit for lit, _ in log[:14]) and not any(lit for lit, _ in log[14:])
    assert all("do not count this press" in m for _, m in log[6:14] + log[35:])      # it stands until the next one
    for i in range(44, 47):
        assert _lit(resp.render(t + i / 60, _finger(250))) and resp.reason is None


def test_g2g_finger_right_before_lost_frames_is_said():
    """One frame of finger, then the camera loses two: the LED's own onset is the second frame of the press."""
    for lost, said in ((2, True), (0, False)):                           # without a lost frame: a limit (docstring)
        resp, t = _learnt()
        resp.render(t, _finger(None, 130))
        assert resp.led_on
        for i in range(8):
            resp.render(t + (1 + lost + i) / 60, _finger(250, 130))
        assert (app.DO_NOT_COUNT in (resp.reason or "")) == said


def test_g2g_press_alone_is_not_called_a_finger():
    """The LED's own rise over its first two frames, our light on the wall and the LED's noise are no finger."""
    for k in ({"first": 0.08}, {"leak": 3.0}, {"glare": 0.08}, {"noise": 8.0}, {"halo": 0.2, "leak": 1.0}):
        log = []
        _simulate(app.G2GResponder(ROI), _presses(260, np.random.default_rng(6)), log=log, **k)
        assert not any("do not count" in m for _, _, m in log), k


@pytest.mark.parametrize("fps", [15, 30, 60, 120])
def test_g2g_frame_dropped_by_the_camera_is_said(fps):
    """Nobody hands over a None: the time jumps, and the LED may have been on in the frame that is missing."""
    r = np.random.default_rng(fps)
    jitter = r.uniform(-0.15, 0.15, 400) / fps                       # frames never come quite evenly
    for lost in (0, 1, 3):
        resp, t = app.G2GResponder(ROI), 0
        while not resp.led_on:
            on = resp.state == "ready" and t > 40
            t += 1 + (lost if on else 0)
            resp.render(t / fps + jitter[t], _frame(250 if on else None))
            assert on or resp.reason is None or resp.led_on is None
        assert (resp.reason is not None) == (lost > 0)
        assert not lost or "the camera frame before the last press was lost" in resp.reason


def test_g2g_weak_led_is_said():
    resp, t = _learnt()
    for i in range(3):
        assert _lit(resp.render(t + i / 60, _frame(100)))
    assert "the LED is only" in resp.reason
    resp.render(t + 3 / 60, _frame())
    assert not _lit(resp.render(t + 4 / 60, _frame(82))) and "still bright" in resp.reason      # too little to be it


# ---------------------------------------------------------------- a changed scene must not light the wall
def _bright_thing(i0, level):
    def scene(i, v):
        if i >= i0:
            v = v.copy()
            v[IN_ROI] = np.maximum(v[IN_ROI], _lin(level))
        return v
    return scene


def test_g2g_black_first_frame_is_not_the_dark_level():
    """Webcams start black. The LED's holder is brighter than the wall."""
    on = _presses(260, np.random.default_rng(1))
    dark = {0: 0.0, 1: 0.0, 2: 0.3}

    def scene(i, v):
        v = v.copy()
        v[28:44, 40:56] = np.maximum(v[28:44, 40:56], _lin(110))
        return v * dark.get(i, 1.0)
    resp = app.G2GResponder(ROI)
    _assert_exact(_simulate(resp, on, scene=scene), on)
    assert resp.reason is None


@pytest.mark.parametrize("at_press", [True, False])
def test_g2g_bright_thing_that_stays_does_not_light_the_wall_again(at_press):
    """Something 45 levels brighter stays in the ROI: at most one lighting that is no press, then nothing until
    relearn(), and it is said why."""
    on = _presses(400, np.random.default_rng(2), first=100)
    i0 = 100 if at_press else 70
    resp, log = app.G2GResponder(ROI), []
    lit = _simulate(resp, on, scene=_bright_thing(i0, 105), log=log)
    end = 100 + int(np.argmin(on[100:]))
    assert not lit[:i0].any() and not lit[end:].any()
    if at_press:
        _assert_exact(lit[:end], on[:end])
    assert all("relearn()" in m or "0.3 s" in m for _, _, m in log[end:]) and "stays" in log[-1][2]
    resp.relearn()
    on = _presses(260, np.random.default_rng(1))
    _assert_exact(_simulate(resp, on, scene=_bright_thing(0, 105)), on)


@pytest.mark.parametrize("shift", [2, 4])
def test_g2g_bumped_camera_is_said(shift):
    r = np.random.default_rng(0)
    big = np.repeat(np.repeat(r.integers(60, 160, (H // 4 + 4, W // 4 + 4, 1)), 4, 0), 4, 1).astype(np.float32)
    f = [np.repeat(big[a:a + H, a:a + W], 3, 2).astype(np.uint8) for a in (0, shift)]
    resp, t = _learnt(f=f[0])
    lit = [_lit(resp.render(t + i / 60, f[1])) for i in range(90)]
    assert resp.reason and "relearn()" in resp.reason and (not lit[0] or "surroundings changed" in resp.reason
                                                            or resp.state == "lit")
    resp.relearn()
    assert not any(_lit(resp.render(3 + i / 60, f[1])) for i in range(60)) and resp.reason is None


def test_g2g_dimmed_light_at_the_very_press_is_refused_then_followed():
    """The light drops to a third in the frame in which a weak LED turns on. That could as well be a hand round
    the LED: not answered, and said. The next press is answered."""
    resp, t = _learnt(f=_frame(v=130))
    low = round(130 * 0.35 ** (1 / GAMMA))
    assert not _lit(resp.render(t, _frame(low + 40, v=low))) and resp.led_on is None
    assert "brighter than its surroundings explain" in resp.reason
    for i in range(1, 10):
        assert not _lit(resp.render(t + i / 60, _frame(v=low)))
    assert resp.reason is None and _lit(resp.render(t + 10 / 60, _frame(low + 40, v=low)))


def test_g2g_lights_off_and_on_again():
    """The dark level is not re-learnt from a black picture: a holder brighter than the wall is no LED when the
    lights come back."""
    room = _frame(110)
    resp, t = _learnt(f=room)
    for i, f in enumerate([room] * 30 + [_frame(0, v=0)] * 300 + [room] * 60):
        assert not _lit(resp.render(t + i / 60, f)) and resp.state == "ready", i
    assert resp.reason is None
    assert _lit(resp.render(t + 390 / 60, _frame(250))) and resp.reason is None


def test_g2g_slow_rise_in_the_roi_is_not_swallowed():
    """The dark level follows slowly: what brightens the ROI alone within a second is told, not learnt."""
    resp, t = _learnt()
    seen = []
    for i in range(60):
        resp.render(t + i / 60, _frame(60 + i))
        seen.append(resp.led_on is not False)
    assert any(seen) and seen[-1]


def test_g2g_led_on_during_the_first_frames_is_not_learnt():
    on = _presses(200, np.random.default_rng(8), first=60)
    on[:8] = True
    log = []
    lit = _simulate(app.G2GResponder(ROI), on, log=log)
    _assert_exact(lit, on, skip=8)
    assert not lit[:8].any() and not any(m for _, _, m in log[35:])


@pytest.mark.parametrize("fps", [10, 30, 60])
def test_g2g_one_dark_frame_does_not_refute_the_dark_level(fps):
    """A dropout over a few pixels is reported and forgotten; an ROI that stays darker is not."""
    resp, t = _learnt()
    spot = _frame()
    spot[30:36, 44:50] = 10
    for i, f in enumerate([_frame(), spot, _frame(), _frame()]):
        resp.render(t + i / fps, f)
        assert (resp.reason is None) == (i != 1) and resp.state == "ready"
    for i in range(4, 64):                                           # and dropouts do not add up
        resp.render(t + i / fps, spot if i % 3 == 0 else _frame())
        assert resp.state == "ready"
    for i in range(64, 64 + int(0.1 * fps) + 3):
        resp.render(t + i / fps, spot)
        assert resp.reason
    assert resp.state == "stale"


def test_g2g_noise_that_prevents_learning_is_said():
    resp, r = app.G2GResponder(ROI), np.random.default_rng(1)
    for i in range(200):
        f = np.clip(60 + r.normal(0, 40, (H, W, 3)), 0, 255).astype(np.uint8)
        assert not _lit(resp.render(i / 60, f))
    assert resp.state == "learn" and "too noisy: more light" in resp.reason


def test_g2g_pitch_black_surroundings():
    """A dark room that the camera clips to 0: no ratio of light can be taken there."""
    resp, t = _learnt(f=_frame(30, v=0))
    for i in range(60):
        on = i % 20 > 16
        assert _lit(resp.render(t + i / 60, _frame(200 if on else 30, v=2 if i > 30 else 0))) == on
        assert resp.reason is None


def test_g2g_one_flashing_sensor_pixel_is_no_led():
    resp, t = _learnt()
    f = _frame()
    f[35, 48] = 255
    for i in range(20):
        assert not _lit(resp.render(t + i / 60, f if i % 4 == 0 else _frame()))


def test_g2g_led_just_above_the_threshold_does_not_flicker():
    """Every lighting is taken for an onset: one per press, also when noise moves the signal round the threshold."""
    on, resp = _presses(400, np.random.default_rng(4)), app.G2GResponder(ROI)
    lit = _simulate(resp, on, led=(69, 69, 69), noise=6.0)            # 30 levels above the wall
    onsets = np.flatnonzero(np.diff(lit.astype(int)) == 1) + 1
    assert 3 <= len(onsets) <= (np.diff(on.astype(int)) == 1).sum() and not (lit & ~on).any()
    assert all(on[i:i + 3].any() and lit[i:i + 3].all() for i in onsets) and resp.reason


@pytest.mark.parametrize("a, b, where", [
    (5, 15, np.s_[:, :54]), (25, 60, np.s_[:, :54]), (150, 200, np.s_[:, :54]), (25, 60, np.s_[:, :44]),
    (150, 200, np.s_[:, :44]), (150, 200, np.s_[20:52, 32:64])],
    ids=["brief", "before_first_press", "later", "edge_before_first_press", "edge_later", "finger_on_led_later"])
def test_g2g_hand_near_the_led(a, b, where):
    """A dark hand (frames a to b) neither lights the wall nor becomes the dark level the LED is judged by."""
    on = _presses(260, np.random.default_rng(5), first=100)
    on[a:b] = False                                                  # the hand hides the LED
    log = []
    lit = _simulate(app.G2GResponder(ROI), on, hand=lambda i: where if a <= i < b else None, log=log)
    _assert_exact(lit, on)
    first = max(a + 1, 25)                                           # 25: learnt
    assert all(m for _, _, m in log[first:b - 1])                    # a covered LED is reported


@pytest.mark.parametrize("where", [np.s_[:, :44], np.s_[:, :54]])
def test_g2g_hand_that_leaves_while_learning_is_not_learnt(where):
    on = _presses(260, np.random.default_rng(5), first=60)
    resp, log = app.G2GResponder(ROI), []
    _assert_exact(_simulate(resp, on, hand=lambda i: where if i < 8 else None, log=log), on)
    assert not any(m for _, _, m in log[30:])


def test_g2g_hand_there_while_learning_is_said():
    """It leaves later and uncovers a brighter wall. That may light the wall once, never without a reason."""
    log = []
    on = _presses(260, np.random.default_rng(5), first=100)
    lit = _simulate(app.G2GResponder(ROI), on, hand=lambda i: np.s_[:, :44] if i < 60 else None, log=log)
    assert all("relearn()" in m or "0.3 s" in m for _, _, m in log[60:]) and not lit[120:].any()


def test_g2g_refuses_a_roi_that_is_already_white():
    resp = app.G2GResponder(ROI)
    on = _presses(80, np.random.default_rng(0))
    assert not _simulate(resp, on, bg=255).any()
    assert resp.led_on is None and "nearly white" in resp.reason


def test_g2g_weak_contrast_is_not_an_led():
    on = _presses(200, np.random.default_rng(0))
    assert not _simulate(app.G2GResponder(ROI), on, led=(40, 40, 40), bg=90).any()


def test_g2g_long_press_warning_and_relearn():
    resp, t = _learnt()
    for i in range(120):                                              # something bright stays in the ROI
        assert _lit(resp.render(t + i / 60, _frame(200)))
        assert (resp.reason is None) == (i / 60 < app.LONG_ON_S + 0.001)
    assert "relearn()" in resp.reason
    resp.relearn()
    assert not any(_lit(resp.render(9 + i / 60, _frame(200))) for i in range(40)) and resp.led_on is False


def test_g2g_bad_frames():
    resp, t = _learnt()
    for bad in (None, _frame()[:, :, 0], _frame().astype(np.float32), np.zeros((0, 0, 3), np.uint8),
                [[1, 2], [3]], "x"):
        assert resp.render(t, bad).max() == 0
        assert resp.led_on is None and "no usable camera frame" in resp.reason
    n = resp.counter
    assert not _lit(resp.render(t + 0.02, _frame())) and _lit(resp.render(t + 0.04, _frame(250)))
    assert resp.counter == n + 2                                      # every call counts one camera frame
    # a frame lost during a press: the wall does not light a second time for the same press
    assert resp.render(t + 0.06, None).max() == 0
    for i in range(4, 40):
        assert not _lit(resp.render(t + i / 50, _frame(250))) and resp.reason
    for i in range(40, 60):
        assert not _lit(resp.render(t + i / 50, _frame()))
    assert _lit(resp.render(t + 60 / 50, _frame(250)))


def test_g2g_other_frame_size_needs_relearn():
    resp, t = _learnt()
    big = _frame(size=(H + 40, W + 40))
    assert resp.render(t, big).max() == 0 and resp.led_on is None
    assert "changed size" in resp.reason and "relearn()" in resp.reason
    resp.relearn()
    for i in range(30):
        resp.render(t + i / 60, big)
    assert resp.led_on is False and resp.reason is None


@pytest.mark.parametrize("clock", [lambda i: 0.0, lambda i: 100 - i / 60, lambda i: None, lambda i: "abc",
                                   lambda i: float("nan"), lambda i: 10 ** 400, lambda i: i * 1e6,
                                   lambda i: i / 60 - (100 if i > 45 else 0)],
                         ids=["still", "backwards", "none", "text", "nan", "huge", "leaps", "jumps_back_after_a_press"])
def test_g2g_the_frames_decide_not_the_clock(clock):
    resp = app.G2GResponder(ROI)
    for i in range(130):
        on = i in (43, 44, 45, 100, 101)                              # a strong press, then a weak one
        assert _lit(resp.render(clock(i), _frame((250 if i < 50 else 125) if on else None))) == on, i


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
    resp, t = _learnt(roi)
    f = _frame()
    g = f.copy()
    x, y, w, h = roi
    g[y:y + h, x:x + w] = 250
    for i in range(60):
        assert _lit(resp.render(t + i / 60, g if i % 20 == 5 else f)) == (i % 20 == 5)


# ---------------------------------------------------------------- the projected frame
def _press(roi, f, **k):
    resp, t = _learnt(roi, f, **k)
    g = f.copy()
    x, y, w, h = roi
    g[y:y + h, x:x + w] = 250
    return resp.render(t, f), resp.render(t + 1 / 60, g)


def test_g2g_frame_format_and_patch_away_from_the_led():
    f = np.full((H, W, 3), 60, np.uint8)
    for roi, side in (((4, 24, 24, 24), "right"), ((66, 24, 24, 24), "left")):
        dark, lit = _press(roi, f)
        assert dark.shape == lit.shape == (720, 1280, 3) and dark.dtype == lit.dtype == np.uint8
        assert dark.max() == 0 and set(np.unique(lit)) == {0, 255}
        cols = np.flatnonzero(lit.any((0, 2)))
        assert (cols.min() > 640) == (side == "right") and (cols.max() < 640) == (side == "left")
    dark, lit = _press(ROI, f, patch=(100, 50, 300, 300))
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
    """It is part of the latency being measured (0.5 ms per frame on the run machine, 2 ms for a huge ROI)."""
    f = np.random.default_rng(0).integers(50, 70, (720, 1280, 3)).astype(np.uint8)
    for roi, limit in (((300, 200, 30, 30), 2.0), ((300, 200, 300, 300), 6.0)):
        resp, cost = app.G2GResponder(roi, barcode=True), []
        for i in range(120):
            a = time.thread_time_ns()
            resp.render(i / 60, f)
            cost.append((time.thread_time_ns() - a) / 1e6)
        assert np.median(cost) < limit
