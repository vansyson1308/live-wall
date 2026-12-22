"""Unit tests of projector mode (livewall/app.py: ProjectorRenderer). Most use a scripted tracker; the closed
loop at the end runs the real one on rendered clips, with our own light added to the camera pictures."""
import dataclasses
import math
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from livewall import app
from livewall.geometry import apply_h, make_wall_camera
from livewall.projector import calibrate, proj_from_world
from livewall.synth.projcam import PROJ_H, PROJ_W, ProjectorCameraSim
from livewall.synth.render import render_clip
from livewall.synth.scenes import default_scenes
from livewall.synth.suites import CLEAN
from livewall.track.base import Detection

MTP = 0.06
GREEN = np.array([0, 255, 0], np.uint8)


@pytest.fixture(scope="module")
def cam():
    return make_wall_camera()


@pytest.fixture(scope="module")
def H(cam):
    """A keystoned projector whose picture covers most of the wall, but not all of it."""
    wall = np.float32([[0.5, 2.0], [3.6, 2.1], [3.4, 0.3], [0.6, 0.35]])         # its corners from the top left
    corners = np.float32([[0, 0], [PROJ_W, 0], [PROJ_W, PROJ_H], [0, PROJ_H]])
    return cv2.getPerspectiveTransform(corners, np.float32(cam.to_img(wall)))


LIGHT = [(1.1, 0.0, 3.0, 170.0), (1.8, 0.0, 6.0, 170.0), (1.1, 0.0, 3.0, 170.0)]     # q, p, SD, wall: a good model


class Script:
    """A tracker that reports the scripted wall position for the frame's time, and keeps what it was given."""

    def __init__(self, cam, path, ready=True):
        self.cam, self.path, self.masks, self.times = cam, path, [], []
        self.pm = SimpleNamespace(ready=ready, fit=LIGHT if ready else None)
        self.ball_bgr = np.array([20, 110, 230.0])

    def update(self, image, t, proj_mask=None):
        self.masks.append(proj_mask)
        self.times.append(t)
        p = self.path(t)
        if p is None:
            return None
        predicted = isinstance(p, Detection)
        return p if predicted else Detection(self.cam.to_img(np.array([p]))[0], conf=1.0)


@pytest.fixture
def scripted(monkeypatch, cam, H):
    def make(path, ready=True, **k):
        tr = Script(cam, path, ready)
        monkeypatch.setitem(app.REGISTRY, "script", lambda: tr)
        rend = app.ProjectorRenderer(H, cam, tracker="script", **k)
        rend._learnt = ready                                          # as learn_light() leaves it
        return rend, tr
    return make


FRAME = np.full((540, 960, 3), 90, np.uint8)
FRAME.setflags(write=False)


def _marker(out):
    """Pixel mask of the marker; everything else must be black."""
    g = cv2.inRange(out, (0, 255, 0), (0, 255, 0))
    assert cv2.countNonZero(g) == cv2.countNonZero(cv2.transform(out, np.ones((1, 3), np.float32)))
    return g > 0


def _centre_m(rend, out):
    ys, xs = np.nonzero(_marker(out))
    return rend.cam.to_world(apply_h(rend.H, [[xs.mean(), ys.mean()]]))[0]


def _roll(t):
    return 1.0 + 1.5 * t, 1.2


# ---------------------------------------------------------------- the marker
@pytest.mark.parametrize("radius", [None, 0.06])
def test_marker_is_the_balls_outline_where_the_ball_will_be(scripted, radius):
    rend, _ = scripted(_roll, **({} if radius is None else {"ball_radius_m": radius}))
    radius = radius or app.BALL_RADIUS_M
    outs = [rend.render(i / 60, FRAME) for i in range(30)]
    t = 29 / 60
    out = outs[-1]
    assert out.shape == (720, 1280, 3) and out.dtype == np.uint8 and rend.reason is None and rend.status == "ball"
    want = np.array(_roll(t + MTP))
    assert np.linalg.norm(_centre_m(rend, out) - want) < 0.002
    assert np.linalg.norm(rend.marker_m - want) < 0.001 and np.linalg.norm(rend.ball_m - _roll(t)) < 1e-6
    # every lit pixel lies within the ball's radius on the wall, and the disc is filled up to it
    ys, xs = np.mgrid[:PROJ_H, :PROJ_W]
    near = _marker(out)
    box = np.s_[max(np.nonzero(near)[0].min() - 5, 0):np.nonzero(near)[0].max() + 6,
                max(np.nonzero(near)[1].min() - 5, 0):np.nonzero(near)[1].max() + 6]
    px = np.c_[xs[box].ravel(), ys[box].ravel()].astype(float)
    d = np.linalg.norm(rend.cam.to_world(apply_h(rend.H, px)) - want, axis=1)
    lit, one = near[box].ravel(), 0.0033                              # one projector pixel is about 2.5 mm
    assert d[lit].max() < radius + one and lit[d < radius - one].all()


@pytest.mark.parametrize("mtp", [0.03, 0.09])
def test_marker_uses_the_given_delay(scripted, mtp):
    rend, _ = scripted(_roll, motion_to_photon_s=mtp)
    for i in range(30):
        out = rend.render(i / 60, FRAME)
    assert np.linalg.norm(_centre_m(rend, out) - _roll(29 / 60 + mtp)) < 0.002


def test_marker_at_the_edge_of_the_picture_is_cut_and_beyond_it_missing(scripted, cam, H):
    x_edge = cam.to_world(apply_h(H, [[PROJ_W, 360.0]]))[0]
    whole = None
    for dx, share in ((-0.10, 1.0), (0.0, 0.5), (0.02, 0.15), (0.10, 0.0), (5.0, 0.0), (-50.0, 0.0)):
        rend, _ = scripted(lambda t: (x_edge[0] + dx, x_edge[1]))
        for i in range(20):
            n = _marker(rend.render(i / 60, FRAME)).sum()
        whole = whole or n
        assert abs(n / whole - share) < 0.08, (dx, n, whole)
        assert (rend.marker_m is None) == (n == 0) and (rend.reason is None) == (n > 0)
        assert n or "outside the projector picture" in rend.reason


def test_marker_that_misses_the_corner_of_the_picture_is_not_reported(scripted, cam, H):
    """Its box still touches the picture, the disc does not: no pixel lit, so a reason and no marker."""
    corner = cam.to_world(apply_h(H, [[0.0, 0.0]]))[0]
    r = app.BALL_RADIUS_M
    for d, lit in ((0.6 * r, True), (0.8 * r, False)):               # along both axes: 0.85 and 1.13 radii away
        rend, _ = scripted(lambda t: (corner[0] - d, corner[1] + d))
        for i in range(20):
            out = rend.render(i / 60, FRAME)
        assert out.any() == lit and (rend.marker_m is not None) == lit and (rend.reason is None) == lit


def test_marker_behind_the_projectors_horizon_is_not_folded_back(scripted):
    rend, _ = scripted(_roll)
    a, b, c = rend._horizon
    on_horizon = np.array([a, b]) * -c / (a * a + b * b)              # w = 0 there
    for xy in (on_horizon, on_horizon * 1.5, on_horizon * 1000):
        out = np.zeros((PROJ_H, PROJ_W, 3), np.uint8)
        assert rend._draw_disc(out, xy) is None and not out.any()


def test_a_position_off_the_measured_area_is_still_lit(monkeypatch, cam, H):
    """The wall area's nominal size is no limit: what counts is where the projector can throw light."""
    small = dataclasses.replace(cam, height_m=1.0)
    monkeypatch.setitem(app.REGISTRY, "script", lambda: Script(cam, lambda t: (2.0, 1.4)))
    rend = app.ProjectorRenderer(H, small, tracker="script")
    for i in range(10):
        out = rend.render(i / 60, FRAME)
    assert _marker(out).any()


# ---------------------------------------------------------------- no marker, and why
def test_reasons_when_nothing_is_drawn(scripted):
    seen = {"on": True}
    rend, _ = scripted(lambda t: _roll(t) if seen["on"] else None)
    assert rend.reason == "no camera frame yet"
    out = rend.render(0.0, FRAME)
    assert not out.any() and rend.reason and rend.status == "ball"    # one position is not a motion yet
    for i in range(1, 30):
        rend.render(i / 60, FRAME)
    seen["on"] = False
    lit = [_marker(rend.render(i / 60, FRAME)).any() for i in range(30, 60)]
    assert lit[0] and lit[1] and not any(lit[4:])                     # bridged for max(50 ms, 2.5 frames) at most
    assert rend.reason == "no ball in the camera image" and rend.status == "no ball" and rend.marker_m is None


def test_reset_forgets_the_ball_and_the_light(scripted):
    rend, tr = scripted(lambda t: _roll(t - 1))
    _learn(rend)
    for i in range(60, 90):
        out = rend.render(i / 60, FRAME)
    assert out.any() and tr.masks[-1].any() and rend.light == "learnt"
    rend.reset()
    assert rend.learning and "not learnt" in rend.light and not rend.render(90 / 60, None).any()
    assert rend.marker_m is None
    rend.render(91 / 60, FRAME)
    assert not tr.masks[-1].any()                                     # what was on the wall is forgotten,
    for i in range(92, 120):
        out = rend.render(i / 60, FRAME)
    assert out.any() and not any(m.any() for m in tr.masks[-28:])     # and that the tracker sees through it


def test_a_lost_or_unusable_frame_is_bridged_then_explained(scripted):
    rend, tr = scripted(_roll)
    for i in range(30):
        rend.render(i / 60, FRAME)
    n = len(tr.times)
    out = rend.render(30 / 60, None)
    assert np.linalg.norm(_centre_m(rend, out) - _roll(0.5 + MTP)) < 0.003 and rend.status == "no frame"
    for i in range(31, 50):
        out = rend.render(i / 60, None)
    assert not out.any() and rend.reason == "no camera frame" and len(tr.times) == n
    for bad, why in ((FRAME[:, :, 0], "unusable"), (FRAME.astype(np.float32), "unusable"), ("x", "unusable"),
                     (FRAME[:270, :480], "480x270, the calibration is for 960x540")):
        assert not rend.render(1.0, bad).any() and why in rend.reason
    for t in (None, "abc", math.nan, math.inf, 10 ** 400):
        assert not rend.render(t, FRAME).any() and "valid time" in rend.reason
    assert len(tr.times) == n
    for i in range(20):
        out = rend.render(1.2 + i / 60, FRAME)
    assert _marker(out).any() and rend.reason is None


def test_positions_made_up_by_the_tracker_are_not_evidence(scripted, cam):
    def path(t):
        if t < 0.5:
            return _roll(t)
        return Detection(cam.to_img(np.array([[1.75, 1.2]]))[0], conf=0.3, predicted=True)
    rend, _ = scripted(path)
    lit = [_marker(rend.render(i / 60, FRAME)).any() for i in range(60)]
    assert all(lit[5:30]) and not any(lit[35:]) and rend.status == "ball (coasting)" and rend.ball_m is None


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_the_gap_that_is_bridged_follows_the_frame_rate(scripted, fps):
    rend, _ = scripted(_roll)
    for i in range(40):
        rend.render(i / fps, FRAME)
    gap = max(0.05, 2.5 / fps)
    assert abs(rend.predictor.max_gap_s - gap) < 1e-6
    assert abs(rend.predictor.max_horizon_s - gap - MTP) < 1e-6
    for _ in range(2):
        t = rend._t + 1 / fps
        assert _marker(rend.render(t, None)).any()                    # two lost frames are bridged at every rate


@pytest.mark.parametrize("jump", [-100.0, -0.5, 3600.0])
def test_clock_jump(scripted, jump):
    """Nothing is drawn from positions of the other clock, and the marker is back within a few frames."""
    t0 = {"t": 0.0}
    rend, tr = scripted(lambda t: _roll(t - t0["t"]))
    for i in range(30):
        rend.render(i / 60, FRAME)
    t0["t"] = 30 / 60 + jump
    ts = [t0["t"] + i / 60 for i in range(20)]
    outs = [rend.render(t, FRAME) for t in ts]
    for t, out in zip(ts, outs):
        if out.any():
            assert np.linalg.norm(_centre_m(rend, out) - _roll(t + MTP - t0["t"])) < 0.02
    assert all(out.any() for out in outs[8:])
    if jump < 0:
        assert not tr.masks[30].any()                                 # our light's times were on the old clock


def test_frames_without_a_capture_time_of_their_own_are_not_used(scripted):
    """The same time twice, or a stalled camera's buffer handed over at once: a position with a wrong time
    makes a wrong velocity. The marker is bridged as over a lost frame, and right again afterwards."""
    rend, tr = scripted(_roll)
    for t in (0.0, 0.0):                                              # also before the frame rate is known
        rend.render(t, FRAME)
    assert len(tr.times) == 1
    for i in range(1, 30):
        rend.render(i / 60, FRAME)
    n = len(tr.times)
    assert _marker(rend.render(29 / 60, FRAME)).any()
    assert rend.status == "no frame" and len(tr.times) == n
    for j in range(1, 4):                                             # 1 ms apart: a burst
        rend.render(29 / 60 + j / 1000, FRAME)
    assert len(tr.times) == n
    out = rend.render(30 / 60, FRAME)
    assert len(tr.times) == n + 1 and np.linalg.norm(_centre_m(rend, out) - _roll(0.5 + MTP)) < 0.003
    for i in range(1, 60):                                            # a camera that really got 8 times faster
        out = rend.render(0.5 + i / 480, FRAME)
    assert len(tr.times) > n + 40 and np.linalg.norm(_centre_m(rend, out) - _roll(0.5 + 59 / 480 + MTP)) < 0.003


# ---------------------------------------------------------------- our own light: what the tracker is told
def test_mask_is_what_was_on_the_wall_when_the_frame_was_taken(scripted, cam):
    """Not the disc just drawn: the one drawn a motion-to-photon earlier, in camera pixels."""
    v = 3.0
    rend, tr = scripted(lambda t: (0.7 + v * t, 1.2), motion_to_photon_s=0.1)
    outs = [rend.render(i / 60, FRAME) for i in range(45)]
    for i in (30, 44):
        m = tr.masks[i]
        assert m.shape == (540, 960) and m.dtype == np.uint8 and set(np.unique(m)) == {0, 255}
        ys, xs = np.nonzero(m)
        c = cam.to_world([[xs.mean(), ys.mean()]])[0]
        # it was drawn for i/60, so it is on the ball in this very frame; the newest one is 30 cm ahead
        assert np.linalg.norm(c - (0.7 + v * i / 60, 1.2)) < 0.03
        on_wall = cv2.warpPerspective(_marker(outs[i - 6]).astype(np.uint8), rend.H, (960, 540))
        k = 2 * app.MASK_MARGIN_PX + 1                                # blur: a margin all around
        assert m[cv2.dilate(on_wall, np.ones((k, k), np.uint8)) > 0].all()
        assert (m > 0).sum() < 6 * max(on_wall.sum(), 1)


def test_mask_is_a_new_array_in_camera_pixels_for_every_frame(scripted):
    """The tracker tells masks apart by identity."""
    for ready in (True, False):
        rend, tr = scripted(lambda t: _roll(t) if t < 0.4 else None, ready=ready)
        for i in range(40):
            rend.render(i / 60, FRAME)
        assert all(m is not None and m.shape == (540, 960) for m in tr.masks)
        assert len({id(m) for m in tr.masks}) == 40                   # all alive, so ids are distinct objects
        assert not any(np.shares_memory(a, b) for a, b in zip(tr.masks, tr.masks[1:]))


@pytest.mark.parametrize("fps, delay", [(60, MTP), (60, 0.053), (60, 0.067), (30, 0.053), (50, 0.067), (120, 0.053)])
def test_a_ball_seen_only_under_our_own_light_must_show_itself_in_the_dark(scripted, fps, delay):
    """A tracker that takes our light for the ball once the ball has gone. The marker keeps itself alive then."""
    drawn = []                                                        # (time, lit?), on the wall `delay` later

    def path(t):
        light = [lit for a, lit in drawn if a + delay <= t + 1e-9]
        return (2.0, 1.2) if t < 3.2 or t > 6.0 or light and light[-1] else None

    rend, _ = scripted(path)
    shown, why = [], []
    for i in range(int(6.5 * fps)):
        drawn.append((i / fps, bool(rend.render(i / fps, FRAME).any())))
        shown.append(drawn[-1][1])
        why.append(rend.reason)
        if i == int(5.9 * fps):
            assert rend.status == "no ball" and "taken for the ball" in rend.light
    t, shown = np.arange(len(shown)) / fps, np.array(shown)
    there = (t > 0.2) & (t < 3.2)                                     # a ball that is there keeps its marker
    n = app.ProjectorRenderer._look_frames(rend)
    assert (~shown[there]).sum() == 2 * n and n == (3 if fps == 120 else 2)
    assert {why[i] for i in np.flatnonzero(there & ~shown)} == {
        "dark for a moment, to see whether the ball is really there"}
    gone = np.flatnonzero(shown & (t > 3.2) & (t < 6.0))              # one that is not loses it, for good
    assert t[gone.max()] - 3.2 < app.OPEN_S + delay + 4 / fps
    assert "it was our own light" in " ".join(filter(None, why))
    assert shown[t > 6.15].all()                                      # until it comes back


def test_a_look_that_was_too_short_gets_longer(scripted):
    """Our light comes 15 ms sooner than set: the picture believed dark shows a lit ball, which the tracker does not
    know without the mask. That costs the marker once, not at every look."""
    drawn, tr = [], None

    def path(t):
        lit = [on for a, on in drawn if a + 0.045 <= t + 1e-9]
        return (2.0, 1.2) if not (lit and lit[-1]) or tr.masks[-1].any() else None

    rend, tr = scripted(path)
    _learn(rend)
    for i in range(60, 420):
        drawn.append((i / 60, bool(rend.render(i / 60, FRAME).any())))
    shown = np.array([on for _, on in drawn])
    assert 0.88 < shown[10:120].mean() < 0.97 and shown[120:].mean() > 0.945 and rend.light == "learnt"


def test_mask_is_withheld_only_while_it_would_hide_the_ball(scripted):
    """Until the light is learnt, a mask on a followed ball blanks it out. With the light learnt, or with no
    ball to lose, the tracker always gets it."""
    on = {"on": True}
    rend, tr = scripted(lambda t: _roll(t) if on["on"] else None, ready=False)
    for i in range(30):
        rend.render(i / 60, FRAME)
    assert not any(m.any() for m in tr.masks)
    on["on"] = False
    rend.render(30 / 60, FRAME)
    rend.render(31 / 60, FRAME)
    assert not tr.masks[30].any() and tr.masks[31].any()
    rend, tr = scripted(_roll, ready=True)
    for i in range(30):
        rend.render(i / 60, FRAME)
    assert all(m.any() for m in tr.masks[12:])


def test_a_light_model_that_came_up_by_itself_is_not_trusted(scripted):
    """A ball lost under its marker is sampled as lit wall: the tracker's model gets ready without having seen
    any. Trusting it hid the ball under every marker from then on."""
    rend, tr = scripted(_roll, ready=False)
    tr.pm.ready = True
    lit = [_marker(rend.render(i / 60, FRAME)).any() for i in range(30)]
    assert all(lit[5:]) and not any(m.any() for m in tr.masks)
    rend, tr = scripted(_roll, ready=True)
    tr.pm.ready = False                                               # and one the tracker gave up is gone
    for i in range(30):
        rend.render(i / 60, FRAME)
    assert not any(m.any() for m in tr.masks)


def test_mask_is_withheld_until_the_balls_colour_is_known(scripted):
    """The tracker looks for that colour under our light; without it the mask blanks a ball just found."""
    rend, tr = scripted(_roll, ready=True)
    tr.ball_bgr = None
    for i in range(30):
        rend.render(i / 60, FRAME)
    assert not any(m.any() for m in tr.masks)
    tr.ball_bgr = np.array([20, 110, 230.0])
    rend.render(30 / 60, FRAME)
    assert tr.masks[-1].any()


def test_light_that_may_or_may_not_be_on_counts():
    """Camera and projector are not in step: within the slack of a change, both pictures are masked."""
    own = app._OwnLight(960, 540)
    a, b = (np.float32([[x, 300], [x + 20, 300], [x + 20, 320], [x, 320]]) for x in (300, 700))
    own.drawn(1.0, [a])
    own.drawn(1.1, [b])
    own.drawn(1.2, [])
    s = app.LIGHT_SLACK_S / 2
    n = [cv2.connectedComponents(own.seen_at(t))[0] - 1
         for t in (1 - 4 * s, 1 - s, 1.05, 1.1 - s, 1.1 + s, 1.15, 1.2 + s, 1.2 + 4 * s)]
    assert n == [0, 1, 1, 2, 2, 1, 1, 0]
    assert [own.steady_at(t, 2 * s) for t in (1.05, 1.15, 1.2 - s, 1.2 + s, 1.3)] == [True, True, False, False, True]
    assert own.steady_at(1.15, 0.04) and not own.steady_at(1.15, 0.06)
    for x, t, under in ((310, 1.05, True), (299.2, 1.05, True), (297, 1.05, False), (310, 1.107, True),
                        (310, 1.15, False)):
        assert own.covers((x, 310.0), t) == under, (x, t)
    for i in range(1000):                                             # the history does not grow
        own.drawn(2.0 + i / 60, [a])
    assert len(own._on) < 100


def test_frames_belong_to_the_caller(scripted):
    rend, tr = scripted(_roll)
    a = rend.render(0.0, FRAME)
    a[:] = 200
    for i in range(1, 20):
        b = rend.render(i / 60, FRAME)
        _marker(b)
        b[:] = 77
    assert not np.shares_memory(a, b) and (tr.masks[-1] > 0).mean() < 0.01


# ---------------------------------------------------------------- learning the light
def _learn(rend, frame=lambda t, out: FRAME, fps=60):
    outs, i, out = [], 0, np.zeros((PROJ_H, PROJ_W, 3), np.uint8)
    while rend.learning:
        out = rend.learn_light(i / fps, frame(i / fps, out))
        outs.append(out)
        i += 1
        assert i < 3 * fps, "never ends"
    return outs, i / fps


@pytest.mark.parametrize("fps", [30, 50, 60])                            # at 50 frames are taken as the light changes
def test_learn_light_shows_spots_on_the_empty_wall_and_ends(scripted, fps):
    rend, tr = scripted(lambda t: None)
    assert rend.learning and "learn_light" in rend.light
    outs, t = _learn(rend, fps=fps)
    lit = np.array([_marker(o).any() for o in outs])
    assert 0.5 < t < 1.0 and rend.light == "learnt"
    k = np.flatnonzero(lit)
    assert not lit[0] and not lit[-1] and lit[k[0]:k[-1] + 1].all()
    assert cv2.connectedComponents(_marker(outs[k[0]]).astype(np.uint8))[0] - 1 == np.prod(app.LEARN_GRID)
    # the tracker saw no frame of a time before our first dark picture landed (the desktop may be on the wall),
    # then a clean wall, then the spots with a mask, and no frame of which it is not known: whatever the true
    # delay is between 40 and 80 ms, the wall was as the mask says
    seen = np.array([m.any() for m in tr.masks])
    assert not seen[0] and seen.sum() * 1.0 / fps > 0.2 and (~seen).sum() / fps > 0.2
    drawn = np.arange(len(outs)) / fps
    for delay in (0.04, 0.05, MTP, 0.07, 0.08):
        i = np.searchsorted(drawn + delay, np.array(tr.times) + 1e-9, side="right") - 1
        assert i.min() >= 0 and (lit[i] == seen).all(), delay


@pytest.mark.parametrize("fit", [
    [(1.0, -32.0, 32.0, 223.0), (1.0, -53.0, 56.0, 255.0), (1.0, -32.0, 32.0, 223.0)],       # seen: 50 ms, 3x
    [(1.0, 0.0, 3.1, 179.0), (1.0, -1.0, 18.9, 217.0), (1.0, 0.0, 3.1, 179.0)],              # seen: 50 ms, 0.5x
    [(1.1, 0.0, 30.0, 170.0), (1.3, 0.0, 60.0, 170.0), (1.1, 0.0, 30.0, 170.0)],
    [(1.0, -53.0, 4.0, 255.0)] * 3], ids=["darker", "nothing", "vague", "clearly darker"])
def test_a_model_that_is_not_our_light_is_refused(scripted, fit):
    rend, tr = scripted(lambda t: None)
    tr.pm.fit = fit
    _learn(rend)
    assert "motion_to_photon_s" in rend.light and not rend._learnt


def test_learn_light_says_when_it_failed(scripted):
    rend, _ = scripted(lambda t: None, ready=False)
    _learn(rend)
    assert "not seen by the camera" in rend.light
    rend, tr = scripted(lambda t: None)
    del tr.pm
    _learn(rend)
    assert "cannot learn" in rend.light
    rend, tr = scripted(lambda t: None)
    _learn(rend, frame=lambda t, out: None)                           # no camera at all: it ends all the same
    assert not tr.times
    rend.reset()
    assert rend.learning and rend.status == "no frame"


# ---------------------------------------------------------------- set-up errors
def test_unusable_calibrations_are_refused_with_a_reason(cam, H):
    left = apply_h(H, [[0, 0], [0, PROJ_H]])[:, 0].min()
    far, sliver, part = (np.array([[1, 0, dx], [0, 1, 0], [0, 0, 1.0]]) @ H for dx in (5000, 930 - left, 860 - left))
    app.ProjectorRenderer(part, cam)
    fold = H.copy()
    fold[2] = [0.002, 0, -1.0]                                        # horizon at x = 500 px, inside the picture
    for bad, why in ((None, "no projector calibration"), ("x", "3x3"), (np.eye(2), "3x3"), (H * np.nan, "3x3"),
                     (np.zeros((3, 3)), "degenerate"), (np.outer([1, 2, 1.0], [1, 0, 1.0]), "degenerate"),
                     (fold, "horizon"), (far, "outside the 960x540 camera image"),
                     (sliver, "outside the 960x540 camera image")):
        with pytest.raises(ValueError, match=why):
            app.ProjectorRenderer(bad, cam)
    for bad in (None, H):
        with pytest.raises(ValueError, match="WallCamera"):
            app.ProjectorRenderer(H, bad)
    for name, v in (("motion_to_photon_s", 0), ("motion_to_photon_s", 60), ("motion_to_photon_s", None),
                    ("ball_radius_m", math.nan), ("ball_radius_m", -1)):
        with pytest.raises(ValueError, match=name):
            app.ProjectorRenderer(H, cam, **{name: v})
    with pytest.raises(ValueError, match="unknown tracker"):
        app.ProjectorRenderer(H, cam, tracker="nope")


@pytest.mark.parametrize("change", [lambda H: -3.0 * H, lambda H: 1e-9 * H,
                                    lambda H: H @ np.array([[-1, 0, PROJ_W], [0, 1, 0], [0, 0, 1.0]])],
                         ids=["negative_scale", "tiny_scale", "mirrored_rear_projection"])
def test_equivalent_and_mirrored_calibrations_work(monkeypatch, cam, H, change):
    monkeypatch.setitem(app.REGISTRY, "script", lambda: Script(cam, _roll))
    rend = app.ProjectorRenderer(change(H), cam, tracker="script")
    for i in range(20):
        out = rend.render(i / 60, FRAME)
    assert np.linalg.norm(_centre_m(rend, out) - _roll(19 / 60 + MTP)) < 0.002


# ---------------------------------------------------------------- closed loop with the real tracker
CROSS = np.array([[1.0, 0.1, 0.0], [0.1, 1.0, 0.1], [0.0, 0.1, 1.0]], np.float32)     # projector -> camera colours


REST = (2.0, 1.2)


class _Still:
    """A ball at rest, or none."""
    duration = 0.2

    def __init__(self, at):
        self.at = at

    def pos(self, t):
        return np.tile(self.at, (np.atleast_1d(t).size, 1)).astype(float)


@pytest.fixture(scope="module")
def room():
    """Simulated camera and projector, the calibration, and some pictures of the wall without and with a ball."""
    sim = ProjectorCameraSim(11)
    empty, ball = ([f.image for f in render_clip(_Still(at), sim.cam, 60.0, CLEAN, 11)] for at in ((-6, -6), REST))
    return SimpleNamespace(sim=sim, H=calibrate(sim.capture), empty=empty, ball=ball)


def _picture(room, img, out, k, wall=None, dim=1.0):
    """The camera picture `img` with a board of another colour behind the ball at rest, the room light x `dim`, and
    the projector frame `out` on the wall and on the ball: a surface reflects its colour times the light on it
    (k = 1: our light is as bright as the room was before it was dimmed)."""
    img = cv2.convertScaleAbs(img, alpha=dim)
    if wall is not None:
        x, y = room.sim.cam.to_img(np.array([REST]))[0].astype(int)
        board = img[y - 90:y + 90, x - 120:x + 120]
        board[cv2.subtract(board[..., 2], board[..., 0]) <= 90 * dim] = np.uint8(np.multiply(wall, dim))
    lit = None if out is None else cv2.warpPerspective(out, room.sim.H_cam_from_proj, img.shape[1::-1])
    if lit is not None and lit.any():
        x, y, w, h = cv2.boundingRect(lit[..., 1])
        at = np.s_[y:y + h, x:x + w]
        img[at] = np.clip(img[at] * (1 + k / dim * (lit[at] / 255.0 @ CROSS.T)), 0, 255)
    return img


def _learnt(room, k, delay=MTP, wall=None):
    """A renderer that has learnt the light, what it drew [(time on the wall, frame)], and the time."""
    rend, log, t, i = app.ProjectorRenderer(room.H, room.sim.cam), [(-9.0, None)], 0.0, 0
    while rend.learning:
        t = i / 60
        img = _picture(room, room.empty[i % len(room.empty)], _on_wall(log, t), k, wall)
        log.append((t + delay, rend.learn_light(t, img)))
        i += 1
    assert rend.light == "learnt"
    return rend, log, i / 60


def _on_wall(log, t):
    return [out for a, out in log if a <= t + 1e-9][-1]


def _loop(room, scene, seconds, k=1.5, clock=lambda i, t: t):
    """Errors (cm) of the marker against the true ball when the light lands, NaN where there is none; of the
    measured position; and, for each frame without the ball in the picture, whether a marker was drawn.
    clock(frame, time) -> what the camera says."""
    rend, log, t0 = _learnt(room, k)
    err, ball, hidden = [], [], []
    for i, f in enumerate(render_clip(scene, room.sim.cam, 60.0, CLEAN, 11)):
        if f.t > seconds:
            break
        t = f.t + t0
        out = rend.render(clock(i, t), _picture(room, f.image, _on_wall(log, t), k))
        log = log[-20:] + [(t + MTP, out)]
        if f.t < 0.15:
            continue
        true = scene.pos(np.array([f.t, f.t + MTP]))
        if not f.visible:                                             # out of the picture: nothing to be right about
            assert rend.ball_m is None
            hidden.append(out.any())
            continue
        g = _marker(out)
        ys, xs = np.nonzero(g)
        err.append(np.nan if not g.any() else
                   np.linalg.norm(room.sim.world_from_proj([[xs.mean(), ys.mean()]])[0] - true[1]) * 100)
        ball.append(np.nan if rend.ball_m is None else np.linalg.norm(rend.ball_m - true[0]) * 100)
    return np.array(err), np.array(ball), np.array(hidden)


RED, DARK, ORANGE = (40, 25, 190), (70, 85, 55), (30, 110, 235)           # orange: a poster of the ball's colour


@pytest.mark.parametrize("wall, dim, k, delay, stays_s", [
    (None, 1.0, 1.5, MTP, 0.1), (RED, 1.0, 1.5, MTP, 0.1), (DARK, 1.0, 1.5, MTP, 0.1),
    (RED, 0.7, 1.5, MTP, 1.15), (DARK, 0.5, 1.5, MTP, 1.15),              # the room got darker after learn_light()
    (ORANGE, 1.0, 0.5, MTP, 1.15),                                        # the ball's colour is never learnt
    (None, 1.0, 3.0, 0.045, 0.1), (None, 1.0, 3.0, 0.05, 0.1)],           # the projector is faster than believed
    ids=["grey", "red", "dark", "red_room_down", "dark_room_down", "orange", "45ms", "50ms"])
def test_closed_loop_the_marker_goes_when_the_ball_is_taken_away(room, wall, dim, k, delay, stays_s):
    """A ball at rest is taken away from under its marker. Our light on the empty wall must not keep it alive."""
    rend, log, t0 = _learnt(room, k, delay, wall)
    shown = []
    for i in range(int((0.5 + stays_s + 0.4) * 60)):
        t = t0 + i / 60
        img = (room.ball if i < 30 else room.empty)[i % len(room.empty)]
        out = rend.render(t, _picture(room, img, _on_wall(log, t), k, wall, dim))
        log = log[-20:] + [(t + delay, out)]
        shown.append(out.any())
    assert np.mean(shown[8:30]) > 0.4                                     # it was there
    assert max(np.flatnonzero(shown)) < 30 + stays_s * 60 and rend.status == "no ball"
    assert stays_s > 1 or rend.light == "learnt"                          # no false alarm


class _Swing:
    """Wide and fast: the marker of the last frame is a quarter of its size behind."""
    duration = 3.0

    def pos(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        return np.c_[2.0 + 0.9 * np.sin(2.6 * t), 1.1 + 0.35 * np.sin(3.7 * t + 0.5)]


def test_closed_loop_ball_is_seen_under_a_marker_that_is_right(room):
    """The mask must have the shape of our light: with discs of other frames in it the tracker lost the ball,
    most often when the marker was exactly on it."""
    err, ball, _ = _loop(room, _Swing(), 2.8)
    assert np.isfinite(ball).mean() >= 0.95 and np.isfinite(err).mean() >= 0.96     # it is dark in 4 frames of 160
    assert np.nanpercentile(err, 95) < 1.5 and np.nanpercentile(ball, 95) < 1.0


@pytest.mark.parametrize("glitch", ["stall", "same_time", "back"])
def test_closed_loop_a_lost_ball_is_found_again_for_good(room, glitch):
    """The prediction is worthless for a moment while our marker is on the ball. The loop must not get stuck in
    marker shown, ball hidden, marker gone, ball found."""
    clock = {"stall": lambda i, t: t + 3600 * (i >= 45), "back": lambda i, t: t - 0.5 * (i >= 45),
             "same_time": lambda i, t: t - max(i - 44, 0) / 60 * (i <= 47)}[glitch]
    err, _, _ = _loop(room, default_scenes(11)["pendulum"], 1.4, clock=clock)
    lit = np.isfinite(err)                                                # from frame 9 on
    assert lit[:35].all() and lit[47:].sum() >= len(lit) - 47 - 2, np.flatnonzero(~lit) + 9


class _Through:
    """Rolls out of the picture, is away for a while and comes back."""
    duration = 2.0

    def pos(self, t):
        x = 2.6 + 2.5 * np.atleast_1d(np.asarray(t, float))
        return np.c_[np.where(x > 4.8, 9.6 - x, x), np.full(x.shape, 1.2)]


def test_closed_loop_ball_leaves_the_picture_and_returns(room):
    """Our light goes out with it: no crash, no marker without a ball, and the marker comes back with the ball.
    Known limit, in the tracker: it takes the size of the ball cut by the picture's edge for the ball's own, and
    then loses it for a few frames at a time under our light (measured in about 80% of the frames, not all)."""
    err, ball, hidden = _loop(room, _Through(), 1.7)
    assert len(hidden) > 20 and hidden.mean() < 0.2
    k = np.flatnonzero(np.isnan(ball))                                # never lost before it left
    assert np.isfinite(ball).mean() > 0.6 and k.min() > 40
    assert np.isfinite(err[-30:]).any() and np.nanpercentile(err[-30:], 95) < 4.0


def test_render_is_cheap(scripted):
    """Everything but the tracker: about 0.8 ms per frame on the run machine."""
    rend, _ = scripted(_roll)
    cost = []
    for i in range(80):
        a = time.thread_time_ns()
        rend.render(i / 60, FRAME)
        cost.append((time.thread_time_ns() - a) / 1e6)
    assert np.median(cost) < 5.0
    assert set(rend.stage_ms) == {"mask", "track", "predict", "draw"} and min(rend.stage_ms.values()) >= 0
