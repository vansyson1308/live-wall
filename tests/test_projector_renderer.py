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
from livewall.geometry import WallCamera, apply_h, make_wall_camera
from livewall.projector import calibrate, proj_from_world
from livewall.synth.projcam import PROJ_H, PROJ_W, ProjectorCameraSim
from livewall.synth.render import render_clip
from livewall.synth.scenes import default_scenes
from livewall.synth.suites import CLEAN
from livewall.track.ball import BallTracker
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


class Script:
    """A tracker that reports the scripted wall position for the frame's time, and keeps what it was given."""

    def __init__(self, cam, path):
        self.cam, self.path, self.masks, self.times = cam, path, [], []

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
    def make(path, **k):
        tr = Script(cam, path)
        monkeypatch.setitem(app.REGISTRY, "script", lambda: tr)
        return app.ProjectorRenderer(H, cam, tracker="script", **k), tr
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
def _wall_distance(rend, xy, box):
    """Distance on the wall (m) of every projector pixel of box (x0, y0, x1, y1) from a wall position."""
    ys, xs = np.mgrid[box[1]:box[3], box[0]:box[2]]
    px = np.c_[xs.ravel(), ys.ravel()].astype(float)
    return np.linalg.norm(rend.cam.to_world(apply_h(rend.H, px)) - xy, axis=1).reshape(ys.shape)


@pytest.mark.parametrize("radius", [None, 0.06])
def test_marker_is_a_ring_round_the_place_where_the_ball_will_be(scripted, radius):
    """The ball itself stays unlit (D-022)."""
    rend, _ = scripted(_roll, **({} if radius is None else {"ball_radius_m": radius}))
    radius = radius or app.BALL_RADIUS_M
    outs = [rend.render(i / 60, FRAME) for i in range(30)]
    t = 29 / 60
    out = outs[-1]
    assert out.shape == (720, 1280, 3) and out.dtype == np.uint8 and rend.reason is None and rend.status == "ball"
    want = np.array(_roll(t + MTP))
    assert np.linalg.norm(_centre_m(rend, out) - want) < 0.003           # the keystone makes one side a little larger
    assert np.linalg.norm(rend.marker_m - want) < 0.001 and np.linalg.norm(rend.ball_m - _roll(t)) < 1e-6
    # lit between 1.7 and 2.3 ball radii on the wall, all of it, and nothing else
    x, y, w, h = cv2.boundingRect(_marker(out).astype(np.uint8))
    box = max(x - 5, 0), max(y - 5, 0), x + w + 5, y + h + 5
    d, lit = _wall_distance(rend, want, box), _marker(out)[box[1]:box[3], box[0]:box[2]]
    one = 0.0033                                                      # one projector pixel is about 2.5 mm
    assert d[lit].min() > 1.6 * radius and d[lit].max() < 2.3 * radius + one
    assert lit[(d > 1.7 * radius + one) & (d < 2.3 * radius - one)].all()


@pytest.mark.parametrize("mtp", [0.03, 0.09])
def test_marker_uses_the_given_delay(scripted, mtp):
    rend, _ = scripted(_roll, motion_to_photon_s=mtp)
    for i in range(30):
        out = rend.render(i / 60, FRAME)
    assert np.linalg.norm(_centre_m(rend, out) - _roll(29 / 60 + mtp)) < 0.002


def test_marker_at_the_edge_of_the_picture_is_cut_and_beyond_it_missing(scripted, cam, H):
    x_edge = cam.to_world(apply_h(H, [[PROJ_W, 360.0]]))[0]
    whole = None
    for dx, share in ((-0.10, 1.0), (0.0, 0.5), (0.04, 0.27), (0.10, 0.0), (5.0, 0.0), (-50.0, 0.0)):
        rend, _ = scripted(lambda t: (x_edge[0] + dx, x_edge[1]))
        for i in range(20):
            out = rend.render(i / 60, FRAME)
        n = _marker(out).sum()
        whole = whole or n
        assert abs(n / whole - share) < 0.05, (dx, n, whole)
        if n:                                                         # the inside stays black up to the very edge
            y = int(np.nonzero(_marker(out))[0].mean())
            box = PROJ_W - 60, y - 40, PROJ_W, y + 40
            d = _wall_distance(rend, (x_edge[0] + dx, x_edge[1]), box)
            assert not _marker(out)[box[1]:box[3], box[0]:box[2]][d < 1.6 * app.BALL_RADIUS_M].any()
        assert (rend.marker_m is None) == (n == 0) and (rend.reason is None) == (n > 0)
        assert n or "outside the projector picture" in rend.reason


def test_marker_that_misses_the_corner_of_the_picture_is_not_reported(scripted, cam, H):
    """Its box still touches the picture, the ring does not: no pixel lit, so a reason and no marker."""
    corner = cam.to_world(apply_h(H, [[0.0, 0.0]]))[0]
    r = app.BALL_RADIUS_M * app.RING[1]
    for d, lit in ((0.6 * r, True), (0.8 * r, False)):               # along both axes: 0.85 and 1.13 outer radii away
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
        assert rend._draw_ring(out, xy) is None and not out.any()


def test_a_place_far_outside_the_picture_has_no_outline(cam, H):
    """OpenCV's cut of a polygon that does not touch the picture is now and then one point at infinity."""
    rend = app.ProjectorRenderer(H, cam)
    out = np.zeros((PROJ_H, PROJ_W, 3), np.uint8)
    xy = np.random.default_rng(0).uniform((-1.0, -2.0), (5.0, 4.0), (4000, 2))
    uv = proj_from_world(H, cam, xy)
    away = ((uv < -60) | (uv > (PROJ_W + 60, PROJ_H + 60))).any(1)
    assert away.sum() > 2000 and all(rend._draw_ring(out, p) is None for p in xy[away]) and not out.any()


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


def test_reset_forgets_the_ball_and_what_was_drawn(scripted):
    on = {"on": True}
    rend, tr = scripted(lambda t: _roll(t) if on["on"] else None)
    for i in range(30):
        out = rend.render(i / 60, FRAME)
    assert out.any()
    on["on"] = False
    rend.render(30 / 60, FRAME)
    rend.render(31 / 60, FRAME)
    assert tr.masks[-1].any()
    rend.reset()
    assert not rend.render(32 / 60, None).any() and rend.marker_m is None
    rend.render(33 / 60, FRAME)
    assert not tr.masks[-1].any() and rend.reason == "no ball in the camera image"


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
    rend, _ = scripted(lambda t: _roll(t - t0["t"]))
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
        assert not rend._light.seen_at(ts[0]).any()                   # our light's times were on the old clock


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
    """Not the ring just drawn: the one drawn a motion-to-photon earlier, in camera pixels, its inside free."""
    v = 3.0
    rend, _ = scripted(lambda t: (0.7 + v * t, 1.2), motion_to_photon_s=0.095)
    outs = [rend.render(i / 60, FRAME) for i in range(45)]
    for i in (30, 44):
        m = rend._light.seen_at(i / 60)
        assert m.shape == (540, 960) and m.dtype == np.uint8 and set(np.unique(m)) == {0, 255}
        ys, xs = np.nonzero(m)
        c = cam.to_world([[xs.mean(), ys.mean()]])[0]
        ball = 0.7 + v * i / 60, 1.2
        # drawn for 5 ms before this frame, so it is round the ball in it; the newest one is 29 cm ahead
        assert np.linalg.norm(c - ball) < 0.02
        assert not BallTracker._under_mask(m, cam.to_img([ball])[0], app.BALL_RADIUS_M * cam.px_per_m())
        on_wall = cv2.warpPerspective(_marker(outs[i - 6]).astype(np.uint8), rend.H, (960, 540))
        assert m[on_wall > 0].all() and (m > 0).sum() < 2 * on_wall.sum()


def test_mask_is_a_new_array_in_camera_pixels_for_every_frame(scripted):
    """The tracker tells masks apart by identity."""
    rend, tr = scripted(lambda t: _roll(t) if t < 0.4 else None)
    for i in range(40):
        rend.render(i / 60, FRAME)
    assert all(m is not None and m.shape == (540, 960) for m in tr.masks)
    assert len({id(m) for m in tr.masks}) == 40                       # all alive, so ids are distinct objects
    assert not any(np.shares_memory(a, b) for a, b in zip(tr.masks, tr.masks[1:]))


def test_mask_is_given_while_there_is_no_ball_to_hide(scripted):
    """On a ball that is followed it could only take pixels away. Without one the tracker must not find our light."""
    on = {"on": True}
    rend, tr = scripted(lambda t: _roll(t) if on["on"] else None)
    for i in range(30):
        rend.render(i / 60, FRAME)
    assert not any(m.any() for m in tr.masks)
    on["on"] = False
    for i in range(30, 45):
        rend.render(i / 60, FRAME)
    given = [m.any() for m in tr.masks[30:]]
    assert given[:6] == [False, True, True, True, True, True] and not any(given[9:])     # until the last ring is off


@pytest.mark.parametrize("off", [0.0, 0.9, 1.4, 2.0, 2.6, 3.2, 4.0])
def test_centre_of_a_disc_that_is_partly_missing(off):
    """A ring of the marker's size, `off` radii beside the disc, takes a part of it away or cuts it in two."""
    yy, xx = np.mgrid[:60, :60]
    r = 7.1
    for a in np.arange(0.2, 6.3, 0.7):
        c = np.array([30.3, 29.6])
        d = np.hypot(xx - c[0] - off * r * math.cos(a), yy - c[1] - off * r * math.sin(a)) / r
        gone = (d > app.RING[0]) & (d < app.RING[1])
        left = (np.hypot(xx - c[0], yy - c[1]) <= r) & ~gone
        _, _, st, middles = cv2.connectedComponentsWithStats(left.astype(np.uint8))
        px = middles[1 + np.argmax(st[1:, 4])]                        # what the tracker gives: its largest piece
        assert np.linalg.norm(app._whole_disc(px, gone, r) - c) < 0.5
        if off in (1.4, 2.0):
            assert np.linalg.norm(px - c) > 1.0
    px = np.array([30.0, 30.0])
    assert (app._whole_disc(px, np.ones((60, 60), bool), r) == px).all()


@pytest.mark.parametrize("x", [0.3, 2.0, 3.7])
def test_the_centre_is_put_back_with_the_size_the_ball_has_at_its_place(x):
    """A camera 2 m beside the middle of the wall sees the ball at the near end 1.7 times as large as at the far end.
    Our light covers a third of it, and the tracker gives the middle of the rest."""
    yaw = math.atan2(-2.0, 3.0)
    turn = np.array([[math.cos(yaw), 0, -math.sin(yaw)], [0, -1.0, 0], [math.sin(yaw), 0, math.cos(yaw)]])
    K = np.array([[700.0, 0, 480], [0, 700.0, 270], [0, 0, 1.0]])
    side = WallCamera(960, 540, 4.0, 2.25, K @ np.c_[turn[:, :2], turn @ (-4.0, -1.1, 3.0)])
    wall = np.float32([[0.5, 2.0], [3.6, 2.1], [3.4, 0.3], [0.6, 0.35]])
    corners = np.float32([[0, 0], [PROJ_W, 0], [PROJ_W, PROJ_H], [0, PROJ_H]])
    rend = app.ProjectorRenderer(cv2.getPerspectiveTransform(corners, np.float32(side.to_img(wall))), side)
    c, r = side.to_img(np.array([[x, 1.1]]))[0], 0.033 * 700 / (turn[2] @ (x - 4.0, 0, 3.0))
    yy, xx = np.mgrid[:540, :960]
    ball, lit = np.hypot(xx - c[0], yy - c[1]) <= r, xx > c[0] + 0.3 * r
    frame = np.full((540, 960, 3), 60, np.uint8)
    frame[ball & ~lit] = 30, 110, 235
    px = np.array([xx[ball & ~lit].mean(), yy[ball & ~lit].mean()])
    assert np.linalg.norm(px - c) > 0.2 * r
    assert np.linalg.norm(rend._centre(px, frame, np.uint8(lit) * 255) - c) < 0.08 * r


def test_measured_centre_makes_up_for_what_our_light_took_away(cam, H):
    """Only where our light was, only where the ball lost its colour, and only for a tracker with a known colour."""
    rend = app.ProjectorRenderer(H, cam)
    r, c = app.BALL_RADIUS_M * cam.px_per_m(), np.array([480.0, 270.0])
    yy, xx = np.mgrid[:540, :960]
    ball = np.hypot(xx - c[0], yy - c[1]) <= r
    lit = np.uint8(255 * (xx > c[0] + 1))                             # the right side of the ball and all beside it
    orange, green = (20, 110, 230), (22, 250, 250)
    plain = np.where(ball[..., None], np.uint8(orange), FRAME).astype(np.uint8)
    seen = np.where((ball & (lit > 0))[..., None], np.uint8(green), plain).astype(np.uint8)
    px = np.array([xx[ball & (lit == 0)].mean(), 270.0])
    assert c[0] - px[0] > 2.0
    assert np.linalg.norm(rend._centre(px, seen, lit) - c) < 0.5
    assert (rend._centre(c, plain, lit) == c).all()                   # weak light: the ball kept its colour
    assert (rend._centre(px, seen, np.zeros_like(lit)) == px).all()   # not our light
    rend.tracker = Script(cam, _roll)
    assert (rend._centre(px, seen, lit) == px).all()


def test_a_ball_surrounded_by_its_own_colour_has_no_centre(cam, H):
    rend = app.ProjectorRenderer(H, cam)
    c, dark = np.array([480.0, 270.0]), np.zeros((540, 960), np.uint8)
    ball = cv2.circle(np.full((540, 960, 3), 90, np.uint8), (480, 270), 7, (20, 110, 230), -1)
    assert np.linalg.norm(rend._centre(c, ball, dark) - c) < 0.1
    for x, is_ball in ((480, True), (440, False)):                    # a poster beside the ball; all around it
        poster = ball.copy()
        poster[200:340, x + 9:x + 100] = 30, 120, 240
        assert (rend._centre(c, poster, dark) is not None) == is_ball
    at_the_edge = rend._centre(np.array([1.0, 538.0]), ball, np.full_like(dark, 255))
    assert np.isfinite(at_the_edge).all()


def test_light_that_may_or_may_not_be_on_counts():
    """Camera and projector are not in step: within the slack of a change, both pictures are masked."""
    own = app._OwnLight(960, 540)
    a, b = ((np.float32([[x, 300], [x + 40, 300], [x + 40, 340], [x, 340]]),
             np.float32([[x + 10, 310], [x + 30, 310], [x + 30, 330], [x + 10, 330]])) for x in (300, 320))
    own.drawn(1.0, a)
    own.drawn(1.1, b)
    own.drawn(1.2, None)
    s = app.LIGHT_SLACK_S / 2
    in_a, in_b, in_hole = (305, 320), (355, 320), (315, 320)          # x, y: only in a, only in b, a's inside
    for t, want in ((1 - 4 * s, (0, 0)), (1 - s, (1, 0)), (1.05, (1, 0)), (1.1 - s, (1, 1)), (1.1 + s, (1, 1)),
                    (1.15, (0, 1)), (1.2 + s, (0, 1)), (1.2 + 4 * s, (0, 0))):
        m = own.seen_at(t) > 0
        assert (m[in_a[::-1]], m[in_b[::-1]]) == want and not m[in_hole[::-1]], t
    m = own.seen_at(1.1)                                              # both rings whole: neither blanks the other
    assert m[302, 335] and m[320, 335]
    own.drawn(1.3, (a[0], None))                                      # its inside is outside the projector picture
    assert own.seen_at(1.35)[in_hole[::-1]]
    for i in range(1000):                                             # the history does not grow
        own.drawn(2.0 + i / 60, a)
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


def _on_wall(log, t):
    return [out for a, out in log if a <= t + 1e-9][-1]


def _loop(room, scene, seconds, k=1.5, clock=lambda i, t: t):
    """Errors (cm) of the marker against the true ball when the light lands, NaN where there is none; of the
    measured position; and, for each frame without the ball in the picture, whether a marker was drawn.
    clock(frame, time) -> what the camera says."""
    rend, log = app.ProjectorRenderer(room.H, room.sim.cam), [(-9.0, None)]
    err, ball, hidden = [], [], []
    for i, f in enumerate(render_clip(scene, room.sim.cam, 60.0, CLEAN, 11)):
        if f.t > seconds:
            break
        t = f.t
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


@pytest.mark.parametrize("wall, dim, k, delay", [
    (None, 1.0, 1.5, MTP), (RED, 1.0, 1.5, MTP), (DARK, 1.0, 1.5, MTP),
    (RED, 0.7, 1.5, MTP), (DARK, 0.5, 1.5, MTP),                          # the room light is turned down
    (None, 1.0, 3.0, 0.03), (None, 1.0, 3.0, 0.045), (None, 1.0, 1.5, 0.08)],         # not the delay it was told
    ids=["grey", "red", "dark", "red_room_down", "dark_room_down", "30ms", "45ms", "80ms"])
def test_closed_loop_the_marker_goes_when_the_ball_is_taken_away(room, wall, dim, k, delay):
    """A ball at rest is taken away from inside its marker. Our light on the empty wall must not keep it alive."""
    rend, log = app.ProjectorRenderer(room.H, room.sim.cam), [(-9.0, None)]
    shown = []
    for i in range(90):                                                   # empty wall, ball, empty wall
        t = i / 60
        img = (room.ball if 10 <= i < 40 else room.empty)[i % len(room.empty)]
        out = rend.render(t, _picture(room, img, _on_wall(log, t), k, wall, dim if i >= 25 else 1.0))
        log = log[-20:] + [(t + delay, out)]
        shown.append(out.any())
    assert not any(shown[:10]) and np.mean(shown[18:40]) > 0.7
    assert max(np.flatnonzero(shown)) < 40 + 6 and rend.status == "no ball"


@pytest.mark.parametrize("k", [0.5, 1.5, 3.0])
def test_closed_loop_no_marker_in_front_of_the_balls_own_colour(room, k):
    """There our ring cuts a disc out of the wall that looks like a ball, and its marker would never go out."""
    rend, log, why = app.ProjectorRenderer(room.H, room.sim.cam), [(-9.0, None)], []
    for i in range(70):
        t = i / 60
        img = (room.ball if 10 <= i < 40 else room.empty)[i % len(room.empty)]
        out = rend.render(t, _picture(room, img, _on_wall(log, t), k, ORANGE))
        log = log[-20:] + [(t + MTP, out)]
        assert not out.any() and rend.ball_m is None
        why.append(rend.reason)
    assert "too much of the ball's colour here" in why[30] and why[-1] == "no ball in the camera image"


class _Swing:
    """Wide and fast."""
    duration = 3.0

    def pos(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        return np.c_[2.0 + 0.9 * np.sin(2.6 * t), 1.1 + 0.35 * np.sin(3.7 * t + 0.5)]


@pytest.mark.parametrize("k", [0.5, 1.5, 3.0])
def test_closed_loop_the_marker_is_round_the_ball_whatever_the_light(room, k):
    """The ball stays unlit inside the ring, so our light can neither move its measured centre nor hide it."""
    err, ball, _ = _loop(room, _Swing(), 1.8, k)
    assert np.isfinite(ball).all() and np.isfinite(err).all()
    assert np.max(err) < 2.0 and np.percentile(err, 95) < 1.5 and np.max(ball) < 1.0


@pytest.mark.parametrize("glitch", ["stall", "same_time", "back"])
def test_closed_loop_a_lost_ball_is_found_again_for_good(room, glitch):
    """The prediction is worthless for a moment and the ring lands on the ball. That must not go on by itself: the
    lit part of the ball pulls its measured centre, the next ring is wrong too and lands on the ball again."""
    clock = {"stall": lambda i, t: t + 3600 * (i >= 45), "back": lambda i, t: t - 0.5 * (i >= 45),
             "same_time": lambda i, t: t - max(i - 44, 0) / 60 * (i <= 47)}[glitch]
    err, _, _ = _loop(room, default_scenes(11)["pendulum"], 1.4, clock=clock)
    lit = np.isfinite(err)                                                # from frame 9 on
    assert lit[:35].all() and lit[43:].all(), np.flatnonzero(~lit) + 9
    assert err[47:].max() < 2.5


class _Through:
    """Rolls out of the picture, is away for a while and comes back."""
    duration = 2.0

    def pos(self, t):
        x = 2.6 + 2.5 * np.atleast_1d(np.asarray(t, float))
        return np.c_[np.where(x > 4.8, 9.6 - x, x), np.full(x.shape, 1.2)]


def test_closed_loop_ball_leaves_the_picture_and_returns(room):
    """Our light goes out with it: no crash, no marker without a ball, and the marker comes back with the ball."""
    err, ball, hidden = _loop(room, _Through(), 1.7)
    assert len(hidden) > 20 and not hidden[6:].any()                  # what was drawn before it left is still on
    assert np.isfinite(ball).all()                                    # measured in every frame in which it is in view
    assert np.isfinite(err[-30:]).all() and err[-24:].max() < 1.5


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
