"""Unit tests of the prior-scored ball tracker (livewall/track/ball.py). Images are drawn here with
OpenCV primitives, not with the referee's renderer, so each test isolates one prior."""
import cv2
import numpy as np
import pytest

from livewall.track import REGISTRY
from livewall.track.ball import BallTracker, KalmanCA, _LocalBackground, measure_component
from livewall.track.base import BaselineColorTracker

ORANGE = (30, 110, 245)       # BGR, saturated orange (a ball)
SKIN = (120, 150, 205)        # BGR, skin: same hue, much less saturated
WALL = (185, 175, 175)
R = 7.0                       # ball radius in px used by these tests


def _wall(h=240, w=320):
    return np.full((h, w, 3), WALL, np.uint8)


def _ball(img, c, r=R, colour=ORANGE):
    """Shaded disc (bright upper-left, darker rim), like a lit sphere."""
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(np.float32)
    d = np.hypot(xx - c[0], yy - c[1])
    k = np.clip(1.15 - 0.45 * np.hypot(xx - c[0] + 0.3 * r, yy - c[1] + 0.3 * r) / r, 0.6, 1.15)
    m = d <= r
    img[m] = np.clip(np.array(colour, np.float32) * k[m][:, None], 0, 255).astype(np.uint8)
    return img


def _comp(mask):
    return mask.astype(np.uint8), np.full(mask.shape, 220, np.uint8)


# ---------- shape features ----------
def test_measure_component_disc_and_rectangle():
    m = np.zeros((40, 60), np.uint8)
    cv2.circle(m, (20, 20), 7, 1, -1)
    comp, sat = _comp(m[10:31, 10:31])
    d = measure_component(comp, 10, 10, sat)
    assert d.centre == pytest.approx([20, 20], abs=0.05)
    assert d.width == pytest.approx(14, rel=0.1) and d.elong < 1.1 and d.disc_fill > 0.8

    r = np.zeros((40, 60), np.uint8)
    r[5:25, 5:55] = 1                                  # 50 x 20 poster
    comp, sat = _comp(r)
    q = measure_component(comp, 0, 0, sat)
    assert q.width > 20 and q.elong > 2 and q.disc_fill < 0.5


def test_square_fails_the_disc_test():
    m = np.zeros((30, 30), np.uint8)
    m[5:20, 5:20] = 1
    comp, sat = _comp(m)
    assert measure_component(comp, 0, 0, sat).disc_fill < 0.68


# ---------- Kalman ----------
def test_kalman_predicts_constant_acceleration():
    kf = KalmanCA()
    t = np.arange(30) / 60
    xy = np.stack([100 + 600 * t, 50 - 900 * t + 0.5 * 2200 * t ** 2], 1)
    for ti, z in zip(t, xy):
        kf.update(ti, z)
    tn = 35 / 60
    x, P = kf.predict(tn)
    truth = np.array([100 + 600 * tn, 50 - 900 * tn + 0.5 * 2200 * tn ** 2])
    assert np.linalg.norm(x[:2] - truth) < 1.0
    assert kf.pos_sigma(P) < 8.0


def test_kalman_reconverges_after_impact():
    kf = KalmanCA()
    for i in range(20):
        kf.update(i / 60, [10.0 * i, 0.0])            # 600 px/s
    for i in range(20, 26):
        kf.update(i / 60, [200.0, 0.0])               # stops dead
    x, _ = kf.predict(26 / 60)
    assert abs(x[0] - 200.0) < 3.0


# ---------- background model ----------
def test_gain_estimate_follows_flicker():
    bg = _LocalBackground()
    img = _wall()
    assert bg.gain(img) == 1.0
    assert bg.gain((img * 1.1).astype(np.uint8)) == pytest.approx(1.1, abs=0.02)


def test_ghost_where_the_ball_rested_is_told_from_the_ball():
    """Inside a ball-coloured poster the ball is found by background difference. Where the ball sat
    before it was tracked, it was learnt into the background: when it leaves, that spot differs from
    the background too (a ghost), but it now looks like the poster again."""
    poster = np.array((40, 95, 215), np.uint8)          # darker orange than the ball
    roi, c0 = (0, 0, 80, 80), (40, 40)
    comp = np.zeros((80, 80), np.uint8)
    cv2.circle(comp, c0, int(R), 1, -1)

    def frame(with_ball):
        img = np.empty((80, 80, 3), np.uint8)
        img[:] = poster
        return _ball(img, c0) if with_ball else img

    learnt_with_ball = _LocalBackground()
    for _ in range(20):
        learnt_with_ball.update(frame(True), 1.0, roi, [])
    assert learnt_with_ball.foreground(frame(False), 1.0, roi, poster, 4.0)[comp > 0].mean() > 0.8
    assert learnt_with_ball.is_ghost(frame(False), 1.0, 0, 0, comp, poster.astype(np.float32), 4.0)

    learnt_clean = _LocalBackground()
    for _ in range(20):
        learnt_clean.update(frame(False), 1.0, roi, [])
    assert learnt_clean.foreground(frame(True), 1.0, roi, poster, 4.0)[comp > 0].mean() > 0.8
    assert not learnt_clean.is_ghost(frame(True), 1.0, 0, 0, comp, poster.astype(np.float32), 4.0)


# ---------- the tracker ----------
def test_registry_points_baseline_at_ball_tracker():
    assert REGISTRY["baseline"] is BallTracker
    assert REGISTRY["baseline_color"] is BaselineColorTracker


@pytest.mark.parametrize("radius_prior", [None, R])
def test_ignores_a_larger_ball_coloured_poster(radius_prior):
    tr = BallTracker(ball_radius_px=radius_prior)
    for i in range(5):
        img = _wall()
        cv2.rectangle(img, (20, 30), (110, 80), ORANGE, -1)      # poster, much larger than the ball
        _ball(img, (200 + 3 * i, 150))
        det = tr.update(img, i / 60)
        assert det is not None and np.linalg.norm(det.px - (200 + 3 * i, 150)) < 1.0


def test_does_not_acquire_skin_or_elongated_static_blobs():
    tr = BallTracker(ball_radius_px=R)
    for i in range(4):
        img = _wall()
        cv2.circle(img, (60, 60), 8, SKIN, -1)                    # ball-sized, skin-coloured
        cv2.rectangle(img, (150, 100), (190, 113), ORANGE, -1)   # ball-wide but long and static
        assert tr.update(img, i / 60) is None


def test_acquires_a_moving_streak_but_not_a_static_one():
    moving, static = BallTracker(ball_radius_px=R), BallTracker(ball_radius_px=R)
    hit = []
    for i in range(4):
        a, b = _wall(), _wall()
        x = 60 + 30 * i
        cv2.line(a, (x - 12, 120), (x + 12, 120), ORANGE, 14)     # 1/60 s streak, moved 30 px/frame
        cv2.line(b, (148, 120), (172, 120), ORANGE, 14)           # the same streak, never moving
        hit.append(moving.update(a, i / 60))
        assert static.update(b, i / 60) is None
    assert hit[0] is None and hit[-1] is not None and abs(hit[-1].px[0] - 150) < 1.5


def test_measures_the_ball_across_a_same_coloured_poster():
    tr = BallTracker(ball_radius_px=R)
    poster = (25, 105, 232)                                      # ball colour, flat
    errs = []
    for i in range(40):
        img = _wall()
        cv2.rectangle(img, (120, 90), (220, 150), poster, -1)
        c = (60 + 6 * i, 120)                                    # crosses the poster
        _ball(img, c)
        det = tr.update(img, i / 60)
        assert det is not None
        errs.append(np.linalg.norm(det.px - c))
    assert max(errs) < 4.0 and np.median(errs) < 1.0


def test_coasts_briefly_then_shows_nothing():
    tr = BallTracker(ball_radius_px=R)
    out = []
    for i in range(30):
        img = _wall()
        if i < 15:
            _ball(img, (40 + 8 * i, 120))
        out.append(tr.update(img, i / 60))
    assert all(d is not None and not d.predicted for d in out[:15])
    coasted = [d for d in out[15:] if d is not None]
    assert all(d.predicted for d in coasted) and len(coasted) <= tr.max_coast
    assert out[-1] is None
    for d, i in zip(coasted, range(15, 30)):
        assert abs(d.px[0] - (40 + 8 * i)) < 3.0                 # each shown prediction is defensible


def test_radius_is_learnt_when_not_given():
    tr = BallTracker()
    for i in range(10):
        img = _wall()
        _ball(img, (100 + 2 * i, 100), r=11)
        tr.update(img, i / 60)
    assert tr.r == pytest.approx(11, rel=0.15)


def test_projector_mask_hides_what_we_drew():
    tr = BallTracker(ball_radius_px=R)
    img = _wall()
    _ball(img, (100, 100))
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(mask, (100, 100), 12, 255, -1)
    assert tr.update(img, 0.0, mask) is None


def test_ball_cut_by_an_occluder_does_not_drag_the_track():
    """A ball sliding behind a wall-coloured arm is first seen as a sliver whose centroid lags the
    ball; the coasted positions after it hides must still follow the true motion."""
    tr = BallTracker(ball_radius_px=R)
    edge = 160                                     # occluder covers x >= edge
    errs = []
    for i in range(30):
        img = _wall()
        x = 40 + 7.5 * i
        _ball(img, (x, 120))
        img[:, edge:] = WALL
        det = tr.update(img, i / 60)
        if det is not None and det.predicted:
            errs.append(abs(det.px[0] - x))
    assert errs and max(errs) < 3.0               # a lagging sliver centroid gave 8 px
