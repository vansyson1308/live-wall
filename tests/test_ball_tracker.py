"""Unit tests of the prior-scored ball tracker (livewall/track/ball.py). Images are drawn here with
OpenCV primitives, not with the referee's renderer, so each test isolates one prior."""
import cv2
import numpy as np
import pytest

from livewall.kinematics import LiveKinematics
from livewall.track import REGISTRY, make_tracker
from livewall.track.ball import (BallTracker, Candidate, KalmanCA, _LocalBackground, ball_outline, measure_component,
                                 wall_radius)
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


@pytest.mark.parametrize("angle", range(0, 180, 15))
def test_the_axis_of_a_streak_is_its_long_side(angle):
    """Also for an exactly vertical, symmetric one (free fall): its axis was reported horizontal."""
    u = np.round([np.cos(np.radians(angle)), np.sin(np.radians(angle))], 12)   # exactly (0, 1) at 90 degrees
    yy, xx = np.mgrid[-40:41, -40:41]
    s = np.clip(xx * u[0] + yy * u[1], -8, 8)
    m = (np.hypot(xx - s * u[0], yy - s * u[1]) <= R).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(m)
    comp, sat = _comp(m[y:y + h, x:x + w])
    assert abs(float(measure_component(comp, x, y, sat).axis @ u)) > 0.98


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


def test_kalman_velocity_after_a_gap_spans_the_time_since_the_last_measurement():
    kf = KalmanCA()
    for i in range(4):
        kf.update(i / 60, [100.0, 200.0])             # at rest
    for i in range(4, 7):
        kf.coast(i / 60)                              # three frames unseen (thrown, blurred away)
    kf.update(7 / 60, [184.0, 200.0])                 # found 84 px on, 4 frames after the last view
    assert kf.x[2] == pytest.approx(84.0 * 60 / 4, rel=0.15)    # ~21 px/frame, not 84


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


# ---------- paths and regressions from review (PR #12) ----------
WARM_SKIN = (100, 140, 210)   # skin under a warm cast: inside the colour box (S ~ 133) but paler than the ball


def _blurred_ball(img, c0, c1, r=R, n=6):
    """Motion blur: the average of n shaded discs along the segment c0 -> c1."""
    acc = np.zeros(img.shape, np.float32)
    for k in range(n):
        f = (k + 0.5) / n
        acc += _ball(img.copy(), (c0[0] + f * (c1[0] - c0[0]), c0[1] + f * (c1[1] - c0[1])), r).astype(np.float32)
    return (acc / n).astype(np.uint8)


def _lock(tr, n=6, x0=40, y=120, step=4):
    """Track a ball moving right for n frames; returns the next frame index and x."""
    for i in range(n):
        img = _wall()
        _ball(img, (x0 + step * i, y))
        assert tr.update(img, i / 60) is not None
    return n, x0 + step * n


def test_under_mask_and_the_masked_coast_bound():
    mask = np.zeros((60, 60), np.uint8)
    mask[:, 30:] = 255
    assert BallTracker._under_mask(mask, (45, 30), 5) == 1.0
    assert BallTracker._under_mask(mask, (10, 30), 5) == 0.0
    assert BallTracker._under_mask(mask, (30, 30), 5) == pytest.approx(0.5, abs=0.15)
    tr = BallTracker(ball_radius_px=R, coast_sigma_masked_r=2.0)
    assert tr._coast_limit((45, 30), mask) == pytest.approx(2.0 * R)
    assert tr._coast_limit((10, 30), mask) == pytest.approx(0.8 * R)
    assert BallTracker(ball_radius_px=R)._coast_limit((45, 30), mask) == pytest.approx(0.8 * R)   # default: same bound


def test_touches_projection():
    tr = BallTracker(ball_radius_px=R)
    img = _wall()
    _ball(img, (100, 100))
    mask = np.zeros(img.shape[:2], np.uint8)
    tr.update(img, 0.0, mask)
    c = tr.last
    tr._proj = mask
    x, y, w, h = c.bbox
    mask[100, x + w + 3] = 255               # beyond the 2 px margin around the ball's box
    assert not tr._touches_proj(c)
    mask[100, x + w + 1] = 255               # within it
    assert tr._touches_proj(c)


def test_refine_splits_the_ball_from_a_merged_pale_blob():
    tr = BallTracker(ball_radius_px=R)
    i, x = _lock(tr)
    for k in range(6):
        img = _wall()
        bx = x + 4 * k
        cv2.circle(img, (int(bx + 11), 120), 9, WARM_SKIN, -1)    # a hand touching the ball
        _ball(img, (bx, 120))
        det = tr.update(img, (i + k) / 60)
        assert det is not None and not det.predicted and np.linalg.norm(det.px - (bx, 120)) < 2.0


def test_acquires_the_ball_inside_a_same_coloured_poster_from_the_background_difference():
    tr = BallTracker(ball_radius_px=R)
    poster = (40, 95, 215)
    for i in range(10):                      # the poster alone: its background is learnt
        img = _wall()
        cv2.rectangle(img, (60, 60), (220, 180), poster, -1)
        assert tr.update(img, i / 60) is None
    shown = []
    for i in range(10, 16):
        img = _wall()
        cv2.rectangle(img, (60, 60), (220, 180), poster, -1)
        c = (100 + 3 * (i - 10), 120)
        _ball(img, c)
        det = tr.update(img, i / 60)
        if det is not None:
            shown.append(np.linalg.norm(det.px - c))
    assert len(shown) >= 4 and max(shown) < 3.0 and tr.last.sub


def test_drops_the_track_and_forgets_the_auto_model_after_max_keep():
    tr = BallTracker()
    i, _ = _lock(tr)
    assert tr.r is not None and tr.sat_ball is not None
    for k in range(tr.max_keep + 2):
        tr.update(_wall(), (i + k) / 60)
    assert not tr.locked and tr.r is None and tr.sat_ball is None and tr.model_last is not None


def test_fresh_lock_elsewhere_once_the_coast_is_not_shown():
    tr = BallTracker(ball_radius_px=R)
    i, x = _lock(tr)
    for k in range(3):                       # hidden for a few frames
        tr.update(_wall(), (i + k) / 60)
    img = _wall()
    _ball(img, (260, 40))                    # the ball shows up far from the prediction
    det = None
    for k in range(3, 8):
        det = tr.update(img, (i + k) / 60)
        if det is not None and not det.predicted:
            break
    assert det is not None and not det.predicted and np.linalg.norm(det.px - (260, 40)) < 1.0


def test_static_dashes_in_a_row_are_not_a_moving_streak():
    """Review B2: a neighbouring static dash must not count as where the streak was."""
    for prior in (None, R):
        tr = BallTracker(ball_radius_px=prior)
        for i in range(20):
            img = _wall()
            for k in range(4):
                cv2.line(img, (40 + 55 * k, 120), (70 + 55 * k, 120), ORANGE, int(2 * R))
            assert tr.update(img, i / 60) is None


def test_a_wrong_first_lock_does_not_lock_the_ball_out():
    """Review B3: a much bigger orange disc seen first (auto size) goes away; the ball comes later."""
    tr = BallTracker()
    for i in range(20):
        img = _wall()
        _ball(img, (160, 120), r=3 * R)
        tr.update(img, i / 60)
    for i in range(20, 20 + tr.max_keep + 2):
        tr.update(_wall(), i / 60)
    shown = 0
    for i in range(60, 75):
        img = _wall()
        c = (40 + 8 * (i - 60), 150)
        _ball(img, c)
        det = tr.update(img, i / 60)
        shown += det is not None and np.linalg.norm(det.px - c) < 2.0
    assert shown >= 13


def test_a_pale_blob_is_not_taken_after_a_long_miss():
    """Review B4: after the coast has stopped, a skin-coloured disc where the ball was is not measured."""
    tr = BallTracker()
    i, x = _lock(tr)
    for k in range(tr.max_coast + 2):
        tr.update(_wall(), (i + k) / 60)
    for k in range(tr.max_coast + 2, tr.max_coast + 12):
        img = _wall()
        cv2.circle(img, (int(x), 120), int(R * 1.2), WARM_SKIN, -1)
        det = tr.update(img, (i + k) / 60)
        assert det is None or det.predicted
    assert tr.sat_ball > 180


def test_reacquires_the_ball_half_hidden_by_an_occluder_edge():
    """QC F1: after a long occlusion (track dropped) the ball re-appears only half, at the edge of
    a wall-coloured arm, and stays there (turning point of a swing)."""
    tr = BallTracker()
    i, _ = _lock(tr)
    for k in range(tr.max_keep + 6):
        tr.update(_wall(), (i + k) / 60)
    assert not tr.locked
    shown = []
    for k in range(10):
        img = _wall()
        _ball(img, (150, 120))
        img[:, 150:] = WALL                  # the arm hides the right half
        det = tr.update(img, (i + tr.max_keep + 6 + k) / 60)
        if det is not None:
            shown.append(np.linalg.norm(det.px - (150, 120)))
    assert len(shown) >= 8 and max(shown) < 0.6 * R * 2


def test_motion_blur_does_not_shrink_the_learnt_radius():
    """QC F3: blurred views are narrower in the colour mask than the ball; they must not teach the size,
    so the ball still passes the size prior when it comes to rest."""
    tr = BallTracker()
    for i in range(4):                       # first seen slowly: the size is learnt
        img = _wall()
        _ball(img, (40 + i, 120))
        tr.update(img, i / 60)
    r0 = tr.r
    for i in range(4, 24):                   # fast and blurred
        img = _wall()
        x = 44 + 12 * (i - 4)
        img = _blurred_ball(img, (x - 6, 120), (x + 6, 120))
        tr.update(img, i / 60)
    assert tr.r == pytest.approx(r0, rel=0.1)
    for i in range(24, 40):                  # at rest
        img = _wall()
        _ball(img, (290, 120))
        det = tr.update(img, i / 60)
    assert det is not None and not det.predicted and np.linalg.norm(det.px - (290, 120)) < 1.0


def test_gain_reference_follows_a_frame_size_change():
    bg = _LocalBackground()
    bg.gain(_wall())
    assert bg.gain(_wall(480, 640)) == 1.0


def test_the_box_around_a_point_is_clipped_to_the_picture_and_never_negative():
    """A negative end would count from the far side of the picture in a slice."""
    shape = (100, 200, 3)
    zone = BallTracker()._ball_zone
    assert zone((50.0, 40.0), 10, shape) == (40, 30, 61, 51)
    assert zone((3.0, 98.0), 10, shape) == (0, 88, 14, 100)              # partly outside
    assert zone((-9.5, 50.0), 10, shape) == (0, 40, 1, 61)               # one column is left
    assert zone((209.0, 50.0), 10, shape) == (199, 40, 200, 61)
    for c in ((-60.0, 50.0), (260.0, 50.0), (100.0, -60.0), (100.0, 160.0), (-1e9, 1e9), (260.0, 160.0)):
        x0, y0, x1, y1 = zone(c, 10, shape)
        assert 0 <= x0 <= x1 <= 200 and 0 <= y0 <= y1 <= 100
        assert (x1 - x0) * (y1 - y0) == 0                                # nothing of it is in the picture


@pytest.mark.parametrize("v", [(9.0, 0.0), (-9.0, 0.0), (0.0, 9.0), (0.0, -9.0)])
def test_nothing_is_shown_outside_the_picture(v):
    """A ball that rolls out of the picture is coasted up to its edge, not beyond: it cannot be seen there."""
    h, w = 240, 320
    tr, outside = BallTracker(ball_radius_px=R), 0
    for i in range(45):
        c = np.array([w / 2, h / 2]) + np.array(v) * i
        det = tr.update(_ball(_wall(h, w), c), i / 60)
        inside = -0.5 <= c[0] < w - 0.5 and -0.5 <= c[1] < h - 0.5
        outside += not inside
        assert det is None or -0.5 <= det.px[0] < w - 0.5 and -0.5 <= det.px[1] < h - 0.5
        if inside:
            assert det is not None and np.linalg.norm(det.px - c) < 0.6 * R
    assert outside > 8


@pytest.mark.parametrize("v, dx, dy", [(8, 20, 30), (8, 40, 20), (12, 20, 45), (16, 20, 30), (16, 60, 20)])
def test_another_ball_like_disc_near_the_exit_is_not_the_ball_going_on(v, dx, dy):
    """The ball leaves over the right border, past a paler disc that lies there. The coast is not shown
    outside the picture, but it still keeps the disc from being taken for the same live track: that
    waits as long as for any lost ball, or the wall would compute a speed from the jump."""
    h, w = 240, 320
    tr, live, last = BallTracker(), LiveKinematics(), None
    for i in range(60):
        c = (60.0 + v * i, 120.0)
        img = _ball(_wall(h, w), (w - dx, 120 + dy), colour=(85, 140, 235))
        det = tr.update(_ball(img, c), i / 60)
        if c[0] < w - 0.5:
            assert det is not None and np.linalg.norm(det.px - c) < R
        elif det is not None:
            assert i - last > tr.max_coast and np.linalg.norm(det.px - (w - dx, 120 + dy)) < 1.0
        if det is not None and not det.predicted:
            speed = live.push(i / 60, det.px / 80)
            assert speed is None or np.linalg.norm(speed) < 1.2 * v * 60 / 80
            last = i if c[0] < w - 0.5 else last
    assert det is not None                                        # in the end the disc is found


def test_the_picture_ends_half_a_pixel_beyond_its_outer_pixel_centres():
    tr = BallTracker()
    tr.update(_wall(100, 200), 0.0)
    for xy in ((-0.4, 50.0), (199.4, 50.0), (100.0, -0.4), (100.0, 99.4)):
        assert tr._in_picture(xy)
    for xy in ((-0.6, 50.0), (199.6, 50.0), (100.0, -0.6), (100.0, 99.6)):
        assert not tr._in_picture(xy)


def test_a_frame_without_a_valid_time_is_ignored():
    """No motion model without a time: nothing is shown and the track is not touched (it used to
    raise ValueError)."""
    tr = BallTracker()
    i, x = _lock(tr)
    state = tr.kf.x.copy()
    for t in (float("nan"), float("inf")):
        with pytest.warns(UserWarning, match="ignored"):
            assert tr.update(_ball(_wall(), (x, 120)), t) is None
    assert np.array_equal(tr.kf.x, state) and tr.misses == 0
    det = tr.update(_ball(_wall(), (x + 4, 120)), i / 60)
    assert det is not None and np.linalg.norm(det.px - (x + 4, 120)) < 1.5


def test_a_ball_still_since_it_was_found_is_not_coasted_when_it_vanishes():
    """Held or resting, then gone: covered or thrown, so where it is cannot be predicted."""
    tr = BallTracker(ball_radius_px=R)
    for i in range(6):
        img = _wall()
        _ball(img, (100, 120))
        assert tr.update(img, i / 60) is not None
    assert tr.update(_wall(), 6 / 60) is None                    # nothing shown ...
    assert tr.locked                                             # ... but the track is kept
    img = _wall()
    _ball(img, (130, 112))                                       # thrown: found again in its gate
    d = tr.update(img, 7 / 60)
    assert d is not None and not d.predicted and d.px[0] == pytest.approx(130, abs=1.5)
    assert tr.moved


def test_a_still_ball_hidden_by_our_own_projection_is_still_coasted():
    """Under our projection we know why the ball is not seen, whether it rests or moves."""
    tr = BallTracker(ball_radius_px=R)
    empty = np.zeros((240, 320), np.uint8)
    for i in range(6):
        img = _wall()
        _ball(img, (100, 120))
        assert tr.update(img, i / 60, empty) is not None
    mask = empty.copy()
    mask[100:140, 80:120] = 255                                  # we drew over the ball
    d = tr.update(_wall(), 6 / 60, mask)
    assert d is not None and d.predicted and d.px[0] == pytest.approx(100, abs=1.5)


def _rest(tr, i0=0, n=10, c=(100, 120), extra=None):
    """A ball resting at c for frames i0..i0+n-1 (plus an optional drawing `extra(img)`), measured
    there each frame. Returns the next frame index."""
    for i in range(i0, i0 + n):
        img = _wall()
        _ball(img, c)
        if extra is not None:
            extra(img)
        det = tr.update(img, i / 60)
        assert det is not None and np.linalg.norm(det.px - c) < 1.5
    return i0 + n


@pytest.mark.parametrize("dist, r, colour, since", [
    (30, R, (85, 140, 235), 5),       # paler than the ball
    (30, R, ORANGE, 5), (24, R, ORANGE, 5), (60, R, ORANGE, 5),
    (30, 1.2 * R, ORANGE, 5),         # larger: measured again from its saturated pixels, still the same blob
    (30, R, ORANGE, 19),              # put down in the last frame that shows the ball
    (17, R, ORANGE, 5),               # almost touching
    (11, 4.0, ORANGE, 5),             # a small spot, its centre within one ball diameter
])
def test_a_disc_that_stood_beside_the_resting_ball_does_not_take_over_its_track(dist, r, colour, since):
    """The ball is taken away: the disc beside it is not the ball. It may be locked once the track is
    lost, and then as a new one: the wall never computes a speed from the jump."""
    tr, live = BallTracker(), LiveKinematics()
    for i in range(55):
        img = _wall()
        if i >= since:                                            # the ball is found first
            _ball(img, (100 + dist, 100), r=r, colour=colour)
        if i < 20:
            _ball(img, (100, 100))
        det = tr.update(img, i / 60)
        if i < 20:
            assert np.linalg.norm(det.px - (100, 100)) < 1.0
        elif i < 20 + tr.max_coast:
            assert det is None
        if det is not None:
            speed = live.push(i / 60, det.px / 80)
            assert speed is None or np.linalg.norm(speed) < 0.1
    assert np.linalg.norm(det.px - (100 + dist, 100)) < 1.0       # in the end the disc is found


def test_a_slowly_rolling_ball_is_not_a_disc_that_stood_beside_it():
    """It moves by less than a quarter of its width per frame, so its blob counts as one that was there
    before: it is the ball's own, not another one."""
    tr, old = BallTracker(), 0
    for i in range(40):
        c = (60 + 3.4 * i, 100.0)
        det = tr.update(_ball(_wall(), c), i / 60)
        assert det is not None and not det.predicted and np.linalg.norm(det.px - c) < 1.0
        old += tr.last.born < i / 60
    assert old > 10


def test_a_disc_beside_the_place_where_the_ball_leaves_the_picture_does_not_take_over_its_track():
    """Last seen half cut by the picture edge, so not whole; the disc is a little over a diameter away."""
    tr = BallTracker()
    for i in range(26):
        img = _ball(_wall(), (305, 121))
        if i < 20:
            _ball(img, (320 - max(0, 19 - i) * 5, 110))
        det = tr.update(img, i / 60)
        if i < 20:
            assert det is not None and abs(det.px[1] - 110) < 2.0
        else:
            assert det is None or det.predicted
        if i == 19:
            assert tr.last.area < 0.6 * np.pi * R ** 2
            assert np.linalg.norm(tr.last.centre - (305, 121)) < 1.25 * 2 * R


def test_the_other_part_of_the_ball_beside_a_thin_pole_is_still_the_ball():
    """A pole splits the ball into two blobs, and the tracker measures one. When that one is covered the
    other was there all along, but the ball was not seen whole: the track goes on with it."""
    r, tr = 10.0, BallTracker(ball_radius_px=10.0)
    for i in range(24):
        img = _ball(_wall(), (100, 100), r=r)
        if i >= 8:
            img[:, 99:102] = (60, 60, 60)
        if i >= 16:                                               # now the part the tracker measured is covered
            side = np.s_[:, :99] if measured < 100 else np.s_[:, 102:]
            img[side] = (60, 60, 60)
        det = tr.update(img, i / 60)
        assert det is not None and np.linalg.norm(det.px - (100, 100)) < 0.8 * r
        if i == 15:
            assert abs(det.px[0] - 100) > 0.3 * r and len(tr.prev_all) == 2
            measured = det.px[0]


def test_a_ball_rolling_behind_a_net_is_measured_in_every_frame():
    """Crossed bars cut it into parts on a diagonal, and the track changes from one to the other."""
    r, tr = 10.0, BallTracker(ball_radius_px=10.0)
    for i in range(60):
        c = (60 + 1.5 * max(0, i - 8), 100.0)
        img = _ball(_wall(), c, r=r)
        for k in range(0, 320, 17):                              # 3 px bars, 14 px meshes, right of the start
            img[:, max(k, 72):max(k + 3, 72)] = (60, 60, 60)
            img[k:k + 3, 72:] = (60, 60, 60)
        det = tr.update(img, i / 60)
        assert det is not None and not det.predicted and np.linalg.norm(det.px - c) < 0.8 * r


def test_a_resting_ball_unseen_for_a_frame_is_not_swapped_for_another_ball():
    """Review R1: a spare ball elsewhere must not take over the track of a ball at rest that is hidden
    for a frame or two (a hand passes over it); the track stays on the ball and follows the throw."""
    spare = lambda img: _ball(img, (260, 40))
    tr = BallTracker()
    i = _rest(tr, 0, 5)                                          # found first
    i = _rest(tr, i, 5, extra=spare)                             # then a spare ball is put down
    for k in range(2):                                           # hidden
        img = _wall()
        spare(img)
        det = tr.update(img, (i + k) / 60)
        assert det is None or np.linalg.norm(det.px - (260, 40)) > 50
    for k in range(2, 8):                                        # back, then thrown to the right
        img = _wall()
        spare(img)
        x = 100 + max(0, k - 4) * 6
        _ball(img, (x, 120))
        det = tr.update(img, (i + k) / 60)
        assert det is not None and np.linalg.norm(det.px - (x, 120)) < 2.0


def test_static_orange_shapes_are_not_taken_for_the_lost_ball_cut_by_an_edge():
    """Review R2: after the ball was tracked and left, a sticker, a half-disc or the corner of a
    poster that were there all along are never measured as the ball half hidden."""
    def shapes(img):
        cv2.rectangle(img, (200, 180), (212, 187), ORANGE, -1)  # 13 x 8 px sticker
        cv2.ellipse(img, (260, 200), (7, 7), 0, 0, 180, ORANGE, -1)   # half-disc sticker
    tr = BallTracker()
    for i in range(60):
        img = _wall()
        shapes(img)
        x = 40 + 8 * i
        if x < 330:
            _ball(img, (x, 60))
        det = tr.update(img, i / 60)
        if x >= 340:
            assert det is None or det.predicted, (i, det.px)


def test_the_lost_ball_model_expires():
    """A cut disc re-acquires the dropped track only for `cut_keep_s` after the ball was last seen."""
    tr = BallTracker(cut_keep_s=0.5)
    i, _ = _lock(tr)
    t = i / 60 + 1.0                                             # a second later: the model has expired
    for k in range(tr.max_keep + 2):
        tr.update(_wall(), t + k / 60)
    img = _wall()
    _ball(img, (150, 120))
    img[:, 150:] = WALL                                          # half hidden by an arm
    for k in range(5):
        assert tr.update(img, t + (tr.max_keep + 2 + k) / 60) is None


def test_a_blurred_first_view_does_not_lower_the_acquisition_threshold():
    """Review: the first view sets the colour model even when blurred, but only a whole, still view
    may lower the saturation needed to acquire (else a pale streak lets skin in)."""
    tr = BallTracker(ball_radius_px=R)
    streak = Candidate(centre=np.array([100.0, 100.0]), area=150.0, width=12.0, length=24.0,
                       axis=np.array([1.0, 0.0]), sat=150.0, disc_fill=0.5, bbox=(88, 94, 24, 12))
    tr._accept(0.0, streak, speed_px=20.0)
    assert tr.sat_ball == pytest.approx(150.0) and tr._sat_acquire() == tr.sat_prior
    img = _wall()
    _ball(img, (100, 100))
    tr.update(img, 1 / 60)                                       # a clean view replaces the guess
    assert tr.sat_clean and tr.sat_ball > 180


def test_a_pale_blurred_ball_thrown_from_rest_is_measured():
    """Thrown from rest, the ball is a pale blur over the wall; the resting track takes it in its gate."""
    tr = BallTracker()
    i = _rest(tr)
    img = _blurred_ball(_wall(), (104, 120), (122, 120))
    hsv, _, cands, _ = tr._candidates(img, None, 1.0)
    assert len(cands) == 1 and cands[0].sat < 0.8 * tr.sat_ball   # paler than the learnt ball
    det = tr.update(img, i / 60)
    assert det is not None and not det.predicted and abs(det.px[0] - 112) < 3


@pytest.mark.parametrize("dist, seen, other", [
    (0.9, 0.6, False),       # not seen whole: a blob within one diameter may be the ball's other part
    (0.9, 0.8, True),        # seen whole: it has no other part
    (1.1, 0.6, True),        # further away than one diameter
    (0.4, 1.0, False),       # the ball's own blob
])
def test_what_counts_as_another_object_beside_the_ball(dist, seen, other):
    """`dist` in ball diameters, `seen` as a share of the ball's disc when it was last measured."""
    def blob(x, area):
        return Candidate(centre=np.array([x, 100.0]), area=area, width=10.0, length=12.0, axis=np.array([0.0, 1.0]),
                         sat=200.0, disc_fill=0.8, bbox=(int(x) - 5, 94, 10, 12), born=0.0)
    tr = BallTracker(ball_radius_px=R)
    tr.last, tr.t_meas = blob(100.0, seen * np.pi * R ** 2), 1.0
    c = blob(100.0 + dist * 2 * R, 80.0)
    assert bool(tr._stood_beside(c)) == other
    c.born = 1.5                                                 # it came into view after that: it may be the ball
    assert not tr._stood_beside(c)


# ---------- the ball's radius is known (wall calibration) ----------
def _side_camera():
    """A pinhole camera 2 m beside the middle of a 4 m wall, 3 m away, turned to the middle: (H image <- wall,
    true radius in px of a 33 mm ball at a wall point)."""
    f, yaw = 500.0, np.arctan2(-2.0, 3.0)
    axis = np.array([np.sin(yaw), 0, np.cos(yaw)])               # to the wall's middle, seen from the camera
    right, down = np.array([np.cos(yaw), 0, -np.sin(yaw)]), np.array([0, -1.0, 0])
    K = np.array([[f, 0, 480], [0, f, 270], [0, 0, 1.0]])
    T = np.stack([right, down, axis])
    H = K @ np.c_[T[:, 0], T[:, 1], T @ np.array([-2.0 - 2.0, -1.1, 3.0])]       # wall point (x, y, 0), camera at x = 4
    return H * -0.7, lambda x, y: 0.033 * f / (T[2] @ (x - 4.0, 0, 3.0))


def test_wall_radius_is_the_size_of_a_ball_seen_from_the_side():
    """Not the local scale of the wall, which is foreshortened; and any factor of the homography is fine."""
    H, true = _side_camera()
    r, sizes = wall_radius(H, 0.033), []
    for x, y in ((0.2, 0.3), (2.0, 1.1), (3.8, 2.0)):
        p = H @ (x, y, 1.0)
        sizes.append(true(x, y))
        assert r(p[:2] / p[2]) == pytest.approx(sizes[-1], rel=1e-6)
    assert max(sizes) > 1.7 * min(sizes)                         # one number would not do here
    assert wall_radius(np.diag([200.0, -200.0, 1.0]), 0.033)((5, 5)) == pytest.approx(6.6)    # looking straight at it


@pytest.mark.parametrize("shape, found", [
    ("hidden", (165, 235)), ("beside", (270, 330)), ("half disc", (0, 200)), ("bar", (0, 255)), ("corner", (0, 200))])
def test_the_outline_of_the_ball_and_of_other_things(shape, found):
    """Degrees of the longest arc of the ball's radius: a hidden ball shows about half, one that touches a
    poster all but a neck."""
    r, m = 14.0, np.zeros((120, 160), np.uint8)
    if shape in ("hidden", "beside", "half disc"):
        cv2.circle(m, (60, 60), int(r), 1, -1)
    if shape == "hidden":
        m[:, 64:] = 0                                            # 60 % of it shows
    if shape == "half disc":
        m[:, 60:] = 0
    if shape == "beside":
        m[20:100, 72:140] = 1
    if shape == "bar":
        cv2.line(m, (60, 60), (120, 60), 1, 2 * int(r))
    if shape == "corner":
        m[40:100, 40:120] = 1
    out = ball_outline(m, np.ones_like(m))
    assert found[0] <= (0 if out is None else out[2]) <= found[1]
    if shape in ("hidden", "beside"):
        assert np.linalg.norm(out[0] - (60, 60)) < 1.0 and out[1] == pytest.approx(r, rel=0.1)


def test_an_edge_that_our_own_light_makes_is_no_outline():
    m, known = np.zeros((60, 60), np.uint8), np.ones((60, 60), np.uint8)
    cv2.circle(m, (30, 30), 14, 1, -1)
    assert ball_outline(m, known)[2] == 360.0
    known[:, 30:] = 0
    assert ball_outline(m, known)[2] < 200


def _half_hidden(arm):
    """A ball at (150, 120) of which about 60 % shows; the rest is covered by `arm` (colour), or missing."""
    img = _ball(_wall(), (150, 120))
    img[80:160, 152:200] = arm
    return img


def test_a_ball_half_hidden_when_first_seen_is_found_with_the_known_radius():
    """The learnt model (`is_cut_disc`) cannot help: no ball was seen before."""
    known, learns, sticker = BallTracker(ball_radius_px=R), BallTracker(), BallTracker(ball_radius_px=R)
    for i in range(5):
        det = known.update(_half_hidden((100, 128, 175)), i / 60)
        assert det is not None and np.linalg.norm(det.px - (150, 120)) < 3.5
        assert learns.update(_half_hidden((100, 128, 175)), i / 60) is None
        assert sticker.update(_half_hidden(WALL), i / 60) is None      # nothing covers it: it is cut like that
    assert known.r == pytest.approx(R)                           # and nothing of its size is learnt from it


def test_a_ball_that_touches_a_poster_of_its_colour_when_first_seen_is_found_with_the_known_radius():
    """One blob, and no picture of the poster without the ball yet (S2 seed 12001)."""
    known, learns, rng = BallTracker(ball_radius_px=R), BallTracker(), np.random.default_rng(1)
    for i in range(6):
        img = _ball(cv2.rectangle(_wall(), (100, 126), (170, 170), (28, 100, 225), -1), (110, 120))
        img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
        det = known.update(img, i / 60)
        assert det is not None and np.linalg.norm(det.px - (110, 120)) < 1.5
        assert learns.update(img, i / 60) is None


def test_orange_things_are_no_partly_hidden_balls():
    """Static, about the ball's size: a bar with round ends, a half disc, a narrow poster, letters. For all of them
    something of another colour stands beside, as an arm would."""
    tr, rng = BallTracker(ball_radius_px=R), np.random.default_rng(0)
    img = _wall()
    img[60:180, 130:160] = (160, 90, 60)
    cv2.line(img, (30, 60), (60, 75), ORANGE, 14)
    cv2.ellipse(img, (60, 130), (7, 7), 30, 0, 180, ORANGE, -1)
    cv2.rectangle(img, (120, 100), (170, 113), ORANGE, -1)
    cv2.putText(img, "GO", (190, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, ORANGE, 4, cv2.LINE_AA)
    for i in range(20):
        noisy = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
        assert tr.update(noisy, i / 60) is None


def test_an_outline_is_looked_at_once_when_the_thing_appears(monkeypatch):
    """What stands in the room for an hour must not get a chance in every noisy frame (nor cost time in it)."""
    tr, asked, look = BallTracker(ball_radius_px=R), [], BallTracker._outlined
    monkeypatch.setattr(BallTracker, "_outlined", lambda self, *a: asked.append(self.now) or look(self, *a))
    for i in range(40):
        img = cv2.rectangle(_wall(), (100, 126), (170, 170), ORANGE, -1)
        tr.update(_ball(img, (240, 60), r=3 * R) if i >= 20 else img, i / 60)
    assert set(asked) == {0.0, 20 / 60}


def test_the_round_end_of_a_bar_was_there_before_the_arm_covered_the_rest():
    """An arm goes over a bar with round ends of the ball's radius. From one frame to the next only an end is
    left, as of a ball half hidden by the arm. Without the bar's past it cannot be told from one."""
    tr, late = BallTracker(ball_radius_px=R), BallTracker(ball_radius_px=R)
    bar = cv2.line(_wall(), (100, 120), (160, 120), ORANGE, int(2 * R))
    covered = bar.copy()
    covered[60:180, 90:158] = (100, 128, 175)
    for i in range(10):
        assert tr.update(bar if i < 6 else covered, i / 60) is None
    assert late.update(covered, 0.0) is not None


def test_a_background_knows_what_it_has_learnt():
    bg, roi, on = _LocalBackground(), (10, 10, 50, 50), np.ones((40, 40), bool)
    img = _wall()
    assert not bg.knows(img, 1.0, roi, on)                       # nothing learnt yet
    bg.update(img, 1.0, roi, [])
    assert bg.knows(img, 1.0, roi, on) and bg.knows(np.uint8(img * 0.8), 0.8, roi, on)
    img[10:50, 10:30] = ORANGE
    assert not bg.knows(img, 1.0, roi, on)


def test_pieces_of_a_letter_and_specks_start_no_track():
    ok = dict(centre=np.array([100.0, 100.0]), axis=np.array([1.0, 0]), sat=230.0, bbox=(90, 93, 20, 14))
    tr = BallTracker(ball_radius_px=3.0)
    speck = Candidate(area=14.0, length=4.4, width=4.0, disc_fill=0.8, **ok)
    assert not tr.is_ball_like(speck)
    speck.width = speck.length = 5.2
    assert tr.is_ball_like(speck)
    tr = BallTracker(ball_radius_px=R)
    before = Candidate(area=300.0, length=24.0, width=14.0, disc_fill=0.7, **{**ok, "centre": np.array([80.0, 100])})
    tr.prev_cands = [before]
    streak = Candidate(area=300.0, length=24.0, width=14.0, disc_fill=0.7, solidity=0.96, **ok)
    assert tr.is_ball_like(streak, [streak])
    streak.solidity = 0.6
    assert not tr.is_ball_like(streak, [streak])
    tr = BallTracker()                                           # the new streak rules need the radius
    tr.prev_cands = [before]
    assert tr.is_ball_like(streak, [streak])


def test_the_known_size_decides_between_candidates_but_does_not_rule_out_the_only_one():
    """A ball held still in front of the wall is 1.9 times as large as on it. A sign beside the ball may be, too."""
    near, sign = 1.9 * R, (100, 120)
    tr = BallTracker(ball_radius_px=R)
    for i in range(10):
        det = tr.update(_ball(_wall(), sign, r=near), i / 60)
        assert det is not None and np.linalg.norm(det.px - sign) < 1
    assert tr.r == pytest.approx(near, rel=0.1)
    for i in range(10, 20):                                      # the ball on the wall comes in: that was the sign
        det = tr.update(_ball(_ball(_wall(), sign, r=near), (220, 100)), i / 60)
        assert np.linalg.norm(det.px - (220, 100)) < 1 and tr.r == pytest.approx(R, rel=0.1)
    tr.reset()                                                   # both in view from the start
    assert np.linalg.norm(tr.update(_ball(_ball(_wall(), sign, r=near), (220, 100)), 0.0).px - (220, 100)) < 1


def test_a_track_of_a_larger_ball_that_has_moved_is_not_given_up():
    tr = BallTracker(ball_radius_px=R)
    for i in range(40):
        c, img = (60 + 2 * i, 120), _wall()
        if i >= 25:
            _ball(img, (270, 60))
        det = tr.update(_ball(img, c, r=1.9 * R), i / 60)
        assert np.linalg.norm(det.px - c) < 1.5


@pytest.mark.parametrize("fps", [30, 60])
@pytest.mark.parametrize("speed_d", [20, 60, 120])
def test_a_fast_ball_in_front_of_the_wall_is_found_though_nobody_held_it_in_view(fps, speed_d):
    """It comes in from the side, 1.9 times as large as on the wall. `speed_d`: its diameters per second (120: 8 m/s)."""
    tr, r = BallTracker(ball_radius_px=R), 1.9 * R
    seen, shown = 0, []
    for i in range(40):
        x = -2 * r + speed_d * 2 * r * i / fps
        if x > 320 - r or seen == 8:
            break
        det = tr.update(_ball(_wall(), (x, 120), r=r), i / fps)
        if x >= r:                                               # the whole ball is in the picture
            seen += 1
            shown.append(det is not None and np.linalg.norm(det.px - (x, 120)) < 1.5)
    assert seen >= 2 and all(shown[2:]) and (seen > 2 or shown[1])


def test_a_ball_known_by_its_outline_does_not_get_the_size_of_the_last_ball():
    """The last one was held in front of the wall, 1.9 times as large, and is long gone."""
    arm = (slice(90, 150), slice(202, 240))
    for gap in (60, 600):                                        # 1 s: its model still counts, but not for the size
        tr = BallTracker(ball_radius_px=R)
        for i in range(30):
            tr.update(_ball(_wall(), (60 + i, 120), r=1.9 * R), i / 60)
        assert tr.r > 1.7 * R
        for i in range(30, 30 + gap):
            tr.update(_wall(), i / 60)
        assert (tr._kept_model() is None) == (gap == 600)
        for i in range(30 + gap, 60 + gap):
            img = _ball(_wall(), (200, 120))
            img[arm] = SKIN
            det = tr.update(img, i / 60)
        assert np.linalg.norm(det.px - (200, 120)) < 0.6 * R and tr.r == pytest.approx(R, rel=0.15)


def test_an_outline_paler_than_the_last_ball_is_not_the_ball():
    """The hand that took the ball, in warm light: saturated enough for a first ball, not for this one again."""
    pale = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[12, 165, 210]]]), cv2.COLOR_HSV2BGR)[0, 0])
    img = _ball(_wall(), (200, 120), colour=pale)
    img[90:150, 202:240] = (120, 60, 40)
    fresh, tr = BallTracker(ball_radius_px=R), BallTracker(ball_radius_px=R)
    assert fresh.update(img, 0.0) is not None
    for i in range(20):
        assert tr.update(_ball(_wall(), (60, 120)), i / 60) is not None
    for i in range(20, 50):
        tr.update(_wall(), i / 60)
    assert tr.update(img, 50 / 60) is None


def _blob(draw):
    m = np.zeros((120, 160), np.uint8)
    draw(m)
    ys, xs = np.nonzero(m)
    x0, y0 = xs.min(), ys.min()
    comp = m[y0:ys.max() + 1, x0:xs.max() + 1]
    return measure_component(comp, x0, y0, np.full(comp.shape, 200, np.uint8))


def test_what_a_blob_covers():
    c = _blob(lambda m: cv2.line(m, (40, 60), (80, 60), 1, 11))
    assert c.covers(np.array([60, 60])) and c.covers(np.array([78, 63]))
    assert not c.covers(np.array([60, 72])) and not c.covers(np.array([95, 60]))


def test_a_bar_that_an_arm_covers_is_no_streak():
    """Its middle moves along it, as that of a fast ball; but a letter beside it does not make it one either."""
    tr = BallTracker(ball_radius_px=R)
    for i in range(24):
        img = _wall()
        cv2.rectangle(img, (100, 113), (150, 126), ORANGE, -1)
        cv2.rectangle(img, (62, 114), (76, 126), ORANGE, -1)     # a letter
        x = 40 + 13 * i                                          # an arm comes from the left
        cv2.rectangle(img, (x - 60, 60), (x, 180), (100, 128, 175), -1)
        assert tr.update(img, i / 60) is None


def test_the_size_follows_the_place_when_the_radius_is_a_function():
    """Seen from the side, the near end of the wall is 1.9 times as large as the far one."""
    size = lambda xy: 7.0 + 0.02 * xy[0]
    one, place, small = (BallTracker(ball_radius_px=v) for v in (size((160, 0)), size, size))
    for i in range(60):
        x = 20 + 4.5 * i
        img = _ball(_wall(), (x, 120), r=size((x, 0)))
        det = place.update(img, i / 60)
        assert det is not None and np.linalg.norm(det.px - (x, 120)) < 1.5
        assert place.r == pytest.approx(size((x, 0)), rel=0.12)
        assert small.update(_ball(_wall(), (300, 120), r=0.5 * size((300, 0))), i / 60) is None        # too small there
    assert one.wall_r((300, 0)) == one.wall_r((0, 0)) == size((160, 0))


def test_the_wall_beside_the_ball_is_learnt_from_the_first_frame_on():
    """The known size must not keep more of it out. Our light may come right after, and is explained by the wall
    learnt before it (S4 seed 250000: 14 frames without the resting ball instead of 6)."""
    img, dark = _ball(_wall(), (150, 120)), np.zeros((240, 320), np.uint8)
    known, learns = BallTracker(ball_radius_px=R), BallTracker()
    for tr in (known, learns):
        assert tr.update(img, 0.0, dark) is not None
    assert (known.pm.valid[108:133, 165:170] > 0).any()
    assert np.array_equal(known.pm.valid, learns.pm.valid)


def test_make_tracker_tells_only_trackers_that_use_it_how_large_the_ball_looks():
    size = wall_radius(np.diag([200.0, -200.0, 1.0]), 0.033)
    assert make_tracker("baseline", size).wall_r((10, 10)) == pytest.approx(6.6)
    assert make_tracker("baseline").wall_r((10, 10)) is None
    assert isinstance(make_tracker("baseline_color", size), BaselineColorTracker)
