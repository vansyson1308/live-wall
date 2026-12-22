"""Unit tests of the prior-scored ball tracker (livewall/track/ball.py). Images are drawn here with
OpenCV primitives, not with the referee's renderer, so each test isolates one prior."""
import cv2
import numpy as np
import pytest

from livewall.kinematics import LiveKinematics
from livewall.track import REGISTRY
from livewall.track.ball import BallTracker, Candidate, KalmanCA, _LocalBackground, measure_component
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


# ---------- a partial first view does not fix the ball's size ----------
ARM = (102, 128, 174)         # skin in the shade: outside the colour box


def _wedge_view(img, arm=159, hand=118):
    """What an arm (x >= arm) and a hand (y >= hand) leave to be seen."""
    img[:, arm:] = ARM
    img[hand:] = ARM
    return img


@pytest.mark.parametrize("hold", [1, 8])
def test_a_wedge_seen_first_does_not_fix_the_size(hold):
    """S3 seed 9040: the first lock is a wedge of the ball between an arm and a hand. The size learnt from
    it (a third of the ball's) must not refuse the whole ball that comes out, however long the wedge stood."""
    r, tr = 9.0, BallTracker()
    for i in range(hold):
        assert tr.update(_wedge_view(_ball(_wall(), (160.5, 120), r=r)), i / 60) is not None
    assert tr.r < 0.5 * r and not tr._size_final()                # the wedge was the first lock
    for k in range(1, 15):
        x = 160.5 - 6.0 * k                                       # the hand is gone, the ball leaves the arm
        det = tr.update(_wedge_view(_ball(_wall(), (x, 120), r=r), hand=240), (hold + k - 1) / 60)
        if x + r < 159:
            assert det is not None and np.linalg.norm(det.px - (x, 120)) < 1.5
    assert tr.r == pytest.approx(r, rel=0.1) and tr._size_final()


def test_no_speed_comes_from_the_jump_when_the_ball_is_uncovered():
    """The ball rests; the centre of the wedge is off by most of its radius. When arm and hand are gone the
    ball is shown at once where it is, but the wall computes no speed across the jump (it is at rest)."""
    r, tr, live, shown = 9.0, BallTracker(), LiveKinematics(), []
    for i in range(50):
        img = _ball(_wall(), (160.5, 120), r=r)
        det = tr.update(_wedge_view(img) if i < 14 else img, i / 60)
        assert det is not None
        v = None if det.predicted else live.push(i / 60, det.px / 100)
        if i < 14:
            assert not det.predicted
            off = np.linalg.norm(det.px - (160.5, 120))
        else:
            assert np.linalg.norm(det.px - (160.5, 120)) < 1.0
            assert det.predicted == (i < 14 + tr.max_coast)
            assert np.linalg.norm(tr.kf.predict((i + 1) / 60)[0][:2] - (160.5, 120)) < 1.5      # nor a motion
            shown += [] if v is None else [np.linalg.norm(v)]
    assert off > 0.6 * r and len(shown) > 10 and max(shown) < 0.1


def test_a_ball_uncovered_slowly_is_followed():
    """The arm and the hand draw back a little each frame from a ball at rest: it is measured again as soon
    as what is seen of it is round (a wedge that is not is no evidence of a ball), and its size is learnt."""
    r, tr = 9.0, BallTracker()
    for i in range(60):
        k = int(0.5 * i)
        det = tr.update(_wedge_view(_ball(_wall(), (160.5, 120), r=r), 159 + k, 118 + k), i / 60)
        if i == 0:
            assert tr.r < 0.5 * r
        if tr.prev_all[0].disc_fill >= 0.7:
            assert det is not None
    assert tr.r == pytest.approx(r, rel=0.1) and tr._size_final()


@pytest.mark.parametrize("x0, vy", [(5.0, 0.0), (5.0, 5.0), (7.0, 0.0)])
def test_size_of_a_ball_entering_from_the_image_border(x0, vy):
    """The ball rests partly outside the image, then flies in: the cut view, however often it is seen, does
    not make the size final, and the whole ball sets it although it is never seen still."""
    r = 12.0
    tr = BallTracker()
    for i in range(24):
        k = max(i - 9, 0)
        c = (x0 + 8.0 * k, 100 + vy * k)
        det = tr.update(_ball(_wall(), c, r=r), i / 60)
        if k == 0:
            assert tr.r is not None and tr.r < 0.87 * r and not tr._size_final()      # learnt from the cut view
    assert det is not None and np.linalg.norm(det.px - c) < 1.0
    assert tr.r == pytest.approx(r, rel=0.06) and tr._size_final()


@pytest.mark.parametrize("alone, both", [(1, 1), (1, 5), (2, 5), (10, 5)])
def test_the_size_does_not_jump_to_a_larger_ball_coloured_shape(alone, both):
    """After `alone` views of the ball a larger orange disc comes in beside it; `both` frames later the ball
    is covered. Neither while the ball is in view nor after is the disc taken for the ball."""
    tr = BallTracker()
    for i in range(alone + both + 10):
        img = _wall()
        if i < alone + both:
            _ball(img, (100, 120))
        if i >= alone:
            _ball(img, (150, 120), r=2 * R)
        det = tr.update(img, i / 60)
        assert tr.r == pytest.approx(R, rel=0.15)
        assert det is None or np.linalg.norm(det.px - (100, 120)) < 2.0
        assert tr._size_final()                                   # the first view was whole


@pytest.mark.parametrize("gap", [1, 25])
@pytest.mark.parametrize("hidden", [1, 3])
@pytest.mark.parametrize("held, alone", [(False, 1), (False, 2), (True, 1), (True, 8)])
def test_a_ball_hidden_while_a_larger_disc_appears_beside_it_is_found_again(held, alone, hidden, gap):
    """The ball is seen whole once or twice, or held with its lower part under the fingers (never whole, so
    its size stays provisional). Then it is hidden, and in the same frame a larger orange disc comes into
    view `gap` px beside it. The disc is never shown, and the ball is measured as soon as it is back."""
    tr, big = BallTracker(), 20.0
    for i in range(alone + hidden + 10):
        img, seen = _wall(), i < alone or i >= alone + hidden
        if i >= alone:
            _ball(img, (110 + R + big + gap, 120), r=big)
        if seen:
            _ball(img, (110, 120))
            if held and i < alone:
                img[int(120 + 0.6 * R):int(120 + 0.6 * R) + 14, 98:123] = ARM
        det = tr.update(img, i / 60)
        if i == alone - 1:
            assert tr.locked and tr._size_final() == (not held)
        if seen:
            assert det is not None and np.linalg.norm(det.px - (110, 120)) < 0.6 * R
        else:
            assert det is None or np.linalg.norm(det.px - (110, 120)) < 0.6 * R
    assert tr.r == pytest.approx(R, rel=0.1) and tr._size_final()


def test_which_larger_disc_is_the_ball_uncovered():
    """`_uncovered` while the size is provisional: a larger disc that spreads over the place of the piece
    measured last. Refused: a disc beside that place, our own projection, a background difference and a
    paler blob; and any, once a whole view has agreed with the size."""
    def disc(x, r=2 * R, fill=0.86, **kw):
        return Candidate(np.array([x, 100.0]), np.pi * r * r, 2 * r, 2 * r, np.array([1.0, 0.0]), kw.pop("sat", 220.0),
                         fill, (int(x - r), int(100 - r), int(2 * r), int(2 * r)), **kw)

    over, beside = 100 + 1.9 * R, 100 + 2.1 * R                   # its rim is 2 R from its centre
    tr = BallTracker()
    tr.update(_wall(), 0.0)
    tr._accept(1.0, disc(100.0, r=R, fill=0.72))                  # not round enough to be the whole ball
    assert tr.r == pytest.approx(R) and not tr._size_final()
    assert tr._uncovered(disc(over)) and not tr._uncovered(disc(beside))
    assert not tr._uncovered(disc(105.0, r=1.1 * R))              # no larger than the ball
    assert not tr._uncovered(disc(over, lit=0.1))
    assert not tr._uncovered(disc(over, sub=True))
    assert not tr._uncovered(disc(over, sat=130.0))
    tr._proj = np.zeros((240, 320), np.uint8)
    tr._proj[90:110, 125:135] = 255                               # our own projection touches it
    assert not tr._uncovered(disc(over))
    tr._proj = None
    tr._accept(1.2, disc(100.0, r=0.8 * R))                       # round, but of another size
    assert not tr._size_final()
    tr._accept(1.3, disc(100.0, r=tr.r))
    assert tr._size_final() and not tr._uncovered(disc(over))
    assert BallTracker(ball_radius_px=R)._size_final()            # a given size is never provisional


def test_a_partial_view_at_a_known_edge_does_not_confirm_the_size():
    """`_cut_by_known_edge`: the image border and our own projection may hide a part of the blob."""
    tr = BallTracker()
    tr.update(_wall(), 0.0)
    c = Candidate(np.array([100.0, 100.0]), 150.0, 14, 14, np.array([1.0, 0.0]), 220, 0.86, (93, 93, 14, 14))
    assert not tr._cut_by_known_edge(c)
    for bbox in ((0, 93, 14, 14), (93, 0, 14, 14), (306, 93, 14, 14), (93, 226, 14, 14)):
        c.bbox = bbox
        assert tr._cut_by_known_edge(c)
    c.bbox = (93, 93, 14, 14)
    tr._proj = np.zeros((240, 320), np.uint8)
    tr._proj[93:107, 107:110] = 255
    assert tr._cut_by_known_edge(c)


def test_a_final_size_survives_the_drop_with_the_model_kept_aside():
    """After a long occlusion the ball re-appears half hidden (cut disc) and takes the kept model: its
    size is as final as it was. A first lock learns the size anew: from a wedge, it is provisional again."""
    tr = BallTracker()
    i, _ = _lock(tr)
    assert tr._size_final()
    for k in range(tr.max_keep + 6):
        tr.update(_wall(), (i + k) / 60)
    img = _ball(_wall(), (150, 120))
    img[:, 150:] = WALL
    assert tr.update(img, (i + tr.max_keep + 6) / 60) is not None
    assert tr.last.cut and tr._size_final()

    tr = BallTracker()
    i, _ = _lock(tr)
    for k in range(tr.max_keep + 6):
        tr.update(_wall(), (i + k) / 60)
    for v in range(int(60 * tr.cut_keep_s)):
        tr.update(_wall(), (i + tr.max_keep + 6 + v) / 60)
    t = (i + tr.max_keep + 6 + v + 1) / 60
    assert tr.update(_wedge_view(_ball(_wall(), (160.5, 120), r=9.0)), t) is not None
    assert not tr.last.cut and tr.r < 5 and not tr._size_final()
