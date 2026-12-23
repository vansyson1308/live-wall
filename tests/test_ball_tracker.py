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


def _hand(img, c):
    cv2.ellipse(img, (int(c[0]), int(c[1])), (int(1.6 * R), int(2.2 * R)), 20, 0, 360, WARM_SKIN, -1)
    return img


def test_a_poster_uncovered_by_a_hand_is_learnt_at_once_but_a_ball_on_it_is_not():
    poster, roi = np.array((40, 95, 215), np.uint8), (0, 0, 80, 80)
    plain = np.empty((80, 80, 3), np.uint8)
    plain[:] = poster
    hand = _hand(plain.copy(), (40, 40))
    spot = (hand != plain).any(2)
    bg = _LocalBackground()
    for _ in range(20):                                          # the hand is there from the start
        bg.update(hand, 1.0, roi, [], poster, 4.0)
    assert bg.foreground(plain, 1.0, roi, poster, 4.0)[spot].all()
    bg.update(plain, 1.0, roi, [(35, 35, 45, 45)], poster, 4.0)  # it leaves; the ball may be in the middle
    left = bg.foreground(plain, 1.0, roi, poster, 4.0) > 0
    assert left[35:45, 35:45].all()                              # nothing is learnt where the ball may be
    left[35:45, 35:45] = False
    assert not left.any()
    bg.update(plain, 1.0, roi, [], poster, 4.0)
    ball = _ball(plain.copy(), (40, 40))
    bg.update(ball, 1.0, roi, [], poster, 4.0)
    assert bg.foreground(ball, 1.0, roi, poster, 4.0)[34:47, 34:47].mean() > 0.6


def test_the_shaken_edge_of_a_poster_and_single_pixels_are_not_learnt_at_once():
    poster, roi = np.array((40, 95, 215), np.uint8), (0, 0, 80, 80)
    clean = np.empty((80, 80, 3), np.uint8)
    clean[:] = WALL
    clean[:, 40:] = poster
    clean[20:60:8, 50:70:8] = (60, 90, 160)                      # dots on the poster
    bg = _LocalBackground()
    for _ in range(20):
        bg.update(clean, 1.0, roi, [], poster, 4.0)
    moved = clean.copy()
    moved[:, 39:] = poster                                       # one frame: a pixel further, and the dots drowned
    assert bg.foreground(moved, 1.0, roi, poster, 4.0).sum() == 80 + 5 * 3
    bg.update(moved, 1.0, roi, [], poster, 4.0)
    assert not bg.foreground(clean, 1.0, roi, poster, 4.0).any()


def test_the_ball_crosses_a_poster_that_a_hand_has_just_left():
    """Every frame is a measurement: what the hand covered is not taken for a part of the ball."""
    tr = BallTracker()
    for i in range(70):
        img = _wall()
        cv2.rectangle(img, (120, 60), (230, 150), (25, 95, 225), -1)
        if i < 40:
            _hand(img, (175, 120 + 5 * max(i - 25, 0)))          # stands before the poster, then moves away
        c = (30 + 3 * i, 120)
        _ball(img, c)
        det = tr.update(img, i / 60)
        assert det is not None and not det.predicted, i
        assert np.linalg.norm(det.px - c) < 3, i


def test_a_ball_not_found_yet_is_not_learnt_at_once():
    """It hangs on a poster of its own colour, comes out of it and is no candidate yet: it stays the difference."""
    tr, poster = BallTracker(), (30, 105, 230)
    for i in range(30):
        img = _wall()
        cv2.rectangle(img, (120, 60), (230, 120), poster, -1)
        c = (200, 116 + max(i - 23, 0))
        cv2.circle(img, c, int(R), poster, -1)
        assert tr.update(img, i / 60) is None, i
    assert np.abs(tr.bg.B[126:129, 200] - WALL).sum(1).max() < 0.2 * np.abs(np.subtract(poster, WALL)).sum()


@pytest.mark.parametrize("side", [-1, 1])
def test_a_hand_that_sticks_out_behind_the_ball_is_cut_off(side):
    """The blob of ball and hand is as large and as saturated as a ball may look, but too long: it is not refused
    as a whole, the ball is cut out of it, and no scrap of the hand is taken for the ball."""
    tr = BallTracker()
    i = _rest(tr)
    for k in range(10):
        img = _wall()
        cv2.ellipse(img, (100 + side * 12, 120), (12, 3), 0, 0, 360, WARM_SKIN, -1)          # a finger
        cv2.circle(img, (100 + side * 30, 120), 4, WARM_SKIN, -1)
        c = (100 + k, 120)
        _ball(img, c)
        det = tr.update(img, (i + k) / 60)
        assert det is not None and not det.predicted and np.linalg.norm(det.px - c) < 1.5, k


@pytest.mark.parametrize("dist, found", [(3, True), (30, False)])
def test_the_ball_is_cut_out_of_a_blob_only_where_it_is_expected(dist, found):
    """Something ball-coloured with a long pale tail comes into view as the resting ball goes away. Close to the
    ball's place it is the ball touched by a finger; elsewhere nothing says that it holds the ball."""
    tr = BallTracker()
    i = _rest(tr)
    img = _wall()
    cv2.ellipse(img, (100 + dist, 137), (2, 17), 0, 0, 360, WARM_SKIN, -1)
    _ball(img, (100 + dist, 120))
    c, = tr._candidates(img, None, 1.0)[2]
    assert not tr._suspicious(c, np.zeros(2), 0.0, 2 * tr.r)
    det = tr.update(img, i / 60)
    assert (det is not None) == found
    assert not found or np.linalg.norm(det.px - (100 + dist, 120)) < 1.5


@pytest.mark.parametrize("v, trunk, arm", [(3, 40, 18), (4, 40, 12), (4, 60, 12)])
def test_a_person_in_an_orange_shirt_who_walks_through_is_no_ball(v, trunk, arm):
    """No ball in view. Where a swinging arm covers wall that was learnt beside the shirt, the difference is as
    large and as orange as a ball."""
    tr, orange = BallTracker(), (30, 105, 230)
    for i in range(440 // v):
        img, x, s = _wall(), v * i - 60, 0.7 * np.sin(2.4 * np.pi * i / 60)
        cv2.rectangle(img, (x - trunk // 2, 90), (x + trunk // 2, 239), orange, -1)
        for k in (-1, 1):
            p = (int(x + 0.35 * k * trunk), 105)
            cv2.line(img, p, (int(p[0] + 70 * np.sin(k * s)), int(p[1] + 70 * np.cos(s))), orange, arm)
        assert tr.update(img, i / 60) is None, i


@pytest.mark.parametrize("v", [1, 2, 4])
def test_a_warm_hand_that_carries_the_ball_off_is_not_the_ball(v):
    """It comes, closes over the resting ball and goes on with it. Nothing is shown while the ball is hidden."""
    tr, hand = BallTracker(), (100, 150, 205)                    # saturation 130: skin in warm light
    for i in range(120):
        img = _wall()
        if i < 60:
            _ball(img, (160, 120))
        cv2.ellipse(img, (160 + v * (i - 60), 120), (16, 24), 20, 0, 360, hand, -1)
        det = tr.update(img, i / 60)
        assert i < 60 or det is None, i


@pytest.mark.parametrize("colour", [(235, 235, 235), (120, 120, 120), SKIN])
def test_a_poster_is_no_ball_after_something_pale_has_left_it(colour):
    """White paper, a hand or a grey sleeve stands before an orange poster while no ball is tracked, and leaves. The
    poster it uncovers is not the ball, and a ball that rolls in a second later is followed."""
    tr, rng, seen = BallTracker(), np.random.default_rng(3), 0
    for i in range(240):
        img = _wall()
        cv2.rectangle(img, (110, 90), (210, 145), (30, 105, 235), -1)
        y = 118 + 10 * max(i - 59, 0)
        if y < 280:
            cv2.ellipse(img, (160, y), (11, 15), 20, 0, 360, colour, -1)
        c = (20 + 2 * (i - 120), 205)
        if i >= 120:
            _ball(img, c)
        img = np.clip(img * (1 + rng.uniform(-0.1, 0.1)) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
        det = tr.update(img, i / 60)
        assert det is None or i >= 120 and np.linalg.norm(det.px - c) < 3, i
        seen += det is not None
    assert seen > 110


def test_a_line_that_touches_the_ball_is_cut_off_but_a_part_of_a_ball_is_kept():
    ball = np.zeros((60, 60), np.uint8)
    cv2.circle(ball, (30, 30), int(R), 1, -1)
    line = ball.copy()
    line[5:55, 29:31] = 1                                        # the outline of a poster
    cut = BallTracker._without_tails(line, 2 * R)
    assert np.argwhere(cut).mean(0) == pytest.approx((30, 30), abs=0.2)
    assert abs(int(cut.sum()) - int(ball.sum())) <= 0.1 * ball.sum()
    cv2.circle(ball, (27, 28), int(R) - 1, 0, -1)                # a crescent: nothing thick is left of it
    assert 10 < ball.sum() and np.array_equal(BallTracker._without_tails(ball, 2 * R), ball)


def test_the_ball_is_measured_at_the_edge_of_a_poster_when_the_picture_shakes():
    """The whole picture jumps by three pixels: a line along the poster's edge differs from the learnt background
    and hangs on the ball."""
    def scene(x, dy=0):
        img = _wall()
        cv2.rectangle(img, (120, 60), (230, 120), (20, 80, 250), -1)
        _ball(img, (x, 122), colour=(35, 125, 225))
        return cv2.warpAffine(img, np.float32([[1, 0, 0], [0, 1, dy]]), (320, 240), borderMode=cv2.BORDER_REPLICATE)
    tr = BallTracker()
    for i in range(60):
        det = tr.update(scene(60 + 2 * i), i / 60)
        assert det is not None and not det.predicted, i
    det = tr.update(scene(180, dy=3), 1.0)
    assert det is not None and not det.predicted and np.linalg.norm(det.px - (180, 125)) < 1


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
