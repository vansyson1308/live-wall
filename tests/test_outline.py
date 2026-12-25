"""Unit tests of the ball known by its outline (livewall/track/outline.py). Images are drawn here with OpenCV
primitives, not with the referee's renderer."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from livewall.track import make_tracker, outline
from livewall.track.ball import BallTracker, measure_component
from livewall.track.base import BaselineColorTracker
from livewall.track.outline import OutlineTracker, _Around, ball_outline, outlined, wall_radius

ORANGE = (30, 110, 245)       # BGR, saturated orange (a ball)
WALL = (185, 175, 175)
ARM = (100, 128, 175)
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


# ---------- the size on the wall and the outline ----------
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


def test_a_background_knows_what_it_has_learnt():
    bg, roi, on = _Around(), (10, 10, 50, 50), np.ones((40, 40), bool)
    img = _wall()
    assert not bg.knows(img, 1.0, roi, on)                       # nothing learnt yet
    bg.update(img, 1.0, roi, [])
    assert bg.knows(img, 1.0, roi, on) and bg.knows(np.uint8(img * 0.8), 0.8, roi, on)
    img[10:50, 10:30] = ORANGE
    assert not bg.knows(img, 1.0, roi, on)


# ---------- the tracker ----------
def _half_hidden(arm):
    """A ball at (150, 120) of which about 60 % shows; the rest is covered by `arm` (colour), or missing."""
    img = _ball(_wall(), (150, 120))
    img[80:160, 152:200] = arm
    return img


def test_a_ball_half_hidden_when_first_seen_is_found_with_the_known_radius():
    """The learnt model (`is_cut_disc`) cannot help: no ball was seen before."""
    known, learns, sticker = OutlineTracker(R), BallTracker(), OutlineTracker(R)
    for i in range(5):
        det = known.update(_half_hidden(ARM), i / 60)
        assert det is not None and np.linalg.norm(det.px - (150, 120)) < 3.5
        assert learns.update(_half_hidden(ARM), i / 60) is None
        assert sticker.update(_half_hidden(WALL), i / 60) is None      # nothing covers it: it is cut like that
    assert known.half.r == pytest.approx(R)                      # and nothing of its size is learnt from it


def test_a_ball_that_touches_a_poster_of_its_colour_when_first_seen_is_found_with_the_known_radius():
    """One blob, and no picture of the poster without the ball yet (S2 seed 12001)."""
    known, learns, rng = OutlineTracker(R), BallTracker(), np.random.default_rng(1)
    for i in range(6):
        img = _ball(cv2.rectangle(_wall(), (100, 126), (170, 170), (28, 100, 225), -1), (110, 120))
        img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
        det = known.update(img, i / 60)
        assert det is not None and np.linalg.norm(det.px - (110, 120)) < 1.5
        assert learns.update(img, i / 60) is None


def test_orange_things_are_no_partly_hidden_balls():
    """Static, about the ball's size: a bar with round ends, a half disc, a narrow poster, letters. For all of them
    something of another colour stands beside, as an arm would."""
    tr, rng = OutlineTracker(R), np.random.default_rng(0)
    img = _wall()
    img[60:180, 130:160] = (160, 90, 60)
    cv2.line(img, (30, 60), (60, 75), ORANGE, 14)
    cv2.ellipse(img, (60, 130), (7, 7), 30, 0, 180, ORANGE, -1)
    cv2.rectangle(img, (120, 100), (170, 113), ORANGE, -1)
    cv2.putText(img, "GO", (190, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, ORANGE, 4, cv2.LINE_AA)
    for i in range(20):
        noisy = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
        assert tr.update(noisy, i / 60) is None


def test_an_edge_that_our_light_makes_is_not_the_edge_of_the_ball():
    """The same picture: a half hidden ball in front of something green, and an edge where our green light begins."""
    img = _half_hidden(ARM)
    yy, xx = np.mgrid[:240, :320]
    d = np.hypot(xx - 150, yy - 120)
    light = (d > R + 0.5) & (d < 24) & (xx < 152)
    img[light] = (90, 235, 90)
    assert OutlineTracker(R).update(img, 0.0) is not None
    assert OutlineTracker(R).update(img, 0.0, np.uint8(light) * 255) is None


def test_half_a_circle_is_not_enough():
    """Clearly more than half of the edge must be seen: many things have a round end."""
    img = _ball(_wall(), (150, 120))
    img[80:160, 151:200] = ARM                                   # one column less than in `_half_hidden`
    assert OutlineTracker(R).update(img, 0.0) is None


def test_a_half_hidden_disc_of_another_size_is_not_the_ball():
    img = _ball(_wall(), (150, 120), r=1.3 * R)
    img[80:160, 153:200] = ARM
    assert OutlineTracker(R).update(img, 0.0) is None
    assert OutlineTracker(1.3 * R).update(img, 0.0) is not None


def test_a_half_hidden_ball_elsewhere_waits_until_the_live_track_is_over():
    """The ball that was followed is not seen for a moment; `BallTracker` still looks for it at its place."""
    tr = OutlineTracker(R)
    for i in range(8):
        assert tr.update(_ball(_wall(), (40, 120)), i / 60) is not None
    img = _ball(_wall(), (280, 120))
    img[80:160, 282:320] = ARM
    assert OutlineTracker(R).update(img, 0.0) is not None
    assert tr.update(img, 8 / 60) is None and tr.half is None


def test_what_stood_beside_a_half_hidden_ball_is_not_taken_for_it_when_it_is_covered():
    tr = OutlineTracker(R)
    for i in range(12):
        img = cv2.rectangle(_wall(), (122, 113), (130, 127), ORANGE, -1)
        if i >= 4:
            _ball(img, (150, 120))
            img[80:160, 152 if i == 4 else 138:200] = ARM
        det = tr.update(img, i / 60)
        assert (det is not None) == (i == 4)
    assert np.linalg.norm(tr.half.last.centre - (150, 120)) < 0.5 * R


def test_a_bar_that_came_while_a_ball_was_followed_is_known_too():
    """`BallTracker` knows the ball's size then and does not count the bar among the structures."""
    tr = OutlineTracker(R)
    for i in range(21):
        img = _wall()
        if i < 10:
            _ball(img, (40, 60))
        if i >= 3:
            cv2.line(img, (200, 120), (260, 120), ORANGE, int(2 * R))
        if i >= 18:                                              # an arm covers it but for its round end
            img[60:180, 190:257] = ARM
        assert (tr.update(img, i / 60) is not None) == (i < 10)


def test_an_outline_is_looked_at_once_when_the_thing_appears(monkeypatch):
    """What stands in the room for an hour must not get a chance in every noisy frame (nor cost time in it)."""
    tr, asked, look = OutlineTracker(R), [], outlined
    monkeypatch.setattr(outline, "outlined", lambda *a: asked.append(tr.now) or look(*a))
    for i in range(40):
        img = cv2.rectangle(_wall(), (100, 126), (170, 170), ORANGE, -1)
        tr.update(cv2.rectangle(img, (220, 30), (260, 90), ORANGE, -1) if i >= 20 else img, i / 60)
    assert set(asked) == {0.0, 20 / 60}


@pytest.mark.parametrize("speed", [0.1, 0.25, 0.5])
def test_a_ball_that_comes_out_slowly_from_behind_an_arm_is_found_while_a_part_is_hidden(speed):
    """It appears as a sliver, and is still the same blob in the frame in which enough of its edge is free."""
    tr, plain = OutlineTracker(R), BallTracker()
    for i in range(200):
        x = 144 + speed * i                                      # the edge of the arm; the ball is at 143 .. 157
        img = _ball(_wall(), (150, 120))
        img[80:160, int(x) + 1:200] = ARM
        img[80:160, int(x)] = (x % 1) * img[80:160, int(x)] + (1 - x % 1) * np.array(ARM)
        det = tr.update(img, i / 60)
        assert plain.update(img, i / 60) is None                 # it waits until nearly the whole disc is free
        if det is not None:
            break
    assert np.linalg.norm(det.px - (150, 120)) < 2 and 151 < x < 152


def test_noise_does_not_get_a_thing_looked_at_again_and_again(monkeypatch):
    """A static thing whose size flickers. An arm uncovers a half of it slowly, and later covers it and leaves again."""
    asked, look, rng, tr = [], outlined, np.random.default_rng(2), OutlineTracker(R)
    monkeypatch.setattr(outline, "outlined", lambda *a: asked.append(tr.now) or look(*a))
    for i in range(200):
        img = cv2.ellipse(_wall(), (150, 120), (7, 7), 0, 90, 270, ORANGE, -1)
        img[60:int(110 + max(0, 12 - i / 4, 10 - abs(i - 150) / 4)), 100:200] = ARM
        tr.update(np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8), i / 60)
    assert 3 <= len(asked) <= 10 and sum(a > 0.6 for a in asked) <= 2


def test_what_came_while_a_ball_was_followed_is_not_looked_at_later(monkeypatch):
    """Only what has just appeared, or was looked at then and has grown."""
    asked, tr = [], OutlineTracker(R)
    monkeypatch.setattr(outline, "outlined", lambda *a: asked.append(tr.now))
    for i in range(40):
        img = _ball(_wall(), (60, 60)) if i < 10 else _wall()
        img = _ball(img, (150, 120)) if i >= 5 else img
        img[80:160, 152:200] = ARM
        tr.update(img, i / 60)
    assert not asked and not tr.locked


def test_no_outline_is_looked_for_in_a_crowd(monkeypatch):
    """On a wall of nearly the ball's colour `BallTracker` alone takes a second for its many specks."""
    img, asked = _wall(), []
    monkeypatch.setattr(outline, "outlined", lambda *a: asked.append(1))
    for i in range(35):
        cv2.rectangle(img, (4 + 9 * i, 10), (7 + 9 * i, 30), ORANGE, -1)
    tr = OutlineTracker(R)
    assert tr.update(img, 0.0) is None and not asked and tr.around.B is None
    assert tr.update(_half_hidden(ARM), 1 / 60) is None and asked


def test_the_round_end_of_a_bar_was_there_before_the_arm_covered_the_rest():
    """An arm goes over a bar with round ends of the ball's radius. From one frame to the next only an end is
    left, as of a ball half hidden by the arm. Without the bar's past it cannot be told from one."""
    tr, late = OutlineTracker(R), OutlineTracker(R)
    bar = cv2.line(_wall(), (100, 120), (160, 120), ORANGE, int(2 * R))
    covered = bar.copy()
    covered[60:180, 90:158] = ARM
    for i in range(10):
        assert tr.update(bar if i < 6 else covered, i / 60) is None
    assert late.update(covered, 0.0) is not None


def _scene(i):
    """A ball that an arm half covers for 10 frames, then in the open, away for 20, held 1.9 times as large in front of
    the wall beside a disc of the size it has there, and thrown; an orange poster all the time."""
    img = cv2.rectangle(_wall(), (20, 150), (70, 200), (28, 100, 225), -1)
    if i < 25:
        _ball(img, (150, 120))
        if i < 10:
            img[80:160, 152 + i // 4:200] = ARM
    elif i >= 45:
        _ball(img, (240, 60))
        _ball(img, (120 + 5 * max(i - 65, 0), 100 + max(i - 65, 0) ** 2 // 6), r=1.9 * R)
    return np.clip(img + np.random.default_rng(i).normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def test_whatever_the_ball_tracker_shows_is_shown_unchanged():
    """The outline only adds frames in which it shows nothing, and leaves no trace in it."""
    plain, tr, added, shown = BallTracker(), OutlineTracker(R), [], 0
    for i in range(85):
        a, b = plain.update(_scene(i), i / 60), tr.update(_scene(i), i / 60)
        if a is None:
            added += [i] if b is not None else []
        else:
            shown += 1
            assert np.array_equal(a.px, b.px) and a.predicted == b.predicted and tr.half is None
        assert plain.r == tr.r and plain.sat_ball == tr.sat_ball and plain.locked == tr.locked
    assert added == list(range(8)) and shown > 50                # the ball is a disc again from frame 8 on


def test_a_ball_found_by_its_outline_is_followed_when_more_of_it_is_hidden():
    """And found again when it comes out from behind the arm (S3 seed 4000): by then its size and colour are known."""
    tr = OutlineTracker(R)
    for i, x in enumerate([152, 151, 150, 149, 148] + [120] * 20 + [148]):       # 60 % of it, 40 %, nothing, 40 %
        img = _ball(_wall(), (150, 120))
        img[80:160, x:200] = ARM
        det = tr.update(img, i / 60)
        assert (det is None) == (x == 120)
        assert det is None or np.linalg.norm(det.px - (150, 120)) < 0.75 * R


def test_a_ball_known_by_its_outline_does_not_get_the_size_of_the_last_ball():
    """The last one was held in front of the wall, 1.9 times as large."""
    tr = OutlineTracker(R)
    for i in range(30):
        tr.update(_ball(_wall(), (60 + i, 120), r=1.9 * R), i / 60)
    assert tr.r > 1.7 * R
    for i in range(30, 90):
        tr.update(_wall(), i / 60)
    img = _half_hidden(ARM)
    det = tr.update(img, 1.5)
    assert np.linalg.norm(det.px - (150, 120)) < 0.5 * R and tr.half.r == pytest.approx(R)


def test_an_outline_paler_than_a_ball_is_not_the_ball():
    """A fist in a sleeve, in warm light: saturated enough for a whole disc, not for an outline. And the ball that was
    here a moment ago says how saturated it is."""
    def covered(saturation):
        colour = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[12, saturation, 230]]]), cv2.COLOR_HSV2BGR)[0, 0])
        img = _ball(_wall(), (200, 120), colour=colour)
        img[90:150, 202:240] = (120, 60, 40)
        return img
    assert OutlineTracker(R).update(covered(165), 0.0) is None
    assert OutlineTracker(R).update(covered(192), 0.0) is not None
    for gone in (10, 30):                                        # frames since: the track still kept, or just its model
        tr = OutlineTracker(R)
        for i in range(20):
            assert tr.update(_ball(_wall(), (60, 120), colour=(5, 100, 245)), i / 60) is not None       # saturation 250
        for i in range(20, 20 + gone):
            tr.update(_wall(), i / 60)
        assert tr.locked == (gone == 10)
        assert tr.update(covered(192), (20 + gone) / 60) is None


def test_the_size_follows_the_place_when_the_radius_is_a_function():
    """Seen from the side, the near end of the wall is 1.9 times as large as the far one."""
    size = lambda xy: 5.0 + 0.02 * xy[0]
    for x in (40, 280):
        img = _ball(_wall(), (x, 120), r=size((x, 0)))
        img[80:160, x + 2:x + 50] = ARM
        found = OutlineTracker(size).update(img, 0.0)
        assert found is not None and np.linalg.norm(found.px - (x, 120)) < 0.5 * size((x, 0))
        assert OutlineTracker(size((320 - x, 0))).update(img, 0.0) is None                 # the size of the other end


def test_the_second_tracker_ends_when_it_would_not_know_the_ball_again():
    """It costs as much time as the first one."""
    tr = OutlineTracker(R)
    assert tr.update(_half_hidden(ARM), 0.0) is not None
    for i in range(1, 140):
        assert tr.update(_wall(), i / 60) is None
        assert (tr.half is None) == (i / 60 > tr.cut_keep_s)


def test_reset_forgets_the_ball_found_by_its_outline():
    tr = OutlineTracker(R)
    assert tr.update(_half_hidden(ARM), 0.0) is not None and tr.half is not None
    tr.reset()
    assert tr.half is None and tr.update(_wall(), 0.0) is None


# ---------- the size after a first view of only a part of the ball ----------
def _peep(img, at, hole):
    """`img` behind a hand with a gap of radius `hole` between its fingers, at `at`."""
    hand = cv2.circle(img.copy(), at, 24, ARM, -1)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    gap = np.hypot(xx - at[0] - 1, yy - at[1] - 1) <= hole
    hand[gap] = img[gap]
    return hand


@pytest.mark.parametrize("nearer", [0.9, 1.0, 1.35, 1.6])
def test_a_size_learnt_from_a_part_of_the_ball_yields_to_the_first_whole_view(nearer):
    """The ball between the fingers of a hand, then the hand opens (as S2 951081 and 930165, S3 962117). Without the
    radius on the wall the whole ball is too large for the track, for 25 frames. In front of the wall it looks larger."""
    known, learns = OutlineTracker(R), BallTracker()
    ball = _ball(_wall(), (150, 120), r=nearer * R)
    for i in range(30):
        img = _peep(ball, (150, 120), 4) if i < 4 else ball
        det, other = known.update(img, i / 60), learns.update(img, i / 60)
        assert det is not None and np.linalg.norm(det.px - (150, 120)) < 2
        assert (other is None) == (4 <= i < 29)
        assert known.part == (i < 4) and (i < 4) == (known.r < 0.6 * R)
    assert known.r == pytest.approx(nearer * R, rel=0.05)


@pytest.mark.parametrize("what, at, hole", [("mark", 150, 5), ("mark", 154, 3.5), ("bright side", 150, 5)])
def test_the_whole_ball_comes_before_a_small_thing_that_is_uncovered_with_it(what, at, hole):
    """The hand also covered a small orange mark beside the ball (whose middle or edge was seen); or the ball is lit from
    the side, and only its bright side was seen. Either is more like the part that was seen than the whole ball is."""
    if what == "mark":
        img = _ball(_ball(_wall(), (150, 120)), (166, 120), r=3)
    else:
        img = _ball(_ball(_wall(), (150, 120), colour=(67, 111, 200)), (151, 121), r=5.3, colour=(18, 89, 230))
    tr = OutlineTracker(R)
    for i in range(12):
        det = tr.update(_peep(img, (at, 120), hole if i < 4 else 24), i / 60)
        assert np.linalg.norm(det.px - (at if i < 4 else 150, 120)) < (2 if i < 4 else 0.5)
    assert tr.r == pytest.approx(R, rel=0.05)


@pytest.mark.parametrize("what", ["part", "too large a radius"])
def test_a_larger_round_thing_that_passes_is_not_the_whole_ball(what):
    """The whole ball covers the place where its part was seen. Until the hand opens its part is still there. The same if
    the radius on the wall is too large (a poor calibration): then the ball itself counts as a part."""
    tr, ball = OutlineTracker(R if what == "part" else 1.4 * R), _ball(_wall(), (150, 120))
    held = _peep(ball, (150, 120), 4) if what == "part" else ball
    for i in range(50):
        det = tr.update(_ball((held if i < 45 else ball).copy(), (9 * i, 140), r=1.5 * R), i / 60)
        assert det is not None and np.linalg.norm(det.px - (150, 120)) < 2
        assert tr.part == (i < 45 or what != "part")


def test_a_ball_let_go_from_a_hand_is_followed_beside_the_place_of_its_part():
    """The hand opens and the ball is a radius and a half further on: nothing else explains the track."""
    tr = OutlineTracker(R)
    for i in range(12):
        c = (150 + 11 * max(i - 3, 0), 120)
        det = tr.update(_peep(_ball(_wall(), c), c, 4) if i < 4 else _ball(_wall(), c), i / 60)
        assert det is not None and np.linalg.norm(det.px - c) < 2


def test_a_thing_larger_than_any_ball_is_not_the_whole_ball():
    """A basketball is carried in front of the hand that holds the ball. The ball comes back elsewhere."""
    ball, tr = _ball(_wall(), (60, 120)), OutlineTracker(R)
    big = _ball(_wall(), (70, 125), r=tr.radius_range[1] + 5)
    for i in range(50):
        det = tr.update(_peep(ball, (60, 120), 4) if i < 8 else big if i < 20 else _ball(big.copy(), (260, 60)), i / 60)
        assert (det is None) == (i in range(8, 20)) and tr.r < 1.1 * R
    assert np.linalg.norm(det.px - (260, 60)) < 2


def test_a_part_is_still_known_as_a_part_after_the_track_is_lost():
    """The hand closes until the track is dropped, half of the gap opens (the cut disc of the last track), then all."""
    ball, tr = _ball(_wall(), (150, 120)), OutlineTracker(R)
    gap = _peep(ball, (150, 120), 4)
    half = gap.copy()
    half[:, 152:175] = _peep(ball, (150, 120), 0)[:, 152:175]
    for i in range(50):
        det = tr.update(gap if i < 4 else _peep(ball, (150, 120), 0) if i < 34 else half if i < 38 else ball, i / 60)
        assert (det is None) == (4 <= i < 34) and tr.part == (i < 28 or 34 <= i < 38)
    assert tr.r == pytest.approx(R, rel=0.05)


def test_what_stood_beside_the_part_is_not_the_whole_ball():
    """The part is covered: an orange disc that has been beside it for a while does not take over the live track."""
    disc, tr = _ball(_wall(), (190, 120), colour=(40, 115, 235)), OutlineTracker(R)
    frames = [_peep(_ball(disc, (150, 120)), (150, 120), 4)] * 10 + [cv2.circle(disc.copy(), (150, 120), 24, ARM, -1)] * 5
    shown = [tr.update(img, i / 60) for i, img in enumerate(frames)]
    assert all(np.linalg.norm(d.px - (150, 120)) < 2 for d in shown[:10]) and shown[10:] == [None] * 5


def test_the_whole_ball_is_found_elsewhere_as_soon_as_the_part_is_lost():
    """The hand closes again and the ball appears in another place: within the time a live track lasts, not four times
    that."""
    ball, tr = _ball(_wall(), (60, 120)), OutlineTracker(R)
    frames = [_peep(ball, (60, 120), 4)] * 4 + [_wall()] * 2 + [_ball(_wall(), (260, 120), r=1.3 * R)] * 24
    shown = [tr.update(img, i / 60) for i, img in enumerate(frames)]
    found = next(i for i in range(6, 30) if shown[i] is not None and shown[i].px[0] > 200)
    assert 4 + tr.max_coast - 1 <= found <= 4 + tr.max_coast and tr.r == pytest.approx(1.3 * R, rel=0.05)


def _alike(frames):
    """Is the same shown with the radius on the wall and without it, and the same learnt?"""
    known, learns = OutlineTracker(R), BallTracker()
    for i, img in enumerate(frames):
        a, b = known.update(img, i / 60), learns.update(img, i / 60)
        if (a is None) != (b is None) or a is not None and not np.array_equal(a.px, b.px) or known.r != learns.r:
            return False
    return known.part


def test_until_a_whole_view_a_small_thing_is_followed_as_before():
    """The radius on the wall widens no gate and shows no prediction longer: a small orange dot, or a scrap of noise in a
    poster, must not lead from one such thing to the next."""
    rng, dot, frames = np.random.default_rng(3), (40, 60), []
    for i in range(40):
        img = _ball(_wall(), (60 + 4 * i, 120), r=3.5)
        if i >= 20:
            img = _ball(_ball(_wall(), dot, r=3.5), (150 + 25 * (i % 2), 100), r=3)
        frames.append(np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8))
    assert _alike(frames)


@pytest.mark.parametrize("what", ["fist", "stripe", "square", "egg"])
def test_what_is_no_whole_ball_does_not_set_the_size(what):
    """After a part of the ball: a fist in warm light closes there, or the edge of something orange comes there."""
    fist = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[12, 160, 225]]]), cv2.COLOR_HSV2BGR)[0, 0])
    other = {"fist": _ball(_wall(), (151, 121), r=1.3 * R, colour=fist),
             "stripe": cv2.line(_wall(), (120, 121), (180, 121), ORANGE, 14),
             "square": cv2.rectangle(_wall(), (143, 113), (158, 128), ORANGE, -1),
             "egg": cv2.ellipse(_wall(), (151, 121), (11, 8), 0, 0, 360, ORANGE, -1)}[what]
    part = _peep(_ball(_wall(), (150, 120)), (150, 120), 4)
    assert _alike([part] * 4 + [other] * 12)


def test_only_a_view_in_the_open_sets_the_size():
    """Not what differs from a poster (`sub`), what an arm cuts (`cut`), or what lies partly in our own light (`lit`)."""
    tr = OutlineTracker(R)
    tr.update(_peep(_ball(_wall(), (150, 120)), (150, 120), 4), 0.0)
    disc = cv2.circle(np.zeros((21, 21), np.uint8), (10, 10), 9, 1, -1)
    c = measure_component(disc, 140, 110, np.full((21, 21), 230, np.uint8))
    assert tr.part and tr._tells_size(c)
    for seen in ({"sub": True}, {"cut": True}, {"lit": 0.2}):
        assert not tr._tells_size(replace(c, **seen))


def test_a_part_is_told_by_the_radius_at_its_place():
    """Seen from the side: the same view is the whole ball at the far end of the wall and half of it at the near end."""
    size = lambda xy: 4.5 + 0.02 * xy[0]
    for x, part in ((20, False), (280, True)):
        tr = OutlineTracker(size)
        assert tr.update(_ball(_wall(), (x, 120), r=4.9), 0.0) is not None
        assert tr.part == part and tr.r == pytest.approx(4.8, abs=0.3)


def test_make_tracker_gives_the_size_only_to_the_tracker_that_uses_it():
    size = wall_radius(np.diag([200.0, -200.0, 1.0]), 0.033)
    assert make_tracker("baseline", size).wall_r((10, 10)) == pytest.approx(6.6)
    assert type(make_tracker("baseline")) is BallTracker
    assert isinstance(make_tracker("baseline_color", size), BaselineColorTracker)
