"""A background of the ball's colour (livewall/track/ball.py: `_unsuitable`): if it is everywhere in the picture the
tracker says so and shows nothing. A room with a plain part is always looked at. The work of a frame has a limit too.
Work is counted here, never timed. The pictures are drawn in this file."""
import cv2
import numpy as np
import pytest

from livewall import app, hardware
from livewall.geometry import WallCamera, make_wall_camera
from livewall.track import BallTracker, ball, make_tracker
from livewall.track.base import Detection

W, H, R = 640, 360, 7.0
SIZE = W * H
ORANGE = (30, 110, 245)


def _wall():
    return np.full((H, W, 3), (185, 175, 175), np.uint8)


def _ball(img, c):
    return cv2.circle(img, (round(c[0] * 16), round(c[1] * 16)), round(R * 16), ORANGE, -1, cv2.LINE_AA, 4)


def _wood(saturation, seed=0):
    """Light wood: long grain that moves the saturation about its mean. The tracker's box begins at 120."""
    grain = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, (H, W)).astype(np.float32), (0, 0), 9, sigmaY=1)
    s = np.clip(saturation + 6 * grain / grain.std(), 0, 255)
    return cv2.cvtColor(np.uint8(np.dstack([np.full_like(s, 14), s, np.full_like(s, 205)])), cv2.COLOR_HSV2BGR)


def _spots(colour=ORANGE, side=12):
    """Squares of 12 x 12 px (or side) in rows, none near the middle row where the ball goes. None looks like a ball."""
    img, d, n = _wall(), side + 6, 0
    for y in range(6, H - side, d):
        for x in range(6, W - side, d if abs(y - H // 2) > 40 else W):
            img[y:y + side, x:x + side], n = colour, n + 1
    return img, n


def _frames(n):
    """n wooden frames, each inside the last. A box round one of them is nearly as large as the picture."""
    img = _wall()
    for d in range(4, 4 + 8 * n, 8):
        cv2.rectangle(img, (d, d), (W - 1 - d, H - 1 - d), ORANGE, 3)
    return img


def _track(picture, n=12, tr=None, t0=0, shown=lambda i: True):
    """The tracker over n frames of a ball that goes 6 px a frame to the right: (tracker, its answers, true places)."""
    tr, at = tr or make_tracker("baseline", R), [(200 + 6 * i, H / 2) for i in range(t0, t0 + n)]
    return tr, [tr.update(_ball(picture.copy(), c) if shown(i) else picture.copy(), (t0 + i) / 60)
                for i, c in enumerate(at)], at


@pytest.fixture
def counted(monkeypatch):
    """How many things are measured, how many distances between two of them, how many pixels their backgrounds have."""
    n = dict(measured=0, distances=0, learnt=0)

    def count(owner, name, what, amount=lambda a: 1):
        f = getattr(owner, name)

        def g(*a, **k):
            n[what] += amount(a)
            return f(*a, **k)
        monkeypatch.setattr(owner, name, g)
    count(ball, "measure_component", "measured")
    count(np.linalg, "norm", "distances")
    count(ball._LocalBackground, "update", "learnt", lambda a: (a[3][2] - a[3][0]) * (a[3][3] - a[3][1]))
    return n


@pytest.mark.parametrize("saturation", [119, 121, 126, 145])
def test_a_wooden_wall_is_refused_before_anything_on_it_is_measured(counted, saturation):
    """Hundreds of flecks, one net of them, or one wall of the ball's colour."""
    tr, seen, _ = _track(_wood(saturation), n=4)
    assert seen == [None] * 4 and tr.refused == ball.WALL_REFUSED
    assert not any(counted.values())


@pytest.mark.parametrize("side", [12, 4])
def test_hundreds_of_things_cost_work_for_each_and_not_for_each_pair(counted, side):
    """They leave the ball a plain place: it is found among them, although each is a little elsewhere in each frame."""
    img, n = _spots(side=side)
    tr = make_tracker("baseline", R)
    for i in range(8):
        counted.update(dict.fromkeys(counted, 0))
        c = np.array((300 + 6 * i, H / 2))
        d = tr.update(_ball(np.roll(img, i % 3, 1), c), i / 60)
        assert np.linalg.norm(d.px - c) < 0.5 and not d.predicted and counted["measured"] > n > 500
        assert counted["measured"] < 3 * n and counted["distances"] < 10 * n and counted["learnt"] < n * 48 ** 2


def test_the_work_of_a_frame_has_a_limit(counted):
    """Eight pictures of boxes: up to there the ball is found, beyond it nothing is measured. And 4608 small things."""
    tr, seen, at = _track(_frames(12))
    assert tr.refused is None and all(np.linalg.norm(d.px - c) < 0.5 and not d.predicted for d, c in zip(seen, at))
    counted.update(dict.fromkeys(counted, 0))
    tr, seen, _ = _track(_frames(14))
    assert tr.refused == ball.WALL_REFUSED and seen == [None] * len(seen) and not any(counted.values())
    empty, one = np.zeros((H, W), np.uint8), np.ones(4609)
    assert not BallTracker._unsuitable(empty, 0 * one[1:], one[1:], one[1:])
    assert BallTracker._unsuitable(empty, 0 * one, one, one)
    dust = np.full((720, 1280, 3), 180, np.uint8)                        # 6400 flecks of 4 x 4 px on a part of a wall
    for y in range(500):
        dust[y, :, :] = np.where((np.arange(1280)[:, None] % 10 < 4) & (y % 10 < 4), ORANGE, 180)
    tr = make_tracker("baseline", R)
    assert tr.update(dust, 0.0) is None and tr.refused and not any(counted.values())


ROOMS = {                     # boxes (x0, y0, x1, y1) in a picture of 640 x 360, and how thick their lines are (-1: full)
    "a poster": [(20, 200, 620, 350, -1)], "a floor": [(0, 200, W, H, -1)], "a frame": [(40, 40, 600, 320, 9)],
    "four posters": [(x, y, x + 280, y + 120, -1) for x in (10, 340) for y in (10, 220)],
    "a floor and a door": [(0, 316, W, H, -1), (0, 0, 80, H, -1)],
    "a beam and a post": [(0, 0, W, 18, -1), (596, 0, W, H, -1)],
    "a frame at the edge of the picture": [(0, 0, W - 1, H - 1, 18)],
    "a frame at the edge and one inside it": [(0, 0, W - 1, H - 1, 18), (40, 40, 600, 320, 9)]}


@pytest.mark.parametrize("room", [*ROOMS, "garlands", "light wood below", "a white board on light wood", "pale spots",
                                  "a cupboard, and small lights everywhere"])
def test_larger_things_of_its_colour_do_not_cost_the_ball(room):
    """The wall is plain. Whatever stands or hangs before it, and however far it reaches, the ball is found."""
    img = _spots((108, 150, 215))[0] if room == "pale spots" else _wall()
    for x0, y0, x1, y1, line in ROOMS.get(room, []):
        cv2.rectangle(img, (x0, y0), (x1, y1), (35, 115, 235), line)
    if room == "garlands":                                               # from corner to corner, above and below the ball
        for y0, y1 in ((2, 150), (212, 356)):
            cv2.line(img, (0, y0), (W, y1), (35, 115, 235), 5)
    if room == "a cupboard, and small lights everywhere":
        ys, xs = np.mgrid[:H, :W]
        img[(ys % 20 < 4) & (xs % 20 < 4) & (abs(ys - H / 2) > 15)] = img[200:, 480:] = ORANGE
    if room == "light wood below":                                       # which is refused as the whole wall
        img[210:] = _wood(121)[210:]
    if room == "a white board on light wood":                            # 30 % of the picture is plain
        img = _wood(121)
        img[81:279, 144:496] = _wall()[81:279, 144:496]
    tr, seen, at = _track(img)
    assert tr.refused is None and all(np.linalg.norm(d.px - c) < 0.6 and not d.predicted for d, c in zip(seen, at))


@pytest.mark.parametrize("width, height", [(640, 360), (640, 480), (960, 540), (1280, 720), (1920, 1080)])
@pytest.mark.parametrize("coloured, refused", [(0.80, False), (0.90, True)])
def test_the_same_wall_gets_the_same_answer_from_every_camera(width, height, coloured, refused):
    """Stripes of the ball's colour in the left part of the picture, 24 to its size: how much is plain decides."""
    m, x, period = np.zeros((height, width), np.uint8), np.arange(width), (width * height) ** 0.5 / 24
    m[:, (x < coloured * width) & (x % period < period / 2)] = 255
    n = np.array([1])
    assert BallTracker._unsuitable(m, width * n, height * n, (m > 0).sum() * n) == refused


def test_nothing_from_before_a_refusal_is_shown_after_it():
    """A ball that is not seen for a frame is predicted. After a refusal it is not, not even in a plain picture again."""
    plain, wood = _wall(), _wood(121)
    for refused, shown in ((0, 1), (1, 0), (3, 0)):
        tr, seen, _ = _track(plain)
        assert seen[-1] is not None
        for i in range(12, 12 + refused):
            assert tr.update(wood, i / 60) is None and tr.refused
        after = [tr.update(plain, i / 60) for i in range(12 + refused, 24)]
        assert [d is not None for d in after[:1]] == [bool(shown)] and tr.refused is None
        assert refused == 0 or not any(after)


@pytest.mark.parametrize("frames", [1, 10, 40])
def test_the_ball_is_back_with_the_first_plain_picture(frames):
    tr, _, _ = _track(_wall())
    for i in range(12, 12 + frames):
        assert tr.update(_ball(_wood(121), (200 + 6 * i, H / 2)), i / 60) is None
    _, seen, at = _track(_wall(), tr=tr, n=5, t0=12 + frames)
    assert all(np.linalg.norm(d.px - c) < 0.5 and not d.predicted for d, c in zip(seen, at))


def test_a_still_thing_is_not_the_ball_after_a_refusal():
    """A streak is the ball if a ball lay behind it in the frame before: before the refusal is too long ago."""
    ball_there, cap = _ball(_wall(), (300, 180)), _wall()
    cv2.line(cap, (313, 180), (335, 180), ORANGE, 12)                    # a pen beside the place where the ball was
    for frames in (1, 2, 5):
        tr = make_tracker("baseline", R)
        assert all(tr.update(ball_there, i / 60) is not None for i in range(12))
        assert all(tr.update(_wood(121), i / 60) is None for i in range(12, 12 + frames))
        assert [tr.update(cap, i / 60) for i in range(12 + frames, 30)] == [None] * (18 - frames)


def test_one_bad_frame_costs_that_frame_and_not_the_evening():
    """A flash, or somebody in orange before the camera. The room is as good as before, so the ball is there again."""
    room = _spots()[0]
    tr, seen, _ = _track(room)
    assert None not in seen and tr.update(_wood(140), 12 / 60) is None and tr.refused
    tr, seen, at = _track(room, tr=tr, n=20, t0=13)
    assert tr.refused is None and all(np.linalg.norm(d.px - c) < 0.5 and not d.predicted for d, c in zip(seen, at))


def test_a_frame_that_is_not_looked_at_is_not_a_refusal():
    tr = make_tracker("baseline", R)
    for t, lit in ((float("nan"), None), (1.0, np.zeros((5, 5), np.uint8))):
        assert tr.update(_wood(140), 0.0) is None and tr.refused
        with pytest.warns(UserWarning):
            assert tr.update(_wood(140), t, lit) is None and tr.refused is None


def test_the_follower_of_a_half_hidden_ball_ends_with_a_refusal():
    half = _ball(_wall(), (300, 180))
    half[140:220, 302:350] = (100, 128, 175)                             # an arm over a part of it
    tr = make_tracker("baseline", R)
    assert tr.update(half, 0.0) is not None and tr.half is not None
    assert tr.update(_wood(121), 1 / 60) is None and tr.half is None
    assert [tr.update(_wall(), i / 60) for i in range(2, 9)] == [None] * 7


# ---------------------------------------------------------------- what the app makes of it
class _Told:
    """A tracker that sees a rolling "ball", "coasts", sees "none", or refuses the "wall"."""
    refused, lo, hi = None, np.array((0, 120, 60), np.uint8), np.array((25, 255, 255), np.uint8)

    def __init__(self, script):
        self.script, self.i = script, -1

    def update(self, image, t, proj_mask=None):
        self.i += 1
        does = self.script[self.i]
        self.refused = ball.WALL_REFUSED if does == "wall" else None
        px = np.array([300.0 + 4 * self.i, 270.0])
        return Detection(px, conf=1.0, predicted=does == "coasts") if does in ("ball", "coasts") else None


def _renderer(monkeypatch, script):
    monkeypatch.setitem(app.REGISTRY, "told", lambda: _Told(script))
    cam = make_wall_camera()
    corners = np.float32([[0, 0], [app.PROJ_W, 0], [app.PROJ_W, app.PROJ_H], [0, app.PROJ_H]])
    H_proj = cv2.getPerspectiveTransform(corners, np.float32(cam.to_img([[0.2, 2.1], [3.8, 2.1], [3.8, 0.1], [0.2, 0.1]])))
    return app.ProjectorRenderer(H_proj, cam, tracker="told")


GREY = np.full((540, 960, 3), 90, np.uint8)


def _rings(monkeypatch, script, frame=lambda i: GREY):
    """For each frame: is there a ring, why not, and the status."""
    r, lit, why, status = _renderer(monkeypatch, script), [], [], []
    for i in range(len(script)):
        lit.append(bool(r.render(i / 60, frame(i)).any()))
        why.append(r.reason)
        status.append(r.status)
    return lit, why, status


def test_the_ring_goes_out_with_the_refusal_and_stays_out(monkeypatch):
    """The predictor could go on for 50 ms: that is for a ball which is not seen for a frame or two."""
    lit, why, _ = _rings(monkeypatch, ["ball"] * 20 + ["none"] * 2 + ["ball"] * 5)
    assert all(lit[5:])
    lit, why, _ = _rings(monkeypatch, ["ball"] * 20 + ["wall"] + ["none"] * 6)
    assert all(lit[5:20]) and not any(lit[20:])
    assert why[20] == ball.WALL_REFUSED and why[21] == "no ball in the camera image"
    for n, back in ((1, 0), (3, 1)):                     # after 50 ms without a position the predictor starts anew
        lit, _, _ = _rings(monkeypatch, ["ball"] * 20 + ["wall"] * n + ["ball"] * 10)
        assert not any(lit[20:20 + n + back]) and all(lit[20 + n + back:])


def test_the_ring_goes_out_when_the_ball_is_in_front_of_its_own_colour(monkeypatch):
    """The ball is seen, but not believed: a prediction from before is no better, from the first such frame on."""
    board = GREY.copy()
    board[170:370, 380:] = ORANGE
    lit, why, status = _rings(monkeypatch, ["ball"] * 30, lambda i: board)
    first = status.index("no ball")
    assert all(lit[5:first]) and first > 15 and not any(lit[first:])
    assert all("too much of the ball's colour here" in w for w in why[first:])
    lit, why, _ = _rings(monkeypatch, ["ball"] * (first + 1) + ["coasts"] * 5, lambda i: board)
    assert not any(lit[first:]) and all(why[first:])


def test_the_position_log_and_the_summary_say_why(monkeypatch, tmp_path):
    """In the columns that are there: status "no ball", and the reason for no marker."""
    r, log = _renderer(monkeypatch, ["ball"] * 5 + ["wall"] * 2), hardware.PositionLog(tmp_path / "a.csv", 60, "given", "r")
    for i in range(7):
        r.render(i / 60, GREY)
        log.add(i / 60, r)
    log.close()
    rows = [dict(zip(hardware.LOG_COLUMNS, x.split(","))) for x in (tmp_path / "a.csv").read_text().splitlines()[1:]]
    assert [x["status"] for x in rows] == ["ball"] * 5 + ["no ball"] * 2
    assert [x["no_marker_reason"] for x in rows[5:]] == [ball.WALL_REFUSED.replace(",", ";")] * 2
    assert not any(x["measured_x_m"] or x["marker_x_m"] for x in rows[5:])


def test_the_screen_demo_says_why_in_the_picture_and_at_the_end():
    wall = WallCamera(W, H, 4.0, 2.25, np.array([[160.0, 0, 0], [0, -160.0, 360], [0, 0, 1]]))
    clip = [(i / 60, _ball(_wall() if i < 6 else _wood(121), (200 + 6 * i, H / 2))) for i in range(10)]
    res = app.run(clip, max_frames=10, wall=wall)
    assert res["n_shown"] == 6 and res["refused"] == {ball.WALL_REFUSED: 4}
    pipe = app.Pipeline(wall)
    pipe.step(0.0, clip[-1][1])
    assert pipe.status == "no ball: too much in the picture has the ball's colour"
