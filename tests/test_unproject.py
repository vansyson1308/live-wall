"""Unit tests of the projection model (livewall/track/unproject.py) and of the tracker reading the
real ball under its own projected light. Images are drawn here with OpenCV primitives (not with the
referee's renderer); the light is composited two ways (alpha blend, additive) to show the model is
not tied to one of them."""
import cv2
import numpy as np
import pytest

from livewall.kinematics import LiveKinematics
from livewall.track.ball import BallTracker, Candidate
from livewall.track.unproject import ProjectionModel, depth_levels, robust_line

ORANGE = np.array((30, 110, 245), np.float32)     # BGR ball
LIGHT = np.array((40, 120, 250), np.float32)      # BGR of the projector's graphics (ball-like)
R = 7.0
H, W = 200, 320


def _wall(seed=0):
    """Textured wall: smooth shading plus a few flat patches (posters, notes)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = 170 + 25 * np.sin(xx / 37.0) * np.cos(yy / 29.0)
    img = np.repeat(base[..., None], 3, 2)
    rng = np.random.default_rng(seed)
    for _ in range(6):
        x0, y0 = int(rng.integers(0, W - 40)), int(rng.integers(0, H - 30))
        img[y0:y0 + 25, x0:x0 + 35] = (rng.uniform(90, 220), rng.uniform(90, 200), rng.uniform(40, 120))
    return img


def _ball(img, c, r=R, colour=ORANGE):
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(np.float32)
    k = np.clip(1.15 - 0.45 * np.hypot(xx - c[0] + 0.3 * r, yy - c[1] + 0.3 * r) / r, 0.6, 1.15)
    m = np.hypot(xx - c[0], yy - c[1]) <= r
    img[m] = np.clip(colour[None, :] * k[m][:, None], 0, 255)
    return img


def _light(centres, r):
    """Projected light coverage in [0, 1] (anti-aliased discs) and the mask the system knows: where
    it drew, widened by 2 px for misalignment."""
    a = np.zeros((H, W), np.uint8)
    for c in centres:
        cv2.circle(a, (int(round(c[0] * 16)), int(round(c[1] * 16))), int(round(r * 16)), 255, -1,
                   cv2.LINE_AA, 4)
    alpha = a.astype(np.float32) / 255.0
    mask = cv2.dilate((alpha > 0.02).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    return alpha, mask


def _project(scene, alpha, mode="blend", strength=0.85):
    if mode == "blend":
        out = scene * (1 - strength * alpha[..., None]) + LIGHT * strength * alpha[..., None]
    else:   # a real projector adds light to a matte wall: brighter in proportion to the albedo
        out = scene * (1 + 1.2 * alpha[..., None] * LIGHT / 255.0)
    return out


def _camera(img, rng, noise=3.0, gain=1.0):
    return np.clip(img * gain + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)


def _vb(i):
    """A virtual ball the projector draws, bouncing around the wall."""
    x = 40 + (7 * i) % 240
    y = 40 + (5 * i) % 120
    return (x, y)


# ---------- helpers ----------
def test_depth_levels_measure_distance_to_the_mask_edge():
    m = np.zeros((60, 80), np.uint8)
    cv2.circle(m, (40, 30), 10, 255, -1)
    lev = depth_levels(m, 6)
    assert lev[30, 40] == 6 and lev[30, 30] == 1 and lev[0, 0] == 0
    assert set(np.unique(lev[m > 0])) == set(range(1, 7))
    # the image border is not the mask edge: a mask touching it stays deep there
    e = np.zeros((60, 80), np.uint8)
    e[:, :20] = 255
    assert depth_levels(e, 6)[30, 0] == 6


def test_robust_line_ignores_outliers_and_counts_repeated_pixels_once():
    rng = np.random.default_rng(0)
    x = rng.uniform(100, 220, 400)
    y = 0.15 * x + 200 + rng.normal(0, 2, 400)
    y[:120] = rng.uniform(0, 255, 120)                     # 30% outliers (stale wall, a hand)
    q, p, s, xm, sxx, n = robust_line(x, y)
    assert q == pytest.approx(0.15, abs=0.02) and p == pytest.approx(200, abs=4) and s < 3.5
    groups = np.arange(400) % 50                           # 400 samples of only 50 pixels
    *_, sxx_g, n_g = robust_line(x, y, groups=groups)
    assert n_g == 50 and n > 200 and sxx_g < sxx


# ---------- the projection model ----------
def _learn(model, mode, frames=30, seed=0):
    rng = np.random.default_rng(seed)
    wall = _wall(seed)
    for i in range(frames):
        alpha, mask = _light([_vb(i), (200, 150), (206, 150), (212, 150)], 6)
        model.observe(_camera(_project(wall, alpha, mode), rng), 1.0, mask)
    return wall, rng


@pytest.mark.parametrize("mode", ["blend", "add"])
def test_model_learns_the_light_and_its_dark_rim(mode):
    pm = ProjectionModel()
    _learn(pm, mode)
    assert pm.ready
    assert pm.dark_levels == {1, 2}                        # the mask is 2 px wider than the light
    assert pm.full_levels and min(pm.full_levels) >= 3


def test_not_ready_without_samples():
    pm = ProjectionModel()
    img = _camera(_wall(), np.random.default_rng(0))
    assert pm.ball_residual(img, 1.0, np.zeros((H, W), np.uint8), ORANGE) is None


@pytest.mark.parametrize("mode", ["blend", "add"])
def test_our_light_over_the_wall_is_explained_and_the_ball_under_it_is_not(mode):
    pm = ProjectionModel()
    wall, rng = _learn(pm, mode)
    c = (120, 100)
    alpha, mask = _light([c, (126, 100), _vb(40)], 6)
    alone = _camera(_project(wall, alpha, mode), rng)
    ball, _ = pm.ball_residual(alone, 1.0, mask, ORANGE)
    assert ball.sum() == 0                                  # nothing to claim: just our light
    scene = _ball(wall.copy(), c)
    with_ball = _camera(_project(scene, alpha, mode), rng)
    ball, _ = pm.ball_residual(with_ball, 1.0, mask, ORANGE)
    core = np.zeros((H, W), np.uint8)
    cv2.circle(core, c, int(R) - 1, 1, -1)
    # the decision is taken on 3x3 means, so a claim may reach one pixel past the ball's
    # anti-aliased rim (R + 1), but no further
    disc = np.zeros((H, W), np.uint8)
    cv2.circle(disc, c, int(R) + 2, 1, -1)
    assert ball[core > 0].mean() > 0.6                      # the real ball under our light
    assert ball[disc == 0].sum() == 0                       # and nothing else


def test_a_ghost_where_the_ball_used_to_be_is_not_claimed():
    """The wall memory still holds the ball where it rested; when our light covers that spot after
    the ball left, nothing there can be told from the ball's colour: nothing is claimed."""
    pm = ProjectionModel()
    wall, rng = _learn(pm, "blend")
    c = (120, 100)
    pm.observe(_camera(_ball(wall.copy(), c), rng), 1.0, np.zeros((H, W), np.uint8))
    alpha, mask = _light([c], 6)
    img = _camera(_project(wall, alpha), rng)
    looks = BallTracker(ball_radius_px=R)._looks_like_ball
    ball, _ = pm.ball_residual(img, 1.0, mask, ORANGE, looks_like_ball=looks)
    assert ball.sum() == 0


def test_an_unknown_wall_colour_is_not_claimed():
    """Fitted only over a narrow range of wall colours, the model cannot predict our light over a
    very different one: it does not claim the ball there (rule 7) rather than guess."""
    pm = ProjectionModel()
    rng = np.random.default_rng(3)
    flat = np.full((H, W, 3), 180, np.float32)
    for i in range(30):
        alpha, mask = _light([_vb(i)], 6)
        pm.observe(_camera(_project(flat, alpha), rng), 1.0, mask)
    assert pm.ready
    dark = flat.copy()
    dark[80:120, 100:140] = (70, 60, 40)                    # a dark poster the light never crossed
    pm.observe(_camera(dark, rng), 1.0, np.zeros((H, W), np.uint8))
    alpha, mask = _light([(120, 100)], 6)
    img = _camera(_project(_ball(dark.copy(), (120, 100), colour=ORANGE * 0.7), alpha), rng)
    ball, _ = pm.ball_residual(img, 1.0, mask, ORANGE)
    assert ball.sum() == 0


# ---------- the tracker under its own projection ----------
def _closed_loop(tracker, path, mode="blend", latency=3, n=60, seed=0):
    """The projector draws the tracker's own shown positions `latency` frames late (a trail) and a
    virtual ball; the camera sees the light over the scene."""
    rng = np.random.default_rng(seed)
    wall = _wall(seed)
    shown, out = {}, []
    for i in range(n):
        c = path(i)
        trail = [shown[k] for k in range(i - latency - 8, i - latency + 1) if shown.get(k) is not None]
        alpha, mask = _light(trail + [_vb(i)], 4) if trail else _light([_vb(i)], 6)
        scene = _ball(wall.copy(), c)
        img = _camera(_project(scene, alpha, mode), rng, gain=1 + 0.03 * np.sin(i / 9))
        det = tracker.update(img, i / 60, mask)
        shown[i] = None if det is None else det.px.copy()
        out.append((c, det, mask))
    return out


@pytest.mark.parametrize("mode", ["blend", "add"])
def test_ball_resting_under_its_own_trail_stays_tracked(mode):
    """A ball released from rest sits under the trail of the positions shown a few frames earlier
    (as at the start of a free fall). Blanking our own light would lose it; here every frame shows it."""
    tr = BallTracker(ball_radius_px=R)
    out = _closed_loop(tr, lambda i: (150.0, 40.0 + 0.5 * 900 * (max(i - 20, 0) / 60) ** 2), mode, n=45)
    under = 0
    for c, det, mask in out:
        assert det is not None
        assert np.linalg.norm(det.px - c) < 3.0
        under += mask[int(c[1]), int(c[0])] > 0
    assert under > 20                                       # the test really put the ball under our light


@pytest.mark.parametrize("mode", ["blend", "add"])
def test_a_ball_thrown_from_rest_leaves_its_trail_behind(mode):
    """The trail stays where the ball rested; once thrown, the ball seen in the open wins over anything
    recovered from under the trail (following our own trail would never end: it is drawn where we show)."""
    tr = BallTracker(ball_radius_px=R)
    out = _closed_loop(tr, lambda i: (60.0 + 12.0 * max(i - 20, 0), 120.0 - 4.0 * max(i - 20, 0)), mode, n=36)
    for c, det, _ in out:
        assert det is not None and np.linalg.norm(det.px - c) < 3.0


def test_the_ball_seen_in_the_open_wins_over_a_claim_under_our_light():
    tr = BallTracker(ball_radius_px=R)

    def disc(x, y, lit=0.0):
        c = Candidate(np.array([x, y]), np.pi * R * R, 2 * R, 2 * R, np.array([1.0, 0.0]), 220.0, 0.85,
                      (int(x - R), int(y - R), 15, 15))
        c.lit = lit
        return c
    for i in range(10):                                     # a ball at rest
        tr._accept(i / 60, disc(100.0, 100.0))
    img = np.zeros((200, 200, 3), np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    pred = tr.kf.predict(10 / 60)
    D = tr._diam()
    trail, ball = disc(100.0, 101.0, lit=1.0), disc(112.0, 96.0)   # thrown: it left our trail behind
    assert tr._associate(img, hsv, hsv[..., 0], 1.0, pred, 1 / 60, [trail, ball], [], D) is ball
    assert tr._associate(img, hsv, hsv[..., 0], 1.0, pred, 1 / 60, [trail], [], D) is trail


def test_the_unseen_wall_is_filled_in_with_its_uncertainty():
    pm = ProjectionModel()
    img = np.full((H, W, 3), 150, np.uint8)
    img[:, ::2] = 90                                        # a striped wall around the unseen spot
    seen = np.zeros((H, W), np.uint8)
    seen[90:110, 140:160] = 255                             # the system's own light covered this spot
    pm.observe(img, 1.0, seen)
    flat = np.full((H, W, 3), 150, np.uint8)
    pm2 = ProjectionModel()
    pm2.observe(flat, 1.0, seen)
    ys, xs = np.array([100, 10]), np.array([150, 10])
    Bh, sd = pm._wall(ys, xs, 4.0)
    assert abs(Bh[0, 0] - 120) < 10 and sd[0, 0] > 20      # filled from a wall that varies: uncertain
    assert sd[1].max() == 0                                  # seen
    Bh2, sd2 = pm2._wall(ys, xs, 4.0)
    assert abs(Bh2[0, 0] - 150) < 1 and sd2[0].max() < 1     # filled from a uniform wall: certain


def test_never_shows_the_virtual_ball_or_the_trail():
    tr = BallTracker(ball_radius_px=R)
    out = _closed_loop(tr, lambda i: (40.0 + 3 * i, 150.0 - 1.0 * i), n=50)
    for i, (c, det, _) in enumerate(out):
        assert det is not None and np.linalg.norm(det.px - c) < 3.0
        assert np.linalg.norm(det.px - np.array(_vb(i))) > 10


def test_a_candidate_under_our_light_is_not_acquired_without_a_track():
    tr = BallTracker(ball_radius_px=R)
    disc = Candidate(np.array([50.0, 50.0]), np.pi * R * R, 2 * R, 2 * R, np.array([1.0, 0.0]), 220.0, 0.85,
                     (43, 43, 15, 15))
    img = np.zeros((100, 100, 3), np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    assert tr._acquire(img, hsv, hsv[..., 0], 1.0, [disc], []) is disc
    disc.lit = 0.9
    assert tr._acquire(img, hsv, hsv[..., 0], 1.0, [disc], []) is None


def test_ball_colour_is_learnt_from_clean_views_only():
    """The tracker sees under its own light only once it knows the light and the ball's colour; the
    colour comes from the central disc of clean, unprojected views (gain-normalised)."""
    tr = BallTracker(ball_radius_px=R)
    assert not tr._sees_under_projection()
    img = _camera(_ball(np.full((H, W, 3), 170, np.float32), (100, 100), colour=ORANGE), np.random.default_rng(0),
                  noise=1.0, gain=1.2)
    c = Candidate(np.array([100.0, 100.0]), np.pi * R * R, 2 * R, 2 * R, np.array([1.0, 0.0]), 220.0, 0.85,
                  (93, 93, 15, 15))
    tr._learn_colour(img, 1.2, c)
    assert np.all(np.abs(tr.ball_bgr - ORANGE) < 0.2 * ORANGE + 5)
    assert not tr._sees_under_projection()                 # the light is not known yet


# ---------- the ball leaves the picture while we project ----------
@pytest.mark.parametrize("mode", ["blend", "add"])
@pytest.mark.parametrize("v", [(14.0, 0.0), (-14.0, 0.0), (0.0, 14.0), (0.0, -14.0), (13.0, -11.0), (2.5, 0.0)])
def test_a_ball_thrown_out_of_the_picture_under_our_projection(v, mode):
    """The prediction runs on outside the picture, so the box in which the tracker explains our own light
    leaves it too (it used to get a negative size: ValueError). Nothing is shown out there, the track is
    dropped, and a ball that comes back in is found again at once."""
    v = np.array(v)
    start = np.array([W / 2, H / 2]) + np.sign(v) * (W / 2 - 80, H / 2 - 50)
    gone = 20 + int(max((((np.sign(v) > 0) * (W, H) - start) / np.where(v == 0, np.nan, v))[v != 0].min(), 0)) + 2
    back = gone + 40
    locked = []                                       # before each frame

    def path(i):
        locked.append(tr.locked)
        return tuple(start + v * max(i - 20, 0)) if i < back else (160.0 - 5.0 * (i - back), 60.0 + 3.0 * (i - back))

    tr = BallTracker(ball_radius_px=R)
    out = _closed_loop(tr, path, mode, n=back + 12)
    for i, (c, det, _) in enumerate(out):
        inside = 0 <= c[0] < W and 0 <= c[1] < H
        if det is not None:
            assert -0.5 <= det.px[0] < W - 0.5 and -0.5 <= det.px[1] < H - 0.5
        if i < gone - 3 or i > back + 1:
            assert inside and det is not None and np.linalg.norm(det.px - c) < 0.6 * R
        if gone + 3 <= i < back:
            assert not inside and det is None
    assert locked[gone] and not locked[back]


def test_our_light_is_explained_in_a_box_that_is_one_pixel_wide_or_empty():
    """The gate can touch the picture with a single column, row or pixel, or not at all."""
    tr = BallTracker(ball_radius_px=R)
    _closed_loop(tr, lambda i: (100.0, 100.0), n=20)
    assert tr._sees_under_projection()
    img = _camera(_wall(), np.random.default_rng(1))
    tr._proj = np.full((H, W), 255, np.uint8)
    for box in ((0, 40, 1, 90), (W - 1, 40, W, 90), (30, 0, 80, 1), (30, H - 1, 80, H), (W - 1, H - 1, W, H)):
        x0, y0, patch = tr._explain_projection(img, 1.0, box)
        assert (x0, y0) == box[:2] and patch.shape == (box[3] - box[1], box[2] - box[0], 3)
        tr._candidates(img, tr._proj, 1.0, (x0, y0, patch))
    for box in ((0, 40, 0, 90), (W, 40, W, 90), (30, 0, 80, 0), (30, H, 80, H)):
        assert tr._explain_projection(img, 1.0, box) is None


@pytest.mark.parametrize("sy, sx", [(0.5, 0.5), (1.5, 1.5), (0.8, 1.0), (1.0, 0.8)])
def test_a_change_of_picture_size_starts_afresh(sy, sx):
    """Positions, sizes and the remembered wall are in the pixels of the old picture (another one used to be
    indexed with them: IndexError). The new lock waits as long as after a lost track, else the wall
    would take it for the same ball going on and compute a speed from the jump."""
    tr, live, scale = BallTracker(), LiveKinematics(), min(sy, sx)
    for i, (_, det, _) in enumerate(_closed_loop(tr, lambda i: (100.0 + 2 * i, 100.0), n=20)):
        live.push(i / 60, det.px / 100)
    assert tr.locked and tr._sees_under_projection() and live.push(20 / 60, np.array([1.4, 1.0])) is not None
    h, w = int(H * sy), int(W * sx)
    for i in range(tr.max_coast + 4):
        c = ((150 + 2 * i) * sx, 60 * sy)
        img = _ball(np.full((h, w, 3), 170, np.float32), c, r=R * scale)
        det = tr.update(_camera(img, np.random.default_rng(i)), (21 + i) / 60, np.zeros((h, w), np.uint8))
        if i < tr.max_coast:
            assert det is None
        else:
            assert det is not None and not det.predicted and np.linalg.norm(det.px - c) < 1.0
            assert live.push((21 + i) / 60, det.px / 100) is None
    assert tr.r == pytest.approx(R * scale, rel=0.2)


def test_a_change_of_picture_size_long_after_the_ball_was_lost_needs_no_wait():
    tr = BallTracker()
    _closed_loop(tr, lambda i: (100.0 + 2 * i, 100.0), n=20)
    for i in range(tr.max_coast + 2):
        tr.update(_camera(_wall(), np.random.default_rng(i)), (20 + i) / 60, np.zeros((H, W), np.uint8))
    assert tr.locked                                  # kept, but no longer live
    img = _camera(_ball(np.full((H // 2, W, 3), 170, np.float32), (60.0, 50.0)), np.random.default_rng(1))
    assert tr.update(img, 30 / 60, np.zeros((H // 2, W), np.uint8)) is not None


def _resized(h, w):
    """A ball at rest in a picture of that size, with an empty projector mask."""
    img = _camera(_ball(np.full((h, w, 3), 170, np.float32), (60.0, 50.0)), np.random.default_rng(1))
    return img, np.zeros((h, w), np.uint8)


def test_one_frame_of_another_size_does_not_cut_the_wait_short():
    """The size is back after one frame: the track is gone all the same, and the wait goes on."""
    tr = BallTracker()
    _closed_loop(tr, lambda i: (100.0 + 2 * i, 100.0), n=20)
    for i in range(tr.max_coast + 1):
        img, mask = _resized(H // 2 if i == 0 else H, W)
        det = tr.update(img, (20 + i) / 60, mask)
        assert (det is None) == (i < tr.max_coast)


def test_reset_ends_the_wait():
    tr = BallTracker()
    _closed_loop(tr, lambda i: (100.0 + 2 * i, 100.0), n=20)
    img, mask = _resized(H // 2, W)
    assert tr.update(img, 20 / 60, mask) is None and tr.wait > 0
    tr.reset()
    assert tr.update(img, 21 / 60, mask) is not None


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_ball_that_comes_back_cut_by_the_picture_edge_gets_its_full_size(side):
    """With the projector on: the ball leaves, the track is dropped, and the first view of the next track is
    cut by the picture edge. The size learnt from it is too small, until the ball is seen whole in the open."""
    def path(i):
        x = 60.0 - 6 * i if i < 15 else -60.0 if i < 55 else 0.3 * R + 5 * (i - 55)
        return (x if side == "left" else W - 1 - x, 110.0)
    tr, sizes = BallTracker(), []

    class Recorder:
        def update(self, *frame):
            det = tr.update(*frame)
            sizes.append(tr.r)
            return det
    out = _closed_loop(Recorder(), path, n=80)
    assert all(det is None for _, det, _ in out[30:55]) and sizes[54] is None      # dropped, size forgotten
    assert next(r for r in sizes[55:] if r is not None) < 0.85 * R                 # cut by the edge
    assert abs(sizes[-1] / R - 1) < 0.1
    for c, det, _ in out[58:]:
        assert det is not None and np.linalg.norm(det.px - c) < 3.0


def test_a_mask_of_another_size_than_the_picture_hides_everything():
    """Which pixels are our own is not known then: nothing is measured (a ball seen may be the one we
    drew), the track coasts as for any missed frame, and goes on when the mask fits again."""
    tr = BallTracker(ball_radius_px=R)
    _closed_loop(tr, lambda i: (60.0 + 4 * i, 100.0), n=20)
    img = _camera(_ball(_wall(), (60.0 + 4 * 20, 100.0)), np.random.default_rng(1))
    with pytest.warns(UserWarning, match="does not fit"):
        det = tr.update(img, 20 / 60, np.zeros((H + 8, W), np.uint8))
    assert det is not None and det.predicted and tr.misses == 1
    img = _camera(_ball(_wall(), (60.0 + 4 * 21, 100.0)), np.random.default_rng(2))
    det = tr.update(img, 21 / 60, np.zeros((H, W), np.uint8))
    assert det is not None and not det.predicted and abs(det.px[0] - 144) < 1.5
    fresh = BallTracker(ball_radius_px=R)
    with pytest.warns(UserWarning, match="does not fit"):
        assert fresh.update(img, 0.0, np.zeros((H, W + 1), np.uint8)) is None and not fresh.locked


def test_a_tracker_told_to_ignore_the_mask_ignores_its_size_too(recwarn):
    tr = BallTracker(ball_radius_px=R, use_proj_mask=False)
    img = _camera(_ball(_wall(), (60.0, 100.0)), np.random.default_rng(1))
    det = tr.update(img, 0.0, np.full((H + 8, W), 255, np.uint8))
    assert det is not None and np.linalg.norm(det.px - (60, 100)) < 1.0 and not recwarn
