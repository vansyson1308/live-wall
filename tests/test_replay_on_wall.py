"""Unit tests of the path at its real place on the wall (livewall/replay: check.py, spatial.py). The room, the throw and
the operator are simulated here: nothing in this file is a measurement."""
import dataclasses
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_replay import Desk, _log, _run

from livewall import evidence, hardware, projector_lock
from livewall.geometry import apply_h, estimate_homography
from livewall.replay import check, draw, glyphs, spatial, timeline
from livewall.replay import main as command

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from make_replay_example import IMG_FROM_WALL, MARKS_M, WALL_FROM_PROJ  # noqa: E402  (a skewed projector and camera)

SIDES = (0.0, 0.75, 3.0, 0.75)                 # the middles of the left and the right side of the marks
ON_WALL = "--on-wall=" + ",".join(map(str, SIDES))
SCREEN = [1920, 1080]
YES = {1: "1", 2: "2", 4: "q"}


def _path(s):
    return 0.4 + 2.2 * s, 0.4 + 4.1 * s - 4.905 * s * s


def _files(tmp_path, throw=_path, screen=SCREEN, note="", linked=True, n=52, film=False, **room):
    """A log and a calibration as a visit has them, by the real writers."""
    H = IMG_FROM_WALL @ WALL_FROM_PROJ
    calib = tmp_path / "room1.json"
    calib.write_text(evidence.to_json({
        "image_size": [1280, 720], "webcam": 1, "made": "2026-12-24 20:00", "marks_m": MARKS_M.tolist(), "width_m": 3.0,
        "height_m": 1.5, "H_img_from_world": IMG_FROM_WALL.tolist(), "H_cam_from_proj": (H / H[2, 2]).tolist(),
        **({} if screen is None else {"projector_screen": screen}), **room}))
    log = _log(tmp_path / "positions1.csv", [(k, throw(k / 60)) for k in range(n)],
               "room1.json made 2026-12-24 20:00" + note, **({"waited": None} if film else {}))
    if linked:
        evidence.write_manifest(log, "position_log", session="s", calibration=calib)
    return log, calib


def _at(files, screen=SCREEN):
    trial = timeline.load(*files)
    return trial, spatial.on_wall(trial, hardware.read_room(files[1]), spatial.picture_size(screen))


def _light(img, middle, half=0.15, px_per_m=1000):
    """What the simulated projector puts on the wall round a point: a square, one px per mm, x to the right, y up."""
    to_img = np.diag([img.shape[1] / 1280, img.shape[0] / 720, 1])
    half_px = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])                   # pixel centres are whole numbers
    img_from_wall = np.linalg.inv(half_px) @ to_img @ half_px @ np.linalg.inv(WALL_FROM_PROJ)
    n = round(2 * half * px_per_m)
    wall_from_out = np.array([[1 / px_per_m, 0, middle[0] - half], [0, -1 / px_per_m, middle[1] + half], [0, 0, 1]])
    return cv2.warpPerspective(img, img_from_wall @ wall_from_out, (n, n),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def _offsets(light, half=0.15, px_per_m=1000):
    """(x, y) in metres from the middle, and the brightness, of all pixels."""
    y, x = np.mgrid[:light.shape[0], :light.shape[1]]
    return x / px_per_m - half, half - y / px_per_m, light.astype(float).min(-1)


# ---------------------------------------------------------------- where the light lands
@pytest.mark.parametrize("screen", [(1280, 720), (1920, 1080), (1366, 768), (1280, 800), (3840, 2160)])
def test_the_light_lands_where_the_ball_was_measured(tmp_path, screen):
    """In cm on the simulated wall: the middle of the white ring at every 4th measurement, against the log."""
    trial, at = _at(_files(tmp_path, n=48), screen)
    assert at.size[0] / at.size[1] == pytest.approx(16 / 9, rel=1e-3)           # as the patterns of the calibration
    assert at.size == {(1280, 800): (1280, 720), (1366, 768): (1365, 768)}.get(screen, screen)
    off = []
    for i in range(2, len(trial.t), 4):
        img = draw.diagram(trial, trial.at(trial.t[i]), size=at.size, at=at)
        x, y, w = _offsets(_light(img, trial.xy[i]))
        w = np.where(np.hypot(x, y) < 0.12, w, 0)
        assert w.sum() > 0
        off.append(100 * np.hypot((w * x).sum(), (w * y).sum()) / w.sum())
    assert len(off) == 12 and max(off) < 0.1


def test_the_crosses_are_round_and_2_cm_on_the_wall_at_the_two_points(tmp_path):
    _, at = _at(_files(tmp_path))
    points = np.reshape(SIDES, (2, 2))
    img = check.crosses(at, points)
    for p in points:
        x, y, lit = _offsets(_light(img, p))
        r, ring = np.hypot(x, y), (lit > 128) & (np.abs(x) > 0.006) & (np.abs(y) > 0.006)
        ring &= (r > 0.01) & (r < 0.03)
        assert ring.sum() > 200
        for part in (x > 0) & (y > 0), (x < 0) & (y > 0), (x < 0) & (y < 0), (x > 0) & (y < 0):
            assert 0.019 < r[ring & part].max() < 0.0221                         # to one pixel, which is 2.1 mm here
            assert 0.0129 < r[ring & part].min() < 0.0171
        for along, across in (x, y), (y, x):                                    # the arms meet in the middle
            arm = (lit > 128) & (np.abs(along) > 0.025) & (np.abs(along) < 0.045) & (np.abs(across) < 0.01)
            assert set(np.sign(along[arm])) == {-1, 1} and np.abs(across[arm].mean()) < 0.0005
    assert not _light(img, (1.5, 0.75)).any()


def test_what_the_projector_cannot_light_is_not_drawn_and_not_moved(tmp_path):
    """A roll out of the picture on the right. The line ends there, and the class and the operator are told."""
    trial, at = _at(_files(tmp_path, throw=lambda s: (1.5 + 2.6 * s, 0.6), n=60))
    px = at.px(trial.xy)
    gone = np.isnan(px[:, 0])
    first = int(gone.argmax())
    assert 40 < first < 58 and gone[first:].all() and not gone[:first].any()
    inside, outside = (draw.diagram(trial, trial.at(trial.t[i]), size=at.size, at=at) for i in (first - 1, first + 1))
    last = px[first - 1]
    yellow = np.argwhere((outside == draw.PATH).all(-1) & (np.arange(1920) > 1000))[:, 1]
    assert abs(yellow.max() - last[0]) < 10                                      # half the line's width, no further
    texts = []
    glyphs_put, glyphs.put = glyphs.put, lambda img, text, *a: texts.append(text)
    try:
        draw.diagram(trial, trial.at(trial.t[first + 1]), size=at.size, at=at)
    finally:
        glyphs.put = glyphs_put
    assert draw.OUTSIDE in texts and (inside != outside).any()


def test_a_line_is_not_drawn_through_a_place_outside():
    """Three measurements, the middle one outside: two dots and no line between them."""
    img = draw.black()
    trial = timeline.load(*command.EXAMPLE)
    a, b = trial.runs[0]
    state = trial.at(trial.t[a + 2])

    def px(xy):
        out = np.array([[300.0, 300.0], [np.nan, np.nan], [900.0, 300.0]])[:len(np.reshape(xy, (-1, 2)))]
        return out
    draw._path(img, trial, state, draw.Options(), px, 1.0)
    assert img[300, 900].any() and not img[250:350, 400:800].any()


def test_the_picture_is_no_diagram_and_keeps_its_labels(tmp_path, monkeypatch):
    texts = []
    monkeypatch.setattr(glyphs, "put", lambda img, text, *a: texts.append(text))
    for synthetic, said in ({"synthetic": "calculated"}, draw.SYNTHETIC), ({}, None):
        folder = tmp_path / str(bool(synthetic))
        folder.mkdir()
        trial, at = _at(_files(folder, **synthetic))
        texts.clear()
        draw.diagram(trial, trial.at(trial.end_s), size=at.size, at=at)
        assert at.frame is None and texts == ["0,87 s", draw.MEASURED, *([said] if said else [])]
        assert not {draw.TITLE, "3 m", "1,5 m"} & set(texts) and not any("1:1" in t for t in texts)


@pytest.mark.parametrize("throw, corner", [
    (_path, "top right"), (lambda s: (0.2 + s, 1.7 - s), "top right"), (lambda s: (1.5, 0.7), "top left"),
    (lambda s: (-0.3 + 4 * min(s, 0.8), 1.6), "bottom left")])
def test_the_letters_stand_away_from_the_path(tmp_path, throw, corner):
    trial, at = _at(_files(tmp_path, throw=throw))
    (x, y), (w, h) = at.letters, np.multiply(draw.letters_room(trial, False), at.size[1] / 720)
    where = f"{'top' if y < 200 else 'bottom'} {'left' if x < 400 else 'right'}"
    assert where == corner and 0 < x and x + w < at.size[0] and 0 < y and y + h < at.size[1]
    px, ring = at.px(trial.xy), 27 * at.size[1] / 720
    assert not ((px > (x - ring, y - ring)) & (px < (x + w + ring, y + h + ring))).all(1).any()


@pytest.mark.parametrize("more, marker, lines", [({}, False, 3), ({}, True, 4), ({"synthetic": "calculated"}, True, 5)])
def test_all_letters_fit_into_their_room(tmp_path, monkeypatch, more, marker, lines):
    trial = timeline.load(*(files := _files(tmp_path, throw=lambda s: (1.5, 0.7), **more)))
    at = spatial.on_wall(trial, hardware.read_room(files[1]), SCREEN, marker)
    (x, y), (w, h) = at.letters, np.multiply(draw.letters_room(trial, marker), at.size[1] / 720)
    for note in draw.LOST, draw.OUTSIDE, draw.NOT_YET:
        monkeypatch.setattr(draw, "_note", lambda *a: note)
        letters = draw.diagram(trial, trial.at(trial.start_s - 9), draw.Options(marker), at.size, at)
        rows = letters.any((1, 2))
        ink = np.argwhere(letters.any(-1))[:, ::-1]
        assert (rows[1:] & ~rows[:-1]).sum() >= lines                            # accents are rows of their own
        assert (ink.min(0) > (x - 18, y - 18)).all() and (ink.max(0) < (x + w, y + h)).all()


def test_no_letters_if_the_path_goes_through_all_corners(monkeypatch, tmp_path, capsys):
    """Rather no label than one across the path."""
    def round_the_edge(s):
        corners = np.array([(-0.35, -0.2), (-0.35, 1.75), (3.35, 1.75), (3.35, -0.2)])
        return tuple(float(np.interp(s / 0.85 * 3, range(4), c)) for c in corners.T)
    files = _files(tmp_path, throw=round_the_edge)
    trial, at = _at(files)
    assert at.letters is None
    img = draw.diagram(trial, trial.at(trial.end_s), size=at.size, at=at)
    assert set(map(tuple, img[img.max(-1) == 255])) == {draw.PATH}               # the line, and no white letter
    _desk(monkeypatch, tmp_path, dict(YES))
    assert _replay(files, "--on-wall=0,0.75,3,0.75") == 0
    assert "the class sees no time and no words" in capsys.readouterr().out


def test_the_letters_keep_away_from_the_line_between_two_measurements_too(tmp_path):
    """Half of them below the top left corner, half to the right of it: only the line goes through."""
    files = _files(tmp_path)
    trial, at = _at(files, draw.SIZE)
    below, right = (at.map.wall_m(uv) for uv in ((100, 300), (620, 60)))
    trial = dataclasses.replace(trial, xy=np.array([below] * 26 + [right] * 26))
    assert spatial.on_wall(trial, hardware.read_room(files[1]), draw.SIZE).letters[0] > 640


def test_the_words_about_the_marker_get_room(monkeypatch, tmp_path):
    files = _files(tmp_path, throw=lambda s: (0.2 + s, 1.7 - s))
    d = _desk(monkeypatch, tmp_path, dict(YES))
    assert _replay(files, ON_WALL, "--show-marker") == 0
    trial, without = _at(files)
    at = spatial.on_wall(trial, hardware.read_room(files[1]), SCREEN, marker=True)
    assert at.letters and at.letters != without.letters
    np.testing.assert_array_equal(d.shown[hardware.PROJECTOR][-1][1],
                                  draw.diagram(trial, trial.at(trial.start_s), draw.Options(marker=True), at.size, at))


# ---------------------------------------------------------------- what the two crosses let through (simulated)
def _projector(x=0.0, y=0.0, z=0.0, pitch=0.0, yaw=0.0, roll=0.0):
    """Wall from pixel for a projector 3 m from the wall with a picture of 4 x 2.25 m: moved by m, turned by degrees."""
    (cx, sx), (cy, sy), (cz, sz) = ((np.cos(a), np.sin(a)) for a in np.radians((pitch, yaw, roll)))
    turn = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) \
        @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ray = turn @ np.diag([1, -1, -1]) @ np.linalg.inv([[960, 0, 640], [0, 960, 360], [0, 0, 1]])
    c = 1.5 + x, 0.75 + y, 3.0 + z
    return np.array([c[0] * ray[2] - c[2] * ray[0], c[1] * ray[2] - c[2] * ray[1], ray[2]])


def _moved(points, **how):
    """How far (cm) the light for these wall points is off after the projector was moved."""
    points = np.reshape(points, (-1, 2)).astype(float)
    return 100 * np.hypot(*(apply_h(_projector(**how), apply_h(np.linalg.inv(_projector()), points)) - points).T)


THROW = np.array([(0.55 + 2.2 * s, 0.4 + 4.1 * s - 4.905 * s * s) for s in np.linspace(0, 0.86, 15)])


CORNERS = [(-0.5, -0.375), (3.5, -0.375), (3.5, 1.875), (-0.5, 1.875)]


@pytest.mark.parametrize("how, places, cm", [
    (dict(x=0.1, y=0.0991, z=-0.0075, pitch=-2, yaw=1.25, roll=-0.319), THROW, 4),
    (dict(x=0.099, y=0.0955, z=0.029, pitch=-1.985, yaw=1.515, roll=-0.18), CORNERS, 9)])
def test_a_projector_that_was_aimed_back_can_deceive_two_crosses(how, places, cm):
    """The honest part of the docstring and of --help: both tape marks inside the rings, and the light is off."""
    assert _moved(SIDES, **how).max() <= 2.0 and round(_moved(places, **how).max()) == cm


def test_a_push_alone_does_not_pass():
    for how in (dict(x=0.03), dict(y=0.03), dict(yaw=0.6), dict(pitch=0.6), dict(roll=1.0), dict(z=0.06)):
        assert _moved(SIDES, **how).max() > 2, how


def test_the_bound_holds_for_every_shift_turn_and_size_and_is_reached():
    rng = np.random.default_rng(0)
    a, b = points = np.reshape(SIDES, (2, 2))
    places = np.array([(0.5, 0.4), (1.5, 1.9), (2.9, 0.1)])
    bound, worst = check.off_by(points, places), 0.0
    za, zb, z = a @ (1, 1j), b @ (1, 1j), places @ (1, 1j)
    for angle_a, angle_b in rng.uniform(0, 2 * np.pi, (4000, 2)):               # both tape marks on the ring itself
        da, db = 0.02 * np.exp(1j * angle_a), 0.02 * np.exp(1j * angle_b)
        worst = max(worst, np.abs(da + (db - da) * (z - za) / (zb - za)).max())
    assert 0.99 * bound < worst <= bound
    assert 100 * check.off_by(points, THROW) == pytest.approx(2.1, abs=0.05)
    assert check.off_by((a, a), places) == np.inf


def test_near_a_mark_a_wrong_mark_is_not_seen():
    """The shares in the docstring: the larger error at the two points if one mark is wrong by 1 cm, at least."""
    def seen(r):
        least = np.inf
        for k in range(4):
            for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                true = MARKS_M.copy()
                true[k] += 0.01 * np.array([np.cos(angle), np.sin(angle)])
                points = np.array([(0, r), (3, r)], float)
                off = apply_h(estimate_homography(MARKS_M, true), points) - points
                least = min(least, np.hypot(*off.T).max() / 0.01)
        return round(least, 2)
    assert [seen(r) for r in (0.75, 0.5, 0.1)] == [0.44, 0.28, 0.05]


# ---------------------------------------------------------------- when nobody is asked
@pytest.mark.parametrize("change, screen, points, why", [
    ({"synthetic": "calculated"}, SCREEN, SIDES, "belongs to no wall"),
    ({"film": True}, SCREEN, SIDES, "made from a film, not with the webcam at the wall"),
    ({"linked": False}, SCREEN, SIDES, "not known that the throw was measured with this calibration"),
    ({"note": "; pictures of 640x360 not 1280x720"}, SCREEN, SIDES, "did not have the size of the calibration"),
    ({"screen": None}, SCREEN, SIDES, "how large the projector's screen was: calibrate again, with --display N"),
    ({"projector_screen": None}, SCREEN, SIDES, "does not say how large the projector's screen was"),
    ({}, None, SIDES, "use --display N"),
    ({}, (1280, 720), SIDES, "1280x720 pixels now, at the calibration it was 1920x1080"),
    ({}, SCREEN, (0, 0.75, 6, 0.75), "cross 2, at x 6.00 m, y 0.75 m, is not inside the projected picture"),
    ({}, SCREEN, (0, 0.75, 3.54, 0.75), "cross 2, at x 3.54 m, y 0.75 m, is not inside"),       # its ring is cut
    ({}, SCREEN, (0.1, 1.4, 3, 0.75), "is 0.14 m from a mark of the calibration, at least 0.50 m"),
    ({}, SCREEN, (1.3, 0.75, 1.9, 0.75), "too close together for this path"),
    ({}, SCREEN, (1.5, 0.75, 1.5, 0.75), "the two crosses are at the same place"),
    ({}, SCREEN, (1.5, 0.75, 1.53, 0.75), "the two crosses are at the same place")])
def test_it_is_the_diagram_without_a_question(tmp_path, capsys, change, screen, points, why):
    files = _files(tmp_path, **change)

    def never(*a):
        raise AssertionError("asked")
    assert check.on_wall(timeline.load(*files), *files, screen, points, never) == (None, None)
    out = capsys.readouterr().out
    assert "shown as a diagram, not at its place on the wall: " in out and why in out and "operator said" not in out
    assert "inf" not in out


# ---------------------------------------------------------------- the command
def _desk(monkeypatch, tmp_path, keys, **k):
    d = Desk(monkeypatch, tmp_path, keys, **k)
    monkeypatch.setattr(hardware, "displays", lambda: [(0, 0, 1280, 720), (1280, 0, *SCREEN)])
    return d


def _replay(files, *more):
    return _run("--log", files[0], "--calib", files[1], "--display", 1, *more)


def test_two_yes_put_the_path_at_its_place(monkeypatch, tmp_path, capsys):
    files = _files(tmp_path)
    d = _desk(monkeypatch, tmp_path, YES)
    assert _replay(files, ON_WALL, "--run", tmp_path) == 0
    wall, desk, out = d.shown[hardware.PROJECTOR], d.shown[command.OPERATOR], capsys.readouterr().out
    trial, at = _at(files)
    crosses = check.crosses(at, np.reshape(SIDES, (2, 2)))
    assert len(d.asked) == 1 and not wall[0][1].any()                            # the yes for the projector comes first
    np.testing.assert_array_equal(wall[1][1], crosses)
    np.testing.assert_array_equal(wall[2][1], crosses)
    np.testing.assert_array_equal(wall[3][1], draw.diagram(trial, trial.at(trial.start_s), size=at.size, at=at))
    assert {i.shape for _, i in wall[1:]} == {(1080, 1920, 3)}                   # the screen's own pixels
    assert {i.shape for _, i in desk} == {(720 + command.STRIP_PX, 1280, 3)}     # the laptop's window stays small
    assert "Cross 1 of 2, at x 0.00 m, y 0.75 m: is the middle of the tape mark inside the ring?" in out
    assert "checked by the operator at two points" in out and "at most 2.1 cm off" in out
    assert not re.search(r"\b1:1\b", out)                       # not "1:1" alone: the time 01:31:11 has it too
    assert "aimed back" in out and "This holds for this run only" in out and not d.open and d.held
    kept = json.loads((tmp_path / "wallcheck1.json").read_text())
    assert [(a["cross"], a["xy_m"], a["operator_said"]) for a in kept["answers"]] == \
        [(1, [0.0, 0.75], "yes"), (2, [3.0, 0.75], "yes")]
    assert all(a["utc"].endswith("Z") for a in kept["answers"]) and kept["shown"] == "at its place on the wall"
    assert kept["ring_m"] == 0.02 and kept["at_most_off_m"] == pytest.approx(0.021, abs=0.001)
    made = evidence.manifest_of(tmp_path / "wallcheck1.json")
    assert (made["kind"], made["calibration"], made["log"]) == ("wall_check", *map(evidence.describe, files[::-1]))
    assert evidence.sha256_of(files[1]) in out and str(tmp_path) not in json.dumps([kept, made])


@pytest.mark.parametrize("keys, gone, said, why", [
    ({1: "n", 3: "q"}, {}, ["no"], "cross 1 is not on its tape mark"),
    ({1: "1", 2: "n", 4: "q"}, {}, ["yes", "no"], "cross 2 is not on its tape mark"),
    ({1: "1", 2: "q", 4: "q"}, {}, ["yes", "no answer"], "no answer about cross 2"),
    ({**{1 + k / 25: "1" for k in range(30)}, 3: "q", 4: "q"}, {}, ["yes", "no answer"], "no answer about cross 2"),
    ({**{1 + k / 25: "y" for k in range(30)}, 3: "2", 4: "q", 5: "q"}, {}, ["no answer"], "no answer about cross 1"),
    ({1: "\x1b", 3: "q"}, {}, ["no answer"], "no answer about cross 1"),
    ({3: "q"}, {1: command.OPERATOR}, ["no answer"], "no answer about cross 1")])
def test_anything_else_is_the_diagram_as_before(monkeypatch, tmp_path, capsys, keys, gone, said, why):
    files = _files(tmp_path)
    d = _desk(monkeypatch, tmp_path, keys, gone=gone)
    assert _replay(files, ON_WALL, "--run", tmp_path) == 0
    trial = timeline.load(*files)
    np.testing.assert_array_equal(d.shown[hardware.PROJECTOR][-1][1], draw.diagram(trial, trial.at(trial.start_s)))
    kept = json.loads((tmp_path / "wallcheck1.json").read_text())
    assert [a["operator_said"] for a in kept["answers"]] == said
    assert (kept["shown"], kept["why_diagram"]) == ("diagram", why)
    assert f"shown as a diagram, not at its place on the wall: {why}" in capsys.readouterr().out


@pytest.mark.parametrize("now", [[(0, 0, 1280, 720), (1280, 0, 1280, 720)], [(0, 0, 1280, 720)]])
@pytest.mark.parametrize("since", [0.0, 1.5])
def test_a_screen_that_changes_after_the_question_gives_the_diagram(monkeypatch, tmp_path, capsys, since, now):
    """The operator's yes was then about crosses in other pixels than those of the path. Its size counts as it was when
    the projector was taken, and is not read anew for the crosses."""
    files = _files(tmp_path)
    d = _desk(monkeypatch, tmp_path, YES)
    before = hardware.displays()
    monkeypatch.setattr(hardware, "displays", lambda: now if d.asked and d.now >= 100 + since else before)
    assert _replay(files, ON_WALL, "--run", tmp_path) == 0
    wall, kept = d.shown[hardware.PROJECTOR], json.loads((tmp_path / "wallcheck1.json").read_text())
    np.testing.assert_array_equal(wall[1][1], check.crosses(_at(files)[1], np.reshape(SIDES, (2, 2))))
    assert wall[-1][1].shape == (720, 1280, 3) and [a["operator_said"] for a in kept["answers"]] == ["yes", "yes"]
    why = kept["why_diagram"]
    assert "the projector's screen had 1920x1080 pixels at the start" in why and kept["shown"] == "diagram"
    assert why in capsys.readouterr().out


def test_a_key_held_down_or_struck_early_is_not_the_other_yes(monkeypatch, tmp_path):
    """Cross 2 waits for its own key, however long the first one is held, and does not take one from before."""
    files = _files(tmp_path)
    d = _desk(monkeypatch, tmp_path, {0.5: "2", **{1 + k / 25: "1" for k in range(30)}, 3: "2", 5: "q"})
    assert _replay(files, ON_WALL) == 0
    asked = [t for t, _ in d.shown[hardware.PROJECTOR]][1:4]                     # cross 1, cross 2, the path
    assert asked == pytest.approx([0, 1, 3], abs=0.1) and d.shown[hardware.PROJECTOR][-1][1].shape == (1080, 1920, 3)


def test_answers_for_another_visit_than_the_throw_are_warned_of(monkeypatch, tmp_path, capsys):
    """Before the projector is taken. `--run last` is the newest visit, which need not be the one of the log."""
    visits = [tmp_path / "runs" / name for name in ("20261224T200000-aaaaaa", "20261225T200000-bbbbbb")]
    for v in visits:
        v.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    for v, warned in zip(visits, (True, False)):
        d = _desk(monkeypatch, tmp_path, dict(YES))
        before = []
        monkeypatch.setattr("builtins.input", lambda text: before.append(capsys.readouterr().out) or "y")
        assert _replay(_files(v), ON_WALL, "--run", "last") == 0 and not d.open
        assert (f"WARNING: the answers go into the visit {visits[1].relative_to(tmp_path)}, but the log is in {v}. "
                in before[0]) == ("WARNING" in before[0]) == warned
    assert not list(visits[0].glob("wallcheck*")) and (visits[1] / "wallcheck2.json").exists()


def test_another_webcam_number_is_said_before_the_question(tmp_path, capsys):
    """The crosses are right also if the positions come from another camera."""
    for note, warned in ("; webcam 2 not 1", True), ("", False):
        folder = tmp_path / str(warned)
        folder.mkdir()
        files, before = _files(folder, note=note), []

        def ask(img, text, yes):
            before.append(capsys.readouterr().out)
            return False
        check.on_wall(timeline.load(*files), *files, SCREEN, SIDES, ask)
        assert ("WARNING: the log was made with another webcam number" in before[0]) == warned


@pytest.mark.parametrize("one, two", [(0x1E3, -0x3E), (0xE3, 0xE2), ("a", "k"), ("A", "K")])
def test_the_crosses_can_be_answered_on_a_vietnamese_keyboard(monkeypatch, tmp_path, capsys, one, two):
    """Its number row types a with a breve and a with a hat where 1 and 2 are printed. One that is held down still
    answers one cross only."""
    d = _desk(monkeypatch, tmp_path, {**{1 + k / 25: one for k in range(30)}, 3: two, 4: "q"})
    assert _replay(_files(tmp_path), ON_WALL) == 0
    out = capsys.readouterr().out
    assert "checked by the operator at two points" in out and "1 or a yes" in out and "2 or k yes" in out
    assert d.shown[hardware.PROJECTOR][-1][1].shape == (1080, 1920, 3) and d.now >= 104


def test_a_key_from_before_a_cross_was_shown_says_nothing_about_it(monkeypatch, tmp_path, capsys):
    """1 while the window opens, then n; 1 and 2 in one go, then n for the second cross."""
    files = _files(tmp_path)
    d = _desk(monkeypatch, tmp_path, {0.0: "1", 0.3: "a", 2: "n", 4: "q"})
    assert _replay(files, ON_WALL) == 0
    assert "operator said no: cross 1" in capsys.readouterr().out and not d.keys
    d = _desk(monkeypatch, tmp_path, {2: "1", 2.01: "2", 4: "n", 6: "q"})
    assert _replay(files, ON_WALL) == 0
    out = capsys.readouterr().out
    assert "operator said yes: cross 1" in out and "operator said no: cross 2" in out and not d.keys


def test_a_closed_projector_ends_it_and_the_answer_is_kept(monkeypatch, tmp_path, capsys):
    files = _files(tmp_path)
    d = _desk(monkeypatch, tmp_path, {1: "1"}, gone={2: hardware.PROJECTOR})
    assert _replay(files, ON_WALL, "--run", tmp_path) == 1
    said = capsys.readouterr()
    assert "was closed" in said.err and "checked by the operator" not in said.out and not d.open
    kept = json.loads((tmp_path / "wallcheck1.json").read_text())
    assert [a["operator_said"] for a in kept["answers"]] == ["yes"] and kept["shown"] == "diagram"
    with projector_lock.hold("next"):
        pass


def test_answers_that_could_not_be_kept_are_an_error_at_the_end(monkeypatch, tmp_path, capsys):
    files = _files(tmp_path)
    d = _desk(monkeypatch, tmp_path, dict(YES))

    def full(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(evidence, "write_new", full)
    assert _replay(files, ON_WALL, "--run", tmp_path) == 1
    said = capsys.readouterr()
    assert "disk full" in said.err and "operator said yes: cross 2" in said.out
    assert d.shown[hardware.PROJECTOR][-1][1].shape == (1080, 1920, 3)           # shown all the same


def test_the_answers_are_for_one_run_and_printed_without_a_visit(monkeypatch, tmp_path, capsys):
    files = _files(tmp_path)
    before = sorted(tmp_path.iterdir())
    _desk(monkeypatch, tmp_path, dict(YES))
    assert _replay(files, ON_WALL) == 0
    out = capsys.readouterr().out
    assert "operator said yes: cross 1, at x 0.00 m, y 0.75 m (20" in out and evidence.sha256_of(files[1]) in out
    assert sorted(p for p in tmp_path.iterdir() if p.suffix != ".lock") == before
    d = _desk(monkeypatch, tmp_path, {1: "n", 3: "q"})                          # the next run asks again
    assert _replay(files, ON_WALL) == 0
    assert "operator said no: cross 1" in capsys.readouterr().out
    assert d.shown[hardware.PROJECTOR][-1][1].shape == (720, 1280, 3)


def test_the_projector_is_held_while_the_crosses_are_shown(monkeypatch, tmp_path):
    files, held = _files(tmp_path), []

    def ask(img, text, yes):
        held.append(projector_lock.path().read_text())
        return False
    _desk(monkeypatch, tmp_path, {2: "q"})
    monkeypatch.setattr(command, "question", ask)
    assert _replay(files, ON_WALL) == 0
    assert len(held) == 1 and '"replay"' in held[0]


def test_positions_outside_the_picture_are_counted_for_the_operator(monkeypatch, tmp_path, capsys):
    files = _files(tmp_path, throw=lambda s: (1.5 + 2.6 * s, 0.6), n=60)
    _desk(monkeypatch, tmp_path, YES)
    assert _replay(files, ON_WALL) == 0
    trial, at = _at(files)
    n = int(np.isnan(at.px(trial.xy)[:, 0]).sum())
    assert n > 1 and f"{n} of the 60 measured positions are outside the projected picture and not drawn" \
        in capsys.readouterr().out


@pytest.mark.parametrize("args, why", [
    (["--example", ON_WALL], "--on-wall needs the projector"),
    (["--example", "--run", "last"], "--run goes with --on-wall"),
    (["--example", ON_WALL, "--display", "1", "--run", "new"], "the visit that has the throw"),
    (["--example", ON_WALL, "--display", "1", "--png", "."], "--png opens no window"),
    (["--example", "--on-wall", "0,1,2"], "needs 4 numbers")])
def test_wrong_arguments_are_named(args, why, capsys):
    assert _run(*args) == 2 and why in capsys.readouterr().err


def test_help_says_what_the_crosses_do_not_show(capsys):
    assert _run("--help") == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "do not show a projector that was moved and aimed back" in text and "simulated" in text and "webcam" in text
