"""Unit tests of the lesson "Đoán đỉnh quỹ đạo" (livewall/replay: flight, board, lesson, lesson_main). All throws are
calculated, the camera and the projector are the simulated ones of test_hardware: nothing here is a measurement."""
import ast
import hashlib
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from test_hardware import Room, _lit, _Nobody, _run, room_file, sim  # noqa: F401 (two of them are fixtures)

from livewall import evidence, hardware, projector_lock
from livewall.replay import board, draw, flight, glyphs, lesson, lesson_main, timeline
from livewall.replay.main import EXAMPLE
from livewall.synth.render import render_clip
from livewall.synth.scenes import Projectile
from livewall.synth.suites import CLEAN

ROOT = Path(__file__).resolve().parents[1]
RECT = {"width_m": 3.0, "height_m": 1.5}
G = 9.81


def _trial(t, xy, seen=None, noise=0.002, seed=0, **room):
    """A Trial from times and true positions. seen: which rows have a measurement."""
    t, xy = np.asarray(t, float), np.asarray(xy, float)
    seen = np.ones(len(t), bool) if seen is None else np.asarray(seen)
    at = np.where(seen[:, None], xy + np.random.default_rng(seed).normal(0, noise, xy.shape), np.nan)
    none = np.full(len(t), np.nan)
    rows = SimpleNamespace(t=t, xy=at, measured=seen, status=["ball" if s else "no ball" for s in seen], marker_t=none,
                           marker_xy=np.c_[none, none], waited_ms=np.full(len(t), 5.0))
    return timeline.make_trial(rows, {**RECT, **room})


def _throw(fps=60, x0=0.6, y0=0.2, vx=1.8, vy=4.4, end=0.85, g=G, ax=0.0):
    t = np.arange(0, end, 1 / fps)
    return t, np.c_[x0 + vx * t + ax / 2 * t ** 2, y0 + vy * t - g / 2 * t ** 2]


def _hand(fps, s, at=(0.6, 0.2)):
    """Waves the ball round `at` and ends there."""
    u = 2 * np.pi * (np.arange(0, s, 1 / fps) - s)
    return np.c_[at[0] + 0.15 * np.sin(0.7 * u), at[1] + 0.12 * np.sin(0.9 * u)]


@pytest.fixture(autouse=True)
def _own_lock(monkeypatch, tmp_path_factory):
    """Not the lock of this computer's user: a lesson may be running."""
    lock = tmp_path_factory.mktemp("lock") / "projector.lock"
    monkeypatch.setattr(projector_lock, "path", lambda: lock)


# ---------------------------------------------------------------- which part is a flight
@pytest.mark.parametrize("fps", [30, 60])
def test_the_flight_is_found_between_the_hand_and_the_floor(fps):
    """Hand, throw, bounce, hand, throw: both flights and the hop between them, the longest first, to one picture."""
    t, throw = _throw(fps, end=0.95)
    hop = _throw(fps, *throw[-1], 1.8, 3.0, 0.5)[1]
    again = _throw(fps, vx=1.2, vy=4.0, end=0.8)[1]
    parts = [_hand(fps, 1.0), throw, hop, _hand(fps, 1.5), again, _hand(fps, 0.3, again[-1])]
    ends = np.cumsum([0] + [len(p) for p in parts])
    trial = _trial(np.arange(ends[-1]) / fps, np.vstack(parts))
    found = flight.propose(trial)
    assert len(found) == 3
    for (a, b), k in zip(found, (1, 4, 2)):
        assert abs(a - ends[k]) <= 1 and abs(b - ends[k + 1]) <= 2
        assert flight.examine(trial, a, b).why is None
    assert all(b <= c for (_, b), (c, _) in zip(sorted(found), sorted(found)[1:]))          # they do not overlap


def test_a_ball_that_is_only_carried_is_no_flight():
    trial = _trial(np.arange(240) / 60, _hand(60, 4.0))
    assert flight.propose(trial) == ()
    f = flight.examine(trial, 0, 240)
    assert f.top is None and "off a parabola" in f.why and f.vi == flight.NOT_FREE


@pytest.mark.parametrize("more, why", [
    ({"g": 7.5}, "7.5 m/s^2 downward"), ({"g": 13.0}, "13.0 m/s^2 downward"), ({"ax": 2.5}, "2.5 m/s^2 sideways"),
    ({"end": 0.25}, "too few")])
def test_what_no_free_fall_in_the_plane_of_the_wall_looks_like_is_refused(more, why):
    """A throw towards the camera seems to fall faster or slower, or to be pushed sideways."""
    trial = _trial(*_throw(**more))
    f = flight.examine(trial, 0, len(trial.t))
    assert why in f.why and f.top is None and f.why.isascii() and f.vi in flight.VI
    assert flight.propose(trial) == ()


def _attempt(vz, fps, vx, grams=40.0, camera_m=4.0, seed=0, bounce=0.0):
    """Hand, throw with air drag, floor, as a camera in front of the middle of the marks sees it on the wall. vz: the
    speed towards the camera. bounce: the part of its speed that the floor leaves. (Trial, first row of the flight, row
    after it, its highest point along the wall)"""
    p, v, path, dt = np.array([1.2, 0.3, 0.1]), np.array([vx, 4.4, vz]), [], 1 / 1200
    lands = None
    drag = 0.5 * 1.2 * 0.47 * math.pi * 0.033 ** 2 / (grams / 1000)
    while p[1] > 0.1 or bounce:
        if p[1] <= 0.1:
            p, v, bounce, lands = p * (1, 0, 1) + (0, 0.101, 0), v * (1, -bounce, 1), 0.0, len(path)
        path.append(p)
        v = v - dt * (np.array([0, G, 0]) + drag * np.linalg.norm(v) * v)
        p = p + dt * v
    path, stop = np.array(path), fps + math.ceil((lands or len(path)) / (1200 // fps))
    middle = np.array([1.5, 0.75])
    seen = middle + (path[:, :2] - middle) * (camera_m / (camera_m - path[:, 2]))[:, None]
    xy = seen[::1200 // fps]
    xy = np.vstack([_hand(fps, 1.0, xy[0]), xy, [xy[-1]] * fps])
    return _trial(np.arange(len(xy)) / fps, xy, seed=seed), fps, stop, path[path[:, 1].argmax(), :2]


@pytest.mark.parametrize("fps", [30, 60])
@pytest.mark.parametrize("vz", [-2.0, 1.0, 2.0, 3.0])
def test_no_piece_of_a_throw_towards_the_camera_gets_a_score(vz, fps, monkeypatch):
    """Such a throw as a whole is no parabola, but a piece of it can look like one for half a second, with a top at the
    wrong place. What goes on smoothly before and after the piece says that it is only a piece."""
    fooled = []
    for seed in range(12):
        trial, _, _, top = _attempt(vz, fps, vx=0.2 * seed - 1.1, grams=20 + 3 * seed, seed=seed)
        monkeypatch.setattr(flight, "BEND", math.inf)
        pieces = [p for p in flight.propose(trial) if flight.examine(trial, *p).top is not None]
        fooled += [math.dist(trial.xy[flight.examine(trial, *p).top], top) for p in pieces]
        monkeypatch.undo()
        s = lesson.loaded(lesson.begin(RECT_, True), trial)
        assert s.flight.top is None and s.flight.vi == flight.NOT_FREE
        assert not pieces or "towards the camera" in s.flight.why
        for p in pieces:                                               # nor if the operator chooses it by hand
            assert "towards the camera" in flight.examine(trial, *p).why
    assert len(fooled) >= 2 and max(fooled) > 0.1                      # without the check, some of these had a score


@pytest.mark.parametrize("fps", [30, 60])
def test_a_throw_along_the_wall_is_found_whole_also_with_a_light_ball(fps):
    for seed in range(12):
        trial, first, stop, top = _attempt(0.0, fps, vx=0.4 * seed - 2.2, grams=20 + 4 * seed, seed=seed)
        (a, b), *_ = flight.propose(trial)
        f = flight.examine(trial, a, b)
        assert abs(a - first) <= 3 and abs(b - stop) <= 3 and f.why is None
        assert math.dist(trial.xy[f.top], top) < 0.1                   # the ball is 10 cm before the wall


@pytest.mark.parametrize("fps", [30, 60])
def test_the_bounce_of_a_refused_throw_is_not_taken_for_the_throw(fps):
    """A ball of 6 g: the air bends its throw too much for a score, but not the slower bounce. The first part is the
    throw, and why it gets no score. If the operator goes on to the bounce, he reads that the ball was higher before,
    and the class that this is the highest point of this part."""
    for seed in range(12):
        trial, _, stop, _ = _attempt(0.0, fps, 0.1 * seed - 0.6, grams=6, seed=seed, bounce=0.6)
        s = lesson.loaded(lesson.click(lesson.begin(trial.rect, True), (1.2, 1.4)), trial)
        assert s.flight.stop <= stop + 1 and s.flight.top is None and "very light ball" in s.flight.why
        s = lesson.press(s, "n", 0)
        assert s.flight.first >= stop - 1 and s.flight.top is not None
        for seen, first in ((0, "THE BALL"), (5, "THE CLASS HAS SEEN THE RESULT of this throw   |   THE BALL")):
            mind = lesson.help_lines(lesson.replace(s, seen=seen), 0)[2]
            assert mind.startswith(first) and mind.endswith(": is this the right part?")
            assert re.search(r"BALL WAS MEASURED 0\.[4-9]\d m HIGHER, at 1\.[34]\d s", mind)
            assert 24 + glyphs.width(mind, 11) < 1280                  # not made smaller
        s = lesson.replace(lesson.press(s, "\r", 0), step="down")
        s = lesson.replace(s, play=s.play.seek(1e9, 0))
        assert lesson.words(s, 0)[0] == board.HIGHEST == "Điểm cao nhất đo được của đoạn này"
    trial, first, _, _ = _attempt(0.0, fps, 1.0, bounce=0.6)           # and a good throw with a bounce
    s = lesson.loaded(lesson.begin(trial.rect, True), trial)
    assert abs(s.flight.first - first) <= 3 and s.flight.top is not None and not lesson.help_lines(s, 0)[2]


@pytest.mark.parametrize("held, thrown, ok", [(15, 60, True), (60, 30, True), (60, 25, True), (60, 15, False)])
def test_the_rate_of_the_flight_itself_counts(held, thrown, ok):
    """Not that of the time in which the ball was held: a dim room, or a busy computer for a while."""
    t, xy = _throw(thrown)
    before = np.arange(-60, 0) / held
    trial = _trial(np.r_[before, t] - before[0], np.vstack([np.repeat(xy[:1], 60, axis=0), xy]))
    f = flight.examine(trial, 60, len(trial.t))
    if ok:
        assert f.why is None and abs(trial.xy[f.top, 1] - (0.2 + 4.4 ** 2 / 2 / G)) < 0.01
        assert f.spread_s >= 0.5 / thrown and flight.propose(trial)[0][1] == len(trial.t)
    else:
        assert "only 15 pictures a second" in f.why and f.vi == "Máy chỉ kịp 15 hình mỗi giây, cần ít nhất 25"
        assert not glyphs.missing(f.vi) and 24 + glyphs.width(f.vi, 30) < 1276


def test_the_highest_measured_point_is_a_sample_and_its_reach_covers_the_real_top():
    held, n = 0, 0
    for seed in range(60):
        fps = (30, 60)[seed % 2]
        t, xy = _throw(fps, vx=1.0 + seed / 30)
        trial = _trial(t + seed / 7000, xy, seed=seed)
        f = flight.examine(trial, 0, len(t))
        assert f.why is None and trial.xy[f.top, 1] == np.nanmax(trial.xy[:, 1])
        assert f.spread_m >= (1.0 + seed / 30) / fps / 2 * 0.8 and f.spread_s >= trial.frame_s / 2
        held, n = held + (abs(trial.xy[f.top, 0] - (0.6 + (1.0 + seed / 30) * 4.4 / G)) <= f.spread_m), n + 1
    assert held >= 0.93 * n                                            # 97 % in the larger simulation of the docstring


@pytest.mark.parametrize("gap, ok", [((0.38, 0.52), False), ((0.449, 0.46), False), ((0.3, 0.44), False),
                                     ((0.47, 0.6), False), ((0.56, 0.66), True), ((0.1, 0.3), True)])
def test_no_top_when_it_may_be_in_a_gap(gap, ok):
    """The real top is at 0.449 s. The parabola across the gap would have a top, but nobody measured it."""
    t, xy = _throw()
    trial = _trial(t, xy, (t < gap[0]) | (t > gap[1]))
    f = flight.examine(trial, 0, len(t))
    assert (f.top is not None) == ok
    if not ok:
        assert f.vi == flight.NO_TOP and "both sides of its highest point" in f.why


@pytest.mark.parametrize("a, b", [(0.0, 0.42), (0.48, 0.85)])
def test_no_top_when_the_flight_was_seen_only_before_or_after_it(a, b):
    t, xy = _throw()
    trial = _trial(t, xy, (t >= a) & (t <= b))
    rows = np.flatnonzero((t >= a) & (t <= b))
    assert flight.examine(trial, int(rows[0]), int(rows[-1]) + 1).vi == flight.NO_TOP


def test_time_dots_are_measured_samples_and_gaps_have_none():
    t, xy = _throw()
    trial = _trial(t, xy, (t < 0.36) | (t > 0.52))
    step, rows = flight.time_dots(trial, 0, len(t))
    assert step == 0.1 and trial.t[list(rows)] == pytest.approx([0, 0.1, 0.2, 0.3, 0.6, 0.7, 0.8])
    assert not np.isnan(trial.xy[list(rows)]).any()
    for fps in np.arange(25, 61):                                      # 0.1 s is 2.5 pictures at 25 fps, 2.7 at 27
        trial = _trial(*_throw(fps))
        step, rows = flight.time_dots(trial, 0, len(trial.t))
        assert step == (0.1 if fps in (30, 40) or fps >= 50 else 0.2), fps
        dots = trial.t[list(rows)]
        assert abs(dots - step * np.arange(len(dots))).max() <= 0.101 * step and len(dots) >= 0.8 / step
        for stop in range(12, len(trial.t)):                           # also in a part, up to its last dot
            dots = trial.t[list(flight.time_dots(trial, 0, stop)[1])]
            assert abs(dots - step * np.arange(len(dots))).max() <= 0.101 * step, (fps, stop)
    late = np.random.default_rng(1).uniform(0, 0.012, 26)              # the times of a busy computer
    trial = _trial(np.arange(26) / 30 + late, _throw(30)[1])
    assert len(flight.time_dots(trial, 0, 26)[1]) == 9


# ---------------------------------------------------------------- picture
def _has(img, colour):
    return (img == colour).all(axis=2)


@pytest.mark.parametrize("size", [(1280, 720), (1152, 720), (1920, 1080), (960, 720)])
@pytest.mark.parametrize("rect", [(0, 0, 3, 1.5), (0.5, 0.4, 2, 2.5)])
def test_a_click_means_the_metres_that_the_picture_shows_there(size, rect):
    lay = board.place(rect, size)
    for xy in ((rect[0], rect[1]), (rect[0] + 1.234, rect[1] + 0.777), (rect[0] + rect[2], rect[1] + rect[3])):
        uv = lay.px(xy)[0]
        assert board.clicked(rect, uv, size) == pytest.approx(xy) and board.shows(rect, xy, size)
        img = board.board(rect, target=xy, size=size)
        u, v = np.rint(uv).astype(int)
        assert _has(img, draw.GUESS)[v, u]                             # the cross is where the click was
    for uv in ((5, 5), (size[0] - 5, size[1] / 2), (size[0] / 3, size[1] - 5), (size[0] / 3, size[1] + 20)):
        assert board.clicked(rect, uv, size) is None                   # title, graph, legend, the operator's strip


def test_the_ball_and_its_height_on_the_right_are_on_one_line():
    trial = _trial(*_throw())
    img = board.board(trial.rect, trial=trial, part=(0, len(trial.t)), t=0.3)
    i = trial.at(0.3).row
    u, v = np.rint(board.place(trial.rect).px(trial.xy[i])[0]).astype(int)
    x = board.RIGHT[0] + (board.RIGHT[1] - board.RIGHT[0]) * trial.t[i] / trial.t[-1]
    white = _has(img, draw.WHITE)
    assert white[v, u] and white[v, round(x)] and white[v, u + 30:round(x) - 30].all()
    assert _has(img, draw.PATH)[:, :u + 5].any() and not _has(img, draw.PATH)[110:612, u + 30:850].any()   # no future


def test_gaps_stay_open_in_both_panels():
    t, xy = _throw()
    trial = _trial(t, xy, (t < 0.5) | (t > 0.7), noise=0)
    img = board.board(trial.rect, trial=trial, part=(0, len(t)), t=trial.t[-1])
    u, v = np.rint(board.place(trial.rect).px(xy[36])[0]).astype(int)  # 0.6 s
    assert not img[v - 15:v + 15, u - 15:u + 15].any()
    x = round(board.RIGHT[0] + (board.RIGHT[1] - board.RIGHT[0]) * 0.6 / trial.t[-1])
    assert not img[v - 15:v + 15, x - 15:x + 15].any()


def _fits_above_the_panels(one, two):
    """Not off the edge, and nothing cut off what is written below: "Chiều" without its accent is another word."""
    trial = _example()
    alone, both = (board.board(trial.rect, trial=trial, part=(0, len(trial.t)), lines=x) for x in ((), (one, two)))
    assert 24 + glyphs.width(two, 30) < 1276 and (both[60:110] != alone[60:110]).any(), two
    for words, u, v, cap in ((draw.TITLE, 24, 147, 25), (board.HEIGHT, board.RIGHT[0] - 14, 147, 22)):
        mine = np.zeros_like(alone)
        glyphs.put(mine, words, (u, v), cap, (255, 255, 255))
        assert (both[mine > 0] == alone[mine > 0]).all(), two


def test_everything_the_class_reads_has_letters_and_fits():
    for f in ("board", "lesson", "flight", "lesson_main"):
        tree = ast.parse((ROOT / f"livewall/replay/{f}.py").read_text(encoding="utf-8"))
        words = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        assert not glyphs.missing("".join(w for w in words if not w.isascii() and "\n" not in w))
    for one in (lesson.TITLE, lesson.QUESTION, lesson.ASK, lesson.NO_SPEED, draw.LOST):
        assert 24 + glyphs.width(one, 40) < 1276, one
    seconds = (*flight.VI, lesson.OUTSIDE, lesson_main.CUT, lesson_main.FOREIGN, lesson_main.CHANGED,
               lesson_main.UNKNOWN, "cách điểm đoán 188 cm (±88 cm)", "Vận tốc thẳng đứng: 12,2 m/s")
    for two in seconds:
        _fits_above_the_panels("Chưa đủ dữ liệu", two)
    assert 612 + glyphs.width(board.HIGHEST, 22) < 1276 and 24 + glyphs.width(board.HIGHEST, 30) < 1276
    dark = ~board.board((0, 0, 3, 1.5), lines=(board.HIGHEST, "cách điểm đoán 50 cm")).any(axis=(1, 2))
    assert dark[:6].all() and dark[46:97].any() and dark[97:146].any()      # off the edge, and off each other


# ---------------------------------------------------------------- states
def _example():
    return timeline.load(*EXAMPLE)


def _shown(trial, target=(1.2, 1.4), capture=True, unfit=None):
    s = lesson.click(lesson.begin(trial.rect, capture, draw.origin(trial)), target)
    s = lesson.loaded(lesson.press(s, "\r", 0), trial, unfit=unfit)
    return lesson.press(s, "\r", 0)


def _play(s, now, until):
    while now < until:
        s, now = lesson.tick(s, now), now + 1 / 60
    return lesson.tick(s, now), now


def test_the_whole_order_of_the_lesson():
    trial = _example()
    s = lesson.begin(trial.rect, True, draw.SYNTHETIC)
    assert lesson.press(s, "\r", 0).phase == "guess"                   # nothing to freeze yet
    s = lesson.click(lesson.click(lesson.click(s, (0.5, 0.5)), (1.2, 1.4)), None)          # moved; then a click outside
    assert s.target == (1.2, 1.4) and not lesson.wall(s, 0).any()
    s = lesson.press(s, "\r", 0)
    assert s.phase == "frozen" and lesson.click(s, (0, 0)).target == (1.2, 1.4)            # it is frozen
    s = lesson.loaded(s, trial)
    assert s.phase == "choose" and not lesson.wall(s, 0).any()         # the class sees nothing before the choice
    s = lesson.press(s, "\r", 0)
    assert s.phase == "show" and lesson.words(s, 0) == (lesson.TITLE,) and not s.play.running(1)
    s, now = _play(lesson.press(s, " ", 1), 1, 20)
    top = s.flight.top
    assert s.step == "asked" and s.play.at(now) == trial.t[top] and s.trial.at(s.play.at(now)).row == top
    assert lesson.words(s, now) == ("Ở đỉnh, bóng có dừng lại không?",)
    s = lesson.press(s, " ", now)
    assert s.step == "told" and lesson.words(s, now) == ("Vận tốc ngang: 2,2 m/s", "Vận tốc thẳng đứng: gần 0")
    s, now = _play(lesson.press(s, " ", now), now, now + 20)
    off = 100 * math.dist((1.2, 1.4), trial.xy[top])
    assert lesson.words(s, now) == ("Điểm cao nhất đo được của đoạn này", f"cách điểm đoán {off:.0f} cm (±11 cm)")
    assert "± is only the noise" in lesson.help_lines(s, now)[0]
    again = lesson.press(s, " ", now)
    assert again.step == "up" and again.play.at(now) == trial.t[s.flight.first] and again.play.running(now)
    back = lesson.press(s, "r", now)
    assert back.step == "up" and back.play.at(now + 9) == trial.t[s.flight.first]          # paused at the start
    new = lesson.press(s, "c", now)
    assert new == lesson.begin(trial.rect, True, draw.SYNTHETIC)                 # nothing of the last throw is left


def test_speed_and_pause_do_not_change_what_is_shown():
    s = _shown(_example())
    fast = lesson.press(lesson.press(s, "1", 0), " ", 0)
    assert [lesson.press(s, k, 0).speed for k in "14fs"] == [1, 0.25, 1, 0.25]
    slow = lesson.press(s, " ", 0)
    np.testing.assert_array_equal(lesson.wall(fast, 0.1), lesson.wall(slow, 0.4))
    held = lesson.press(slow, " ", 0.4)
    np.testing.assert_array_equal(lesson.wall(held, 99), lesson.wall(slow, 0.4))


def test_the_operator_can_choose_again_and_reads_what_the_class_has_seen():
    trial = _example()
    s, now = _shown(trial), 0.0
    assert not lesson.help_lines(lesson.loaded(lesson.begin(trial.rect, True), trial), 0)[2]
    said = []
    assert "±" not in lesson.help_lines(s, 0)[0]
    for key, wait in ((" ", 20), (" ", 0), (" ", 20)):                 # to the question, the velocity, the end
        s, now = _play(lesson.press(s, key, now), now, now + wait)
        back = lesson.press(s, "p", now)
        assert (back.phase, back.flight, back.target) == ("choose", s.flight, s.target)
        assert not lesson.wall(back, now).any()                        # the class does not watch the choice
        said.append(lesson.help_lines(back, now)[2])
    assert said == [f"THE CLASS HAS SEEN {w} of this throw" for w in ("THE QUESTION", "THE VELOCITY", "THE RESULT")]
    s = lesson.press(lesson.press(back, "right", now), "\r", now)       # another part: from its beginning, and paused
    assert s.step == "up" and s.play.start_s == trial.t[back.flight.first + 1] and not s.play.running(now + 1)
    assert "THE RESULT" in lesson.help_lines(lesson.press(s, "p", now), now)[2]            # that is not forgotten
    assert lesson.press(s, "c", now).seen == 0


def test_black_and_quit_work_in_every_phase():
    trial = _example()
    guess = lesson.click(lesson.begin(trial.rect, True), (1, 1))
    for s in (guess, lesson.loaded(guess, trial), _shown(trial),
              lesson.loaded(guess, None, timeline.NotEnough("why", "Bản ghi quá ngắn"))):
        dark = lesson.press(s, "b", 1)
        assert not lesson.wall(dark, 1).any() and not lesson.desk(dark, 1).any()
        assert "BLACK" in lesson.help_lines(dark, 1)[0]
        assert lesson.press(dark, "b", 1) == s
        assert lesson.press(s, "q", 1).phase == lesson.press(dark, "\x1b", 1).phase == "quit"


def test_the_operator_chooses_the_flight():
    t, one = _throw()
    two = _throw(vx=0.9, vy=3.9, end=0.7)[1]
    parts = [one, _hand(60, 1.0), two]
    n = [len(p) for p in parts]
    trial = _trial(np.arange(sum(n)) / 60, np.vstack(parts))
    s = lesson.loaded(lesson.click(lesson.begin(trial.rect, True), (1, 1)), trial)
    assert len(s.parts) == 2 and "part 1 of 2: 0.00 s to 0.83 s, 0.83 s of the 2.53 s measured there" \
        in lesson.help_lines(s, 0)[0]
    other = lesson.press(s, "n", 0)
    assert other.flight.first > n[0] and lesson.press(other, "n", 0).flight == s.flight
    a, b = other.flight.first, other.flight.stop
    for key, first, stop in (("right", a + 1, b), ("left", a - 1, b), ("down", a, b - 1),
                             ("up", a, min(b + 1, len(trial.t)))):
        f = lesson.press(other, key, 0).flight
        assert (f.first, f.stop) == (first, stop)
    s = other
    for _ in range(60):                                                # with the hand in it, it is no flight any more
        s = lesson.press(s, "left", 0)
    assert s.flight.top is None and "NO SCORE" in lesson.help_lines(s, 0)[2]
    assert lesson.press(other, "\r", 0).play.start_s == trial.t[a]


@pytest.mark.parametrize("case", ["gap", "carried", "outside", "cut"])
def test_without_a_supported_top_there_is_no_stop_no_question_and_no_score(case):
    t, xy = _throw(vy=5.6, end=1.1) if case == "outside" else _throw()
    trial = {"gap": lambda: _trial(t, xy, (t < 0.38) | (t > 0.52)), "outside": lambda: _trial(t, xy + (0, 0.7)),
             "carried": lambda: _trial(np.arange(240) / 60, _hand(60, 4)), "cut": lambda: _trial(t, xy)}[case]()
    s = _shown(trial, unfit=("the log ends early", lesson_main.CUT) if case == "cut" else None)
    why = {"gap": flight.NO_TOP, "carried": flight.NOT_FREE, "outside": lesson.OUTSIDE, "cut": lesson_main.CUT}[case]
    s, now, said = lesson.press(s, " ", 0), 0.0, set()
    while not (s.step == "down" and s.play.ended(now)):
        s, now = lesson.tick(s, now), now + 0.05
        said.add(lesson.words(s, now))
        assert now < 30
    assert lesson.words(s, now) == ("Chưa đủ dữ liệu", why) and "±" not in lesson.help_lines(s, now)[0]
    assert said <= {(lesson.TITLE,), (draw.LOST,), ("Chưa đủ dữ liệu", why)}
    assert not _has(lesson.wall(s, now), board.TOP).any()              # and no point is marked as the highest


def test_a_guess_from_after_the_throw_is_called_that_in_every_picture():
    trial = _example()
    before, after = _shown(trial), _shown(trial, capture=False)
    for now in (0, 3):
        a, b = (lesson.wall(lesson.press(s, " ", 0), now) for s in (before, after))
        assert (a[620:670, 96:560] != b[620:670, 96:560]).any()
        a[620:670, 96:560] = b[620:670, 96:560] = 0
        np.testing.assert_array_equal(a, b)
    s = lesson.begin(trial.rect, False)
    assert "after the throw" in lesson.help_lines(s, 0)[0]
    assert lesson.press(_shown(trial, capture=False), "c", 0).phase == "show"           # there is no camera to go to


def test_velocity_is_that_of_livekinematics_and_near_zero_only_within_the_noise():
    trial = _example()
    s = _shown(trial)
    v = lesson.velocity(s)
    assert v[0] == trial.v[s.flight.top][0] and v[1] == 0 and 0 < abs(trial.v[s.flight.top][1]) <= G * s.flight.spread_s
    trial.v.flags.writeable = True
    trial.v[s.flight.top] = -1.26, 0.9
    s = lesson.replace(s, flight=lesson.replace(s.flight, v_mps=(-1.2, 0.8)))              # not these: only the check
    assert lesson.words(lesson.replace(s, step="told"), 0) == ("Vận tốc ngang: 1,3 m/s", "Vận tốc thẳng đứng: 0,9 m/s")
    trial.v[s.flight.top] = -1.26, -0.9                                # as fast, but down
    assert lesson.velocity(s) is None
    short = _trial(*_throw(30, vy=2.2, end=0.45))                      # 7 pictures up to the top: no velocity yet
    s = _shown(short)
    assert s.flight.top is not None and lesson.words(lesson.replace(s, step="told"), 0) == (lesson.NO_SPEED,)
    why = short.v_why[s.flight.top]
    assert why and lesson.help_lines(lesson.replace(s, phase="choose"), 0)[2] == f"NO VELOCITY AT THE TOP: {why}"


@pytest.mark.parametrize("fps", [30, 60])
def test_a_velocity_that_does_not_fit_the_flight_is_not_said(fps):
    """Two pictures at the top 25 mm beside the ball: LiveKinematics is wrong by 0.4 m/s, the flight still looks free."""
    t, xy = _throw(fps)
    clean = _shown(_trial(t, xy))
    top = clean.flight.top
    assert lesson.words(lesson.replace(clean, step="told"), 0)[0] == "Vận tốc ngang: 1,8 m/s"
    assert "VELOCITY" not in lesson.help_lines(lesson.replace(clean, phase="choose"), 0)[2]
    xy[top - 1:top + 1, 0] -= 0.025
    trial = _trial(t, xy)
    s = _shown(trial)
    assert s.flight.top == top and abs(trial.v[top][0] - 1.8) > 0.4
    assert lesson.velocity(s) is None
    assert lesson.words(lesson.replace(s, step="told"), 0) == ("Không đo được vận tốc ở đỉnh",)
    told = lesson.help_lines(lesson.replace(s, phase="choose"), 0)[2]
    assert f"NO VELOCITY AT THE TOP: {np.hypot(*trial.v[top]):.1f} m/s, 1.8 fits the flight: just left the hand" in told
    assert "string or hand in front of the ball" in told and "--motion-to-photon-ms" in told
    assert 24 + glyphs.width(told, 11) < 1280                          # not made smaller


def test_at_the_top_just_after_the_hand_the_last_pictures_are_not_only_of_the_flight():
    """0.2 s after the hand, at 30 pictures a second. Without any fault in the measurements."""
    for seed in range(4):
        t, xy = _throw(30, vy=2.0, end=0.55)
        trial = _trial(np.arange(30 + len(t)) / 30, np.vstack([_hand(30, 1.0), xy]), seed=seed)
        s = _shown(trial)
        top = s.flight.top
        assert math.dist(trial.v[top], (1.8, 2.0 - G * (trial.t[top] - 1.0))) > 0.4
        assert not trial.v_why[top] and lesson.velocity(s) is None


def test_a_failed_recording_can_be_repeated_with_the_same_guess_only_while_nothing_was_shown():
    s = lesson.press(lesson.click(lesson.begin(RECT_, True), (1, 1)), "\r", 0)
    s = lesson.replace(s, kept="guess1.json")
    failed = lesson.loaded(s, None, timeline.NotEnough("no ball", "Không đo được vị trí nào của bóng"))
    np.testing.assert_array_equal(lesson.wall(failed, 0), draw.refusal("Không đo được vị trí nào của bóng"))
    again = lesson.press(failed, "a", 0)
    assert (again.phase, again.kept, again.target) == ("frozen", "guess1.json", (1, 1))
    assert lesson.press(failed, "c", 0).kept is None
    for s in (lesson.loaded(again, _example()), lesson.press(lesson.loaded(again, _example()), "\r", 0)):
        assert lesson.press(s, "a", 0).phase == s.phase                # the operator has seen the path: a new guess


RECT_ = (0.0, 0.0, 3.0, 1.5)


# ---------------------------------------------------------------- the guess's file
def _guess(path, target, trial, calib, **change):
    who = {"session": "s", "trial": trial}
    path.write_text(json.dumps({**lesson_main.guess_file(target, who, calib), **change}))
    return path


def test_only_the_guess_of_this_throw_and_this_calibration_is_used(tmp_path):
    calib, other = EXAMPLE[1], tmp_path / "other.json"
    other.write_text("{}")
    log = {"trial": "t1"}
    good = _guess(tmp_path / "g1.json", (1.25, 0.8), "t1", calib)
    assert lesson_main.guess_of(good, evidence.describe(good), log, calib) == ((1.25, 0.8), None)
    wrong = {"of another throw": (_guess(tmp_path / "g2.json", (1, 1), "t2", calib), log, calib),
             "another calibration": (good, log, other), "no manifest": (good, None, calib),
             "no guess from before": (_guess(tmp_path / "g3.json", (1, 1), "t1", calib, made="afterwards"), log, calib),
             "KeyError": (_guess(tmp_path / "g4.json", (1, 1), "t1", calib, calibration={}), log, calib),
             "FileNotFoundError": (tmp_path / "g5.json", log, calib)}
    for why, (path, *more) in wrong.items():
        target, (said, _) = lesson_main.guess_of(path, evidence.describe(path) if path.exists() else {}, *more)
        assert target is None and why in said, why


def test_a_guess_that_was_changed_after_it_was_frozen_gets_no_score(tmp_path):
    """And without a manifest nobody says that the guess is that of another throw."""
    log, calib = tmp_path / "positions1.csv", tmp_path / "room1.json"
    log.write_bytes(EXAMPLE[0].read_bytes())
    calib.write_bytes(EXAMPLE[1].read_bytes())
    evidence.write_manifest(log, "position_log", session="s", trial="t1", calibration=calib)
    guess = _guess(tmp_path / "guess1.json", (1.2, 1.4), "t1", calib)
    s = lesson.replace(lesson.begin(RECT_, True), phase="frozen", target=(1.2, 1.4), kept=str(guess),
                       seal=evidence.describe(guess))
    assert lesson_main.load(s, log, calib).flight.top is not None
    kept = guess.read_bytes()
    _guess(guess, (0.7, 1.2), "t1", calib)
    changed = lesson_main.load(s, log, calib)
    assert changed.flight.top is None and changed.target == (1.2, 1.4) and changed.flight.vi == lesson_main.CHANGED
    assert "changed or exchanged" in changed.flight.why
    guess.write_bytes(kept)
    evidence.manifest_path(log).unlink()
    lost = lesson_main.load(s, log, calib)
    assert lost.flight.top is None and lost.flight.vi == lesson_main.UNKNOWN and "no manifest" in lost.flight.why


# ---------------------------------------------------------------- the whole lesson, with a simulated camera
class Stage(Room):
    """test_hardware's room, and an operator at the lesson's window. picture(t, projector frame) gets the time since the
    camera was opened. operator: a generator that yields the next key, a click as (u, v), or None for doing nothing."""
    NAMES = {"\r": 13, "left": 0xFF51, "up": 0xFF52, "right": 0xFF53, "down": 0xFF54}

    def __init__(self, monkeypatch, picture, operator, ends, **more):
        """ends: how many camera pictures each recording has until q."""
        super().__init__(monkeypatch, lambda t, out: picture(t - self.opened / 60, out), frames=10 ** 6, **more)
        self.opened, self.ends, self.now, self.seen, self.mouse = 0, list(ends), 100.0, [], None
        self.desk = self.beamer = None                                 # what the two windows show now
        self.operator = operator(self)
        monkeypatch.setattr(lesson_main, "clock", self._time)
        monkeypatch.setattr(cv2, "waitKeyEx", self._key_ex)
        monkeypatch.setattr(cv2, "setMouseCallback", self._mouse)
        monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
        monkeypatch.setattr("builtins.input", self._answer)
        self.questions, self.reply = [], "y"

    def used(self):
        """What was opened, windows and cameras."""
        return [e[1] for e in self.events if e[0] in ("open", "camera")]

    def _answer(self, question):
        self.questions.append(question)
        return self.reply

    def _time(self):
        return self.now

    def _mouse(self, name, f, *_):
        self.mouse = f

    def _open(self, index):
        self.opened = self.i
        self.keys[self.i + self.ends.pop(0)] = "q"
        return super()._open(index)

    def _show(self, name, img):
        super()._show(name, img)
        self.events.append(("show", name))
        if name == lesson_main.OPERATOR:
            self.desk = img.copy()
        if name == hardware.PROJECTOR:
            self.beamer = img.copy()

    def _key_ex(self, ms):
        self.now += max(ms, 5) / 1000
        act = next(self.operator)
        if isinstance(act, tuple):
            self.mouse(cv2.EVENT_LBUTTONDOWN, *act, 0, None)
            return -1
        return -1 if act is None else self.NAMES.get(act) or ord(act)


@pytest.fixture(scope="module")
def film(sim):
    """picture(t, projector frame): one second of empty wall, then a ball that flies and lies where it fell. empty: no
    ball at all. top: the highest point, in the metres of the room file."""
    wall = [f.image for f in render_clip(_Nobody(), sim.cam, 60.0, CLEAN, 11)][:20]
    scene = Projectile("throw", 1.0, x0=0.9, y0=0.7, vx=2.0, vy=4.2, t0=0.0, floor=0.3)
    ball = [f.image for f in render_clip(scene, sim.cam, 60.0, CLEAN, 11)]

    def picture(t, out):
        i = round(t * 60)
        return _lit(wall[i % 20] if i < 60 else ball[min(i - 60, len(ball) - 1)], out, sim, 1.5)
    top = scene.pos(np.array([4.2 / G]))[0] - (0.5, 0.4)               # the marks begin there: wall metres of the room
    return SimpleNamespace(picture=picture, empty=lambda t, out: _lit(wall[round(t * 60) % 20], out, sim, 1.5), top=top)


SESSION = "20261224T200000-abc123"


@pytest.fixture
def visit(room_file, tmp_path):
    """A visit's folder with a calibration."""
    folder = tmp_path / "visit"
    folder.mkdir()
    (folder / "room1.json").write_bytes(room_file.read_bytes())
    evidence.write_manifest(folder / "room1.json", "calibration", session=SESSION)
    return folder


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _wait(stage, s):
    end = stage.now + s
    while stage.now < end:
        yield None


def _uv(rect, xy):
    return tuple(int(round(v)) for v in board.place(rect).px(xy)[0])


def test_the_whole_lesson_twice(visit, film, monkeypatch, capsys):
    """Guess, throw, choose, watch, once more. The files, the windows and the two pictures are checked on the way."""
    rect = timeline.rect_of(hardware.read_room(visit / "room1.json"))
    first, second = (float(film.top[0]) + 0.3, float(film.top[1])), (0.5, 0.5)
    pictures = {}

    def operator(st):
        yield (400, 30)                                                # the title: no place on the wall
        yield "\r"
        assert not list(visit.glob("guess*"))
        yield _uv(rect, (2.0, 1.0))
        yield _uv(rect, first)
        yield None
        pictures["guess"] = st.desk
        assert ("open", hardware.PROJECTOR) not in st.events           # nothing on the projector before the throw
        yield "\r"
        # ---- recorded
        assert st.released == 1 and st.events[-1] != ("show", hardware.LAPTOP)
        kept = _json(visit / "guess1.json")
        assert kept["apex_m"] == pytest.approx(first, abs=0.006) and kept["made"] == "before"
        assert not st.beamer.any()                                     # black while the operator chooses
        pictures["choose"] = st.desk
        yield "\r"
        yield None
        yield " "
        yield from _wait(st, 4)                                        # a quarter of the speed: up to the top
        pictures["asked"] = st.beamer
        yield " "
        yield None
        pictures["told"] = st.beamer
        yield " "
        yield from _wait(st, 6)
        pictures["end"] = st.beamer
        yield "c"
        yield None
        assert not st.beamer.any()                                     # the guess is not on the wall
        yield _uv(rect, second)
        yield "\r"
        # ---- recorded
        for _ in range(30):
            yield "q"                                                  # the one that ended the recording: still held
        yield "\r"
        yield from _wait(st, 1.1)
        yield "q"

    stage = Stage(monkeypatch, film.picture, operator, ends=[125, 125])
    assert _run("lesson", "--run", str(visit), "--display", "1", "--motion-to-photon-ms", "60") == 0
    assert sorted(p.name for p in visit.iterdir()) == sorted(
        ["room1.json", "room1.json.manifest.json"]
        + [f"{s}{n}.{e}" for n in (1, 2) for s, e in (("guess", "json"), ("lesson", "json"), ("positions", "csv"),
                                                      ("positions", "csv.manifest.json"))])
    trials = []
    for n, target in ((1, first), (2, second)):
        guess, log = _json(visit / f"guess{n}.json"), _json(visit / f"positions{n}.csv.manifest.json")
        bound = _json(visit / f"lesson{n}.json")
        assert guess["trial"] == log["trial"] == bound["trial"] and guess["utc"] <= log["started_utc"]
        assert guess["session"] == log["session"] == bound["session"] == SESSION
        assert guess["apex_m"] == pytest.approx(target, abs=0.006)
        room = evidence.describe(visit / "room1.json")
        assert guess["calibration"] == log["calibration"] == bound["calibration"] == room
        assert bound["guess"] == evidence.describe(visit / f"guess{n}.json")
        assert bound["log"] == evidence.describe(visit / f"positions{n}.csv") == log["file"]
        trials.append(guess["trial"])
    assert trials[0] != trials[1]
    out = capsys.readouterr().out
    assert len(stage.questions) == 1 and "for the lesson" in stage.questions[0] and "projector is free again" in out
    names = [e for e in stage.events if e[0] in ("open", "close", "camera")]
    for k in [i for i, e in enumerate(names) if e[0] == "camera"]:     # each recording has the projector for itself
        assert names[k - 2:k] in ([("open", hardware.LAPTOP), ("open", hardware.PROJECTOR)],
                                  [("open", hardware.PROJECTOR), ("open", hardware.LAPTOP)])
        before = names[:k - 2]
        for w in (hardware.PROJECTOR, lesson_main.OPERATOR):
            assert before.count(("open", w)) <= before.count(("close", w))
    # what the lesson says is right for this throw
    trial = timeline.load(visit / "positions1.csv", visit / "room1.json")
    f = flight.examine(trial, *flight.propose(trial)[0])
    assert abs(trial.xy[f.top] - film.top).max() < 0.06 + f.spread_m and abs(trial.xy[f.top, 1] - film.top[1]) < 0.02
    s = lesson.replace(_shown(trial, tuple(_json(visit / "guess1.json")["apex_m"])), step="asked")
    np.testing.assert_array_equal(pictures["asked"], lesson.wall(lesson.replace(s, play=s.play.seek(1e9, 0)), 0))
    assert (pictures["told"] != pictures["asked"]).any() and _has(pictures["end"], board.TOP).any()
    assert 24 <= 100 * math.dist(first, trial.xy[f.top]) <= 36 and not _has(pictures["asked"], (0, 255, 0)).any()


def _session(monkeypatch, film, run):
    """What `run` prints, writes and shows while the camera is open, without the names of files."""
    shown = []

    def operator(st):
        yield (400, 400)
        yield "\r"
        while True:
            yield from _wait(st, 1.2)
            yield "q"
    stage = Stage(monkeypatch, film.picture, operator, ends=[110])
    show = stage._show

    def keep(name, img):
        if len(stage.events) and any(e[0] == "camera" for e in stage.events) and not stage.released:
            shown.append((name, img.shape, hashlib.sha256(img.tobytes()).digest()))     # 300 pictures are 0.8 GB
        show(name, img)
    monkeypatch.setattr(cv2, "imshow", keep)
    run()
    return shown, stage


def test_the_recording_is_that_of_app_projector_unchanged(visit, film, monkeypatch, capsys):
    """The same text, the same log, the same pictures on both screens as `app --projector --log-positions`."""
    room = str(visit / "room1.json")
    plain, a = _session(monkeypatch, film, lambda: _run(
        "app", "--projector", room, "--log-positions", str(visit / "x.csv"), "--display", "1", "--motion-to-photon-ms",
        "60"))
    said = capsys.readouterr().out
    in_lesson, b = _session(monkeypatch, film, lambda: _run(
        "lesson", "--run", str(visit), "--display", "1", "--motion-to-photon-ms", "60"))
    out = capsys.readouterr().out
    assert plain == in_lesson and len(plain) > 100
    assert (visit / "x.csv").read_bytes() == (visit / "positions1.csv").read_bytes()
    assert a.asked == b.asked
    text = [t.replace("x.csv", "positions1.csv").splitlines() for t in (said, out)]
    ends = [[next(i for i, ln in enumerate(t) if word in ln) for word in ("calibration ", "no video kept")]
            for t in text]
    text = [t[i:j + 1] for t, (i, j) in zip(text, ends)]
    assert text[0] == text[1] and len(text[0]) > 5
    assert "for compare: " in said and "for compare: " not in out            # no film is made of a lesson
    x, y = _json(visit / "x.csv.manifest.json"), _json(visit / "positions1.csv.manifest.json")
    for m in (x, y):
        for k in ("session", "trial", "started_utc", "written_utc", "file"):
            m.pop(k)
    loop = [m["settings"].pop("loop_software_only_not_the_latency") for m in (x, y)]
    ms = [m.pop("ms") for m in loop]
    assert loop[0] == loop[1] and ms[0].keys() == ms[1].keys()              # how long the computer took differs each time
    assert x == y


def test_the_lesson_keeps_the_projector_while_the_throw_is_recorded(visit, film, monkeypatch, capsys):
    """From the first question to the end, no other command gets it, and the recording is not refused for that. The
    calibration may be one of another visit."""
    tried = []

    def picture(t, out):
        with pytest.raises(projector_lock.Busy, match="livewall lesson"), projector_lock.hold("replay"):
            pass
        tried.append(t)
        return film.picture(t, out)

    def operator(st):
        yield (400, 400)
        yield "\r"
        yield from _wait(st, 1.2)
        yield "q"
    Stage(monkeypatch, picture, operator, ends=[60])
    monkeypatch.chdir(visit.parent)
    new = visit.parent / "runs" / evidence.new_id()                    # with the calibration of another visit
    new.mkdir(parents=True)
    assert _run("lesson", "--run", "last", "--calib", str(visit / "room1.json"), "--display", "1") == 0
    assert {p.name for p in new.iterdir()} == {"guess1.json", "positions1.csv", "positions1.csv.manifest.json",
                                               "lesson1.json"}
    assert len(tried) > 20 and "in use" not in capsys.readouterr().err
    with projector_lock.hold("replay"):
        pass


def test_a_recording_without_a_ball_can_be_done_again_with_the_same_guess(visit, film, monkeypatch):
    def operator(st):
        yield (300, 400)
        yield "\r"
        yield None
        why = "Không đo được vị trí nào của bóng"
        np.testing.assert_array_equal(st.beamer, draw.refusal(why))
        yield "a"
        yield "\r"
        yield None
        assert _has(st.beamer, draw.GUESS).any()                       # the throw is shown, with the guess
        yield from _wait(st, 1.2)
        yield "q"
    stage = Stage(monkeypatch, lambda t, out: (film.picture if stage.released else film.empty)(t, out), operator,
                  ends=[60, 125])
    assert _run("lesson", "--run", str(visit), "--display", "1") == 0
    assert not (visit / "guess2.json").exists() and not stage.ends
    trial = _json(visit / "guess1.json")["trial"]
    for n in (1, 2):
        assert _json(visit / f"positions{n}.csv.manifest.json")["trial"] == trial
        assert _json(visit / f"lesson{n}.json")["guess"] == evidence.describe(visit / "guess1.json")


def test_a_camera_that_is_not_there_costs_no_guess(visit, film, monkeypatch, capsys):
    """The session ends at once with an error. Plug it in, press a."""
    def operator(st):
        yield (300, 400)
        yield "\r"
        yield None
        assert "nothing was recorded" in lesson.help_lines(states[-1], 0)[0]
        np.testing.assert_array_equal(st.beamer, draw.refusal(lesson_main.FAILED))
        assert (visit / "guess1.json").is_file() and not list(visit.glob("positions*"))
        plugged.append(True)
        yield "a"
        yield "\r"
        yield from _wait(st, 1.1)
        yield "q"
    states, plugged, wall = [], [], lesson.wall
    monkeypatch.setattr(lesson, "wall", lambda s, *a: states.append(s) or wall(s, *a))
    stage = Stage(monkeypatch, film.picture, operator, ends=[125, 125])
    monkeypatch.setattr(stage, "isOpened", lambda: bool(plugged))
    assert _run("lesson", "--run", str(visit), "--display", "1") == 0
    assert "cannot open webcam 0" in capsys.readouterr().err and states[-1].flight.top is not None
    assert not (visit / "guess2.json").exists() and (visit / "positions1.csv").is_file()


@pytest.mark.parametrize("args, why", [
    ([], "give --run"), (["--run", "x", "--example"], "give --run"), (["--log", "x.csv"], "--log and --calib"),
    (["--run", "x"], "needs the projector"), (["--example", "--motion-to-photon-ms", "60"], "goes with --run"),
    (["--run", "nowhere", "--display", "1"], "there is no folder nowhere"),
    (["--run", "EMPTY", "--display", "1"], "no calibration yet"),
    (["--run", "new", "--display", "1"], "`calibrate --run new` first, then `lesson --run last`"),
    (["--run", "new", "--calib", "ROOM", "--display", "1"], "`calibrate --run new` first, then `lesson --run last`"),
    (["--run", "VISIT", "--display", "1", "--motion-to-photon-ms", "0.06"], "in milliseconds")])
def test_wrong_arguments_are_named_before_anything_opens(args, why, visit, tmp_path, monkeypatch, capsys):
    stage = Stage(monkeypatch, None, lambda st: iter(()), ends=[])
    (tmp_path / "none").mkdir()
    names = {"EMPTY": str(tmp_path / "none"), "VISIT": str(visit), "ROOM": str(visit / "room1.json")}
    assert _run("lesson", *(names.get(a, a) for a in args)) == 2 and why in capsys.readouterr().err
    assert not stage.used() and not stage.questions


def test_without_a_yes_there_is_no_lesson(visit, monkeypatch, capsys):
    stage = Stage(monkeypatch, None, lambda st: iter(()), ends=[])
    stage.reply = ""
    assert _run("lesson", "--run", str(visit), "--display", "1") == 1
    assert not stage.used() and len(list(visit.iterdir())) == 2 and "was not taken" in capsys.readouterr().err
    assert _run("lesson", "--example", "--display", "1") == 1
    assert "while a throw is recorded" in stage.questions[0]             # and nothing is recorded with --example
    assert "a throw that is there already" in stage.questions[1] and "record" not in stage.questions[1]


def test_a_recorded_log_gets_a_guess_from_after_the_throw(tmp_path, monkeypatch, capsys):
    """Its file says so and names the log; the log's own files are not touched. A cut log is shown without a score."""
    log, calib = tmp_path / "positions1.csv", tmp_path / "room1.json"
    log.write_bytes(EXAMPLE[0].read_bytes())
    calib.write_bytes(EXAMPLE[1].read_bytes())
    evidence.write_manifest(log, "position_log", session="s", trial="t7", calibration=calib, complete=False,
                            problem="the camera stopped")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    states, desk = [], lesson.desk
    monkeypatch.setattr(lesson, "desk", lambda s, *a: states.append(s) or desk(s, *a))

    def operator(st):
        yield (300, 400)
        yield "\r"
        yield "\r"
        yield " "
        yield from _wait(st, 6)
        yield "q"
    stage = Stage(monkeypatch, None, operator, ends=[])
    assert _run("lesson", "--log", str(log), "--calib", str(calib)) == 0
    assert not stage.questions and stage.used() == [lesson_main.OPERATOR]
    guess = _json(tmp_path / "guess1.json")
    assert guess["made"] == "afterwards" and guess["trial"] == "t7" and guess["log"] == evidence.describe(log)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.name in before} == before
    assert lesson.words(states[-1], stage.now) == ("Chưa đủ dữ liệu", lesson_main.CUT)
    out = capsys.readouterr().out
    assert "ends early: the camera stopped" in out and "a guess after the throw" in out


def test_the_example_needs_nothing_and_leaves_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    stage = Stage(monkeypatch, None, lambda st: iter([(300, 400), "\r", "\r", *[None] * 40, "q"]), ends=[])
    assert _run("lesson", "--example") == 0 and not list(tmp_path.iterdir()) and stage.desk.any()
    assert "SYNTHETIC" in capsys.readouterr().out and stage.used() == [lesson_main.OPERATOR]


def test_a_log_that_cannot_be_shown_is_said_on_every_screen(tmp_path, monkeypatch, capsys):
    log = tmp_path / "p.csv"
    log.write_bytes(EXAMPLE[0].read_bytes().split(b"\n")[0] + b"\n")
    stage = Stage(monkeypatch, None, lambda st: iter([None, "a", "\r", *[None] * 40, "q"]), ends=[])
    assert _run("lesson", "--log", str(log), "--calib", str(EXAMPLE[1]), "--display", "1") == 1
    np.testing.assert_array_equal(stage.beamer, draw.refusal("Bản ghi trống: camera chưa gửi hình nào"))
    assert "refused" in capsys.readouterr().err and len(list(tmp_path.iterdir())) == 1


def test_a_mistyped_name_is_a_wrong_argument(tmp_path, monkeypatch, capsys):
    stage = Stage(monkeypatch, None, lambda st: iter([None, "\r", *[None] * 40, "q"]), ends=[])
    assert _run("lesson", "--log", str(tmp_path / "thorw.csv"), "--calib", str(EXAMPLE[1]), "--display", "1") == 2
    np.testing.assert_array_equal(stage.beamer, draw.refusal("Không tìm thấy bản ghi"))
    assert "there is no file" in capsys.readouterr().err and not list(tmp_path.iterdir())


def test_the_lesson_starts_no_thread_and_opens_no_socket():
    """Nothing beside the measurement: the modules know no way to, and no other command loads them."""
    for f in ("lesson", "lesson_main", "board", "flight", "gravity", "pendulum"):
        code = ast.parse((ROOT / f"livewall/replay/{f}.py").read_text(encoding="utf-8"))
        names = {a.name for n in ast.walk(code) if isinstance(n, ast.Import) for a in n.names} \
            | {n.module for n in ast.walk(code) if isinstance(n, ast.ImportFrom)}
        assert not names & {"threading", "multiprocessing", "concurrent.futures", "asyncio", "socket", "subprocess"}
        assert not any(re.match(r"livewall\.(synth|metrics|bench)", n) for n in names)
