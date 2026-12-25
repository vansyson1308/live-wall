"""Unit tests of "Nếu trọng lực yếu hơn?" (livewall/replay/gravity.py and its place in the lesson). All throws are
calculated: nothing here is a measurement. The true ball is integrated here, step by step and with the air; it knows
nothing of the fit that it judges."""
import ast
import math
import re

import cv2
import numpy as np
import pytest
from test_lesson import (ROOT, Stage, _fits_above_the_panels, _has, _own_lock, _play, _shown,  # noqa: F401 (a fixture)
                         _throw, _trial)

from livewall.replay import board, draw, flight, glyphs, gravity, lesson, lesson_main, timeline
from livewall.replay.main import EXAMPLE

HALF, MARS, MOON = (g for _, g in gravity.WEAKER)
STEP = 1 / 1200


def _fly(p, v, g, s, grams=None, hit=None, towards=0.0):
    """Places and velocities every STEP for s seconds (midpoint rule). grams: a 66 mm ball with air drag, None: no air.
    hit: (time, change of velocity). towards: m/s to a camera 4 m from the wall, that sees the ball on the wall."""
    p, v, out = np.array([*p, 0.0]), np.array([*v, towards]), []
    drag = 0.5 * 1.2 * 0.47 * math.pi * 0.033 ** 2 / (grams / 1000) if grams else 0.0

    def pull(v):
        return -drag * np.linalg.norm(v) * v - (0, g, 0)
    for i in range(round(s / STEP) + 1):
        if hit and i == round(hit[0] / STEP):
            v = v + (*hit[1], 0)
        out.append((*((p[:2] - (1.5, 0.9)) * 4 / (4 - p[2]) + (1.5, 0.9)), *v[:2]))
        middle = v + pull(v) * STEP / 2
        p, v = p + middle * STEP, v + pull(middle) * STEP
    return np.array(out)


def _log(path, fps=60, **more):
    rows = np.arange(0, len(path), round(1 / fps / STEP))
    return _trial(rows * STEP, path[rows, :2], **more), rows


@pytest.mark.parametrize("fps", [30, 60])
@pytest.mark.parametrize("grams", [None, 60, 35, 20])
def test_the_curve_is_where_the_ball_would_be(grams, fps):
    """From the ball's true place and velocity at that moment, also with air, of which the model knows nothing: for the
    lightest ball and a whole throw that is up to 20 cm at the end."""
    for seed in range(6):
        true = _fly((0.3, 0.3), (1.0 + seed / 4, 4.6 - seed / 6), 9.81, 0.9, grams)
        trial, rows = _log(true, fps, seed=seed, noise=0.003 if grams else 0.0)
        fit, top = gravity.fitted(trial, 0, len(rows)), flight.examine(trial, 0, len(rows)).top
        for g in (HALF, MARS, MOON):
            for row, limit in ((top, 0.04), (0, 0.22 if grams == 20 else 0.16)):
                m, i = fit.model(float(trial.t[row]), g), rows[row]
                left = _fly(true[i, :2], true[i, 2:], g, trial.t[-1] - trial.t[row], grams)
                off = np.linalg.norm(m.at(trial.t[-1])[0] - left[-1, :2])
                assert off < (limit if grams else 0.002), (g, row, seed)
                assert np.linalg.norm(np.subtract(m.xy_m, true[i, :2])) < 0.03
                assert np.linalg.norm(np.subtract(m.v_mps, true[i, 2:])) < 0.3


def test_the_model_begins_with_the_ball_and_falls_with_the_chosen_gravity_alone():
    trial = _trial(*_throw(), noise=0)
    fit = gravity.fitted(trial, 0, len(trial.t))
    for g in (HALF, MOON):
        m = fit.model(0.4, g)
        np.testing.assert_allclose(m.at(0.4)[0], [0.6 + 1.8 * 0.4, 0.2 + 4.4 * 0.4 - 9.81 / 2 * 0.16], atol=1e-6)
        s = np.arange(0, 0.4, 0.01)
        np.testing.assert_allclose(np.diff(m.at(0.4 + s)[:, 1], 2), -g * 0.01 ** 2, atol=1e-12)
        np.testing.assert_allclose(np.diff(m.at(0.4 + s)[:, 0], 2), 0, atol=1e-12)
    np.testing.assert_allclose(fit.model(0.4, 9.81).at(trial.t), trial.xy, atol=1e-6)     # the same throw again


def _refused(trial, first=0, stop=None):
    with pytest.raises(timeline.NotEnough) as e:
        gravity.fitted(trial, first, stop or len(trial.t))
    assert str(e.value).isascii() and not glyphs.missing(e.value.vi)
    return e.value.vi


def test_a_flight_that_the_model_does_not_describe_is_refused():
    up = (0.3, 0.3), (1.8, 4.4), 9.81, 0.85, 45
    hits = [_refused(_log(_fly(*up, hit=(0.35, (0.5 * math.cos(seed), 0.5 * math.sin(seed)))), seed=seed)[0])
            for seed in range(12)]
    assert set(hits) == {gravity.SUDDEN, flight.NOT_FREE} and hits.count(gravity.SUDDEN) >= 5
    for seed in range(5):
        assert _refused(_log(_fly(*up, towards=2.5), seed=seed)[0]) in (gravity.SUDDEN, gravity.POOR, flight.NOT_FREE)
        assert gravity.fitted(_log(_fly(*up), seed=seed)[0], 0, 52).off_m < 0.01
    feather = _fly((0.3, 0.3), (5.5, 3.0), 9.81, 0.7, 12)
    assert _refused(_log(feather)[0]) in (gravity.POOR, flight.NOT_FREE)


@pytest.mark.parametrize("hole, ok", [(4, True), (5, True), (7, False)])
def test_a_part_with_a_long_hole_is_refused(hole, ok):
    t, xy = _throw()
    seen = np.ones(len(t), bool)
    seen[35:35 + hole] = False
    trial = _trial(t, xy, seen)
    if ok:
        assert gravity.fitted(trial, 0, len(t))
    else:
        assert _refused(trial) == gravity.HOLE


def test_too_few_measurements_are_refused():
    trial = _trial(*_throw(30, end=0.5))
    assert _refused(trial, 0, 11) == flight.SHORT and gravity.fitted(trial, 0, 12)


def test_without_a_measured_top_the_model_can_still_begin_with_the_throw():
    trial = _trial(*_throw(end=0.4))
    assert flight.examine(trial, 0, len(trial.t)).vi == flight.NO_TOP
    s, now = _play(lesson.press(_shown(trial), " ", 0), 0, 4)
    s = lesson.press(s, "g", now)
    assert s.model.t0 == trial.t[0] and lesson.press(s, "t", now).model == s.model
    assert "t other beginning" not in lesson.help_lines(s, now)[1]


@pytest.mark.parametrize("why", [("the log ends early", lesson_main.CUT), ("another guess", lesson_main.FOREIGN)])
def test_a_throw_without_a_score_has_its_curve_from_the_top_all_the_same(why):
    """What is wrong with the guess or with the end of the log says nothing against the highest point."""
    trial = timeline.load(*EXAMPLE)
    s, now = _play(lesson.press(_shown(trial, unfit=why), " ", 0), 0, 9)
    assert s.step == "down" and s.flight.top is None and lesson.words(s, now) == (draw.NOT_ENOUGH, why[1])
    s = lesson.press(s, "g", now)
    first, stop = s.flight.first, s.flight.stop
    assert s.model.t0 == trial.t[flight.examine(trial, first, stop).top] > trial.t[first]
    assert "t other beginning" in lesson.help_lines(s, now)[1]
    begins = lesson.press(s, "t", now)
    assert begins.model.t0 == trial.t[first] and lesson.press(begins, "t", now).model == s.model


# ---------------------------------------------------------------- in the lesson
def _asked(trial=None):
    """After the throw was shown and its distance said: (state, time)."""
    s, now = _play(lesson.press(_shown(trial or timeline.load(*EXAMPLE)), " ", 0), 0, 4)
    s, now = _play(lesson.press(lesson.press(s, " ", now), " ", now), now, now + 4)
    assert s.step == "down" and s.play.ended(now)
    return s, now


def test_the_order_of_the_question():
    s, now = _asked()
    said, seen = lesson.words(s, now), lesson.wall(s, now)
    assert "g weaker gravity" in lesson.help_lines(s, now)[1]
    for name, g in gravity.WEAKER:
        s = lesson.press(s, "g", now)
        assert s.model.g == g and s.play.at(now) == s.model.t0 == s.trial.t[s.flight.top] and not s.play.running(now)
        assert lesson.words(s, now) == (lesson.WEAKER, f"Trọng lực {name}, {g} m/s²".replace(".", ","))
        s, now = _play(lesson.press(s, " ", now), now, now + 1)
        middle = s.play.at(now)
        assert s.model.t0 < middle < s.trial.t[s.flight.stop - 1]
        s, now = _play(s, now, now + 4)
        assert s.play.at(now) == pytest.approx(s.trial.t[s.flight.stop - 1]) and s.step == "model"
    begins = lesson.press(s, "t", now)
    assert begins.model.t0 == s.trial.t[s.flight.first] and begins.model.g == s.model.g
    again = lesson.press(s, "r", now)
    assert again.play.at(now) == s.model.t0 and not again.play.running(now) and again.model == s.model
    s = lesson.press(s, "g", now)
    assert s.step == "down" and s.model is None and lesson.words(s, now) == said
    np.testing.assert_array_equal(lesson.wall(s, now), seen)
    s = lesson.press(s, "g", now)
    assert lesson.press(s, "c", now).model is None
    other = lesson.press(s, "p", now)                                      # another part, without a curve from this one
    assert other.phase == "choose" and other.model is None and "SEEN THE RESULT" in lesson.help_lines(other, now)[2]
    assert lesson.press(other, "\r", now).step == "up"


def test_before_the_end_of_the_throw_the_key_does_nothing():
    s, now = _shown(timeline.load(*EXAMPLE)), 0.0
    for _ in range(3):
        assert lesson.press(s, "g", now) == lesson.tick(s, now)
        s, now = _play(lesson.press(s, " ", now), now, now + 0.5)
        assert lesson.press(s, "g", now).step == s.step != "model"
        s, now = _play(s, now, now + 4) if s.step == "up" else (s, now)


def test_as_long_as_a_curve_is_there_it_is_called_calculated_and_has_no_number_of_its_own():
    s, now = _asked()
    s = lesson.press(s, "g", now)
    for start in range(2):
        still = lesson.wall(s, now)
        curve = _has(still, board.MODEL)[104:612]
        assert curve.any() and curve.sum() < 1700                          # only the two marks where it begins
        s = lesson.press(s, " ", now)
        for _ in range(40):
            s, now = _play(s, now, now + 0.1)
            one, two = lesson.words(s, now)
            assert one == "Mô phỏng: trọng lực một nửa Trái Đất, 4,9 m/s²" and two == lesson.ASSUMED
            assert re.findall(r"[\d,]*\d", one + two) == ["4,9"]
        s = lesson.press(s, "t", now)
    trial = _trial(*_throw())                                              # the class reads nothing of a measured g
    g = -2 * gravity.fitted(trial, 0, len(trial.t)).y[0]
    s, now = _asked(trial)
    s = lesson.press(s, "g", now)
    assert abs(g - 9.81) < 0.5 and not any(f"{g:.1f}" in t for t in lesson.help_lines(s, now))


def test_the_curve_ends_at_the_border_and_leaves_what_was_measured_as_it_is():
    trial = _trial(*_throw())
    part, end = (0, len(trial.t)), float(trial.t[-1])
    m = gravity.fitted(trial, *part).model(0.0, MOON)
    plain = board.board(trial.rect, trial=trial, part=part, t=end)
    img = board.board(trial.rect, trial=trial, part=part, t=end, model=m)
    pink = _has(img, board.MODEL)[:612]
    assert not pink[:148].any() and pink[148:156, :852].any() and pink[148:156, 890:].any()    # up to there, twice
    assert (pink[150:160].sum(axis=1) < 40).all()                                    # and nothing along the border
    left = board.place(trial.rect).px(m.at(np.arange(0, end, 0.01)))
    inside = left[(left[:, 1] > 200) & (left[:, 1] < 420)]
    hit = [pink[int(v) - 4:int(v) + 5, int(u) - 4:int(u) + 5].any() for u, v in inside]
    assert 0.4 < np.mean(hit) < 1.0                                                        # dashes, on the curve
    for colour in (draw.PATH, draw.WHITE):
        measured = _has(plain, colour)[104:612]
        assert _has(img, colour)[104:612][measured].mean() > 0.995                         # nothing lies over it


@pytest.mark.parametrize("fps", [30, 60])
def test_between_two_pictures_the_calculated_ball_is_not_ahead_of_the_measured_one(fps):
    t, xy = _throw(fps)
    trial, begins = _trial(t, xy), int(np.argmax(xy[:, 1]))
    m = gravity.fitted(trial, 0, len(t)).model(float(t[begins]), MOON)
    right = {}
    for now in t[-1] - np.arange(9) / 240:                                 # late: there the diamond is clear of the ring
        img, row = board.board(trial.rect, trial=trial, part=(0, len(t)), t=now, model=m), trial.at(now).row
        pink, white = _has(img, board.MODEL)[156:570], _has(img, draw.WHITE)[156:570]
        ring = board.place(trial.rect).px(xy[row])[0, 0]
        cross = 890 + int(np.argmax(white[:, 890:].sum(axis=0)))           # the line through the ball in the height panel
        for name, end, ball in (("diagram", np.flatnonzero(pink[:, :852].any(axis=0))[-1], ring),
                                ("height", 890 + np.flatnonzero(pink[:, 890:].any(axis=0))[-1], cross)):
            right.setdefault(name, []).append(end - ball)                  # to the right corner of the diamond
    assert all(np.ptp(v) <= 3 and 17 < np.median(v) < 25 for v in right.values()), right


@pytest.mark.parametrize("size", [(1920, 1080), (1280, 800), (1024, 768)])
def test_the_curve_scales_with_the_picture(size):
    trial = _trial(*_throw())
    m = gravity.fitted(trial, 0, len(trial.t)).model(float(trial.t[26]), HALF)
    img = board.board(trial.rect, trial=trial, part=(0, len(trial.t)), t=9.0, model=m, size=size)
    u, v = board.place(trial.rect, size).px(m.at(trial.t[-1]))[0]
    r = round(19 * min(size[0] / 1280, size[1] / 720))
    assert _has(img, board.MODEL)[round(v) - r - 2:round(v) - r + 3, round(u) - 2:round(u) + 3].any()     # its diamond


def test_a_throw_without_a_model_says_why_and_the_way_back_is_the_same_key():
    t, xy = _throw()
    seen = np.ones(len(t), bool)
    seen[36:44] = False
    s, now = _asked(_trial(t, xy, seen))
    end = lesson.words(s, now)
    s = lesson.press(s, "g", now)
    assert s.model is None and lesson.words(s, now) == (lesson.NO_MODEL, gravity.HOLE)
    assert "no model" in lesson.help_lines(s, now)[0] and not _has(lesson.wall(s, now), board.MODEL).any()
    assert lesson.words(lesson.press(s, "g", now), now) == end and lesson.press(s, "t", now) == s


def test_a_beginning_outside_the_diagram_does_not_lock_out_the_curve_from_the_top():
    s, now = _asked(_trial(*_throw(x0=-0.9, vx=2.4)))
    good = lesson.press(s, "g", now)
    out = lesson.press(good, "t", now)
    assert good.model and out.model is None and lesson.words(out, now) == (lesson.NO_MODEL, lesson.BEGIN_OUT)
    s = lesson.press(out, "g", now)
    assert s.step == "down" and lesson.press(s, "g", now).model == good.model


def test_everything_the_class_reads_has_letters_and_fits():
    tree = ast.parse((ROOT / "livewall/replay/gravity.py").read_text(encoding="utf-8"))
    words = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert not glyphs.missing("".join(w for w in words if "\n" not in w))
    name = "trọng lực một nửa Trái Đất, 4,9 m/s²"
    for one, two in ((lesson.WEAKER, "T" + name[1:]), (f"Mô phỏng: {name}", lesson.ASSUMED),
                     *((lesson.NO_MODEL, w) for w in (*gravity.VI, lesson.BEGIN_OUT))):
        assert 24 + glyphs.width(one, 30) < 1276, one
        _fits_above_the_panels(one, two)


def test_with_real_keys_the_question_writes_nothing(tmp_path, monkeypatch, capsys):
    from test_hardware import _run
    monkeypatch.chdir(tmp_path)
    wait, seen = [None] * 700, []

    def operator(stage):
        yield from ((300, 400), "\r", "\r", " ", *wait, " ", " ", *wait, "g", " ", *wait)
        seen.append(stage.desk.copy())
        yield "q"
    Stage(monkeypatch, None, operator, ends=[])
    assert _run("lesson", "--example") == 0 and not list(tmp_path.iterdir())
    assert _has(seen[0], board.MODEL)[150:612].sum() > 1500
    assert cv2.countNonZero(seen[0][..., 0]) and "4.9" not in capsys.readouterr().out
