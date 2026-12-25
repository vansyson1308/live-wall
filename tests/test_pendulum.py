"""The preset "Con lắc nhanh nhất ở đâu?" (livewall/replay/pendulum.py). The swings here have their own equation of
motion and noise: nothing of them comes from the code that judges them. All numbers in here are simulated."""
import ast
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from test_hardware import _lit, _Nobody, _run, room_file, sim  # noqa: F401 (two of them are fixtures)
from test_lesson import (  # noqa: F401 (two of them are fixtures)
    ROOT, Stage, _example, _fits_above_the_panels, _has, _json, _own_lock, _play, _trial, _wait, visit)

from livewall import evidence
from livewall.replay import board, draw, glyphs, lesson, lesson_main, pendulum, timeline
from livewall.replay.flight import time_dots
from livewall.synth.render import render_clip
from livewall.synth.scenes import Pendulum
from livewall.synth.suites import CLEAN

STEP = 1 / 4800


def _swing(fps=60, length=1.0, degrees=25.0, damping=0.1, turned=0.0, s=4.0, noise=0.003, seed=0, seen=None,
           slow_from=99.0, beside=()):
    """A ball on a string, let go at the right. turned: degrees between its plane and the wall; a camera 4 m from the
    wall sees it. slow_from: only each third picture from then on. beside: (row, row after it, metres): there the ball was
    measured so far to the right of its place. (Trial, speed along the wall in each row)"""
    a, w, path = math.radians(degrees), 0.0, []
    for _ in range(round(s / STEP)):
        path.append((length * math.sin(a), -length * math.cos(a), length * w))
        w -= (9.81 / length * math.sin(a) + damping * w) * STEP
        a += w * STEP
    along, up, speed = np.array(path)[::round(1 / fps / STEP)].T
    x, z = along * math.cos(math.radians(turned)), along * math.sin(math.radians(turned))
    near = 4 / (4 - z)
    xy = np.c_[1.5 + x * near, 0.75 + (up + length - 0.1) * near]
    for first, stop, m in beside:
        xy[first:stop, 0] += m
    rows = np.arange(len(xy))
    rows = rows[(rows < slow_from * fps) | (rows % 3 == 0)]
    return _trial(rows / fps, xy[rows], seen, noise, seed), abs(speed[rows])


def _moved(x, y, fps=60, s=4.0):
    """A ball in a hand, or something else that is no pendulum."""
    t = np.arange(0, s, 1 / fps)
    return _trial(t, np.c_[1.5 + x(t), 0.75 + y(t)], noise=0.003)


def _whys(trial):
    parts = pendulum.propose(trial)
    assert parts
    found = [pendulum.examine(trial, *p) for p in parts]
    assert all((s.top is None) == (s.why is not None) == (s.vi is not None) for s in found)
    return found


@pytest.mark.parametrize("fps, seed", [(30, 0), (60, 1), (60, 2)])
@pytest.mark.parametrize("length, degrees", [(0.6, 20), (1.0, 12), (1.5, 25), (1.0, 25), (1.0, 35), (1.0, 40), (1.0, 45)])
def test_a_clean_swing_is_found_between_its_turning_points_and_is_fastest_in_the_middle(fps, seed, length, degrees):
    trial, speed = _swing(fps, length, degrees, seed=seed)
    for s in _whys(trial):
        assert s.why is None
        left, middle, right = s.places
        assert {left, right} == {s.first, s.stop - 1} and trial.xy[left, 0] < trial.xy[middle, 0] < trial.xy[right, 0]
        assert speed[[left, right]].max() < 0.15 and speed[middle] > 0.95 * speed[s.first:s.stop].max()
        assert abs(np.hypot(*trial.v[middle]) - speed[middle]) < 0.25
        assert abs(s.fast - speed[middle]) < 0.06                      # what it is checked with
        first, said = pendulum.result(trial, s)
        assert first == "Đo được: nhanh nhất ở giữa"
        assert said.startswith("Trái gần 0, Giữa ") and said.endswith(" m/s, Phải gần 0")
        # and that is also what the dots say: they are farthest apart round the middle
        apart = np.linalg.norm(np.diff(trial.xy[list(time_dots(trial, s.first, s.stop)[1])], axis=0), axis=1)
        assert 0 < apart.argmax() < len(apart) - 1 and apart.max() > 1.5 * max(apart[0], apart[-1])


def _sin(size, hz, late=0.0):
    return lambda t: size * np.sin(2 * math.pi * hz * t + late)


@pytest.mark.parametrize("trial, why, vi", [
    (_moved(_sin(0.3, 0.5), _sin(0.3, 0.5, math.pi / 2)), "off a swing|above the middle", pendulum.NO_SWING),   # circle
    (_moved(_sin(0.3, 0.6), _sin(0.02, 0.4)), "off a swing|above the middle", pendulum.NO_SWING),               # hand
    (_moved(_sin(0.4, 0.3), lambda t: 0.3 * np.sin(2 * math.pi * 0.3 * t) ** 2), "moved by a hand", pendulum.NO_SWING),
    (_moved(lambda t: 0.6 * abs((t % 2) - 1), lambda t: 0 * t), "above the middle|off a swing", pendulum.NO_SWING),
    (_swing(turned=45)[0], "towards the camera", pendulum.NO_SWING),
    (_swing(turned=-60)[0], "towards the camera", pendulum.NO_SWING),
    (_swing(degrees=6)[0], "so small", pendulum.SMALL),
    (_swing(fps=30, length=0.1, degrees=50)[0], "too few", "Đoạn này quá ngắn"),
    (_swing(length=0.12, degrees=40)[0], "too few", "Đoạn này quá ngắn")])                                  # 4 dots
def test_what_is_no_clean_swing_along_the_wall_gets_no_answer(trial, why, vi):
    """A circle, a wave, an arc drawn too slowly for a pendulum, a triangle, two swings towards the camera, ..."""
    for s in _whys(trial):
        assert s.top is None and s.vi == vi and any(w in s.why for w in why.split("|")), s


def test_the_clean_swings_come_first_and_the_others_say_why():
    trial, _ = _swing(s=6, slow_from=2.2)                                            # 60, then 20 pictures a second
    good, *slow = _whys(trial)
    assert good.why is None and len(slow) >= 2
    assert {s.vi for s in slow} == {"Máy chỉ kịp 20 hình mỗi giây, cần ít nhất 25"}


def test_the_widest_of_the_clean_swings_comes_first():
    trial, _ = _swing(degrees=15, damping=-0.2)                                      # each one wider than the one before
    parts = pendulum.propose(trial)
    assert len(parts) == 2 and list(parts) == sorted(parts, reverse=True) and _whys(trial)[0].why is None
    first, *others = _whys(_swing(length=1.5, degrees=50, seed=1)[0])                # but not one that is too wide
    assert first.why is None and first.first > others[0].first and others[0].vi == pendulum.WIDE


def test_a_swing_with_a_hole_is_offered_with_that_reason_and_half_a_swing_is_none():
    t = np.arange(240) / 60
    trial, _ = _swing(seen=(t < 1.4) | (t > 1.5))                                    # turning points near 1, 2 and 3 s
    good, hole = _whys(trial)
    assert good.why is None and good.first > 91 and hole.first < 84 < 91 < hole.stop
    assert (hole.why, hole.vi) == ("the ball was not measured in every picture of this part", "Có đoạn không đo được bóng")
    for s in _whys(_swing(seen=np.arange(240) % 40 != 20)[0]):                       # single pictures: not "no swing"
        assert s.vi == "Có đoạn không đo được bóng"
    turned, _ = _swing(seen=(t < 1.93) | (t > 2.2))                                  # it was not seen turning round there
    assert all(s.why for s in _whys(turned))
    whole, _ = _swing()
    first, stop = pendulum.propose(whole)[0]
    assert pendulum.examine(whole, first, stop).why is None
    assert "turning point" in pendulum.examine(whole, first, stop - 25).why
    assert "turning point" in pendulum.examine(whole, first - 20, stop).why


@pytest.mark.parametrize("degrees", [60, 70])
def test_a_swing_that_is_too_wide_is_called_that(degrees):
    first = _whys(_swing(degrees=degrees)[0])[0]
    assert first.vi == "Con lắc vung quá rộng" and "let it go lower" in first.why


def test_the_dots_of_a_part_are_at_equal_times_up_to_its_end():
    trial, _ = _swing(30, 0.6, 20)                                                   # 0.78 s: no dot at 0.8 s
    first, stop = pendulum.propose(trial)[0]
    dots = trial.t[list(time_dots(trial, first, stop)[1])]
    assert len(dots) == 8 and dots - dots[0] == pytest.approx(0.1 * np.arange(8)) and trial.t[stop - 1] - dots[-1] > 0.05


@pytest.mark.parametrize("place, pictures, says", [
    ("left", 3, "Trái chưa rõ"), ("middle", 4, ", Giữa chưa rõ, "), ("right", 3, "Phải chưa rõ")])
def test_a_speed_that_does_not_fit_the_swing_is_not_said(place, pictures, says):
    """Something in front of the ball, or the ring on it: a few pictures 25 mm beside its place, and LiveKinematics is
    wrong by 0.3 to 0.5 m/s. The part as a whole is still a clean swing."""
    clean, speed = _swing(degrees=17)
    first, stop = min(pendulum.propose(clean))                                       # from the left to the right
    at = tuple(pendulum.PLACES).index(place)
    row = pendulum.examine(clean, first, stop).places[at]
    trial, _ = _swing(degrees=17, beside=[(row - pictures + 1, row + 1, -0.025)])
    s = pendulum.examine(trial, first, stop)
    wrong = s.places[at]
    assert s.why is None and abs(np.hypot(*trial.v[wrong]) - speed[wrong]) > 0.3
    first_line, said = pendulum.result(trial, s)
    assert first_line == "Chưa đủ dữ liệu" and says in said and said.count("chưa rõ") == 1
    told = lesson.help_lines(lesson.replace(lesson.loaded(_begin(trial), trial), flight=s), 0)[2]
    assert f"NO ANSWER, take another part: {np.hypot(*trial.v[wrong]):.1f} m/s at the {place}, " in told
    assert "string or hand in front of the ball" in told and "--motion-to-photon-ms" in told
    assert 24 + glyphs.width(told, 11) < 1280                                        # not made smaller
    assert None not in pendulum.speeds(clean, pendulum.examine(clean, first, stop))[0]


def test_a_speed_is_only_said_where_there_is_one_and_a_small_difference_is_no_answer():
    def said(*v, why=(None,) * 3, wide=0.3, fast=1.94):
        """wide: metres from the middle to an end, in one second from end to end. fast: that of the fit"""
        trial = SimpleNamespace(v=np.c_[v, (0, 0, 0)], v_why=why, t=np.array([0, 0.5, 1]), xy=np.c_[(-wide, 0, wide), (0, 0, 0)])
        return pendulum.result(trial, pendulum.Swing(0, 3, None, None, (0, 1, 2), fast))
    assert said(0.05, -1.94, 0.1) == ("Đo được: nhanh nhất ở giữa", "Trái gần 0, Giữa 1,9 m/s, Phải gần 0")
    assert said(1.3, 1.94, 0.1) == ("Chưa đủ dữ liệu", "Trái chưa rõ, Giữa 1,9 m/s, Phải gần 0")       # it turns there
    assert said(0.1, 1.94, 1.3) == ("Chưa đủ dữ liệu", "Trái gần 0, Giữa 1,9 m/s, Phải chưa rõ")
    for v in (0.9, 1.68, 2.2, 3.0):                                                  # too slow, or too fast
        assert said(0.05, v, 0.1) == ("Chưa đủ dữ liệu", "Trái gần 0, Giữa chưa rõ, Phải gần 0")
    assert said(0.05, 1.7, 0.1)[1] == "Trái gần 0, Giữa 1,7 m/s, Phải gần 0"         # LiveKinematics's own, not the fit's
    assert said(0.21, 0.48, 0.1, fast=0.6) == (pendulum.SAME, "Trái 0,2 m/s, Giữa 0,5 m/s, Phải gần 0")
    for v in (np.nan, 9.0):
        assert said(v, 1.94, 0.1, why=("short", None, None)) == \
            ("Chưa đủ dữ liệu", "Trái chưa rõ, Giữa 1,9 m/s, Phải gần 0")
    assert "Trái 0,2 m/s" in said(0.21, 1.94, 0.1)[1] and "Trái gần 0" in said(0.27, 2.9, 0.1, wide=0.6, fast=2.9)[1]


# ---------------------------------------------------------------- the lesson
def _begin(trial, capture=True):
    return lesson.replace(lesson.begin(trial.rect, capture, draw.SYNTHETIC), preset="pendulum")


def test_the_guess_is_one_of_three_places():
    trial, _ = _swing()
    s = _begin(trial)
    assert lesson.press(s, "\r", 0).phase == "guess"
    for x, place in ((0.1, "left"), (0.99, "left"), (1.01, "middle"), (2.9, "right"), (-0.2, "left"), (3.2, "right")):
        s = lesson.click(s, (x, 0.5))
        assert s.target == place and not lesson.wall(s, 0).any()
    assert "at least three times" in lesson.help_lines(s, 0)[2] and not lesson.help_lines(_begin(trial, False), 0)[2]
    assert lesson.click(lesson.press(s, "\r", 0), (0.1, 0.5)).target == "right"      # frozen


def _written(s, now):
    """All words of the operator's picture."""
    words, put = [], glyphs.put
    with pytest.MonkeyPatch.context() as m:
        m.setattr(glyphs, "put", lambda img, text, *a: words.append(text) or put(img, text, *a))
        lesson.desk(s, now)
    return words


@pytest.mark.parametrize("capture, words, other", [(True, "Dự đoán: trái", "Đoán sau khi đo: trái"),
                                                   (False, "Đoán sau khi đo: trái", "Dự đoán: trái")])
def test_a_guess_that_was_made_after_the_recording_is_called_that_in_every_picture(capture, words, other):
    trial, _ = _swing()
    s = lesson.click(_begin(trial, capture), (0.1, 0.5))
    assert {"Trái", "Giữa", "Phải", words} <= set(_written(s, 0))
    s = lesson.loaded(lesson.press(s, "\r", 0), trial)
    s, now, seen = lesson.press(lesson.press(s, "\r", 0), " ", 0), 0.0, [_written(s, 0)]
    for step in ("up", "asked", "told"):
        assert s.step == step
        seen.append(_written(s, now))
        s, now = _play(s, now, 20) if step == "up" else (lesson.press(s, " ", now), now)
    assert all(words in w and other not in w for w in seen)


def test_a_clean_swing_without_a_speed_at_one_place_comes_later_and_the_operator_is_told():
    trial, _ = _swing()
    best = pendulum.examine(trial, *pendulum.propose(trial)[0])
    why = tuple("short" if row == best.places[0] else w for row, w in enumerate(trial.v_why))
    trial = lesson.replace(trial, v_why=why)
    s = lesson.loaded(_begin(trial), trial)
    assert (s.flight.first, s.flight.stop) != (best.first, best.stop) and not lesson.help_lines(s, 0)[2]
    s = lesson.replace(s, flight=best)
    assert "NO ANSWER, take another part: no speed is known at the left" in lesson.help_lines(s, 0)[2]
    assert pendulum.result(trial, best)[0] == "Chưa đủ dữ liệu"


def test_the_order_of_the_question():
    trial, _ = _swing()
    s = lesson.loaded(lesson.press(lesson.click(_begin(trial), (0.1, 0.5)), "\r", 0), trial)
    assert s.phase == "choose" and not lesson.wall(s, 0).any()
    assert "one clean swing. Was it really a ball on a string?" in lesson.help_lines(s, 0)[0]
    s = lesson.press(s, "\r", 0)
    assert lesson.words(s, 0) == (pendulum.TITLE,)
    s, now = _play(lesson.press(s, " ", 0), 0, 20)
    dots, asked = time_dots(trial, s.flight.first, s.flight.stop)[1], lesson.wall(s, now)
    assert s.step == "asked" and lesson.words(s, now) == ("Chấm thưa nhất ở đâu?",)
    assert s.play.at(now) == pytest.approx(trial.t[s.flight.stop - 1])               # all of it, not only to the middle
    at = np.rint(board.place(pendulum.near(trial, s.flight)).px(trial.xy[list(dots)])).astype(int)
    assert asked[at[:, 1], at[:, 0]].any(axis=1).all()
    (u0, v0), (u1, v1) = at.min(axis=0) - 10, at.max(axis=0) + 11
    assert not _has(asked[v0:v1, u0:u1], draw.GUESS).any() and _has(asked, draw.GUESS)[:612, :852].any()
    assert not asked[v0:v1, u0 - 20:u0].any() and not asked[v0:v1, u1:u1 + 20].any()  # and no ring round the last one
    assert u1 - u0 > 350                                                             # large enough to see the distances
    s = lesson.tick(lesson.press(s, " ", now), now)
    assert s.step == "told" and lesson.words(s, now) == pendulum.result(trial, s.flight)
    assert lesson.words(s, now)[0] == "Đo được: nhanh nhất ở giữa" and s.target == "left"
    assert lesson.press(s, "g", now) == s and "gravity" not in lesson.help_lines(s, now)[1]
    assert "plays it again" in lesson.help_lines(s, now)[0] and "wrong by 0.2 m/s" in lesson.help_lines(s, now)[0]
    again = lesson.press(s, " ", now)
    assert again.step == "up" and again.play.running(now)
    fresh = lesson.press(s, "c", now)
    assert (fresh.phase, fresh.preset, fresh.target, fresh.trial) == ("guess", "pendulum", None, None)


def test_without_a_swing_there_is_no_question_and_no_speed():
    trial = _moved(_sin(0.3, 0.5), _sin(0.3, 0.5, math.pi / 2))
    s = lesson.loaded(lesson.press(lesson.click(_begin(trial), (0.1, 0.5)), "\r", 0), trial)
    assert "NO ANSWER: the measurements are" in lesson.help_lines(s, 0)[2]
    s, now = _play(lesson.press(lesson.press(s, "\r", 0), " ", 0), 0, 20)
    assert s.step == "down" and lesson.words(s, now) == ("Chưa đủ dữ liệu", pendulum.NO_SWING)
    assert lesson.wall(s, now).any() and lesson.press(s, "g", now) == s
    unfit = lesson.loaded(_begin(trial), _swing()[0], unfit=("cut", lesson_main.CUT))
    assert unfit.flight.top is None and unfit.flight.vi == lesson_main.CUT


def test_the_operator_reads_of_a_swing_and_not_of_a_throw():
    trial, _ = _swing()
    for capture in (True, False):
        guess = lesson.click(_begin(trial, capture), (0.1, 0.5))
        s = lesson.loaded(lesson.press(guess, "\r", 0), trial)
        for one in (guess, s, lesson.replace(s, seen=2), lesson.press(s, "\r", 0), lesson.loaded(guess, None, "why")):
            assert "throw" not in " ".join(lesson.help_lines(one, 0)) and "SCORE" not in " ".join(lesson.help_lines(one, 0))
    assert "THE CLASS HAS SEEN THE QUESTION of this swing" in lesson.help_lines(lesson.replace(s, seen=2), 0)[2]


def test_the_guess_is_beside_the_dots_of_a_wide_swing_too():
    trial, _ = _swing(degrees=65, length=0.9)
    s = pendulum.examine(trial, *pendulum.propose(trial)[0])
    assert s.vi == pendulum.WIDE
    rect = pendulum.near(trial, s)
    lowest = np.nanmin(trial.xy[s.first:s.stop, 1])
    assert lowest - pendulum.position(rect, "middle", trial, s)[1] > 0.12 * rect[3]          # the mark and half a dot


def test_everything_the_class_reads_has_letters_and_fits():
    tree = ast.parse((ROOT / "livewall/replay/pendulum.py").read_text(encoding="utf-8"))
    words = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert not glyphs.missing("".join(w for w in words if "\n" not in w))
    for one in (pendulum.TITLE, pendulum.QUESTION):
        assert 24 + glyphs.width(one, 40) < 1276, one
    unknown = "Trái chưa rõ, Giữa chưa rõ, Phải chưa rõ"
    for one, two in ((draw.NOT_ENOUGH, unknown), (pendulum.SAME, "Trái 1,0 m/s, Giữa 1,2 m/s, Phải 1,1 m/s"),
                     ("Đo được: nhanh nhất ở giữa", "Trái 0,3 m/s, Giữa 1,9 m/s, Phải 0,2 m/s"),
                     *((draw.NOT_ENOUGH, w) for w in pendulum.VI)):
        assert 24 + glyphs.width(one, 30) < 1276, one
        _fits_above_the_panels(one, two)
    for place in pendulum.PLACES:                                                   # beside "Mỗi 0,1 giây"
        assert 96 + glyphs.width(pendulum.guessed(place, False), 26) < 570
    assert pendulum.guessed("left", True) == "Dự đoán: trái"
    assert pendulum.guessed("left", False) == "Đoán sau khi đo: trái"


# ---------------------------------------------------------------- the command
def test_the_whole_preset_from_the_guess_to_the_speeds(visit, sim, monkeypatch, capsys):                             # noqa: F811
    """A rendered pendulum in front of the simulated camera: guess, record, choose, look."""
    wall = [f.image for f in render_clip(_Nobody(), sim.cam, 60.0, CLEAN, 11)][:20]
    scene = Pendulum("swing", 2.6, px=2.0, py=2.0, length=1.0, theta0_deg=25.0)
    ball = [f.image for f in render_clip(scene, sim.cam, 60.0, CLEAN, 11)]
    rect = timeline.rect_of(json.loads((visit / "room1.json").read_text(encoding="utf-8")))
    pictures, states, desk = {}, [], lesson.desk
    monkeypatch.setattr(lesson, "desk", lambda s, *a: states.append(s) or desk(s, *a))

    def picture(t, out):
        i = round(t * 60)
        return _lit(wall[i % 20] if i < 60 else ball[min(i - 60, len(ball) - 1)], out, sim, 1.5)

    def operator(st):
        yield tuple(int(v) for v in board.place(rect).px((rect[0] + 0.1, rect[1] + 0.5))[0])
        assert not st.used().count("camera")
        yield "\r"
        guess = _json(visit / "guess1.json")
        assert (guess["preset"], guess["fastest"], guess["made"]) == ("pendulum", "left", "before")
        assert "apex_m" not in guess and guess["utc"] <= _json(visit / "positions1.csv.manifest.json")["started_utc"]
        assert not st.beamer.any()
        yield "\r"
        yield " "
        yield from _wait(st, 6)
        pictures["asked"] = st.beamer
        yield " "
        yield None
        pictures["told"] = st.beamer
        yield "q"
    stage = Stage(monkeypatch, picture, operator, ends=[60 + len(ball)])
    assert _run("lesson", "--run", str(visit), "--display", "1", "--preset", "pendulum") == 0
    assert stage.released == 1 and (pictures["asked"] != pictures["told"]).any()
    s = states[-1]
    said, speeds = lesson.words(s, stage.now)
    assert s.step == "told" and said == "Đo được: nhanh nhất ở giữa" and s.target == "left"
    v = float(np.hypot(*s.trial.v[s.flight.places[1]]))
    assert v == pytest.approx(math.sqrt(2 * 9.81 * (1 - math.cos(math.radians(25)))), rel=0.12)
    assert f"Giữa {v:.1f} m/s".replace(".", ",") in speeds and "swing three times or more" in capsys.readouterr().out


def test_the_guess_file_has_its_own_kind_and_is_checked_as_the_other_one(tmp_path):
    calib, path = tmp_path / "room.json", tmp_path / "guess1.json"
    calib.write_text("{}")
    guess = lesson_main.guess_file("middle", {"session": "s", "trial": "t1"}, calib)
    path.write_text(json.dumps(guess))
    seal = evidence.describe(path)
    assert lesson_main.guess_of(path, seal, {"trial": "t1"}, calib) == ("middle", None)
    assert "another throw" in lesson_main.guess_of(path, seal, {"trial": "t2"}, calib)[1][0]
    path.write_text(json.dumps({**guess, "fastest": "left"}))
    assert lesson_main.guess_of(path, seal, {"trial": "t1"}, calib)[1][1] == lesson_main.CHANGED


def test_the_example_is_a_throw_and_no_pendulum(monkeypatch, capsys):
    stage = Stage(monkeypatch, None, lambda st: iter(()), ends=[])
    assert _run("lesson", "--example", "--preset", "pendulum") == 2 and "is a throw" in capsys.readouterr().err
    assert not stage.used()
    trial = _example()
    assert lesson.loaded(_begin(trial), trial).flight.top is None
