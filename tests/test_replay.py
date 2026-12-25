"""Unit tests of the replay of a recorded log (livewall/replay). The logs are made here with the real writer, or are the
synthetic example of the package: nothing in this file is a measurement."""
import ast
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from livewall import app, evidence, hardware, projector_lock
from livewall.__main__ import build_parser, main
from livewall.kinematics import LiveKinematics
from livewall.poslog import read_log
from livewall.projector import proj_from_world
from livewall.replay import draw, glyphs, playback, timeline
from livewall.replay import main as command
from livewall.replay.spatial import WallMap

ROOT = Path(__file__).resolve().parents[1]
LOG, ROOM = command.EXAMPLE


@pytest.fixture(scope="module")
def throw():
    return timeline.load(LOG, ROOM)


def _log(path, rows, calibration="room.json", fps=60, waited=0.006):
    """A log by the real writer. rows: (time in frames, (x, y) or a status that has no position). waited None: as
    `app --video` writes it."""
    log = hardware.PositionLog(path, 60, "assumed", calibration)
    for k, what in rows:
        ball = what if isinstance(what, tuple) else None
        r = SimpleNamespace(status="ball" if ball else what, ball_m=ball, marker_m=None, reason="none")
        log.add(k / fps, r, waited)
    log.close()
    return path


def _trial(tmp_path, rows, **k):
    return timeline.load(_log(tmp_path / "p.csv", rows, **k), ROOM)


def _roll(first, stop):
    return [(k, (0.01 * k, 0.5)) for k in range(first, stop)]


def _run(*args):
    with pytest.raises(SystemExit) as e:
        main(["replay", *map(str, args)])
    return e.value.code


# ---------------------------------------------------------------- timeline
def test_the_same_source_time_gives_the_same_state_whatever_was_asked_before(throw):
    times = np.linspace(-0.1, throw.t[-1] + 0.1, 700).tolist()
    first = {t: throw.at(t) for t in times}
    random.Random(1).shuffle(times)
    again = timeline.load(LOG, ROOM)
    assert all(throw.at(t) == first[t] == again.at(t) for t in times)
    assert {s.why for s in first.values()} == {None, "no ball", "ball (coasting)", timeline.OLD, timeline.BEFORE}


def test_a_trial_cannot_be_changed(throw):
    with pytest.raises(AttributeError):
        throw.end_s = 9.0
    for a in (throw.t, throw.xy, throw.until, throw.v, throw.marker_t, throw.marker_xy):
        with pytest.raises(ValueError):
            a[0] = 1.0


@pytest.mark.parametrize("hole, why", [
    ([(30, "ball (coasting)"), (31, "ball (coasting)")], "ball (coasting)"),
    ([(30, "no ball"), (31, "no ball")], "no ball"),
    ([], timeline.OLD), ([(31, (0.31, 0.5))], None)])
def test_a_gap_breaks_the_line_and_nothing_stands_in_it(tmp_path, hole, why):
    """Coasting, no ball, pictures that never came, and one single missing picture (30)."""
    t = _trial(tmp_path, _roll(0, 30) + hole + _roll(32, 60))
    second = 32 if why in ("no ball", "ball (coasting)") else 30                # row in the log, where some are missing
    more = why is None                                                          # the second run is one longer then
    assert t.runs == ((0, 30), (second, second + 28 + more))
    assert t.at(29.9 / 60).row == 29 and t.at(30.5 / 60).xy_m is None           # the last one stands for one interval
    s = t.at(31.5 / 60)
    assert s.why == why and (s.xy_m is None) == (why is not None)
    assert t.at(40.1 / 60).trail == ((0, 30), (second, second + 9 + more))
    assert t.at(29.5 / 60).trail == ((0, 30),) and t.at(10.5 / 60).trail == ((0, 11),)


def test_a_measurement_stands_until_the_next_row(tmp_path):
    """Also when the camera is a little uneven: no blinking between two pictures of one run."""
    rng = random.Random(4)
    t = _trial(tmp_path, [(k + rng.uniform(-0.2, 0.2), xy) for k, xy in _roll(1, 80)])
    assert t.runs == ((0, 79),) and t.frame_s == pytest.approx(1 / 60, rel=0.1)
    for i in range(78):
        for share in (0, 0.5, 0.999):
            at = t.t[i] + share * (t.t[i + 1] - t.t[i])
            assert t.at(at).row == i and t.at(at).xy_m == tuple(t.xy[i])
    assert max(np.diff(t.t)) < timeline.GAP_STEPS * t.frame_s
    assert t.end_s - t.t[-1] == pytest.approx(1 / 60, rel=0.1) and t.at(t.end_s).xy_m is None      # one normal interval
    assert t.at(t.end_s).why == timeline.AFTER and t.at(t.end_s).trail == t.runs


def test_a_picture_that_came_twice_is_no_gap(tmp_path):
    t = _trial(tmp_path, _roll(0, 20) + [(19, (0.19, 0.5))] + _roll(20, 40))
    assert t.runs == ((0, 41),) and t.at(19 / 60 + 0.001).row == 20 and "time not after" in t.v_why[20]


@pytest.mark.parametrize("fps", [25, 30])
def test_a_slow_camera_has_longer_steps(tmp_path, fps):
    t = _trial(tmp_path, [(k, (0.02 * k, 0.5)) for k in range(30) if k != 15], fps=fps)
    assert t.runs == ((0, 15), (15, 29)) and t.frame_s == pytest.approx(1 / fps, abs=1e-4)
    assert t.v[14] == pytest.approx([0.02 * fps, 0], abs=1e-2)


@pytest.mark.parametrize("before", [0.1, 0.2, 1.3])
@pytest.mark.parametrize("status", ["no ball", "ball (coasting)"])
def test_a_slow_time_without_a_ball_does_not_hide_a_gap_in_the_throw(tmp_path, before, status):
    """60 slow rows, then a throw at 60 fps, of which 8 pictures round the top never came."""
    begin = 60 * before * 60                                                    # in frames
    throw = [(begin + k, xy) for k, xy in THROW]
    t = _trial(tmp_path, [(k * before * 60, status) for k in range(60)] + throw[:20] + throw[28:])
    assert t.runs == ((60, 80), (80, 100)) and t.frame_s == pytest.approx(1 / 60, abs=1e-3)
    hole = t.at((begin + 24) / 60)
    assert hole.xy_m is None and hole.why == timeline.OLD
    assert t.v_why[79] is None and all(t.v_why[80:88])                          # the warm-up again: nothing from across


THROW = [(k, (0.4 + 2.2 * k / 60, 0.4 + 4.1 * k / 60 - 4.905 * (k / 60) ** 2)) for k in range(48)]


@pytest.mark.parametrize("held, thrown", [(15, 60), (22, 60), (5, 30), (30, 60), (60, 30), (60, 60)])
def test_the_rate_of_the_throw_counts_and_not_that_of_the_ball_in_the_hand(tmp_path, held, thrown):
    """The camera changes its rate with the light, the computer was busy: 60 pictures before the throw. In the throw one
    picture is missing: it is a gap at any rate."""
    begin = 60 * 60 / held
    throw = [(begin + k, xy) for k, xy in THROW[::60 // thrown]]
    lost = len(throw) // 2
    t = _trial(tmp_path, [(60 * k / held, (0.4, 0.4)) for k in range(60)] + throw[:lost] + throw[lost + 1:])
    *_, (a, b), (c, d) = t.runs
    assert b == c == 60 + lost and d == len(t.t) and a <= 60
    assert t.at((begin + THROW[::60 // thrown][lost][0]) / 60 + 0.001).why == timeline.OLD
    assert t.v_why[b - 1] is None
    assert t.v[b - 1] == pytest.approx([2.2, 4.1 - 9.81 * (t.t[b - 1] - begin / 60)], abs=0.1)
    if held < 20:
        assert all(stop - first == 1 for first, stop in t.runs if stop < 60)    # no line where it was too slow for one


def test_a_ball_in_every_second_picture_is_not_called_a_slow_computer(tmp_path):
    for fps in (2, 60):
        f = _log(tmp_path / f"{fps}.csv", [(k, (0.01 * k, 0.5) if k % 2 else "no ball") for k in range(40)], fps=fps)
        with pytest.raises(timeline.NotEnough, match="at most 1 measured") as e:
            timeline.load(f, ROOM)
        assert e.value.vi == "Bóng chỉ được đo 1 lần liên tiếp, cần ít nhất 9 lần"


@pytest.mark.parametrize("ms, one_run", [(49, True), (52, False)])
def test_no_step_inside_a_run_is_longer_than_50_ms(tmp_path, ms, one_run):
    """At 30 fps 1.5 intervals are 50 ms, at 25 fps they would be 60."""
    late = 40 * 19 + ms
    rows = [(40 * k, (0.01 * k, 0.5)) for k in range(20)] + [(late + 40 * k, (0.2 + 0.01 * k, 0.5)) for k in range(20)]
    t = _trial(tmp_path, rows, fps=1000)
    assert t.runs == (((0, 40),) if one_run else ((0, 20), (20, 40)))
    assert max(t.until[i] - t.t[i] for a, b in t.runs for i in range(a, b)) <= timeline.MAX_STEP_S + 1e-9


@pytest.mark.parametrize("step, said", [(0.5, "2"), (1.3, "0,8"), (1 / 15, "15"), (1 / 24, "24")])
def test_too_few_pictures_a_second_are_refused_with_the_number(tmp_path, capsys, step, said):
    f = _log(tmp_path / "p.csv", [(60 * step * k, (0.01 * k, 0.5)) for k in range(40)])
    with pytest.raises(timeline.NotEnough, match="pictures a second") as e:
        timeline.load(f, ROOM)
    assert e.value.vi == f"Máy chỉ kịp {said} hình mỗi giây, cần ít nhất 25"
    assert _run("--log", f, "--calib", ROOM, "--png", tmp_path) == 1


def test_the_replay_starts_shortly_before_the_ball_is_seen(tmp_path):
    before, after = ([(k, "no ball") for k in range(*r)] for r in ((0, 600), (660, 900)))
    t = _trial(tmp_path, before + _roll(600, 660) + after)
    assert t.start_s == pytest.approx(9.5) and t.end_s == pytest.approx(11, abs=1e-3)


def test_velocity_is_that_of_livekinematics_on_the_samples_of_the_log(throw):
    rows = read_log(LOG)
    for a, b in throw.runs:
        live = LiveKinematics()
        for i in range(a, b):
            v = live.push(rows.t[i], rows.xy[i])
            s = throw.at(rows.t[i] + 1e-6)
            assert s.row == i and s.v_mps == (None if v is None else tuple(v)) and (s.v_why is None) == (v is not None)
            assert (v is None) == (i - a < 8)                                   # the warm-up, again after every gap
    assert throw.at(1.93).v_mps is None and throw.at(1.93).v_why == "ball (coasting)"
    top = int(np.nanargmax(throw.xy[:, 1]))
    assert throw.v[top] == pytest.approx([2.2, 0], abs=0.35)                    # the example's throw: 2.2 m/s sideways


def test_uv_is_not_moved_to_the_edge(throw):
    for xy, uv in (((0, 0), (0, 1)), ((3, 1.5), (1, 0)), ((1.5, 0.75), (0.5, 0.5)), ((-3, 3), (-1, -1))):
        assert throw.uv(xy) == pytest.approx(uv)


def test_no_number_no_state(throw):
    for t in (math.nan, math.inf):
        with pytest.raises(ValueError, match="no source time"):
            throw.at(t)


# ---------------------------------------------------------------- which log, and is there enough of it
def test_the_calibration_must_not_be_another_one(tmp_path):
    room = json.loads(ROOM.read_text())
    other = evidence.write_new(tmp_path / "other.json", json.dumps({**room, "webcam": 3}))
    with pytest.raises(timeline.NotEnough, match="another calibration"):
        timeline.load(LOG, other)
    old = _log(tmp_path / "old.csv", _roll(0, 30), calibration="room.json made 2025-12-01 09:00; webcam 1 not 0")
    with pytest.raises(timeline.NotEnough, match="calibration of 2025-12-01 09:00, synthetic_room.json is of 2026"):
        timeline.load(old, ROOM)                                                # no manifest, but its own words tell
    fits = _log(tmp_path / "fits.csv", _roll(0, 30), calibration=f"room.json made {room['made']}")
    assert timeline.load(fits, ROOM).link == "unverified" and timeline.load(LOG, ROOM).link == "verified"


@pytest.mark.parametrize("harm", ["log changed", "manifest broken", "manifest of something else"])
def test_changed_files_are_not_called_another_calibration(tmp_path, capsys, harm):
    f = _log(tmp_path / "p.csv", _roll(0, 30))
    m = evidence.write_manifest(f, "position_log", session="s", calibration=ROOM)
    assert timeline.load(f, ROOM).link == "verified"
    if harm == "log changed":
        f.write_bytes(f.read_bytes().replace(b"0.2900", b"0.2800"))
    else:
        m.write_text("{half a" if harm == "manifest broken" else "{}")
    with pytest.raises(timeline.Damaged) as e:
        timeline.load(f, ROOM)
    assert e.value.vi == "Bản ghi hoặc tệp mô tả đi kèm đã bị thay đổi hoặc hỏng" and not glyphs.missing(e.value.vi)
    assert _run("--log", f, "--calib", ROOM, "--png", tmp_path) == 2
    err = capsys.readouterr().err
    assert m.name in err and "calibration" not in err
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / "replay_refused.png")), draw.refusal(e.value.vi))


def test_a_mistyped_name_is_not_called_a_changed_log(tmp_path, capsys):
    with pytest.raises(timeline.Damaged) as e:
        timeline.load(tmp_path / "thorw.csv", ROOM)
    assert e.value.vi == "Không tìm thấy bản ghi" and not glyphs.missing(e.value.vi)
    assert _run("--log", tmp_path / "thorw.csv", "--calib", ROOM, "--png", tmp_path) == 2
    assert "there is no file" in capsys.readouterr().err
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / "replay_refused.png")), draw.refusal(e.value.vi))


def test_a_second_refused_log_gets_its_own_picture_beside_the_first(tmp_path):
    for n, what in enumerate(("empty", "never a ball", "empty")):
        f = tmp_path / f"p{n}.csv"
        f.write_text("") if what == "empty" else _log(f, SHORT[what])
        assert _run("--log", f, "--calib", ROOM, "--png", tmp_path / "png") == 1
    a, b, c = (cv2.imread(str(tmp_path / f"png/replay_refused{n}.png")) for n in ("", 2, 3))
    assert (a == c).all() and (a != b).any() and len(list((tmp_path / "png").iterdir())) == 3


@pytest.mark.parametrize("change, ok", [({}, True), ({"marks_m": [[0, 0]] * 4}, False), ({"marks_m": "3 x 1.5"}, False),
                                        ({"marks_m": [[0, 0], [2, 0], [2, 1], [0, 1]]}, False)])
def test_the_rectangle_is_that_of_the_marks(tmp_path, change, ok):
    f = evidence.write_new(tmp_path / "r.json", json.dumps({**json.loads(ROOM.read_text()), **change}))
    log = _log(tmp_path / "p.csv", _roll(0, 30))
    if ok or change["marks_m"][1] == [2, 0]:
        assert timeline.load(log, f).rect == ((0, 0, 3, 1.5) if ok else (0, 0, 2, 1))
    else:
        with pytest.raises(ValueError, match="how large the rectangle"):
            timeline.load(log, f)


SHORT = {"empty": "", "only the columns": ",".join(hardware.LOG_COLUMNS) + "\n",
         "never a ball": [(k, "no ball") for k in range(50)], "too few in a row": _roll(0, 8) + _roll(10, 18),
         "one time": [(0, (1.0, 0.5))] * 20}


@pytest.mark.parametrize("what", SHORT)
def test_too_little_is_refused_with_a_reason_for_both(tmp_path, what, capsys):
    f = tmp_path / "p.csv"
    if isinstance(SHORT[what], str):
        f.write_text(SHORT[what], newline="\n")
    else:
        _log(f, SHORT[what])
    with pytest.raises(timeline.NotEnough) as e:
        timeline.load(f, ROOM)
    assert str(e.value).isascii() and not glyphs.missing(e.value.vi) and not e.value.vi.isascii()
    assert _run("--log", f, "--calib", ROOM, "--png", tmp_path) == 1
    assert "refused" in capsys.readouterr().err
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / "replay_refused.png")), draw.refusal(e.value.vi))


def test_a_damaged_log_is_no_short_log(tmp_path, capsys):
    f = tmp_path / "p.csv"
    f.write_bytes(LOG.read_bytes()[:-40])
    assert _run("--log", f, "--calib", ROOM, "--png", tmp_path) == 2
    assert "ends in the middle of a row" in capsys.readouterr().err and len(list(tmp_path.iterdir())) == 1


# ---------------------------------------------------------------- playback
def test_every_speed_shows_the_same_states_and_pixels(throw):
    """The same displays at 1x and at 0.25x: a quarter of the speed is only four times as long."""
    fast, slow = (playback.begin(throw.start_s, throw.end_s, s).play(100.0) for s in (1.0, 0.25))
    for k in range(0, 200, 7):
        a, b = fast.at(100 + k / 64), slow.at(100 + 4 * k / 64)
        assert a == b and throw.at(a) == throw.at(b)
        if k % 49 == 0:
            np.testing.assert_array_equal(draw.diagram(throw, throw.at(a)), draw.diagram(throw, throw.at(b)))


def test_seeks_pauses_and_speeds_do_not_change_what_a_source_time_shows(throw):
    rng, p, now = random.Random(2), playback.begin(throw.start_s, throw.end_s, 0.25), 5.0
    target, plain = 1.77, draw.diagram(throw, throw.at(1.77))
    for _ in range(60):
        now += rng.uniform(0, 3)
        p = rng.choice([lambda: p.toggle(now), lambda: p.seek(rng.uniform(-1, 4), now), lambda: p.restart(now),
                        lambda: p.at_speed(rng.choice([0.25, 1.0, 0.1]), now)])()
        draw.diagram(throw, throw.at(p.at(now)))
    p = p.seek(target, now).pause(now)
    assert p.at(now + 1e6) == target and throw.at(p.at(now + 9)) == throw.at(target)
    np.testing.assert_array_equal(draw.diagram(throw, throw.at(p.at(now + 9))), plain)


def test_a_long_pause_and_another_speed_do_not_move_the_source_time():
    p = playback.begin(0.0, 1000.0).play(10.0)
    assert p.at(10.0) == 0 and p.at(12.5) == 2.5
    p = p.pause(12.5)
    assert p.at(12.5) == p.at(1e6) == 2.5 and not p.running(20)
    p = p.play(1e6)
    assert p.at(1e6) == 2.5 and p.at(1e6 + 1) == 3.5
    q = p.at_speed(0.25, 1e6 + 1)
    assert q.at(1e6 + 1) == 3.5 and q.at(1e6 + 5) == 4.5 and q.epoch == 0
    for k in range(1000):                                             # no rounding error adds up
        q = q.pause(1e6 + 5 + k).play(1e6 + 5 + k)
    assert q.at(1e6 + 5 + 999) == pytest.approx(4.5 + 999 / 4, abs=1e-6)


def test_the_source_time_does_not_depend_on_how_often_it_is_asked():
    p = playback.begin(0.0, 100.0, 0.25).play(0.0)
    for k in range(5000):
        p.at(k * 0.0017)
    assert p.at(80.0) == 20.0
    assert p.at(-5.0) == 0.0                                          # a clock that goes back: not before the anchor


def test_the_end_holds_and_play_starts_again():
    p = playback.begin(0.5, 2.5, 1.0).play(0.0)
    assert p.running(1.9) and not p.running(2.0) and p.ended(2.0) and p.at(2.0) == p.at(500.0) == 2.5
    again = p.toggle(500.0)
    assert again.at(500.0) == 0.5 and again.running(500.1) and again.epoch == p.epoch + 1
    back = p.seek(p.at(500.0) - 0.1, 500.0)
    assert back.at(500.0) == back.at(600.0) == 2.4                    # looking back from the end: it stands there
    assert p.restart(500.0).running(500.1) and not p.pause(1.0).restart(500.0).running(500.1)


def test_the_epoch_goes_up_when_the_source_time_jumps_and_only_then():
    p = playback.begin(0.0, 10.0)
    for step, jumps in ((lambda p: p.play(1), 0), (lambda p: p.pause(2), 0), (lambda p: p.at_speed(0.25, 3), 0),
                        (lambda p: p.toggle(4), 0), (lambda p: p.seek(5, 5), 1), (lambda p: p.restart(6), 1),
                        (lambda p: p.another(0.0, 3.0, 7), 1)):
        q = step(p)
        assert q.epoch - p.epoch == jumps
        p = q
    assert p.at(100) == 0.0 and p.speed == 0.25 and p.end_s == 3.0 and not p.playing


def test_one_trial_after_another_starts_like_the_first(throw, tmp_path):
    """Repeated sessions: nothing of the trial before is left."""
    other = _trial(tmp_path, _roll(0, 60))
    p = playback.begin(throw.start_s, throw.end_s, 0.25).play(0.0)
    for now, trial in ((20.0, other), (40.0, throw), (60.0, other), (80.0, throw)):
        p = p.another(trial.start_s, trial.end_s, now)
        fresh = playback.begin(trial.start_s, trial.end_s, 0.25)
        for dt in (0.0, 1.3, 2.6, 30.0):
            a, b = p.play(now).at(now + dt), fresh.play(0.0).at(dt)
            assert a == pytest.approx(b, abs=2e-6) and trial.at(a).row == trial.at(b).row


def test_seeks_stay_inside_and_bad_numbers_are_refused():
    p = playback.begin(1.0, 3.0)
    assert p.seek(-5, 0).at(0) == 1.0 and p.seek(50, 0).at(0) == 3.0
    for bad in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError, match="speed"):
            p.at_speed(bad, 0)
    with pytest.raises(ValueError, match="nothing to play"):
        playback.begin(3.0, 1.0)


# ---------------------------------------------------------------- picture
def _has(img, colour):
    return (img == colour).all(axis=2)


def test_the_picture_is_black_with_the_path_where_it_was_measured(throw):
    s, at = throw.at(2.1), draw.layout(throw.rect)
    img = draw.diagram(throw, s)
    assert img.shape == (720, 1280, 3) and img.dtype == np.uint8 and (img.max(axis=2) == 0).mean() > 0.9
    (a, b), (c, d) = s.trail
    for i in [*range(a, b, 9), *range(c, d - 3)]:
        u, v = np.rint(at.px(throw.xy[i])[0]).astype(int)
        assert _has(img, draw.PATH)[v, u]
    u, v = np.rint(at.px((throw.xy[b - 1] + throw.xy[c]) / 2)[0]).astype(int)      # the middle of the gap
    assert not img[v - 12:v + 13, u - 12:u + 13].any()
    u, v = np.rint(at.px(s.xy_m)[0]).astype(int)
    assert _has(img, draw.WHITE)[v, u] and _has(img, draw.WHITE)[v, u + 24] and not img[v, u + 15].any()
    assert at.k == pytest.approx(320) and at.frame == pytest.approx((160, 120, 1120, 600), abs=0.5)     # one scale


def test_no_cursor_without_a_measurement(throw):
    """In the gap and at the end the cursor is gone, and only in the gap the picture says why."""
    u, v = np.rint(draw.layout(throw.rect).px(throw.xy[114])[0]).astype(int)
    for t in (1.93, throw.end_s):
        img = draw.diagram(throw, throw.at(t))
        assert not _has(img, draw.WHITE)[v - 40:v + 40, u - 40:u + 40].any() and _has(img, draw.PATH)[v, u]
    notes = [draw.diagram(throw, throw.at(t))[30:100, 400:950].any() for t in (0.3, 1.77, 1.93, throw.end_s)]
    assert notes == [True, False, True, False]


def test_a_ball_outside_is_said_and_not_moved_to_the_edge(tmp_path):
    t = _trial(tmp_path, [(k, (1.0 + 0.2 * k, 0.75)) for k in range(30)])
    last = max(i for i in range(30) if draw.layout(t.rect).px(t.xy[i])[0, 0] < 1280)
    inside, outside = (draw.diagram(t, t.at((last + n) / 60 + 1e-3)) for n in (-2, 1))
    assert _has(inside, draw.WHITE)[300:420, 1000:].any() and not _has(outside, draw.WHITE)[300:420, 170:].any()
    assert not inside[30:100, 400:950].any() and outside[30:100, 400:950].any()


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (1152, 720), (960, 720), (640, 360)])
def test_no_text_is_cut_and_the_frame_is_round_the_middle(throw, size):
    for t in (0.2, 1.93):
        img = draw.diagram(throw, throw.at(t), draw.Options(marker=True), size)
        assert img.shape == (size[1], size[0], 3)
        for edge in (img[:4], img[-4:], img[:, :4], img[:, -4:]):
            assert not edge.any()
    left, top, right, bottom = draw.layout(throw.rect, size).frame
    assert left + right == pytest.approx(size[0]) and top + bottom == pytest.approx(size[1])
    assert (right - left) / (bottom - top) == pytest.approx(2)


def test_the_labels_below_the_diagram_do_not_touch():
    for what in (draw.SYNTHETIC, draw.VIDEO):                          # right, on the line of the width
        assert 1280 - 24 - glyphs.width(what, 28) > 640 + glyphs.width("9,75 m", 28) / 2 + 20
    assert 40 + 80 + glyphs.width(draw.MEASURED, 28) < 640 - 40
    assert 640 + 24 + glyphs.width(draw.GUESSED, 28) <= 1280 - 24


def test_the_marker_is_shown_only_when_asked_at_its_own_time_and_in_another_shape(throw):
    rows, s = read_log(LOG), throw.at(1.3)
    assert s.markers == (rows.marker_t <= 1.3).sum() < np.isfinite(rows.marker_t[rows.t <= 1.3]).sum()
    plain, asked = draw.diagram(throw, s), draw.diagram(throw, s, draw.Options(marker=True))
    assert not _has(plain, draw.GUESS).any() and _has(asked, draw.GUESS).any()
    lone = SimpleNamespace(**{**vars(throw), "marker_xy": np.array([[1.5, 0.75]])})
    alone = draw.diagram(lone, timeline.State(1.0, None, None, None, "", "", (), 1), draw.Options(marker=True))
    assert _has(alone, draw.GUESS)[348:373, 628:653].any() and not alone[358:363, 638:643].any()        # a hollow shape


def test_only_synthetic_data_is_called_synthetic(throw, tmp_path):
    real = timeline.make_trial(read_log(LOG), _real_room(tmp_path))
    a, b = (draw.diagram(t, t.at(1.0)) for t in (throw, real))
    assert a[612:660, 850:].any() and not b[612:660, 700:].any()
    np.testing.assert_array_equal(a[:600], b[:600])


def _real_room(tmp_path):
    room = {k: v for k, v in json.loads(ROOM.read_text()).items() if k != "synthetic"}
    return hardware.read_room(evidence.write_new(tmp_path / "real.json", json.dumps(room)))


def test_a_log_of_a_film_is_called_that(tmp_path, capsys):
    """`app --video` writes no waits. A session has them, but not in the first row and not in every one."""
    rows, ball = _roll(0, 30), SimpleNamespace(status="ball", ball_m=(0.3, 0.5), marker_m=None, reason="none")
    film = _log(tmp_path / "film.csv", rows, waited=None)
    log = hardware.PositionLog(tmp_path / "live.csv", 60, "assumed", "room.json")
    for k in range(31):
        log.add(k / 60, ball, 0.005 if k == 17 else None)
    log.close()
    room = _real_room(tmp_path)
    a, b = (timeline.make_trial(read_log(f), room) for f in (film, tmp_path / "live.csv"))
    assert a.video and not b.video and (draw.origin(a), draw.origin(b)) == ("Dữ liệu từ video", "")
    a, b = (draw.diagram(t, t.at(0.3))[612:660, 700:] for t in (a, b))
    assert a.any() and not b.any()
    assert _run("--log", film, "--calib", tmp_path / "real.json", "--png", tmp_path) == 0
    assert "FROM A VIDEO" in capsys.readouterr().out


def test_all_words_of_the_picture_have_letters():
    assert not glyphs.missing("".join(draw.TEXTS)) and not glyphs.missing(command.KEYS)
    code = ast.parse((ROOT / "livewall/replay/draw.py").read_text(encoding="utf-8"))
    words = {n.value for n in ast.walk(code) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    words = {w for w in words if not w.isascii() and "\n" not in w}
    assert words and words <= set(draw.TEXTS)                         # no word that the check above does not see


# ---------------------------------------------------------------- the wall
SKEWED = {"example": {}, "keystone": {"H_cam_from_proj": [[0.7, 0.12, 150.0], [-0.05, 0.75, 90.0], [-2e-4, 3e-4, 1.0]]},
          "other camera": {"H_img_from_world": [[260.0, 30.0, 220.0], [20.0, -250.0, 560.0], [0.05, -0.03, 1.0]]}}


@pytest.mark.parametrize("change", SKEWED)
def test_projector_to_wall_and_back(change):
    m = WallMap({**json.loads(ROOM.read_text()), **SKEWED[change]})
    for uv in [(0, 0), (1279, 0), (1279, 719), (0, 719), (640, 360), (17.25, 700.5), (-0.4, 719.4)]:
        back, why = m.projector_px(m.wall_m(uv))
        assert why is None and back == pytest.approx(uv, abs=1e-6)
    for uv in [(-1, 300), (1280, 300), (640, -1), (640, 720), (1500, 300)]:
        assert m.projector_px(m.wall_m(uv)) == (None, "outside the projected picture")


def test_the_marks_are_inside_the_picture_and_not_its_corners():
    room = hardware.read_room(ROOM)
    H, _ = hardware.room_at(room, 1280, 720)
    m = WallMap(room)
    for mark, px in zip(room["marks_m"], room["marks_px"]):
        (u, v), _ = m.projector_px(mark)
        q = H @ [u, v, 1]
        assert q[:2] / q[2] == pytest.approx(px, abs=0.02)             # the camera sees the tape mark where this lands
        assert 100 < u < 1180 and 100 < v < 620
    for bad in ((math.nan, 1), (1, 2, 3), (math.inf, 0)):
        assert m.projector_px(bad)[0] is None


def test_a_point_behind_the_camera_gets_no_pixel():
    """The formula alone puts x = -60 m into this picture."""
    room = {**json.loads(ROOM.read_text()),
            "H_img_from_world": [[281.0, 0.0, 205.0], [0.0, -272.0, 590.0], [0.2, 0.0, 1.0]],
            "H_cam_from_proj": [[1.0, 0.0, 500.0], [0.0, 1.0, -200.0], [0.0, 0.0, 1.0]]}
    m = WallMap(room)
    u, v = proj_from_world(*hardware.room_at(room, 1280, 720), (-60.0, 0.5))[0]
    assert 0 < u < 1279 and 0 < v < 719
    assert m.projector_px((-60.0, 0.5)) == (None, "the calibration cannot place this position")
    assert m.projector_px((3.0, 0.5))[1] is None


# ---------------------------------------------------------------- the command
class Desk:
    """Stands in for the screens, the keyboard and the clock. keys: {second: key or key code}. No camera, no network."""

    def __init__(self, monkeypatch, tmp_path, keys, reply="y", tty=True, gone=None):
        self.now, self.keys, self.gone, self.reply = 100.0, dict(keys), dict(gone or {}), reply
        self.shown, self.open, self.events, self.asked, self.held = {}, set(), [], [], False
        monkeypatch.setattr(command, "clock", lambda: self.now)
        monkeypatch.setattr(app, "gui_problem", lambda *a, **k: None)
        monkeypatch.setattr(hardware, "displays", lambda: [(0, 0, 1920, 1080), (1920, 0, 1280, 800)])
        monkeypatch.setattr(projector_lock, "path", lambda: tmp_path / "projector.lock")
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: tty))
        monkeypatch.setattr("builtins.input", self._ask)
        monkeypatch.setattr("socket.socket", self._never)
        for name, f in {"VideoCapture": self._never, "imshow": self._show,
                        "namedWindow": lambda n, *a: self.open.add(n),
                        "destroyWindow": self._close, "resizeWindow": lambda *a: None, "waitKey": lambda ms: -1,
                        "moveWindow": lambda *a: self.events.append(a), "waitKeyEx": self._key,
                        "setWindowProperty": lambda *a: self.events.append(a),
                        "getWindowProperty": lambda n, *a: float(n in self.open)}.items():
            monkeypatch.setattr(cv2, name, f)

    def _never(self, *a, **k):
        raise AssertionError("the native replay uses no camera and no network")

    def _ask(self, question):
        self.asked.append(question)
        return self.reply

    def _show(self, name, img):
        assert name in self.open
        self.shown.setdefault(name, []).append((self.now - 100, img.copy()))

    def _close(self, name):
        if name in self.open and name == hardware.PROJECTOR:
            self.held = projector_lock.path().read_text() != ""        # still ours while the window closes?
        self.open.discard(name)

    def _key(self, ms):
        self.now += ms / 1000
        assert self.now < 200, "it never ends"
        for due in [k for k in self.gone if self.now - 100 >= k]:
            self.open.discard(self.gone.pop(due))
        for due in sorted(self.keys):
            if self.now - 100 >= due:
                k = self.keys.pop(due)
                if k == "crash":
                    raise RuntimeError("a crash")
                return ord(k) if isinstance(k, str) else k
        return -1


def test_a_preview_opens_one_window_and_asks_nothing(throw, monkeypatch, tmp_path, capsys):
    d = Desk(monkeypatch, tmp_path, {1: " ", 3: "q"})
    assert _run("--example") == 0
    assert set(d.shown) == {command.OPERATOR} and not d.asked and not d.open and not list(tmp_path.iterdir())
    out = capsys.readouterr().out
    assert "SYNTHETIC" in out and "verified" in out and "space play/pause" in out
    pictures = d.shown[command.OPERATOR]
    assert {p.shape for _, p in pictures} == {(720 + command.STRIP_PX, 1280, 3)}
    np.testing.assert_array_equal(pictures[0][1][:720], draw.diagram(throw, throw.at(throw.start_s)))
    began = pictures[1][0]                                            # paused until the key
    assert 1 <= began < 1.05
    t = playback.begin(throw.start_s, throw.end_s, 0.25).play(began).at(pictures[-1][0])
    assert t == pytest.approx(throw.start_s + 0.5, abs=0.02)          # two seconds at a quarter of the speed
    np.testing.assert_array_equal(pictures[-1][1][:720], draw.diagram(throw, throw.at(t)))


def test_the_projector_gets_the_picture_without_the_operators_text(monkeypatch, tmp_path, capsys):
    d = Desk(monkeypatch, tmp_path, {0.5: "1", 1: " ", 1.5: " ", 2: "b", 3: "b", 4: "q"})
    assert _run("--example", "--display", 1) == 0
    assert len(d.asked) == 1 and "1280x800 at 1920,0" in d.asked[0] and not d.open
    assert (hardware.PROJECTOR, 1960, 40) in d.events and (hardware.PROJECTOR, cv2.WND_PROP_FULLSCREEN, 1.0) in d.events
    wall, desk = d.shown[hardware.PROJECTOR], d.shown[command.OPERATOR]
    assert not wall[0][1].any() and len(wall) == len(desk) + 1                  # black while the window opens
    for (_, a), (_, b) in zip(wall[1:], desk):
        assert a.shape == (720, 1152, 3) and np.array_equal(a, b[:720])         # the shape of the screen: not stretched
    dark = [t for t, img in wall[1:] if not img.any()]
    assert len(dark) == 1 and dark[0] == pytest.approx(2, abs=0.05)
    np.testing.assert_array_equal(wall[-1][1], wall[-3][1])                     # paused: the same after the black
    assert "free again" in capsys.readouterr().out and projector_lock.path().read_text() == ""


def test_a_size_that_nobody_knows_is_not_said(monkeypatch, tmp_path):
    """--display-pos may name a place where no known screen starts. The picture is 1280x720 then."""
    d = Desk(monkeypatch, tmp_path, {1: "q"})
    assert _run("--example", "--display-pos", "5000,0") == 0
    assert "whole screen at 5000,0" in d.asked[0] and d.shown[hardware.PROJECTOR][-1][1].shape == (720, 1280, 3)


@pytest.mark.parametrize("how, code", [("no", 1), ("no keyboard", 1), ("taken", 2), ("no such screen", 2)])
def test_the_projector_is_not_taken_without_a_yes(monkeypatch, tmp_path, capsys, how, code):
    d = Desk(monkeypatch, tmp_path, {1: "q"}, reply="n" if how == "no" else "y", tty=how != "no keyboard")
    if how == "taken":
        with projector_lock.hold("calibrate"):
            assert _run("--example", "--display", 1) == code
        assert "in use by `livewall calibrate`" in capsys.readouterr().err
    else:
        assert _run("--example", "--display", 5 if how == "no such screen" else 1) == code
    assert not d.shown and not d.events


@pytest.mark.parametrize("end", ["q", "\x1b", "crash", "projector closed", "operator closed"])
def test_the_projector_is_free_however_it_ends(monkeypatch, tmp_path, end):
    gone = {"projector closed": {1: hardware.PROJECTOR}, "operator closed": {1: command.OPERATOR}}.get(end)
    d = Desk(monkeypatch, tmp_path, {} if gone else {1: end}, gone=gone)
    if end == "crash":
        with pytest.raises(RuntimeError):
            main(["replay", "--example", "--display", "1"])
    else:
        assert _run("--example", "--display", 1) == 0
    assert not d.open and d.now < 102 and (d.held or end == "projector closed")
    with projector_lock.hold("next"):
        pass


def test_blackout_and_quit_work_when_there_is_nothing_to_show(monkeypatch, tmp_path, capsys):
    f = _log(tmp_path / "p.csv", [(k, "no ball") for k in range(50)])
    d = Desk(monkeypatch, tmp_path, {0.5: " ", 0.6: "r", 0.7: "4", 0.8: 0x250000, 1: "b", 2: "b", 3: "q"})
    assert _run("--log", f, "--calib", ROOM, "--display", 1) == 1
    wall = [img for _, img in d.shown[hardware.PROJECTOR]]
    assert [bool(img.any()) for img in wall] == [False, True, False, True]
    np.testing.assert_array_equal(wall[1], draw.refusal("Không đo được vị trí nào của bóng", (1152, 720)))
    out = capsys.readouterr()
    assert "no row of the log has a measured position" in out.out and "refused" in out.err


def test_a_second_receiver_is_told_in_every_turn(throw, monkeypatch, tmp_path):
    """Also while it is paused, black or at the end, when nothing new is drawn: it is a sign of life."""
    d, told = Desk(monkeypatch, tmp_path, {1: " ", 3: "b", 14: "q"}), []
    command.windows(throw, None, draw.Options(), 0.25, "x.csv", draw.SIZE, False,
                    lambda p, now, dark: told.append((now - 100, p, dark)))
    times = [t for t, _, _ in told]
    assert max(np.diff(times)) < 0.05 and times[-1] > 13.9 and len(told) > len(d.shown[command.OPERATOR])
    assert {p.running(100 + t) for t, p, _ in told if t < 1} == {False} and told[-1][1].ended(114)
    assert {dark for t, _, dark in told if t > 3.1} == {True}


def test_the_operator_and_the_class_read_the_same_time(throw):
    for t in (throw.start_s, 1.234, throw.end_s):
        p = playback.begin(throw.start_s, throw.end_s).seek(t, 0)
        said = re.search(r"([\d.]+) s of ([\d.]+) s \(in the log ([\d.]+) s\)", command.status("x", p, 0, False, throw))
        img, clock = draw.diagram(throw, throw.at(t)), np.zeros((720, 1280, 3), np.uint8)
        text = f"{said[1]} s".replace(".", ",")
        glyphs.put(clock, text, (1280 - 24 - glyphs.width(text, 46), 78), 46, draw.WHITE)
        np.testing.assert_array_equal(img[:100, 1000:], clock[:100, 1000:])
        assert float(said[2]) == pytest.approx(throw.end_s - throw.start_s, abs=0.006)
        assert float(said[3]) == pytest.approx(t, abs=0.006)


def test_keys_of_windows_and_x11():
    p = playback.begin(0.0, 10.0).seek(5.0, 0)
    for codes, t in (((0xFF51, 0x10FF51, 0x250000), 4.9), ((0xFF53, 0x270000), 5.1), ((0xFF52, 0x260000), 6.0),
                     ((0xFF54, 0x280000), 4.0), ((ord("r"), ord("R"), 0x100072), 0.0),
                     ((ord("x"), 0, -1, 0xFFE1), 5.0)):
        for code in codes:
            assert command.press(p, command.letter(code), 1.0).at(1.0) == pytest.approx(t), hex(code)
    assert command.press(p, command.letter(ord(" ")), 1.0).playing
    assert [command.press(p, k, 1.0).speed for k in "14fs"] == [1.0, 0.25, 1.0, 0.25]
    assert command.letter(ord("Q")) == "q" and command.letter(0x100000 + 27) == "\x1b"


def test_the_number_row_of_a_vietnamese_keyboard():
    """As the Qt windows of OpenCV 5.1 gave it for real key presses; as X11 names the letters; as in code page 1258. Alt
    and Ctrl alone end in the same 8 bits, and are no digits."""
    for codes in ((0x1E3, -0x3E, -0x36, -0x2C, 0x1F0), (0x1E3, 0xE2, 0xEA, 0xF4, 0x1F0), (0xE3, 0xE2, 0xEA, 0xF4, 0xF0),
                  (0x1C3, 0xC2, 0xCA, 0xD4, 0x1D0), (0x1001E3, 0x1000E2, 0x1000EA, 0x1000F4, 0x1001F0)):
        assert [command.letter(c) for c in codes] == list("12340")
    assert [command.letter(c) for c in (0xFFE3, 0xFFE2, 0xFFEA, 0xE9, -1, 0x61)] == ["", "", "", "", "", "a"]


def test_png_files_are_chosen_pictures_and_never_overwrite(throw, tmp_path, capsys):
    assert _run("--example", "--png", tmp_path, "--at", "1.77,0.3") == 0
    img = cv2.imread(str(tmp_path / "replay_001.770s.png"))
    np.testing.assert_array_equal(img, draw.diagram(throw, throw.at(1.77)))
    before = (tmp_path / "replay_000.300s.png").read_bytes()
    assert _run("--example", "--png", tmp_path, "--at", "0.5,0.3") == 2 and "not overwritten" in capsys.readouterr().err
    assert sorted(f.name for f in tmp_path.iterdir()) == ["replay_000.300s.png", "replay_001.770s.png"]
    assert (tmp_path / "replay_000.300s.png").read_bytes() == before
    assert _run("--example", "--png", tmp_path, "--show-marker") == 0 and len(list(tmp_path.iterdir())) == 3


def test_png_makes_its_folder(tmp_path, capsys):
    assert _run("--example", "--png", tmp_path / "week 3" / "throw 1") == 0
    assert len(list((tmp_path / "week 3" / "throw 1").glob("*.png"))) == 1
    assert _run("--example", "--png", tmp_path / "typo", "--at", "99") == 2 and not (tmp_path / "typo").exists()
    (tmp_path / "file").write_text("")
    assert _run("--example", "--png", tmp_path / "file") == 2 and str(tmp_path / "file") in capsys.readouterr().err


@pytest.mark.parametrize("args, why", [
    ([], "--log and --calib, or --example"), (["--log", "x.csv"], "--log and --calib"),
    (["--example", "--speed", "0"], "--speed 0"), (["--example", "--speed", "nan"], "--speed nan"),
    (["--example", "--at", "1"], "goes with --png"), (["--example", "--png", ".", "--at", "99"], "--at 99"),
    (["--example", "--png", ".", "--display", "1"], "opens no window")])
def test_wrong_arguments_are_named(args, why, capsys):
    assert _run(*args) == 2 and why in capsys.readouterr().err


def test_a_log_that_ended_early_is_said(tmp_path, capsys):
    f = _log(tmp_path / "p.csv", _roll(0, 30))
    evidence.write_manifest(f, "position_log", session="s", calibration=ROOM, complete=False, problem="disk full")
    assert _run("--log", f, "--calib", ROOM, "--png", tmp_path) == 0
    assert "WARNING: the log ends early: disk full" in capsys.readouterr().out


def test_without_a_window_it_says_what_to_do(monkeypatch, capsys):
    monkeypatch.setattr(app, "gui_problem", lambda *a, **k: "this OpenCV build has no GUI support")
    assert _run("--example") == 2
    err = capsys.readouterr().err
    assert "opencv-python" in err and "--png" in err


def test_the_owners_command_parses():
    a = build_parser().parse_args("replay --log throw.csv --calib room.json --speed 0.25 --renderer native".split())
    assert (a.log, a.calib, a.speed, a.renderer, a.display, a.display_pos, a.example) == \
        ("throw.csv", "room.json", 0.25, "native", None, None, False)


# ---------------------------------------------------------------- nothing else changes
def test_other_commands_do_not_load_the_replay():
    code = ("import sys\nfrom livewall.__main__ import build_parser\nbuild_parser()\n"
            "import livewall.app, livewall.hardware, livewall.scalecheck, livewall.poslog\n"
            "bad = [m for m in sys.modules if m.startswith('livewall.replay')]\n"
            "assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def _imports(f):
    for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            yield from (a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            yield from (n.module, *(f"{n.module}.{a.name}" for a in n.names))


def test_the_native_replay_imports_no_referee_and_no_network():
    package = ROOT / "livewall/replay"
    native = [package / f"{m}.py" for m in ("__init__", "timeline", "playback", "draw", "glyphs", "spatial", "check",
                                            "main", "flight", "gravity", "pendulum", "board", "lesson", "lesson_main")]

    def bad(files, names):
        return [(f.name, m) for f in files for m in _imports(f) if any(m == b or m.startswith(b + ".") for b in names)]
    referee = ("livewall.synth", "livewall.metrics", "livewall.bench", "livewall.feasibility")
    assert not bad([*package.rglob("*.py")], (*referee, "PIL"))
    native.append(ROOT / "livewall/projector_lock.py")
    assert not bad(native, ("socket", "asyncio", "http", "urllib", "subprocess"))
    pure = ("timeline", "playback", "draw", "spatial", "check", "flight", "gravity", "pendulum", "board", "lesson")
    assert not bad([f for f in native if f.stem in pure], ("time",))
