"""What `app --projector` says at its end about its log (livewall/compare/beforehand.py): the verdict that `compare` would
give on the waiting times, in the room and not after 200 clicks. The logs are written by hardware.PositionLog itself, with
waiting times that are made up. All numbers are synthetic."""
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from livewall import hardware, projector_lock
from livewall.compare import beforehand, rows
from livewall.poslog import read_log
from test_hardware import Room, _run, _still, room_file, sim  # noqa: F401  (two of them are fixtures)


def write(path, waits, ball=lambda i: True, came=lambda i: True):
    log = hardware.PositionLog(path, 60, "given", "room.json made 2026-12-25 10:00")
    for i, ms in enumerate(waits):
        r = SimpleNamespace(status="ball", ball_m=(1.0, 0.5), marker_m=(1.0, 0.5), reason=None) if ball(i) else \
            SimpleNamespace(status="no ball", ball_m=None, marker_m=None, reason="no ball")
        if came(i):
            log.add(100 + i / 60, r, ms / 1000)
    log.close()
    return path


def test_a_log_without_a_busy_second_is_refused_with_the_reason_of_compare_and_what_to_do(tmp_path):
    f = write(tmp_path / "p.csv", [8.3, 4.8, 8.3, 8.3])
    said = beforehand.line(f)
    with pytest.raises(hardware.Refused) as e:
        rows.path_of(read_log(f))
    assert said == f"for compare: record again now: this log will be refused: {e.value}" and "\n" not in said
    assert "the smallest wait for a picture is 4.8 ms" in said and "must be made very busy once, for a second" in said


def slow_at(*parts, n=900):
    """15 s at 60 pictures a second, late from row a to row b."""
    return [0.3 if any(a <= i < b for a, b in parts) else 8.3 for i in range(n)]


def test_the_verdict_comes_from_the_worst_four_seconds_and_the_time_from_all_that_are_bad(tmp_path):
    f = tmp_path / "p.csv"
    for parts, words in (
            ([(60, 83)], "usable as far as its times go: at most 10 % of the clicks lost in any 4 s. Film and motion are judged "
                         "after the clicks"),
            ([(60, 84)], "better once more: this computer was too busy (close other programs): up to 11 % of the clicks in 4 s "
                         "would be left out, between 14 and 13 s before the end. If you did not film then, the log can be used"),
            ([(60, 176)], "better once more: this computer was too busy (close other programs): up to 49 % of the clicks"),
            ([(60, 179)], "record again now: this computer was too busy (close other programs): up to 50 % of the clicks"),
            ([(60, 85), (600, 899)], "record again now: this computer was too busy (close other programs): up to 100 % of the "
                                     "clicks in 4 s would be left out, between 14 and 0 s before the end. ")):
        f.unlink(missing_ok=True)
        said = beforehand.line(write(f, slow_at(*parts)))
        assert said.startswith("for compare: " + words) and "\n" not in said


def test_time_without_a_ball_does_not_count(tmp_path):
    """The busy second belongs before the throw: there it costs no click. A ball that was there for a second only is judged on
    this second."""
    slow = slow_at((60, 120))
    assert "at most 0 % of the clicks lost in any 4 s" in beforehand.line(write(tmp_path / "a.csv", slow, lambda i: i >= 130))
    short = beforehand.line(write(tmp_path / "b.csv", slow, lambda i: 90 <= i < 150))
    assert "record again now" in short and "up to 51 % of the clicks in 1 s would be left out, between 14 and 12 s" in short
    never = beforehand.line(write(tmp_path / "c.csv", slow, lambda i: False))
    assert never == "for compare: record again now: this log will be refused: the ball was never measured in it"


def test_a_computer_that_was_busy_all_the_time_is_not_told_to_be_busy_once_more(tmp_path):
    """Its waits are all about nothing: the picture was there already. One that waits for 2.7 ms keeps up."""
    said = beforehand.line(write(tmp_path / "a.csv", [0.2, 0.0] * 100))
    assert said.startswith("for compare: record again now: this computer was too busy the whole time") and "very busy once" not in said
    assert "usable" in beforehand.line(write(tmp_path / "b.csv", [0.2] + [2.7] * 100))


def test_no_film_outside_of_the_time_that_is_named_loses_half_of_its_clicks(tmp_path):
    """However short it is: 200 clicks need 200 frames. rows.look_up is asked at the moments of the frames, as compare does."""
    rng, seen = np.random.default_rng(4), {"usable": 0, "better once more": 0, "record again now": 0}
    for k in range(60):
        parts = [(a, a + rng.integers(1, 90 if k % 2 else 12)) for a in rng.integers(1, 800, rng.integers(1, 5))]
        waits, holes = np.array(slow_at(*parts)), set(rng.integers(1, 899, rng.integers(0, 90 if k % 2 else 20)).tolist())
        f = write(tmp_path / f"{k}.csv", waits, came=lambda i: i not in holes)
        said, path = beforehand.line(f), rows.path_of(read_log(f))
        seen[next(v for v in seen if v in said)] += 1
        _, _, _, begin, end = beforehand.worst(path)
        bad = path.t[-1] - begin, path.t[-1] - end
        for start in rng.uniform(0, path.t[-1] - 4, 100):
            at = np.arange(start, start + rng.uniform(200, 960) / 240, 1 / 240)
            if at[0] >= bad[1] or at[-1] <= bad[0] or begin == 0:
                assert np.isin(rows.look_up(path, at)[0], (rows.LATE, rows.GAP)).mean() < 0.5, (said, at[[0, -1]])
    assert min(seen.values()) > 3, seen


# ---------------------------------------------------------------- at the end of the command
def session(monkeypatch, room_file, *more, keys={30: "q"}, **room):
    Room(monkeypatch, lambda t, out: _still(), keys=dict(keys), **room)
    return _run("app", "--projector", str(room_file), *more)


def waits(monkeypatch, ms):
    """The log gets these waiting times: in the simulated room every wait is a whole picture long."""
    add, left = hardware.PositionLog.add, iter(ms)
    monkeypatch.setattr(hardware.PositionLog, "add", lambda log, t, r, waited_s=None, note="": add(
        log, t, SimpleNamespace(status="ball", ball_m=(1.0, 0.5), marker_m=None, reason="x"), next(left) / 1000, note))


def test_it_is_the_last_line_of_app_projector(room_file, tmp_path, monkeypatch, capsys):
    f = tmp_path / "p.csv"
    assert session(monkeypatch, room_file, "--log-positions", str(f)) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[-1] == beforehand.line(f) and out.count("for compare") == 1 and f"saved {f}: 30 rows" in out
    assert "record again now: this log will be refused: the smallest wait for a picture is 16.7 ms" in out
    waits(monkeypatch, [0.3] + [8.3] * 99)
    assert session(monkeypatch, room_file, "--log-positions", str(tmp_path / "good.csv")) == 0
    assert "for compare: usable as far as its times go: at most 4 % of the clicks lost in any 0.48 s" in capsys.readouterr().out


def test_it_is_said_also_when_the_window_or_the_camera_ends_the_session(room_file, tmp_path, monkeypatch, capsys):
    assert session(monkeypatch, room_file, "--log-positions", str(tmp_path / "a.csv"), close={20: hardware.PROJECTOR}) == 0
    assert session(monkeypatch, room_file, "--log-positions", str(tmp_path / "b.csv"), keys={}, frames=20) == 1
    assert capsys.readouterr().out.count("for compare: record again now: this log will be refused") == 2


@pytest.mark.parametrize("how, code", [(dict(), 0), (dict(keys={}, frames=20), 1)])
def test_everything_else_is_done_before_it(room_file, tmp_path, monkeypatch, capsys, how, code):
    """A long log takes seconds. Then the projector is dark and free, and it is said why the session ended: Ctrl-C now costs
    only the line."""
    f, room = tmp_path / "p.csv", []
    monkeypatch.setattr(Room, "__init__", lambda r, *a, _init=Room.__init__, **k: (_init(r, *a, **k), room.append(r))[0])

    def line(path):
        assert path == f and f.with_name("p.csv.manifest.json").exists() and room[0].released == 1
        assert [("close", w) in room[0].events for w in (hardware.PROJECTOR, hardware.LAPTOP)] == [True, True]
        with projector_lock.hold("another command"):
            pass
        assert ("the camera stopped after" in capsys.readouterr().err) == (code == 1)
        room.append("asked")
        raise KeyboardInterrupt
    monkeypatch.setattr(beforehand, "line", line)
    assert session(monkeypatch, room_file, "--log-positions", str(f), **how) == code
    assert room[1:] == ["asked"] and capsys.readouterr().out == "for compare: this log was not checked: KeyboardInterrupt: \n"


def test_nothing_is_said_without_a_log_of_a_camera(room_file, tmp_path, monkeypatch, capsys):
    import cv2
    clip = str(tmp_path / "clip.avi")
    w = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*"MJPG"), 30, (960, 540))
    for _ in range(12):
        w.write(_still())
    w.release()
    assert _run("app", "--projector", str(room_file), "--video", clip, "--headless", "--log-positions", str(tmp_path / "v.csv")) == 0
    assert session(monkeypatch, room_file) == 0
    assert session(monkeypatch, room_file, "--log-positions", str(tmp_path / "none.csv"), frames=0) == 1
    assert "for compare" not in capsys.readouterr().out and (tmp_path / "v.csv").exists()


@pytest.mark.parametrize("error", [RuntimeError("a bug"), OSError("the stick is gone"), MemoryError(), ImportError("half an update")])
def test_an_error_while_saying_it_costs_nothing(room_file, tmp_path, monkeypatch, capsys, error):
    """The same log, the same manifest but for its names and times, the same other lines and the same exit code."""
    kept = {}
    for name in ("with", "without"):
        def fail(path):
            raise error
        monkeypatch.setattr(beforehand, "line", (lambda p: "for compare: x") if name == "with" else fail)
        f = tmp_path / name / "p.csv"
        f.parent.mkdir()
        assert session(monkeypatch, room_file, "--log-positions", str(f)) == 0
        out, err = capsys.readouterr()
        kept[name] = f.read_bytes(), out.replace(str(f.parent), "").splitlines(), err
        assert (f.parent / "p.csv.manifest.json").exists()
    assert kept["with"][0] == kept["without"][0] and kept["with"][2] == kept["without"][2] == ""
    assert f"for compare: this log was not checked: {type(error).__name__}" in kept["without"][1][-1]
    changing = "ms p50"                                       # and the line of the loop: how long this computer took
    a, b = ([ln for ln in kept[k][1][:-1] if changing not in ln and "software" not in ln] for k in ("with", "without"))
    assert a == b and len(a) > 3


def test_the_app_does_not_load_compare_before_it_needs_it():
    """Neither the start of the app waits for it, nor can the two modules import each other in a circle."""
    code = "import sys, livewall.hardware; print([m for m in sys.modules if m.startswith('livewall.compare')])"
    for first in ("", "import livewall.compare.beforehand; "):
        r = subprocess.run([sys.executable, "-c", first + code], capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        assert (r.stdout.strip() == "[]") == (not first)
