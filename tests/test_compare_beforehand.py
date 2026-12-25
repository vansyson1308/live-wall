"""What `app --projector` says at its end about its log (livewall/compare/beforehand.py): the verdict that `compare` would
give on the waiting times, in the room and not after 200 clicks. The logs are written by hardware.PositionLog itself, with
waiting times that are made up. All numbers are synthetic."""
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from livewall import hardware
from livewall.compare import beforehand, rows
from livewall.poslog import read_log
from test_hardware import Room, _run, _still, room_file, sim  # noqa: F401  (two of them are fixtures)

BUSY = [0.3] * 5 + [8.3] * 95                                  # ms: once busy, then 95 good rows


def write(path, waits, ball=lambda i: True):
    log = hardware.PositionLog(path, 60, "given", "room.json made 2026-12-25 10:00")
    for i, ms in enumerate(waits):
        r = SimpleNamespace(status="ball", ball_m=(1.0, 0.5), marker_m=(1.0, 0.5), reason=None) if ball(i) else \
            SimpleNamespace(status="no ball", ball_m=None, marker_m=None, reason="no ball")
        log.add(100 + i / 60, r, ms / 1000)
    log.close()
    return path


def test_a_log_without_a_busy_second_is_refused_with_the_reason_of_compare_and_what_to_do(tmp_path):
    f = write(tmp_path / "p.csv", [8.3, 4.8, 8.3, 8.3])
    said = beforehand.line(f)
    with pytest.raises(hardware.Refused) as e:
        rows.path_of(read_log(f))
    assert said == f"for compare: this log will be refused: {e.value}. Record again now" and "\n" not in said
    assert "the smallest wait for a picture is 4.8 ms" in said and "must be made very busy once, for a second" in said


def in_a_row(n):
    return [8.3] * 20 + [0.3] * n + [8.3] * (80 - n)


@pytest.mark.parametrize("waits, again, words", [
    (in_a_row(5), False, "usable as far as its times go, 6 % beside late rows. Film and motion are judged after the clicks"),
    (in_a_row(30), False, "usable as far as its times go, but about 31 % of the clicks will be lost beside late rows: better record "
                          "once more. Film and motion are judged after the clicks"),
    (in_a_row(48), False, "usable as far as its times go, but about 49 % of the clicks will be lost"),
    ([8.3, 0.3, 8.3] * 33 + [8.3], True, "this log will probably be refused: 67 % of the time with a measured ball lies beside late rows")])
def test_the_share_beside_late_rows_decides(tmp_path, waits, again, words):
    """100 rows are 99 intervals, and a late row spoils the two that it ends: one in three is worse than 48 in a row."""
    said = beforehand.line(write(tmp_path / "p.csv", waits))
    assert said.startswith("for compare: " + words) and "\n" not in said and ("record again now" in said) == again


def test_only_the_time_with_a_ball_counts(tmp_path):
    """The busy second belongs before the throw: there it costs no click."""
    before = write(tmp_path / "a.csv", BUSY, ball=lambda i: i >= 10)
    during = write(tmp_path / "b.csv", BUSY, ball=lambda i: i < 8)
    assert "usable as far as its times go, 0 % beside" in beforehand.line(before) and "will probably" in beforehand.line(during)
    never = beforehand.line(write(tmp_path / "c.csv", BUSY, ball=lambda i: False))
    assert never == "for compare: this log will be refused: the ball was never measured in it. Record again now"


def test_the_share_is_that_of_look_up_at_any_moment(tmp_path):
    """No rule of its own: what look_up says for 20 000 moments, with holes between the pictures."""
    rng = np.random.default_rng(1)
    waits = np.where(rng.random(400) < 0.15, 0.3, 8.3)
    path = rows.path_of(read_log(write(tmp_path / "p.csv", waits)))
    path = replace(path, t=path.t + 0.7 * (np.arange(400) >= 200))                 # the computer stood still
    at = rng.uniform(path.t[0], path.t[-1], 20000)
    state, _, _ = rows.look_up(path, at)
    assert beforehand.beside_late_rows(path) == pytest.approx(np.mean(state == rows.LATE), abs=0.01)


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
    assert "will be refused: the smallest wait for a picture is 16.7 ms" in out
    waits(monkeypatch, [0.3] + [8.3] * 99)
    assert session(monkeypatch, room_file, "--log-positions", str(tmp_path / "good.csv")) == 0
    assert "for compare: usable as far as its times go, 3 % beside late rows" in capsys.readouterr().out


def test_it_is_said_also_when_the_window_or_the_camera_ends_the_session(room_file, tmp_path, monkeypatch, capsys):
    assert session(monkeypatch, room_file, "--log-positions", str(tmp_path / "a.csv"), close={20: hardware.PROJECTOR}) == 0
    assert session(monkeypatch, room_file, "--log-positions", str(tmp_path / "b.csv"), keys={}, frames=20) == 1
    assert capsys.readouterr().out.count("for compare: this log will be refused") == 2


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
