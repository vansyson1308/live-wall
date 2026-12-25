"""livewall/evidence.py and livewall/poslog.py: nothing is overwritten, half written or repaired."""
import dis
import errno
import functools
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from livewall import evidence, hardware, poslog


def names(folder):
    return sorted(p.name for p in folder.iterdir())


def refuses(code):
    """What a disk does that says no with this error."""
    def act(*a):
        raise OSError(code, os.strerror(code))
    return act


def test_a_new_file_gets_its_name_only_when_it_is_whole(tmp_path):
    f = evidence.write_new(tmp_path / "a.json", "xin chào\n")
    assert f.read_bytes() == "xin chào\n".encode() and names(tmp_path) == ["a.json"]


@pytest.mark.parametrize("what", ["file", "folder", "link", "stale link"])
def test_a_name_in_use_is_refused_and_left_alone(tmp_path, what):
    p, other = tmp_path / "a.json", tmp_path / "other.json"
    if what == "file":
        p.write_text("old")
    elif what == "folder":
        p.mkdir()
    else:
        if what == "link":
            other.write_text("old")
        p.symlink_to(other)
    before = names(tmp_path)
    with pytest.raises(evidence.Taken, match="not overwritten"):
        evidence.refuse_taken(p)
    assert names(tmp_path) == before
    with pytest.raises(evidence.Taken, match="not overwritten") as e:      # taken since then: the result is not lost
        evidence.write_new(p, "new")
    kept, = set(names(tmp_path)) - set(before)
    assert (tmp_path / kept).read_text() == "new" and kept in str(e.value) and p.is_symlink() == ("link" in what)
    assert not other.exists() if what == "stale link" else what == "folder" or p.read_text() == "old"


@pytest.mark.parametrize("links", [True, False])
def test_a_name_taken_at_the_last_moment_keeps_both(tmp_path, monkeypatch, links):
    p, link = tmp_path / "a.json", os.link

    def late(*a):
        p.write_text("from the other program")
        (link if links else refuses(errno.EPERM))(*a)
    monkeypatch.setattr(evidence.os, "link", late)
    with pytest.raises(evidence.Taken) as e:
        evidence.write_new(p, "mine")
    kept = next(q for q in tmp_path.iterdir() if q != p)
    assert p.read_text() == "from the other program" and kept.read_text() == "mine" and str(kept) in str(e.value)


def test_a_full_disk_leaves_no_half_file(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence.os, "fsync", refuses(errno.ENOSPC))
    (tmp_path / "old.json").write_text("old")
    with pytest.raises(OSError, match="No space"):
        evidence.write_new(tmp_path / "a.json", "x" * 100)
    with pytest.raises(OSError, match="No space"):
        evidence.checkpoint(tmp_path / "old.json", "new")
    assert names(tmp_path) == ["old.json"] and (tmp_path / "old.json").read_text() == "old"


@functools.cache
def _signal_points(code):
    """Offsets where a real Ctrl-C can come out: CPython looks for signals at calls, loops and function starts, and some
    other bytecodes run Python code below them (pathlib's). Not while an exception passes an `except` that is not
    meant for it."""
    names = ("CALL", "PRECALL", "JUMP_BACKWARD", "POP_JUMP_BACKWARD", "RESUME", "FORMAT_", "BINARY_OP", "LOAD_ATTR",
             "LOAD_METHOD", "BEFORE_WITH")
    ops = [(i.offset, i.opname.startswith(names)) for i in dis.get_instructions(code)]
    return {at for (at, here), (_, before) in zip(ops, [(0, True), *ops]) if here or before}


def _interrupted_at(step, act):
    """Ctrl-C at the step-th bytecode that `act` runs in evidence.py. (what `act` raised, was that bytecode reached,
    could a real Ctrl-C arrive there?)"""
    left, real, raised = [step], [], None

    def trace(frame, event, arg):
        if frame.f_code.co_filename != evidence.__file__:
            return None
        frame.f_trace_opcodes = True
        if event == "opcode":
            left[0] -= 1
            if left[0] == 0:
                real.append(frame.f_lasti in _signal_points(frame.f_code))
                raise KeyboardInterrupt
        return trace
    old = sys.gettrace()
    sys.settrace(trace)
    try:
        act()
    except (KeyboardInterrupt, evidence.Taken) as e:
        raised = e
    finally:
        sys.settrace(old)
    return raised, bool(real), any(real)


@pytest.mark.parametrize("disk", ["links", "no links", "windows"])
@pytest.mark.parametrize("there", [False, True])
def test_ctrl_c_at_any_moment_never_costs_a_whole_result(tmp_path, monkeypatch, disk, there):
    """It deleted a result that had its name already, or left an empty file under it. Now a whole result stays, the
    interruption says where, and half of one goes."""
    if disk == "no links":
        monkeypatch.setattr(evidence.os, "link", refuses(errno.EPERM))
    if disk == "windows":
        _windows(monkeypatch)
    monkeypatch.setattr(evidence.os, "fsync", lambda fd: None)
    whole = 0
    for step in range(1, 5000):
        d = tmp_path / str(step)
        d.mkdir()
        p = d / "a.json"
        if there:
            p.write_text("")                                    # somebody else's, and empty: also to be left alone
        e, reached, real = _interrupted_at(step, lambda: evidence.write_new(p, "mine"))
        files = {q.name: q.read_text() for q in d.iterdir()}
        assert not there or files.pop("a.json") == ""
        assert all(t == "mine" for t in files.values()) and len(files) <= 1, (step, files)
        if not reached:
            break
        if real:
            assert isinstance(e, KeyboardInterrupt), (step, e)
            assert set(files) <= {"a.json"} or str(d / next(iter(files))) in str(e), (step, files, str(e))
            whole += bool(files)
    assert not reached and step > 100 and whole > 5


def _windows(monkeypatch, held=0):
    """What differs there: os.rename refuses a taken name, os.link is not used, and a scanner may hold a new file."""
    left, rename, replace = [held], os.rename, os.replace

    def move(act, *a):
        if left[0] > 0:
            left[0] -= 1
            raise PermissionError(errno.EACCES, "used by another process")
        act(*a)

    def win_rename(a, b):
        if os.path.lexists(b):
            raise FileExistsError(errno.EEXIST, "already exists")
        move(rename, a, b)
    waits = []
    monkeypatch.setattr(evidence, "WINDOWS", True)
    monkeypatch.setattr(evidence.os, "rename", win_rename)
    monkeypatch.setattr(evidence.os, "replace", lambda a, b: move(replace, a, b))
    monkeypatch.setattr(evidence.os, "link", lambda *a: pytest.fail("not on Windows"))
    monkeypatch.setattr(evidence.time, "sleep", waits.append)
    return waits, left


def test_a_new_file_on_windows(tmp_path, monkeypatch):
    """Imitated, not tried on Windows."""
    p = tmp_path / "a.json"
    waits, left = _windows(monkeypatch, held=2)
    assert evidence.write_new(p, "1") == p and names(tmp_path) == ["a.json"] and len(waits) == 2
    with pytest.raises(evidence.Taken, match="kept-") as e:
        evidence.write_new(p, "2")
    kept, = set(tmp_path.iterdir()) - {p}
    assert p.read_text() == "1" and kept.read_text() == "2" and str(kept) in str(e.value)
    kept.unlink()
    left[0] = 1000                                              # held for good: it waits, but not for ever
    waits.clear()
    with pytest.raises(OSError, match="the whole result is in") as e:
        evidence.write_new(tmp_path / "b.json", "3")
    part, = set(tmp_path.iterdir()) - {p}
    assert part.read_text() == "3" and str(part) in str(e.value) and 1 < sum(waits) < 5


@pytest.mark.parametrize("held, code", [(1000, errno.EACCES), (1000, errno.EIO), (0, errno.EACCES)])
def test_a_whole_result_that_cannot_be_read_now_is_not_thrown_away(tmp_path, monkeypatch, held, code):
    """The virus scanner has it, or the stick has read errors, or another program took the name. All of it was written,
    and that is what counts."""
    p = tmp_path / "a.json"
    if not held:
        p.write_text("theirs")
    _windows(monkeypatch, held)
    for name in ("read_bytes", "read_text", "open", "stat", "exists"):
        monkeypatch.setattr(Path, name, refuses(code))
    with pytest.raises((OSError, evidence.Taken)) as e:
        evidence.write_new(p, "mine")
    left, = {q.path for q in os.scandir(tmp_path)} - {str(p)}
    with open(left) as f:
        assert f.read() == "mine" and left in str(e.value)


def test_a_finished_file_is_no_checkpoint(tmp_path):
    p = tmp_path / "a.json"
    evidence.write_new(p, "the result")
    evidence.write_manifest(p, "latency", session="s")
    with pytest.raises(evidence.Taken, match="is finished, it has a manifest"):
        evidence.checkpoint(p, "work goes on")
    assert p.read_text() == "the result" and names(tmp_path) == ["a.json", "a.json.manifest.json"]


def test_a_checkpoint_that_another_program_holds(tmp_path, monkeypatch):
    """The newest state is on the disk and said, there is one such file and not one for each press, and it is put away
    when the file is free again."""
    p, other = tmp_path / "p.unfinished.json", tmp_path / ".p.unfinished.json.txt.part"
    other.write_text("not ours")
    evidence.checkpoint(p, "1")
    waits, left = _windows(monkeypatch, held=2)
    evidence.checkpoint(p, "2")
    assert p.read_text() == "2" and len(waits) == 2 and sum(waits) < 0.1
    left[0] = 1000
    for text in "345":
        with pytest.raises(OSError, match="cannot be replaced, the newest state is in") as e:
            evidence.checkpoint(p, text)
        part, = set(tmp_path.iterdir()) - {p, other}
        assert p.read_text() == "2" and part.read_text() == text and str(part) in str(e.value)
    left[0] = 0
    evidence.checkpoint(p, "6")
    assert p.read_text() == "6" and set(tmp_path.iterdir()) == {p, other}
    left[0] = 1000
    with pytest.raises(OSError):
        evidence.checkpoint(p, "7")
    evidence.forget(p)
    assert set(tmp_path.iterdir()) == {other}
    evidence.forget(p)                                          # nothing there: nothing to do


@pytest.mark.parametrize("code", [errno.EPERM, errno.ENOTSUP, errno.EIO])
def test_a_disk_without_hard_links(tmp_path, monkeypatch, code):
    """A USB stick. The file is written once: with room for one copy only, a second one would lose the result."""
    synced, sync = [], os.fsync
    monkeypatch.setattr(evidence.os, "link", refuses(code))
    monkeypatch.setattr(evidence.os, "fsync", lambda fd: synced.append(sync(fd)))
    evidence.write_new(tmp_path / "a", b"1")
    assert names(tmp_path) == ["a"] and len(synced) == 1
    with pytest.raises(evidence.Taken):
        evidence.write_new(tmp_path / "a", b"2")
    assert (tmp_path / "a").read_bytes() == b"1"


def test_a_whole_result_that_gets_no_name_is_kept_and_found(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence.os, "link", refuses(errno.EPERM))
    monkeypatch.setattr(evidence.os, "replace", refuses(errno.EIO))
    with pytest.raises(OSError, match="the whole result is in") as e:
        evidence.write_new(tmp_path / "a.json", "mine")
    kept, = tmp_path.iterdir()
    assert kept.read_text() == "mine" and str(kept) in str(e.value)


def test_a_result_that_cannot_get_its_name_is_not_hidden(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence, "_publish", refuses(errno.EIO))
    with pytest.raises(OSError, match="the whole result is in"):
        evidence.write_new(tmp_path / "a.json", "mine")
    assert re.fullmatch(r"a\.kept-[0-9a-f]{6}\.json", names(tmp_path)[0])


def test_a_checkpoint_is_replaced_but_not_through_a_link(tmp_path):
    p = tmp_path / "clicks.part.json"
    for text in ("1", "2"):
        evidence.checkpoint(p, text)
    assert p.read_text() == "2" and names(tmp_path) == [p.name]
    (tmp_path / "link").symlink_to(p)
    with pytest.raises(evidence.Taken):
        evidence.checkpoint(tmp_path / "link", "3")
    assert p.read_text() == "2"


def test_json_has_no_infinity():
    with pytest.raises(ValueError):
        evidence.to_json({"median": float("inf")})
    assert json.loads(evidence.to_json(evidence.tagged(
        {"a": np.float64("inf"), "b": [-np.inf, np.nan, np.int64(3), np.True_, None, "x"], "c": (1.5,)}))) == {
        "a": "infinite", "b": ["-infinite", "not a number", 3, True, None, "x"], "c": [1.5]}


# ---------- manifests
@pytest.fixture
def visit(tmp_path):
    run = tmp_path / "runs" / evidence.new_id()
    run.mkdir(parents=True)
    room, log = run / "room.json", run / "throw.csv"
    room.write_text("{}")
    log.write_text("a,b\n")
    evidence.write_manifest(log, "position_log", session=run.name, trial=evidence.new_id(), calibration=room,
                            settings={"motion_to_photon_ms": 62.5}, film={"name": "f.mp4"})
    return room, log


def test_a_manifest_says_what_belongs_together_and_nothing_private(visit, tmp_path):
    room, log = visit
    m = evidence.manifest_of(log)
    assert m["calibration"]["sha256"] == evidence.sha256_of(room) and m["complete"] and m["film"] == {"name": "f.mp4"}
    assert evidence.calibration_link(log, room)[0] == "verified"
    assert str(tmp_path) not in evidence.manifest_path(log).read_text()
    with pytest.raises(evidence.Taken):
        evidence.write_manifest(log, "position_log", session="x")
    assert evidence.manifest_of(room) is None


def test_two_visits_in_the_same_second_do_not_meet():
    assert len({evidence.new_id() for _ in range(20)}) == 20


def test_a_changed_file_or_calibration_is_noticed(visit):
    room, log = visit
    room.write_text("{} ")
    assert evidence.calibration_link(log, room)[0] == "mismatch"
    log.write_text("a,c\n")
    with pytest.raises(ValueError, match="changed or exchanged"):
        evidence.manifest_of(log)
    assert evidence.calibration_link(log, room)[0] == "mismatch"


def test_a_file_that_is_not_there_is_no_mismatch(visit):
    room, log = visit
    for a, b, gone in ((log, room.with_name("no.json"), "no.json"), (log.with_name("no.csv"), room, "no.csv")):
        with pytest.raises(ValueError, match=f"cannot read {gone}"):
            evidence.calibration_link(a, b)
    log.unlink()
    with pytest.raises(ValueError, match="cannot read throw.csv"):
        evidence.manifest_of(log)


def test_a_file_without_manifest_is_unverified(visit):
    room, log = visit
    evidence.manifest_path(log).unlink()
    status, why = evidence.calibration_link(log, room)
    assert status == "unverified" and "no manifest" in why


@pytest.mark.parametrize("change", [{"version": 2}, {"format": "x"}, {"file": None}, {"complete": 1}, {"session": 3},
                                    {"calibration": {"name": "room.json"}}, None, float("nan")])
def test_a_damaged_manifest_is_not_used(visit, change):
    room, log = visit
    m = evidence.manifest_path(log)
    d = json.loads(m.read_text())
    m.write_text("{" if change is None else json.dumps(d | (change if isinstance(change, dict) else {"x": change})))
    with pytest.raises(ValueError, match="cannot use"):
        evidence.manifest_of(log)
    assert evidence.calibration_link(log, room)[0] == "mismatch"


# ---------- the position log
HEAD = ",".join(hardware.LOG_COLUMNS)
ROWS = ["0,0.0000,3.1,no ball,,,,,,no ball in the camera image,60,assumed,room.json",
        "1,0.0167,12.0,ball,1.5000,0.7500,,,,too few pictures,60,assumed,room.json",
        "2,0.0333,,ball (coasting),,,0.0933,1.6000,-0.0100,,60,assumed,room.json",
        "3,0.0333,0.0,no frame,,,,,,no camera frame,60,assumed,room.json; pictures of 960x540 not 1280x720"]


def text(rows=ROWS, head=HEAD):
    return ("\n".join([head, *rows]) + "\n").encode()


def test_only_a_seen_ball_is_a_measurement():
    r = poslog.parse_log(text())
    assert r.measured.tolist() == [False, True, False, False] and len(r) == 4
    assert r.xy[1].tolist() == [1.5, 0.75] and np.isnan(r.xy[2]).all() and r.marker_xy[2].tolist() == [1.6, -0.01]
    assert np.isnan(r.waited_ms).tolist() == [False, False, True, False]
    assert r.motion_to_photon_ms == 60 and r.motion_to_photon_source == "assumed" and "960x540" in r.calibration[3]


@pytest.mark.parametrize("row, change, why", [
    (0, ("0,0.0", "1,0.0"), "rows are missing"), (1, ("0.0167", "0.0367"), "goes back"), (1, ("0.0167", ""), "missing"),
    (1, ("1.5000", ""), "contradict"), (1, ("1.5000", "nan"), "not a number"), (1, ("1.5000", "inf"), "not a number"),
    (1, ("1.5000", "1e3"), "not a number"), (1, ("1.5000,0.7500", "1;5,0;75"), "not a number"),
    (1, ("ball", "no ball"), "contradict"), (2, ("(coasting),,", "(coasting),1.0000,1.0000"), "contradict"),
    (1, ("ball", "Ball"), "unknown status"), (2, ("1.6000", ""), "half a marker"), (1, ("12.0", "-1.0"), "negative"),
    (1, (",60,", ",61,"), "two logs"), (1, (",60,", ",,"), "no motion"), (1, (",room.json", ""), "12 cells"),
    (1, ("1.5000,0.7500", "1,5000,0,7500"), "15 cells"),
    (1, ("1.5000", "15000"), "app writes it like 1.5400"), (1, ("0.7500", "0.75"), "app writes it like"),
    (1, ("0.0167", "0.02"), "app writes it like"), (1, ("1.5000", "01.5000"), "app writes it like"),
    (0, ("3.1", "3"), "app writes it like 1.5\\."), (0, (",60,", ",60.0,"), "app writes it like"),
    (0, ("0.0000", "0.0100"), "first picture is not at 0 s"), (2, ("0.0933", "5.0933"), "marker_time_s is not"),
    (2, ("0.0933", "0.0000"), "marker_time_s is not"), (2, ("0.0933", "0.0935"), "marker_time_s is not"),
    (1, ("too few pictures", ""), "no marker and no reason"), (2, ("room.json", "other.json"), "another calibration"),
    (3, ("room.json", "other.json"), "another calibration"), (3, (" not 1280x720", "\r"), "never writes")])
def test_a_log_that_contradicts_itself_is_refused(row, change, why):
    rows = list(ROWS)
    assert change[0] in rows[row]
    rows[row] = rows[row].replace(change[0], change[1], 1)
    with pytest.raises(ValueError, match=why):
        poslog.parse_log(text(rows))


@pytest.mark.parametrize("raw, why", [
    (b"", "empty"), (text([]), "no rows"), (text()[:-9], "middle of a row"),
    (text(head=HEAD.replace(",", ";")), "columns"),
    (text().replace(b"\n", b"\r\n"), "columns"), (b"\xef\xbb\xbf" + text(), "ASCII")])
def test_a_file_that_is_no_whole_log_is_refused(raw, why):
    with pytest.raises(ValueError, match=why):
        poslog.parse_log(raw)


def test_it_reads_what_the_app_writes(tmp_path):
    class Renderer:
        status, ball_m, marker_m, reason = "ball", (1.25, 0.5), (1.3, 0.55), None

    log = hardware.PositionLog(tmp_path / "p.csv", 62.5, "given", "room.json")
    log.add(100.0, Renderer, 0.01)
    Renderer.status, Renderer.ball_m, Renderer.marker_m, Renderer.reason = "no ball", None, None, "no ball, sorry"
    log.add(100.02, Renderer)
    log.close()
    r = poslog.read_log(tmp_path / "p.csv")
    assert r.t.tolist() == [0, 0.02] and r.xy[0].tolist() == [1.25, 0.5] and r.marker_t[0] == 0.0625
    assert r.no_marker_reason[1] == "no ball; sorry" and r.waited_ms[0] == 10


@pytest.mark.parametrize("room", ["room.json made 2026-12-24 10:00; webcam 1 not 0", "", "x; pictures of 3x4.json",
                                  "phòng 'học', \"1\" #2\n.json"])
@pytest.mark.parametrize("ms", [5, 62.333333, 80.00005, 999.99949, 0.0123456789, 1234567.89])
def test_it_reads_every_row_that_the_app_can_write(tmp_path, ms, room):
    """The real writer, with delays far outside what the app takes, long sessions and a picture size that changes."""
    rng, t0 = np.random.default_rng(0), 1234567.1234567
    log = hardware.PositionLog(tmp_path / "p.csv", ms, "given", room)
    t = t0 + np.r_[0, np.cumsum(rng.choice([0, 1e-5, 1 / 60, 1 / 30, 700.0], 400))]
    for i, (at, kind) in enumerate(zip(t, rng.integers(0, 4, len(t)))):
        r = type("Renderer", (), {"status": poslog.STATUSES[kind], "ball_m": None, "marker_m": None, "reason": "a, b"})
        if kind == 0:
            r.ball_m = rng.normal(0, 3, 2) * rng.choice([1e-6, 1, 100])
        if kind < 2 and i % 3:
            r.marker_m, r.reason = rng.normal(0, 3, 2), None
        log.add(at, r, None if i % 5 == 0 else rng.uniform(0, 0.2),
                "; pictures of 960x540 not 1280x720" if 100 < i < 200 else "")
    log.close()
    r = poslog.read_log(tmp_path / "p.csv")
    assert len(r) == len(t) == log.rows and np.allclose(r.t, t - t0, atol=1e-4, rtol=0) and r.t[-1] > 40000
    assert r.measured.any() and np.isfinite(r.marker_t).any() and ms == pytest.approx(r.motion_to_photon_ms, rel=5e-6)


def test_a_log_that_is_not_there_is_said(tmp_path):
    with pytest.raises(ValueError, match="cannot read"):
        poslog.read_log(tmp_path / "none.csv")


@pytest.mark.parametrize("name", ["Test-1", "20261224T080000", "20261224T080000-abcde", "x20261224T080000-abcdef", "",
                                  "20261224T080000-abcdef\n", "20261224T080000-ABCDEF", "\u0662" * 8 + "T080000-abcdef",
                                  None, 5])
def test_only_our_own_ids_are_ids(name):
    assert evidence.is_id(evidence.new_id()) and not evidence.is_id(name)
