"""livewall/evidence.py and livewall/poslog.py: nothing is overwritten, half written or repaired."""
import errno
import json
import os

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
    run = evidence.new_run(tmp_path / "runs")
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


def test_two_visits_in_the_same_second_do_not_meet(tmp_path):
    assert len({evidence.new_run(tmp_path).name for _ in range(20)}) == 20


def test_a_changed_file_or_calibration_is_noticed(visit):
    room, log = visit
    room.write_text("{} ")
    assert evidence.calibration_link(log, room)[0] == "mismatch"
    log.write_text("a,c\n")
    with pytest.raises(ValueError, match="changed or exchanged"):
        evidence.manifest_of(log)
    assert evidence.calibration_link(log, room)[0] == "mismatch"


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
        "3,0.0333,0.0,no frame,,,,,,no camera frame,60,assumed,room.json another picture size"]


def text(rows=ROWS, head=HEAD):
    return ("\n".join([head, *rows]) + "\n").encode()


def test_only_a_seen_ball_is_a_measurement():
    r = poslog.parse_log(text())
    assert r.measured.tolist() == [False, True, False, False] and len(r) == 4
    assert r.xy[1].tolist() == [1.5, 0.75] and np.isnan(r.xy[2]).all() and r.marker_xy[2].tolist() == [1.6, -0.01]
    assert np.isnan(r.waited_ms).tolist() == [False, False, True, False]
    assert r.motion_to_photon_ms == 60 and r.motion_to_photon_source == "assumed" and "size" in r.calibration[3]


@pytest.mark.parametrize("row, change, why", [
    (0, ("0,0.0", "1,0.0"), "rows are missing"), (1, ("0.0167", "0.0367"), "goes back"), (1, ("0.0167", ""), "missing"),
    (1, ("1.5000", ""), "contradict"), (1, ("1.5000", "nan"), "not a number"), (1, ("1.5000", "inf"), "not a number"),
    (1, ("1.5000", "1e3"), "not a number"), (1, ("1.5000,0.7500", "1;5,0;75"), "not a number"),
    (1, ("ball", "no ball"), "contradict"), (2, ("ball (coasting),,", "ball (coasting),1.0,1.0"), "contradict"),
    (1, ("ball", "Ball"), "unknown status"), (2, ("1.6000", ""), "half a marker"), (1, ("12.0", "-1.0"), "negative"),
    (1, (",60,", ",61,"), "two logs"), (1, (",60,", ",,"), "no motion"), (1, (",room.json", ""), "12 cells"),
    (1, ("1.5000,0.7500", "1,5000,0,7500"), "15 cells")])
def test_a_log_that_contradicts_itself_is_refused(row, change, why):
    rows = list(ROWS)
    assert change[0] in rows[row]
    rows[row] = rows[row].replace(change[0], change[1], 1)
    with pytest.raises(ValueError, match=why):
        poslog.parse_log(text(rows))


@pytest.mark.parametrize("raw, why", [
    (b"", "empty"), (text([]), "no rows"), (text()[:-9], "middle of a row"), (text(head=HEAD.replace(",", ";")), "columns"),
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
    with pytest.raises(ValueError, match="cannot read"):
        poslog.read_log(tmp_path / "none.csv")
