"""Unit tests of the agreement on who has the projector (livewall/projector_lock.py)."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from livewall import projector_lock
from livewall.projector_lock import Busy, hold

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def folder(monkeypatch, tmp_path):
    for name in ("TMPDIR", "TMP"):                                     # TMP on Windows
        monkeypatch.setenv(name, str(tmp_path))


def _other(tmp_path):
    """Another process that has the projector."""
    code = ("import time; from livewall import projector_lock as p\n"
            "with p.hold('app --projector'):\n    print('has it', flush=True); time.sleep(60)")
    other = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, cwd=ROOT,
                             env={**os.environ, "TMPDIR": str(tmp_path), "TMP": str(tmp_path)})
    assert other.stdout.readline() == "has it\n"
    return other


def test_only_one_command_has_the_projector_and_the_other_is_named(tmp_path):
    other = _other(tmp_path)
    try:
        for _ in range(2):
            with pytest.raises(Busy, match=rf"`livewall app --projector`, process {other.pid}, since 20.*nothing was"):
                with hold("replay"):
                    raise AssertionError("both have it")
        assert other.poll() is None                                    # it was not touched
    finally:
        other.kill()
        other.wait()


def test_what_a_killed_command_leaves_is_stale_and_does_not_block(tmp_path, capsys):
    other = _other(tmp_path)
    other.kill()
    other.wait()
    assert json.loads(projector_lock.path().read_text())["pid"] == other.pid
    with hold("replay"):
        assert json.loads(projector_lock.path().read_text())["pid"] == os.getpid()
    assert f"process {other.pid}" in (out := capsys.readouterr().out) and "it is gone" in out


def test_a_number_that_another_program_has_now_does_not_block(tmp_path):
    """The file names a process that runs, but it is not one of ours: only the lock counts."""
    projector_lock.path().write_text(json.dumps({"pid": os.getpid(), "command": "app", "since": "yesterday"}))
    with hold("replay"):
        pass
    projector_lock.path().write_text("{half a")
    with hold("replay"):
        pass


def test_it_is_given_back_also_after_an_error(capsys):
    for _ in range(3):
        with pytest.raises(RuntimeError):
            with hold("replay"):
                with pytest.raises(Busy, match="livewall replay"):
                    with hold("calibrate"):
                        pass
                raise RuntimeError
    with hold("calibrate"):
        pass
    assert projector_lock.path().read_text() == "" and capsys.readouterr().out == ""


def test_windows_is_told_to_unlock_before_the_file_is_closed(monkeypatch):
    """With a stand-in for msvcrt: the same byte far behind the text, and only by the command that had the lock."""
    told, held = [], []

    def locking(fd, mode, n):
        told.append((mode, os.lseek(fd, 0, os.SEEK_CUR), n))           # fails if the file is closed already
        if mode == "lock" and held:
            raise PermissionError(13, "Permission denied")
        held[:] = ["lock"] * (mode == "lock")
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(locking=locking, LK_NBLCK="lock", LK_UNLCK="unlock"))
    monkeypatch.setattr(projector_lock, "os", SimpleNamespace(**{**vars(os), "name": "nt"}))
    with hold("replay"):
        with pytest.raises(Busy, match="livewall replay"):
            with hold("calibrate"):
                pass
        assert held
    far = projector_lock._FAR
    assert told == [("lock", far, 1), ("lock", far, 1), ("unlock", far, 1)] and not held


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="Windows: the folder is the user's own")
def test_a_link_with_its_name_is_not_written_through(tmp_path):
    """/tmp belongs to everybody: somebody else's link must not make us empty a file of ours."""
    mine = tmp_path / "thesis.txt"
    mine.write_text("years of work")
    projector_lock.path().symlink_to(mine)
    with pytest.raises(ValueError, match="cannot find out"):
        with hold("replay"):
            pass
    assert mine.read_text() == "years of work"


@pytest.mark.parametrize("system, env, place", [
    ("posix", {}, "/tmp"), ("posix", {"TMPDIR": "/gone", "TMP": "/t"}, "/gone"), ("posix", {"TMPDIR": ""}, "/tmp"),
    ("nt", {"TMP": "/gone", "TEMP": "/temp", "LOCALAPPDATA": "/me"}, "/gone"),
    ("nt", {"TEMP": "/temp", "LOCALAPPDATA": "/me"}, "/temp"), ("nt", {"LOCALAPPDATA": "/me"}, "/me/Temp"),
    ("nt", {}, None)])
def test_the_place_is_one_and_does_not_depend_on_what_can_be_written(monkeypatch, system, env, place):
    monkeypatch.setattr(projector_lock, "os", SimpleNamespace(**{**vars(os), "name": system, "environ": env}))
    if place is None:
        with pytest.raises(ValueError, match="cannot find out whether the projector is in use: there is no temp"):
            projector_lock.path()
    else:
        assert projector_lock.path().parent == Path(place)


def test_a_folder_that_cannot_be_used_is_an_error_and_no_free_projector(monkeypatch, tmp_path):
    """tempfile.gettempdir() would go on to /var/tmp or the current folder, where nobody has the projector."""
    monkeypatch.chdir(tmp_path)
    for name in ("TMPDIR", "TMP"):
        monkeypatch.setenv(name, str(tmp_path / "gone"))
    with pytest.raises(ValueError, match="cannot find out whether the projector is in use"):
        with hold("replay"):
            pass
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("first", ["before", "after"])
def test_a_full_disk_does_not_give_the_projector_to_two(monkeypatch, tmp_path, first):
    """The first command came before the disk was full, or after: the lock needs no room, only the name in it does."""
    write, full = os.write, first == "after"

    def no_room(fd, data):
        if full and data:
            raise OSError(28, "No space left on device")
        return write(fd, data)
    monkeypatch.setattr(projector_lock.os, "write", no_room)
    with hold("app --projector"):
        full = True
        with pytest.raises(Busy, match="app --projector" if first == "before" else "another LiveWall command"):
            with hold("replay"):
                pass
    with hold("replay"):
        pass
