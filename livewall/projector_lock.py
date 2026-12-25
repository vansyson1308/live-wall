"""One LiveWall command at a time on the projector. Agent-owned (system side).

    with hold("replay"):            Busy if another command has it
        ... open the full-screen window, close it again

A file in the user's temporary folder says who has the projector: process id, command, since when. The owner is the
process that has the file locked with the operating system, not the one whose number is in it. A process that ends,
also after a crash or a power cut, loses its lock. So a file that is left behind is recognised as stale at once, and a
process number that was given to another program cannot block the projector. Nothing is ever ended or closed here: the
operator is told which command to close. The file stays, empty, when nobody has the projector.

The folder is the same one for all commands that are started with the same TMPDIR (Windows: TMP). One with another
folder there finds nobody, and two have the projector. So if the file cannot be made there, that is an error, and no
other folder is tried. A full disk does not matter.

It is an agreement between LiveWall commands of the same user. Other programs do not know it: whether the projector
shows something else is for the operator to see.
"""
from __future__ import annotations

import errno
import json
import os
import time
from contextlib import contextmanager, suppress
from pathlib import Path

_FAR = 1 << 30               # Windows locks a range of bytes, and a locked one cannot be read: one far behind the text


class Busy(ValueError):
    """Another command has the projector."""


def path() -> Path:
    """Not in tempfile.gettempdir(): that tries to write, and goes on to other folders without a word."""
    env = os.environ.get
    if os.name == "nt":
        folder = env("TMP") or env("TEMP") or env("LOCALAPPDATA", "") and Path(env("LOCALAPPDATA"), "Temp")
    else:
        folder = env("TMPDIR") or "/tmp"
    if not folder:
        raise ValueError("cannot find out whether the projector is in use: there is no temporary folder")
    user = f"-{os.getuid()}" if hasattr(os, "getuid") else ""      # /tmp is shared; on Windows everybody has one
    return Path(folder) / f"livewall-projector{user}.lock"


@contextmanager
def hold(command: str):
    """Have the projector for the time of the block. ValueError if that cannot be found out."""
    p = path()
    try:
        fd = os.open(p, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0), 0o600)
    except OSError as e:
        raise ValueError(f"cannot find out whether the projector is in use: {p}: {e.strerror or e}") from e
    try:
        if not _lock(fd):
            raise Busy(f"the projector is in use by {_owner(fd)}. Close that command first; nothing was changed")
        if left := _read(fd):
            print(f"the last command on the projector did not end cleanly ({_words(left)}): it is gone, going on")
        with suppress(OSError):                               # the disk is full: the lock counts, not the name in it
            _write(fd, json.dumps({"pid": os.getpid(), "command": command,
                                   "since": time.strftime("%Y-%m-%d %H:%M:%S")}))
        try:
            yield
        finally:
            try:
                _write(fd, "")
            finally:
                _unlock(fd)
    finally:
        os.close(fd)


def _lock(fd: int) -> bool:
    try:
        if os.name == "nt":
            import msvcrt
            os.lseek(fd, _FAR, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        if e.errno in (errno.EAGAIN, errno.EACCES, errno.EDEADLK):
            return False
        raise ValueError(f"cannot find out whether the projector is in use: {e.strerror or e}") from e
    return True


def _unlock(fd: int) -> None:
    """Closing the file gives the lock back too, on Windows perhaps only some time later: say it there."""
    if os.name == "nt":
        import msvcrt
        os.lseek(fd, _FAR, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


def _read(fd: int) -> str:
    os.lseek(fd, 0, os.SEEK_SET)
    return os.read(fd, 1000).decode("utf-8", "replace").strip()


def _write(fd: int, text: str) -> None:
    os.ftruncate(fd, 0)
    os.lseek(fd, 0, os.SEEK_SET)
    os.write(fd, text.encode())


def _owner(fd: int) -> str:
    return _words(_read(fd)) or "another LiveWall command"


def _words(text: str) -> str:
    try:
        d = json.loads(text)
        return f"`livewall {d['command']}`, process {d['pid']}, since {d['since']}"
    except (ValueError, KeyError, TypeError):
        return ""
