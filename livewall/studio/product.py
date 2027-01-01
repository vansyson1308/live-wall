"""What the Studio needs when it is a program that was installed, and not a command in a window: a version, a place for its
files, a log, and a word to the person if it cannot go on. Agent-owned (system side).

Started without a console (pythonw.exe) there is no stdout: everything that the commands print goes into the log then. The log
holds no picture, no name and no folder of a person (record.nowhere). Nothing is sent anywhere.
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

NAME, VERSION = "LiveWall Studio", "0.9.0"
ROOT = Path(__file__).resolve().parents[2]
KEEP = 10                                                     # logs


def packed() -> bool:
    """Is this the installed program? packaging/windows/build.py puts the file there."""
    return (ROOT / "packed.txt").is_file()


def bundled() -> Path:
    """Models that came with the program."""
    return ROOT / "models"


def _local() -> Path:
    base = os.environ.get("LOCALAPPDATA") if sys.platform == "win32" else os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "livewall" / "studio"


def results() -> Path:
    """Where a person finds the results: in the documents, also if Windows keeps those somewhere else."""
    home = None
    if sys.platform == "win32":
        import ctypes
        text = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, text) == 0 and text.value:
            home = Path(text.value)
    return (home or Path.home() / "Documents") / NAME


class _Both:
    """A stream that writes into the log, and to the console if there is one."""
    encoding, errors = "utf-8", "replace"

    def __init__(self, file, old):
        self.file, self.old = file, old

    def write(self, text: str) -> int:
        from livewall.studio import record
        self.file.write(record.nowhere(text))
        self.file.flush()
        if self.old is not None:
            try:
                self.old.write(text)
            except (OSError, ValueError, UnicodeError):
                self.old = None
        return len(text)

    def flush(self) -> None:
        if self.old is not None:
            try:
                self.old.flush()
            except (OSError, ValueError):
                self.old = None

    def isatty(self) -> bool:
        return False


def log() -> Path | None:
    """From now on what is printed is kept. None: the folder cannot be written; the program goes on without."""
    try:
        folder = _local() / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        for old in sorted(folder.glob("studio-*.log"))[:-KEEP + 1]:
            old.unlink(missing_ok=True)
        path = folder / f"studio-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.log"
        file = path.open("w", encoding="utf-8")
    except OSError:
        return None
    sys.stdout, sys.stderr = _Both(file, sys.stdout), _Both(file, sys.stderr)
    print(f"{NAME} {VERSION}, {time.strftime('%Y-%m-%d %H:%M')}")
    return path


def tell(words: str, title: str = NAME) -> None:
    """A box that waits for a click. Without Windows, or for a test (LIVEWALL_QUIET), only the line."""
    print(words)
    if sys.platform == "win32" and not os.environ.get("LIVEWALL_QUIET"):
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, words, title, 0x30 | 0x10000)


def failed(path: Path | None) -> None:
    """Call it in an except block: what happened is in the log, and the person gets a sentence."""
    print(traceback.format_exc())
    where = f"\n\nTệp nhật ký, gửi kèm khi báo lỗi:\n{path}" if path else ""
    tell("LiveWall Studio gặp lỗi và phải dừng. Tường đã được trả lại cho Windows. Mở lại chương trình để chơi tiếp." + where)


def show(path: Path) -> bool:
    """Open a file or a folder as a double click does."""
    try:
        if sys.platform == "win32":
            os.startfile(path)                                # noqa: S606  our own file
            return True
    except OSError as e:
        print(f"cannot open {path.name}: {e.strerror or e}")
    return False
