"""What the Studio needs when it is a program that was installed, and not a command in a window: a version, a place for its
files, a log, and a word to the person if it cannot go on. Agent-owned (system side).

Started without a console (pythonw.exe) there is no stdout: everything that the commands print goes into the log then. The log
holds no picture, no name and no folder of a person (record.nowhere). Nothing is sent anywhere.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import time
import traceback
from contextlib import contextmanager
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
    """Where a person finds the results: in the documents, also if Windows keeps those somewhere else; if nothing can be
    written there (Windows guards the folder, or it lies on a server that is off), beside the logs."""
    return next((f for f in (_documents(), spare()) if writable(f) is None), spare())


def spare() -> Path:
    return _local() / "ket-qua"


def writable(folder: Path) -> str | None:
    """None, or why not. With a file of a fixed name: tempfile takes a folder that is closed for a name that is taken, and tries
    the next one two thousand million times (Windows, Python 3.11)."""
    probe = folder / f"livewall-{os.getpid()}.tmp"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe.write_bytes(b"x" * 4096)
        probe.unlink()
    except OSError as e:
        print(f"{folder.name} cannot be written: {e.strerror or e}")
        return e.strerror or str(e)
    return None


def _documents() -> Path:
    home = None
    if sys.platform == "win32":
        import ctypes
        text = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, text) == 0 and text.value:
            home = Path(text.value)
    return (home or Path.home() / "Documents") / NAME


def _trying() -> Path:
    return _local() / f"opengl-{VERSION}.txt"


def trying(on: bool) -> None:
    """A note is there while the first pictures of a window go through the graphics driver. A driver that is broken takes the
    program with it, without a word, and the note stays."""
    try:
        if on:
            _trying().parent.mkdir(parents=True, exist_ok=True)
            _trying().write_text("first pictures\n", encoding="utf-8")
        else:
            _trying().unlink(missing_ok=True)
    except OSError:
        pass


def crashed() -> bool:
    """Did the graphics driver take this version down within the last week? Then the processor draws: coarser, but it is there."""
    try:
        return time.time() - _trying().stat().st_mtime < 7 * 86400
    except OSError:
        return False


class _Both:
    """A stream that writes into the log, and to the console if there is one."""
    encoding, errors = "utf-8", "replace"

    def __init__(self, file, old):
        self.file, self.old = file, old

    def write(self, text: str) -> int:
        from livewall.studio import record
        try:
            self.file.write(record.nowhere(text))
            self.file.flush()
        except (OSError, ValueError):                         # a full disk: the word to the person must still come
            pass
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
    faulthandler.enable(file)                                 # a graphics driver that takes the whole program down leaves the line where it was
    sys.stdout, sys.stderr = _Both(file, sys.stdout), _Both(file, sys.stderr)
    print(f"{NAME} {VERSION}, {time.strftime('%Y-%m-%d %H:%M')}")
    return path


@contextmanager
def awake():
    """The screens stay on meanwhile: who plays at the wall does not touch the laptop, and Windows turns them off after minutes."""
    def ask(what: int) -> None:
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(what))
    ask(0x80000003)                                           # until it is taken back: the system, the display
    try:
        yield
    finally:
        ask(0x80000000)


def first() -> bool:
    """False: the program is open already, and its window was put in front. The name of the mutex is also in studio.iss: nobody
    takes the program away or puts a new one over it while it runs."""
    if sys.platform != "win32":
        return True
    import ctypes
    kernel, user = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.windll.user32
    kernel.CreateMutexW.restype = user.FindWindowExW.restype = ctypes.c_void_p
    user.FindWindowExW.argtypes = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p
    MUTEX.append(kernel.CreateMutexW(None, False, "LiveWallStudioIsOpen"))
    if ctypes.get_last_error() != 183:
        return True

    def find():                                               # not the folder of the results, whose window has the same name
        at, kind = None, ctypes.create_unicode_buffer(100)
        while at := user.FindWindowExW(None, at, None, NAME):
            user.GetClassNameW(ctypes.c_void_p(at), kind, 100)
            if kind.value.startswith(("GLFW", "Main HighGUI")):
                return ctypes.c_void_p(at)
        return None
    end = time.monotonic() + 20                               # the other one may have been started a moment ago, or is between two windows
    while not (window := find()) and time.monotonic() < end:
        time.sleep(0.2)
    if not window or user.IsHungAppWindow(window):            # it hangs: then another one is what is wanted
        return True
    user.ShowWindow(window, 9)
    user.SetForegroundWindow(window)
    return False


MUTEX = []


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
