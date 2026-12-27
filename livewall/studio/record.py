"""On what a number of the studio was measured: one note per run, so that nobody mixes two computers, two versions of the
program or two screens. Agent-owned (system side).

    about(command, windows, source)          everything that is known, and why the rest is not

`code` is one number for the program itself: the same files give the same one, from Git or from a ZIP file, whatever the line
ends. It names what was tested, and a report that is committed later does not change it. Nothing of a person or of a place is
in a note: no name of the computer, no folder, no serial number, no picture.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as meta
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = "numpy", "opencv-contrib-python", "moderngl", "glfw", "mediapipe"
TESTED = "livewall/**/*.py", "livewall/studio/font/atlas.*", "scripts/*studio*", "tools/studio_report.py", "Studio.cmd"
REFEREE = "synth/", "metrics/", "bench.py", "feasibility.py"    # the studio cannot reach them, and nothing here reads them
UNKNOWN = "the system does not say"


# ------------------------------------------------ the program
def files(root: Path = ROOT) -> list[str]:
    """Every file that a run of the studio uses."""
    names = {f.relative_to(root).as_posix() for p in TESTED for f in root.glob(p) if f.is_file()}
    return sorted(n for n in names if not n.startswith(tuple(f"livewall/{x}" for x in REFEREE)))


def code(root: Path = ROOT) -> str:
    whole = hashlib.sha256()
    for name in files(root):
        data = (root / name).read_bytes()
        if not name.endswith(".png"):
            data = data.replace(b"\r\n", b"\n")
        whole.update(f"{name} {hashlib.sha256(data).hexdigest()}\n".encode())
    return whole.hexdigest()


def revision(root: Path = ROOT) -> dict:
    """The commit, which files were changed after it, and which files of the program it does not have at all. `code` alone if this is no checkout (a ZIP file)."""
    out = {"code": code(root)}
    if not (root / ".git").exists():
        return out | {"commit": None, "why": "no Git here: a ZIP file? `code` says which program it is"}

    def git(*words):
        return subprocess.run(["git", "-C", str(root), *words], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    try:
        changed = [line[3:] for line in git("status", "--porcelain", "--untracked-files=no").splitlines()]
        new = sorted(set(git("-c", "core.quotepath=off", "ls-files", "--others").splitlines()) & set(files(root)))
        return out | {"commit": git("rev-parse", "HEAD").strip(), "tree": git("rev-parse", "HEAD^{tree}").strip(), "changed files": changed,
                      "files that are not in the commit": new}
    except (OSError, subprocess.CalledProcessError) as e:
        return out | {"commit": None, "why": f"git: {type(e).__name__}"}


# ------------------------------------------------ the computer
def _version(name: str) -> str | None:
    try:
        return meta.version(name)
    except meta.PackageNotFoundError:
        return None


def _processor() -> str | None:
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if sys.platform.startswith("linux"):
        found = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
        return found and found[1].strip()
    return platform.processor() or None


def _memory() -> float | None:
    """Gigabytes."""
    if sys.platform == "win32":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in (
                "total", "free", "page_total", "page_free", "virtual_total", "virtual_free", "extended")]
        s = Status(length=ctypes.sizeof(Status))
        return round(s.total / 1e9, 1) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)) else None
    return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)


def _power() -> str | None:
    """On a battery most laptops are slower."""
    if sys.platform != "win32":
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("line", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte), ("saver", ctypes.c_ubyte),
                    ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
    s = Status()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return None
    return {0: "battery", 1: "plugged in"}.get(s.line)


def _asked(ask):
    try:
        return ask()
    except Exception:                                         # noqa: BLE001  a note that is not complete is no reason not to measure
        return None


def machine() -> dict:
    out = {"system": f"{platform.system()} {platform.release()}", "build": platform.version(), "kind": platform.machine(),
           "processor": _asked(_processor), "cores": os.cpu_count(), "memory GB": _asked(_memory), "power": _asked(_power),
           "python": platform.python_version(), "packages": {n: _version(n) for n in PACKAGES}}
    return out | _why(out, "processor", "memory GB", "power")


def _why(out: dict, *names) -> dict:
    lack = [n for n in names if out.get(n) is None]
    return {"not known": {n: UNKNOWN for n in lack}} if lack else {}


# ------------------------------------------------ screens and cameras
def windows(w) -> dict:
    """What draws, and on which screens. w: Windows of window_gl or window_cv, or what stands in for them."""
    if w is None:
        return {"renderer": None, "why": "nothing was drawn in a window"}
    out = {"renderer": w.name, "wall": bool(w.wall), "wall lost": bool(w.lost_wall)}
    tell = getattr(w, "about", None)
    return out | (_asked(tell) or {"why": "the window does not say what draws, and on which screens"} if tell else {})


def camera(source) -> dict | None:
    """None: no camera was used."""
    if source is None or getattr(source, "kind", "") != "camera":
        return None
    what, mode = getattr(source, "what", None), getattr(source, "mode", None)
    out = {"looks for": what, "number": getattr(source, "index", None), "asked for": getattr(source, "asked", None), "mode": mode,
           "mirror": getattr(source, "mirror", None)}
    from livewall.studio import models
    if what in models.ALL:
        m = models.ALL[what]
        problem = models.problem(m)
        out["model"] = {"file": m.file.name, "sha256": m.sha256 if problem is None else None} | ({"why": problem} if problem else {})
    return out | ({} if mode else {"why": "the camera has not said what it delivers"})


PATH = re.compile(r"""(?:\\\\[?.]\\)?\b[A-Za-z]:[\\/]+(?:[^\\/'"<>|:\r\n]+[\\/]+)*(?P<a>[^\\/'"<>|:\r\n]*)         # C:\Users\An Binh\x.dll is broken, C:/Users/An
                    |\\\\+(?:[^\\/'"<>|:\r\n]+[\\/]+)*(?P<b>[^\\/'"<>|:\r\n]*)                                  # \\server\folder
                    |(?:\bfile:/+|(?<![\w/.)])/)(?=[^\s/'"<>|:]+/)(?:[^\s/'"<>|:]+/)+(?P<c>[^\s/'"<>|:]*)""", re.VERBOSE)          # /home/an/x.so
FILE = re.compile(r".+?\.(?:cc?|cpp|dll|exe|hpp?|jpe?g|json|lock|onnx|png|pyc?|pyd|so|task|tflite|txt)\b", re.IGNORECASE)


def nowhere(thing):
    """What a report holds, without the folders in what a driver or a camera said when it failed: they often have somebody's name.
    A file keeps its own name. Where a Windows path has none, nobody can say where it ends: what follows it goes too."""
    if isinstance(thing, dict):
        return {k: nowhere(v) for k, v in thing.items()}
    if isinstance(thing, (list, tuple)):
        return [nowhere(v) for v in thing]
    if not isinstance(thing, str):
        return thing
    for folder in (ROOT, Path.home()):                        # wherever they stand, and with a blank in them
        if len(str(folder)) > 3:
            thing = re.sub(r"[\\/]+".join(map(re.escape, re.split(r"[\\/]+", str(folder)))) + r"(?!\w)", lambda _: "C:/~", thing, flags=re.IGNORECASE)

    def told(m):
        rest = m["a"] or m["b"] or m["c"] or ""
        return rest if FILE.match(rest) else "<folder>" + (rest[1:] if rest.startswith("~") else "")
    return PATH.sub(told, thing)


def plain(words) -> str:
    """The command without anybody's folders: of a path only its last part is told."""
    return " ".join(re.split(r"[\\/]", w)[-1] if re.search(r"[\\/]", w) else w for w in map(str, words))


def about(command: str, w=None, source=None) -> dict:
    return {"command": command, "when": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "revision": revision(), "machine": machine(),
            "windows": windows(w), "camera": camera(source)}
