"""Is this computer ready for a visit (docs/HARDWARE_RUNBOOK.md)? Agent-owned (system side).

    python -m livewall doctor                                       looks only
    python -m livewall doctor --webcam 1 --display 1 --frames 300   also takes pictures from that webcam
    python -m livewall doctor --webcam 1 --display 1 --show         also shows a test picture there and asks about it
    python -m livewall doctor --webcam 1 --calib room.json          does the calibration still fit?

Without an option it opens no camera and no window. It never writes a file, installs anything or uses the network, and
it keeps no picture. Only with --show does it have the projector, like every command that shows something there: not
while another one measures, and the file that says so is the one it touches (livewall/projector_lock.py). The result
goes to stdout, as text or with --json, what is said on the way to stderr.

CHECKS is the table of what is looked at. Every line of the result has one status, what was found and what to do:
- ok
- warning: the visit can go on, but its numbers may suffer. It does not change the exit code.
- failed: the visit would stop here. The exit code is 1, otherwise 0 (2: the options make no sense).
- unavailable: not known, and why. That is no "ok": nobody looked, or nothing here can tell.
The whole is "failed", "warning", "incomplete" (nothing worse, but something is not known) or "ok". The number of a
camera or a screen says nothing about which one it is: only the operator can see that (--show).

The camera is opened as in `calibrate`, `app --projector` and `app --g2g`. The rate is how fast pictures arrive in this
program, by the clock of this computer. It is not when a picture was taken, so it says nothing about the delay from the
wall to the screen (docs/LATENCY_MEASUREMENT.md). Pictures that are the same, bit by bit, as the one before are
counted; that the others differ does not prove that the camera took each of them anew.

This module must also work where OpenCV does not: it is what tells so. Therefore cv2 and what needs it are imported in
the checks. Nothing here has run on Windows yet; the calls for the refresh rate and the scaling are tested against an
imitation.
"""
from __future__ import annotations

import contextlib
import ctypes
import importlib
import io
import json
import os
import platform
import re
import shutil
import struct
import sys
from ctypes import wintypes
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

OK, WARNING, FAILED, UNAVAILABLE = STATUSES = "ok", "warning", "failed", "unavailable"
PYTHON = 3, 10                # as in pyproject.toml
WHEEL = re.compile(r"opencv(-contrib)?-python(-headless)?")           # they all bring the same folder cv2
WARM_UP = 30                  # pictures left out at the start, as `app --g2g` does: the exposure settles
MIN_FRAMES = 30               # fewer say nothing about the rate
LIMIT_S = 30                  # a camera at 60 fps needs 6 s for 330 pictures: no use to wait for ever
MIN_FPS = 55                  # runbook, section 0
MIN_HZ = 59                   # Windows says 59 for 59.94
CLOCK = "time.perf_counter of this computer when a picture arrives, not when it was taken"
PATH = 'type first, in every new PowerShell window: $env:Path = "$PWD\\.venv-desktop\\Scripts;$env:Path"'
OTHER_DRIVER = 'type "$env:OPENCV_VIDEOIO_PRIORITY_MSMF=0" first: it selects another camera driver'
EXTEND = ('switch the projector on and set the desktop to "Extend" (Windows key + P): with "Duplicate" both screens '
          'show the same')
REDO = ("calibrate again, then scale-check; film the latency again too if the webcam, its picture size or the "
        "projector's settings are not as they were")
QUESTIONS = (                 # name, question, status if the answer is no, what to do then
    ("right camera", "Is this the picture of the webcam that looks at the wall?", FAILED,
     "try another number: --webcam 0, 1 or 2"),
    ("right screen", "Is the test picture (a circle, a number) on the projector?", FAILED,
     "try another number: --display 0, 1 or 2, or give its position with --display-pos=X,Y"),
    ("not a copy", "Is the test picture only on the projector, and not on the laptop's screen too?", FAILED, EXTEND),
    ("edges", "Can you see the white line along all four edges?", WARNING,
     "switch off overscan, zoom and keystone in the projector's menu, and set the screen to the projector's own "
     "resolution"),
    ("circle", "Is the circle round?", WARNING,
     "set the screen to a 16:9 resolution (1920x1080 or 1280x720), and the projector's picture format to 16:9 or auto"))


def result(check: str, status: str, found: str, action: str | None = None, **values) -> dict:
    """One line of the report. found: a sentence with the actual values, or why they are not known. values: the same
    numbers for a program, None if not known."""
    return {"check": check, "status": status, "found": found, "action": action, "values": values}


def _size(size) -> str:
    return "x".join("?" if v is None else str(v) for v in size)


# ---------------------------------------------------------------- what is installed
def python(a, seen):
    version, own = platform.python_version(), sys.prefix != sys.base_prefix
    text = f"Python {version}" + (" in an environment of its own" if own else "")
    desktop = Path.cwd() / ".venv-desktop"                    # made by scripts/setup_desktop.py
    if sys.version_info[:2] < PYTHON:
        said = FAILED, text, "install Python 3.11 from python.org and run scripts/setup_desktop.py with it"
    elif desktop.is_dir() and Path(sys.prefix).resolve() != desktop.resolve():
        said = WARNING, f"{text}, but not the one in {desktop.name}, which was made for the visit", PATH
    else:
        said = OK, text
    yield result("python", *said, version=version, own_environment=own)


def too_old(version: str, package: str) -> str:
    """" (too old: ...)" if pyproject.toml asks for a newer one, else "". The file is read because the program runs from
    the folder of the repository: pip has no metadata of it there."""
    def numbers(v: str) -> list[int]:
        return [int(n) for n in re.findall(r"\d+", v)[:3]]
    with contextlib.suppress(OSError):
        text = (Path(__file__).parent.parent / "pyproject.toml").read_text(encoding="utf-8")
        need = re.search(rf'"{package}>=([\d.]+)"', text)
        if need and numbers(version) < numbers(need[1]):
            return f" (too old: the program needs {need[1]})"
    return ""


def packages(a, seen):
    found, text, missing, old = {}, [], [], []
    for name, package in ("numpy", "numpy"), ("scipy", "scipy"), ("yaml", "pyyaml"):
        try:
            found[package] = importlib.import_module(name).__version__
            text.append(f"{package} {found[package]}{(why := too_old(found[package], package))}")
            old += [package] * bool(why)
        except Exception as e:                                # a broken package raises whatever it likes
            found[package] = None
            text.append(f"{package} cannot be imported ({type(e).__name__}: {e})")
            missing.append(package)
    do = [f'type "python -m pip install {how} {" ".join(which)}"'
          for how, which in (("--force-reinstall", missing), ("--upgrade", old)) if which]
    yield result("packages", FAILED if do else OK, "; ".join(text), "; ".join(do) or None, **found)


def wheels() -> list[tuple[str, str]]:
    """(name, version) of every OpenCV package that pip knows here."""
    known = {(re.sub(r"[-_.]+", "-", (d.metadata["Name"] or "").lower()), d.version) for d in metadata.distributions()}
    return sorted(w for w in known if WHEEL.fullmatch(w[0]))


def wheel_fix(there) -> str:
    """How to get exactly one OpenCV, the one with windows. Both packages have to go, whichever is there: they share
    their files, and what is left after removing one is broken."""
    names = " ".join(dict.fromkeys(("opencv-python-headless", "opencv-python", *(name for name, _ in there))))
    return f'type "python -m pip uninstall -y {names}", then "python -m pip install opencv-python"'


def opencv(a, seen):
    there = wheels()
    text = ", ".join(" ".join(w) for w in there) or "no OpenCV package"
    values = dict(packages=[" ".join(w) for w in there])
    try:
        import cv2
        values["version"] = cv2.__version__                   # what is left of a package can be imported, but has none
    except Exception as e:
        yield result("opencv", FAILED, f"cv2 does not work ({type(e).__name__}: {e}); pip knows {text}",
                     wheel_fix(there), version=None, **values)
        return
    seen["cv2"] = True
    if len(there) > 1:
        yield result("opencv", FAILED, f"{len(there)} OpenCV packages that write over each other's files: {text}",
                     wheel_fix(there), **values)
    elif not there:
        yield result("opencv", UNAVAILABLE, f"OpenCV {cv2.__version__} works, but pip does not know where it is from",
                     "nothing, if the next line is ok", **values)
    elif why := too_old(cv2.__version__, "opencv-python-headless"):
        yield result("opencv", FAILED, text + why, f'type "python -m pip install --upgrade {there[0][0]}"', **values)
    else:
        yield result("opencv", OK, f"{text}, and no other OpenCV package", **values)


def window(a, seen):
    from livewall import app
    why = app.gui_problem()
    if why is None:
        yield result("window", OK, "this OpenCV can open windows (it says so; not tried)", possible=True)
    else:
        yield result("window", FAILED, f"no window can be opened: {why}",
                     app.NO_DISPLAY_HELP if why.startswith("no display") else wheel_fix(wheels()), possible=False)


def folder(a, seen):
    here = Path.cwd()
    places = [p for p in (here, here / "runs") if os.path.lexists(p)]
    may = all(p.is_dir() and os.access(p, os.W_OK | os.X_OK) for p in places)
    if not may:
        status, text, do = FAILED, "its permissions allow no new files", "work in a folder of your own"
    elif sys.platform == "win32":                             # os.access says yes to every folder there
        status, may = UNAVAILABLE, None
        text = "Windows tells only when a file is written whether that is allowed, and nothing is written here"
        do = "save any small file in this folder once, and delete it"
    else:
        status, text, do = OK, "its permissions allow new files (not tried: nothing is written here)", None
    if shutil.disk_usage(here).free < 1e9 and status != FAILED:
        status, text, do = WARNING, "less than 1 GB is free", "make room: the films and logs of a visit need some GB"
    yield result("output folder", status, f"the current folder: {text}", do, may_write=may)


# ---------------------------------------------------------------- screens
def screens(a, seen):
    """seen["screen"] = (its number or None, its rectangle or None) of the screen that is meant to be the projector, and
    seen["no screen"]: the list is known, and it is not in there."""
    from livewall import hardware
    hardware._real_pixels()
    try:
        found = hardware.displays()
        text = f"{len(found)} found: " + ", ".join(f"{i}: {w}x{h} at {x},{y}" for i, (x, y, w, h) in enumerate(found))
    except ValueError as e:
        found, text = [], f"not known: {e.__cause__ or e}"
    status, do = OK, None
    if not found:
        status, do = UNAVAILABLE, "look in the display settings, and give the projector's corner: --display-pos=X,Y"
    elif len({r[:2] for r in found}) < len(found):
        status, text, do = FAILED, text + ". Two of them show the same picture", EXTEND
    elif len(found) == 1:
        text += ". A projector, if there is one, is off or shows a copy of it"
    yield result("screens", status, text, do, screens=[list(r) for r in found] or None)
    n = a.display
    if a.display_pos is not None:
        px, py = a.display_pos
        n = next((i for i, (x, y, w, h) in enumerate(found) if x <= px < x + w and y <= py < y + h), None)
    mine = found[n] if n is not None and 0 <= n < len(found) else None
    seen["screen"], seen["no screen"] = (n, mine), bool(found) and mine is None
    yield projector_screen(a, n, mine, len(found))
    yield refresh(found, n if mine else None)


def projector_screen(a, n, screen, count: int) -> dict:
    """What the size and the place of the screen say. That it is the projector is only what was typed in."""
    name = "projector screen"
    if a.display is None and a.display_pos is None:
        return result(name, UNAVAILABLE, "not asked: nobody said which screen is the projector",
                      "add --display N with a number from the line above", display=None)
    if not count:
        return result(name, UNAVAILABLE, "not known: the screens were not found",
                      "add --show and look where the test picture lands", display=n)
    if screen is None:
        what = f"screen {n}" if a.display_pos is None else "screen at {},{}".format(*a.display_pos)
        return result(name, FAILED, f"there is no {what} among the {count} found", EXTEND, display=n)
    from livewall import app
    from livewall.projector import PROJ_H, PROJ_W
    x, y, w, h = screen
    text, do = [f"screen {n} is {w}x{h} at {x},{y}"], []
    if n == 0:
        text.append("this is the main screen, where the laptop's windows open")
        do.append("take the number of the projector, unless this is it")
    if abs(w / h / (PROJ_W / PROJ_H) - 1) > app.ASPECT_TOL:
        text.append("it is not 16:9, so the picture is stretched or gets black edges")
        do.append("set it to 1920x1080 or 1280x720 before you calibrate")
    return result(name, WARNING if do else OK, "; ".join(text), "; ".join(do) or None, display=n, position=[x, y],
                  size=[w, h])


def windows_modes(found) -> list[tuple[int, int, int] | None]:
    """(width, height, refresh rate) of the signal that goes to each of these screens. The graphics driver answers in
    real pixels, also where the desktop is scaled. Reads only. The offsets are those of MONITORINFOEXW and DEVMODEW."""
    user32, out = ctypes.windll.user32, []
    user32.MonitorFromPoint.restype = ctypes.c_void_p
    for x, y, w, h in found:
        info, mode = ctypes.create_string_buffer(104), ctypes.create_string_buffer(220)
        struct.pack_into("<I", info, 0, 104)
        struct.pack_into("<H", mode, 68, 220)
        monitor = user32.MonitorFromPoint(wintypes.POINT(x + w // 2, y + h // 2), 0)
        ok = monitor and user32.GetMonitorInfoW(ctypes.c_void_p(monitor), info) and user32.EnumDisplaySettingsW(
            info.raw[40:].decode("utf-16-le").split("\0")[0], -1, mode)
        width, height, _, hz = struct.unpack_from("<4I", mode, 172)
        out.append((width, height, hz) if ok and width and height else None)
    return out


def windows_scaling() -> tuple[int, str]:
    """(dots per inch that Windows takes this program to draw for, of which screens it tells it the scaling)."""
    level = ctypes.c_int(-1)
    ctypes.windll.shcore.GetProcessDpiAwareness(None, ctypes.byref(level))
    return (int(ctypes.windll.user32.GetDpiForSystem()),
            {0: "no screen", 1: "the main screen", 2: "each screen"}.get(level.value, "an unknown screen"))


def refresh(found, mine) -> dict:
    """The refresh rate and the scaling of all screens; only the projector's, number `mine`, is judged."""
    name = "refresh rate and scaling"
    look = ("look in the display settings: 60 Hz and the same scaling for all screens; and compare the rate with what "
            "the projector's own menu says that it gets")
    if sys.platform != "win32":
        return result(name, UNAVAILABLE, "not known: they are only read on Windows", look, screens=None)
    try:
        modes, (dpi, told) = windows_modes(found), windows_scaling()
    except Exception as e:                                    # an old Windows without one of these calls
        return result(name, UNAVAILABLE, f"not known: Windows did not answer ({type(e).__name__}: {e})", look,
                      screens=None)
    text, values, do = [], [], []
    for i, ((_, _, w, h), mode) in enumerate(zip(found, modes)):
        hz = mode[2] if mode and mode[2] > 1 else None        # 0 and 1: "the default of the hardware"
        if mode is None:
            text.append(f"screen {i}: not known")
            values.append(None)
            continue
        scale = None if told == "each screen" else round(100 * dpi / 96 * mode[0] / w)      # then w says nothing of it
        text.append(f"screen {i}: {_size(mode[:2])}, {f'{hz} Hz' if hz else 'refresh rate not known'}, "
                    + (f"{scale} %" if scale else "scaling not known"))
        values.append({"signal": list(mode[:2]), "hz": hz, "scale_percent": scale})
        if i == mine and hz and hz < MIN_HZ:
            do.append("set the projector's screen to 60 Hz (advanced display settings)")
        if i == mine and mode[:2] != (w, h):
            text.append(f"this program is told {w}x{h} there, so Windows scales its picture once more")
            do.append("look with --show whether the picture fills that screen; if not, set the same scaling for all "
                      "screens, then sign out and in again")
    unknown = not any(values) or mine is not None and not all((values[mine] or {"hz": None}).values())
    status = WARNING if do else UNAVAILABLE if unknown else OK
    return result(name, status, "; ".join(text) + f" (Windows tells this program the scaling of {told})",
                  "; ".join(do) or (look if unknown else None), screens=values, scaling_told_of=told)


# ---------------------------------------------------------------- camera
def camera_request(a) -> SimpleNamespace:
    """What hardware.open_source is asked for: like `app --projector`, the size of the calibration if none is given."""
    from livewall import hardware
    size = a.width, a.height
    if a.calib and not any(size):
        with contextlib.suppress(Exception):                  # the calibration has a line of its own
            size = hardware.read_room(a.calib)["image_size"]
    return SimpleNamespace(webcam=a.webcam, width=size[0], height=size[1])


def arrivals(frames, n: int) -> tuple[list[float], int, int, object, bool]:
    """Arrival times of `n` pictures, how many were left out before them, how many of the `n` are the same as the one
    before, the last picture, and whether the camera stopped. There are fewer than `n` then, or after LIMIT_S."""
    import numpy as np
    t, early, same, last, first, stopped = [], 0, 0, None, None, True
    for at, frame in frames:
        first = at if first is None else first
        if early < WARM_UP:
            early += 1
        else:
            if t and frame.shape == last.shape:               # a few pixels first: noise makes most pairs differ there
                same += np.array_equal(frame[::16, ::16], last[::16, ::16]) and np.array_equal(frame, last)
            t.append(at)
        last = frame
        if len(t) == n or at - first > LIMIT_S:
            stopped = False
            break
    return t, early, int(same), last, stopped


def camera(a, seen):
    """seen["size"], seen["picture"]: of the last picture, if the camera works."""
    if a.webcam is None:
        yield result("camera", UNAVAILABLE, "not asked: no camera was opened",
                     "add --webcam N; the USB webcam of a laptop is often 1", webcam=None)
        return
    import cv2
    import numpy as np
    from livewall import hardware
    asked, name = camera_request(a), f"webcam {a.webcam}"
    broken = ("close every other program that uses a camera, try the numbers 0, 1 and 2 and another USB port"
              + f"; if that does not help, {OTHER_DRIVER}" * (sys.platform == "win32"))
    print(f"taking pictures from {name}: some seconds")
    cap = None
    try:
        cap, _, frames = hardware.open_source(asked)
        backend, nominal = cap.getBackendName(), cap.get(cv2.CAP_PROP_FPS)
        t, early, same, last, stopped = arrivals(frames, a.frames)
    except (ValueError, cv2.error) as e:
        yield result("camera", FAILED, f"{name}: {e}", broken, webcam=a.webcam)
        return
    finally:
        if cap is not None:
            cap.release()
    n, bad = early + len(t), None
    if stopped:
        bad = f"stopped after {n} pictures" if n else "opened, but sent no picture", broken
    elif len(t) < MIN_FRAMES or not t[-1] > t[0]:
        bad = f"sent only {n} pictures in {LIMIT_S} s", broken
    elif same == len(t) - 1:
        bad = (f"sends a picture that never changes: {same} of {same} are the same as the one before",
               "it is a virtual camera, its lens is covered, the room is all dark, or another program has it: take the "
               "cover off, close other programs, or try another number: --webcam 0, 1 or 2")
    if bad:
        yield result("camera", FAILED, f"{name} ({backend}) {bad[0]}", bad[1], webcam=a.webcam, backend=backend,
                     pictures=n)
        return
    seen["picture"], seen["size"] = last, last.shape[1::-1]
    size, want = seen["size"], (asked.width, asked.height) if asked.width or asked.height else (1280, 720)
    gaps = 1000 * np.diff(t)
    p50, p95, longest = (round(float(v), 1) for v in np.percentile(gaps, (50, 95, 100)))
    rate = (len(t) - 1) / (t[-1] - t[0])
    nominal = round(float(nominal), 1) if np.isfinite(nominal) and nominal > 0 else None
    text = [f"{name} ({backend}): asked for {_size(want)}, got {_size(size)}",
            f"{len(t)} pictures arrived at {rate:.1f} per second, {early} before them are left out"
            + f" ({LIMIT_S} s were over before all {a.frames} came)" * (len(t) < a.frames),
            f"gaps p50 {p50} p95 {p95} max {longest} ms by the clock of this computer",
            f"{same} the same as the one before",
            f"the driver says {nominal:g} fps, which proves nothing" if nominal else "the driver names no rate"]
    do = []
    if rate * (1 - same / len(gaps)) < MIN_FPS:               # a repeated picture is no new one
        do.append("give the camera more light or a shorter exposure, plug it into another USB port without a hub, "
                  "close other programs that use it, choose MJPG in its own program"
                  + (", or take a smaller picture: add --width 960 --height 540 to every command that opens the webcam"
                     if size[0] > 960 else ""))
    if any(w and w != s for w, s in zip(want, size)):
        do.append("this camera does not have that picture size: ask for one that it has, in every command the same, "
                  "before you calibrate")
    yield result("camera", WARNING if do else OK, "; ".join(text), "; ".join(do) or None,
                 webcam=a.webcam, backend=backend, asked_size=list(want), size=list(size), pictures=len(t),
                 left_out_before=early, arrival_per_s=round(rate, 1), same_as_before=same, nominal_fps=nominal,
                 gap_ms={"p50": p50, "p95": p95, "max": longest}, clock=CLOCK)


# ---------------------------------------------------------------- calibration
def calibration(a, seen):
    if a.calib is None:
        yield result("calibration", UNAVAILABLE, "not asked: no file was given",
                     "add --calib ROOM.JSON when there is one", made=None)
        return
    from livewall import hardware
    from livewall.projector import MOTION_TO_PHOTON_S
    try:
        room = hardware.read_room(a.calib)
        if "webcam" not in json.loads(Path(a.calib).read_text()):                    # read_room puts a 0 there
            room["webcam"] = None
        view = hardware.ProjectorView(room, MOTION_TO_PHOTON_S, "baseline")         # all checks of `app --projector`
        width, height = (round(v, 2) for v in hardware.projected_size(room))
    except Exception as e:                                    # whatever it is, `app --projector` stops there too
        why = str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"
        yield result("calibration", FAILED, why, f"give another file, or {REDO}", made=None)
        return
    made, which = room.get("made"), room["webcam"]
    yield result("calibration", OK, f"the program can use {Path(a.calib).name}: "
                 + ("the file does not say which webcam" if which is None else f"webcam {which}")
                 + f", {_size(room['image_size'])}, "
                 + (f"made {made}" if isinstance(made, str) else "it does not say when it was made"),
                 made=made if isinstance(made, str) else None, webcam=which, size=room["image_size"])
    yield same_camera(a, seen, room, view)
    yield same_projector(seen, room, width, height)


def same_projector(seen, room: dict, width: float, height: float) -> dict:
    """The resolution is all of the projector that the file has, and old files do not have it. The same one is no "ok":
    nothing here knows whether the projector was moved."""
    now, then = seen.get("screen", (None, None))[1], room.get("projector_screen")
    now, then = list(now[2:]) if now else None, then if isinstance(then, list) else None
    status, action = UNAVAILABLE, (
        "measure the picture on the wall with the tape: if it has another size, or the projector was moved, or its "
        f"resolution, zoom, keystone or game mode changed, {REDO}")
    if then is None:
        text = "not known: the file does not say which resolution and settings the projector had"
        text += f"; its screen is now {_size(now)}" if now else ""
    elif now is None:
        text = f"not compared: the projector's screen was {_size(then)} at the calibration"
        action = "add --display N to compare it with the screen there is now, and " + action
    elif now == then:
        text = (f"the projector's screen is still {_size(now)}. That does not prove that the projector was not moved "
                "or its zoom or keystone not changed")
    else:
        status = WARNING
        text = f"the projector's screen is now {_size(now)}, at the calibration it was {_size(then)}"
        action = f"set it back to {_size(then)} in the display settings, or {REDO}"
    text += f". Its picture was {width:.2f} x {height:.2f} m on the wall"
    return result("calibration and projector", status, text, action, projected_m=[width, height], screen_now=now,
                  screen_then=then)


def same_camera(a, seen, room: dict, view) -> dict:
    """Compared with the pictures just taken, by the same code that looks at the first picture of `app --projector`.
    Never "ok": nothing in the file and nothing in a picture tells whether the camera still looks at the same place."""
    name, size, then, said = "calibration and camera", seen.get("size"), room["webcam"], io.StringIO()
    if size is None:
        return result(name, UNAVAILABLE, "not compared: there is no picture from the camera",
                      "add --webcam N" + f": it was {then}, if no camera was plugged in or out" * (then is not None),
                      size_now=None)
    values = dict(size_then=room["image_size"], size_now=list(size), webcam_then=then, webcam_now=a.webcam)
    try:
        with contextlib.redirect_stdout(said):                # it prints its warning
            view._fit(size)
    except ValueError as e:                                   # no use to ask again for a size that was refused just now
        asked, wanted = camera_request(a), "add --width {} --height {}, or ".format(*room["image_size"])
        refused = [asked.width, asked.height] == room["image_size"]
        return result(name, FAILED, str(e), wanted * (not refused) + REDO, **values)
    text = [said.getvalue().removeprefix("WARNING: ")] if said.getvalue() else []
    if then not in (None, a.webcam):
        text.append(f"webcam {a.webcam} is not the number of the calibration, {then}: that is right only if it is the "
                    "same camera, not moved")
    status = WARNING if text else UNAVAILABLE
    if then is None:
        text.append("the file does not say which camera it was")
    elif not text:
        text = ["not known: the same number and picture size do not prove that it is the same camera, or that it still "
                "looks at the same part of the wall"]
    return result(name, status, "; ".join(text), "hold the ball at one of the two extra marks: the "
                  f"position shown must agree with the tape; if not, {REDO}", **values)


# ---------------------------------------------------------------- the operator
def screen_picture(title: str, size: str):
    """For the projector, as large as the pictures of the visit: a line along the very edge, a circle and a name."""
    import cv2
    import numpy as np
    from livewall.projector import PROJ_H, PROJ_W
    out, font = np.zeros((PROJ_H, PROJ_W, 3), np.uint8), cv2.FONT_HERSHEY_SIMPLEX
    out[:3] = out[-3:] = out[:, :3] = out[:, -3:] = 255
    y, x = np.ogrid[:PROJ_H, :PROJ_W]
    out[abs(np.hypot(x - PROJ_W / 2, y - PROJ_H / 2) - 330) < 2] = 255               # cv2.circle draws a polygon
    for text, below in (title, -20), (size, 80):
        scale = min(3.0, 560 / cv2.getTextSize(text, font, 1, 6)[0][0])
        left = (PROJ_W - cv2.getTextSize(text, font, scale, 6)[0][0]) // 2
        cv2.putText(out, text, (left, PROJ_H // 2 + below), font, scale, (255, 255, 255), 6, cv2.LINE_AA)
    return out


def ask(question: str, wall, laptop, windows: set) -> bool | None:
    """The answer, pressed in one of the two windows: typing it in the terminal would leave them frozen meanwhile. None
    if the operator gives up (q, Esc, Ctrl-C, a closed window)."""
    import cv2
    from livewall import app, hardware
    how = "y yes   n no   q stop"
    print(f"{question}   (click on one of the two windows, then: {how})")
    hardware.enlarge(laptop.shape[1], laptop.shape[0])
    for name, picture in (hardware.PROJECTOR, wall), (hardware.LAPTOP, laptop):
        picture = picture.copy()
        app.draw_hud(picture, [question, how])
        cv2.imshow(name, picture)
    with contextlib.suppress(KeyboardInterrupt):              # what was found before is still told
        while True:
            key = chr(cv2.waitKey(20) & 0xFF).lower()
            if key in "yn":
                return key == "y"
            if key in "q\x1b" or hardware.closed(windows):
                break
    return None


def operator(a, seen):
    if not a.show:
        yield result("operator", UNAVAILABLE, "not asked: only somebody in the room can see whether these are the "
                     "right camera and the right screen, and whether the picture is whole",
                     "add --show to --webcam N --display N, and answer the questions", source="operator", answer=None)
        return
    if seen.get("no screen"):
        yield result("operator", FAILED, "no test picture: there is no such screen", EXTEND, source="operator",
                     answer=None)
        return
    from livewall import app, hardware, projector_lock
    try:
        with hardware.keep_projector("doctor"):
            yield from answers(a, seen)
    except projector_lock.Busy as e:
        yield result("operator", FAILED, f"no test picture: {e}", "run it again when that command has ended",
                     source="operator", answer=None)
    except (ValueError, app.GuiUnavailable) as e:
        yield result("operator", FAILED, f"the test picture cannot be shown: {e}", "see the lines above",
                     source="operator", answer=None)


def answers(a, seen):
    import numpy as np
    from livewall import app, hardware
    n, screen = seen.get("screen", (a.display, None))         # that check may have broken off
    title = "AT {},{}".format(*a.display_pos) if n is None else f"SCREEN {n}"
    wall = screen_picture(title, _size(screen[2:]) if screen else "size not known")
    laptop = np.zeros((*hardware.WINDOW_PX[::-1], 3), np.uint8)
    windows, stop = set(), None
    try:
        hardware.open_windows(a)
        for name, question, if_no, what in QUESTIONS:
            picture = laptop
            if name == "right camera":
                picture = seen.get("picture")
                if picture is None:
                    continue
            yes = None if stop else ask(question, wall, picture, windows)
            values = dict(question=question, source="operator", answer={True: "yes", False: "no"}.get(yes))
            if yes is None:
                stop = stop or "the operator stopped"
                yield result(name, UNAVAILABLE, f"not answered, {stop}: {question}", "run it again, with --show",
                             **values)
            else:
                yield result(name, OK if yes else if_no, f"operator said {values['answer']}: {question}",
                             None if yes else what, **values)
            if yes is False and name in ("right screen", "not a copy"):       # the next would be about another thing
                stop = f'after the "no" to "{name}"'
    finally:                                                  # first dark, then free for the next command
        for name in hardware.PROJECTOR, hardware.LAPTOP:
            app._close_window(name)


# ---------------------------------------------------------------- the report
CHECKS = (                    # in this order: what is looked at, whether that needs a cv2 that works, its options
    (python, False, None), (packages, False, None), (opencv, False, None), (window, True, None), (folder, False, None),
    (screens, True, "display display_pos"), (camera, True, "webcam"), (calibration, True, "calib"),
    (operator, True, "show"))


def examine(a) -> list[dict]:
    """All lines of the report. A check that breaks off leaves the others alone. What it looked for is unknown, but if
    it was asked for, the visit would stop there."""
    out, seen = [], {}
    for check, needs_cv2, options in CHECKS:
        name = check.__name__
        if needs_cv2 and not seen.get("cv2"):
            out.append(result(name, UNAVAILABLE, "not known: this needs an OpenCV that works",
                              'put right first what the line "opencv" says'))
            continue
        try:
            for r in check(a, seen):
                out.append(r)
        except Exception as e:
            given = [getattr(a, o) for o in (options or "").split()]
            asked = any(x is not None and x is not False for x in given)        # number 0 is a number
            out.append(result(name, FAILED if asked else UNAVAILABLE, f"this check broke off ({type(e).__name__}: {e})",
                              "send this line to whoever looks after the program"))
    known = [Path.cwd(), Path.home(), sys.prefix, sys.base_prefix, *([Path(a.calib).parent] if a.calib else [])]
    return [{**r, "found": without_folders(r["found"], known, a.calib)} for r in out]


def without_folders(text: str, known, typed=None) -> str:
    """The text on one line, without the folders of this computer: a report is sent around, and a folder can hold the
    name of its owner. typed: the path of a file as it was typed in, of which only the name stays."""
    def pattern(path) -> str:                                 # with / or \, one or, as repr writes it, two
        return r"[\\/]+".join(re.escape(part) for part in re.split(r"[\\/]+", str(path)))
    if typed:
        name = "(a folder)" if os.path.isdir(typed) else re.split(r"[\\/]", str(typed))[-1]
        text = re.sub(pattern(typed), lambda m: name, text)
    for f in sorted({str(f) for p in known for f in (p, Path(p).resolve())}, key=len, reverse=True):
        if len(f) > 3:                                        # not "/", "C:\\" or "."
            text = re.sub(pattern(f) + r"[\\/]*", "", text, flags=re.I)
    return " ".join(text.split())


SAID = {FAILED: "NOT READY: put right what failed",
        WARNING: "The visit can go on, but its numbers may suffer: read the warnings first",
        "incomplete": "Nothing failed, but not all is known", OK: "All of it was looked at"}


def report(results: list[dict]) -> dict:
    n = {s: sum(r["status"] == s for r in results) for s in STATUSES}
    whole = FAILED if n[FAILED] else WARNING if n[WARNING] else "incomplete" if n[UNAVAILABLE] else OK
    return {"format": "livewall.doctor", "version": 1, "result": whole, "counts": n, "checks": results}


def lines(rep: dict) -> list[str]:
    out = []
    for r in rep["checks"]:
        status = r["status"].upper() if r["status"] == FAILED else r["status"]
        out.append(f"{status:12} {r['check']}: {r['found']}")
        if r["action"]:
            out.append(f"{'':12}   -> {r['action']}")
    n = rep["counts"]
    return [*out, "", f"Result: {rep['result']} (" + ", ".join(f"{n[s]} {s}" for s in STATUSES)
            + f"). {SAID[rep['result']]}." + " Unavailable means not known, not ok." * bool(n[UNAVAILABLE])]


def main(a) -> int:
    wrong = None
    if a.show and a.display is None and a.display_pos is None:
        wrong = "--show needs --display N or --display-pos=X,Y: nobody can guess which screen is the projector"
    elif a.frames < MIN_FRAMES:
        wrong = f"--frames {a.frames}: at least {MIN_FRAMES} are needed"
    if wrong:
        print(f"livewall doctor: {wrong}", file=sys.stderr)
        return 2
    if hasattr(sys.stdout, "reconfigure"):                    # a letter that the terminal does not know
        sys.stdout.reconfigure(errors="replace")
    try:
        with contextlib.redirect_stdout(sys.stderr):          # what the helpers print would spoil --json
            rep = report(examine(a))
    except KeyboardInterrupt:
        print("livewall doctor: interrupted", file=sys.stderr)
        return 130
    print(json.dumps(rep, indent=1, allow_nan=False) if a.json else "\n".join(lines(rep)))
    return int(rep["result"] == FAILED)
