"""Commands of the projector session (docs/HARDWARE_RUNBOOK.md, SPEC §4.2). Agent-owned (system side).

    python -m livewall calibrate --webcam 0 --display 1 --out room.json
    python -m livewall app --projector room.json --display 1 --log-positions positions.csv
    python -m livewall app --g2g --led-roi x,y,w,h --display 1
    python -m livewall g2g --video phone.mp4 --led-roi x,y,w,h --wall-roi x,y,w,h

What can be checked (files, regions, screens, windows) is checked before the camera opens. No command writes over a
file: a name that is taken is refused then, and one that is taken by the end leaves both files (evidence.py). Exit
codes: 0 done, 1 refused, stopped with a reason or not saved, 2 cannot start. The projector window gets the projector
frame of a camera frame first; the laptop window (camera picture, status, keys) comes after it and only every
PREVIEW_EVERY frames. One command at a time has the projector (projector_lock.py): from before its first window opens
until the last one is closed, however it ends. Another one cannot start in between; nothing is closed for it.

calibrate. projector.calibrate gives camera <- projector. The metres come from four tape marks, clicked in the
camera picture (or --marks-px), in the order MARKS; by default the corners of a 3 x 1.5 m rectangle. Wall
origin = the first mark, X right, Y up. Four points fix the wall mapping exactly: they leave no residual to
check it with. So the command prints the size the projected picture must have, to be measured with the tape.
The file is also a calibration for `app --calib` (app.read_calibration).

Presses (`app --g2g` and `g2g --video`). The camera cannot tell that a finger lit the wall before the LED did, but
G2GResponder notices afterwards and says DO_NOT_COUNT. Only such a press is left out of the latencies; a late
answer is real delay and stays in. `app --g2g --log FILE` writes when each press lit the wall and whether it
counts, at the end; until then unfinished(FILE) holds the presses. `g2g --log FILE` finds the time shift between the
two clocks that fits most presses and leaves out the marked ones. A log that does not fit the film leaves nothing out,
and the output says so.

What a film is worth (`g2g --video`). latency_verdict decides and latency_lines prints what it decided; --out FILE keeps
it. "complete": at least MIN_PRESSES presses, and nothing is open. "open": something is missing or must be checked.
"retake": only a new film helps. "refused": no latency can be told. Whether the wall is fast enough is another question
(`targets`): a slow wall in a complete measurement is a result, not a reason to film again.

Delay for `app --projector`. --motion-to-photon-ms takes the median of `g2g --video`. The two are not the same
thing: a press waits half a camera frame on average for the camera (8 ms at 60 fps), and no tracker runs in the
latency test (its time per frame is printed at the end of `app --projector`). The two differences nearly cancel
(calculated, not measured).

Position log (`app --projector --log-positions FILE`), to compare with manual clicks in a film (AC-6.4). One row per
camera frame, LOG_COLUMNS, positions in wall metres. An empty cell means that there is none:
- measured_x_m, measured_y_m: only with status "ball", the ball was seen in this picture. Not while the tracker coasts.
- marker_x_m, marker_y_m: a prediction. It can also come from the pictures before, when this one shows no ball.
picture_time_s is when the app got the picture, by the clock of this computer, counted from the first one. It was taken
earlier, by a camera delay that nobody knows here. The delay is the same for every picture that the app had to wait
for. While the app was busy for longer, the driver may have kept pictures: until the app has caught up, they are older
than their time says, by up to some camera intervals. No status shows that, but waited_for_picture_ms is then as small
as it gets. For a comparison with a film make the computer very busy once, for a second, while the app runs. If the
smallest wait in the column is then below a quarter of its median, leave out the rows in which it is empty or below
half of the median. If it is not, late rows cannot be told from good ones: take a smaller picture and repeat. The last
line of the command says which of the two it is (compare/beforehand.py), while the ball can still be thrown again.
A gap in picture_time_s with a long wait: the camera sent nothing, or the whole computer stood still and this row is
late. A picture sent twice gives two rows with two times.
marker_time_s = picture_time_s + motion-to-photon is the moment the marker is for: compare marker_x_m with the ball at
that time, not with measured_x_m of the same row. A film has a clock of its own, so it needs one time offset, which
takes in the camera delay too.
The last three columns say what the numbers rest on. They are columns and no comment lines, commas inside a text become
";" and letters that are not ASCII "?", so pandas.read_csv(f) and numpy.genfromtxt(f, delimiter=",", names=True) need
no more than that. A spreadsheet with a decimal comma must import it as English numbers, or 1.2345 becomes 12345.

Files of a visit (--run FOLDER). One folder in runs/ for each visit: `calibrate --run new` makes it, `--run last` finds
it again, and the files are named and numbered there. With or without --run, every file that a command writes gets a
manifest beside it (evidence.py): which visit and which start of a command it is from, the calibration as it was before
the session, the settings, the versions, and whether the file ends early. A file from before that, or made by hand,
works as well and is called unverified. A manifest that cannot be written changes nothing for its file. No name of a
folder is in it: people put their names there.

Not tested on hardware: the positions of the screens (Windows API, xrandr) and full screen on a second one. The
screens found are printed; --display-pos X,Y sets the position by hand.
"""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import textwrap
import time
from collections import Counter, defaultdict, deque
from contextlib import contextmanager, suppress
from itertools import chain
from pathlib import Path

import cv2
import numpy as np

from livewall import app, evidence, projector_lock
from livewall.app import DO_NOT_COUNT, G2GResponder, ProjectorRenderer
from livewall.geometry import apply_h, estimate_homography
from livewall.latency import video
from livewall.projector import MOTION_TO_PHOTON_S, PROJ_H, PROJ_W, calibrate_report
from livewall.track import REGISTRY

PROJECTOR, LAPTOP = "LiveWall projector", "LiveWall camera"
MARKS = ("bottom left", "bottom right", "top right", "top left")
WINDOW_PX = 1280, 720        # the laptop's window
MIN_LINES = 20, 11           # projector lines read across and down, of 39 and 22: with fewer, a few late pictures can
                             # give a wrong mapping with a perfect error
MIN_MARK_SIDE_PX = 60        # marks closer than this in the picture: a click error of 2 px is more than 3 %
ASPECT_WARN = 1.15           # projected picture this far from 16:9: more than a projector 30 degrees off axis
SKIP_FRAMES = 2              # camera frames thrown away after a new pattern ...
PREVIEW_EVERY = 3
DELAY_MS = 5, 1000           # --motion-to-photon-ms: less than this was meant in seconds; the renderer's limit
NO_WAIT = 0.25               # the camera's next picture is there within this share of its interval after the work on
                             # one: it was waiting already (fetching it takes some ms) ...
RATE_KEPT = 0.97             # ... which does not matter if the camera's own rate is kept to this share
MAX_ROI_SIDE = 120           # px; a larger LED region costs time and takes in hands
LOG_TOL_S = 0.05             # a press in the film and in the log are the same one within this ...
LOG_MIN_SHARE = 0.8          # ... if this share of the presses in the log is found in the film (log_of: both ways) ...
LOG_MIN_COST_S = 0.012       # ... and a wrong pairing is off by more than camera frames alone explain (30 fps)
LIT_FRAMES, LIT_STEP = 1500, 5       # the picture to draw regions on: 6 s of a film at 240 fps
LIT_RISE = 30                # grey levels between lit and dark; noise of SD 3 gives 18 over 300 pictures
SLOW_DISK_S = 0.2            # a press is written in the 0.3 s before the next one can come; the loop then catches up
LEFT_OUT_WARN = 0.1          # more presses than this left out: the set-up is wrong, not the presses
MIN_PRESSES = 50             # for AC-6.2 and AC-6.3: really made, and seen in the film
TARGETS = {"AC-6.2": ("p95", 60.0), "AC-6.3": ("sd", 8.0)}           # ms, at most
UNCHANGED = "unchanged since it was written"
OTHER_WEBCAM = ("WARNING: webcam {} is not the one of the calibration. That is right only if it is the same camera "
                "with a new number, and it was not moved")
BETWEEN = "between pictures"
EVENLY = "the presses are too evenly spaced to tell which is which: press at uneven intervals"
LOG_COLUMNS = ("frame", "picture_time_s", "waited_for_picture_ms", "status", "measured_x_m", "measured_y_m",
               "marker_time_s", "marker_x_m", "marker_y_m", "no_marker_reason", "motion_to_photon_ms",
               "motion_to_photon_source", "calibration")

clock = time.perf_counter


class Refused(Exception):
    """The command ran and has no result; the text says why."""


class CameraStopped(RuntimeError):
    """No more pictures while patterns were shown. calibrate_report takes a RuntimeError as this."""


# ---------------------------------------------------------------- screens
def displays() -> list[tuple[int, int, int, int]]:
    """(x, y, width, height) of every screen: the main one first, then from left to right."""
    try:
        found = _windows_displays() if sys.platform == "win32" else parse_xrandr(subprocess.run(
            ["xrandr", "--query"], capture_output=True, text=True, timeout=5, check=True).stdout)
    except (OSError, AttributeError, subprocess.SubprocessError) as e:
        raise ValueError(f"cannot find the screens ({e}): give the projector's position with --display-pos X,Y") from e
    return [d[1:] for d in sorted(found, key=lambda d: (not d[0], d[1], d[2]))]


def parse_xrandr(text: str) -> list[tuple[bool, int, int, int, int]]:
    """(main screen?, x, y, width, height) of the connected outputs that show a picture."""
    return [(bool(m[1]), int(m[4]), int(m[5]), int(m[2]), int(m[3]))
            for m in re.finditer(r"^\S+ connected (primary )?(\d+)x(\d+)\+(\d+)\+(\d+)", text, re.M)]


def _real_pixels() -> None:
    """Windows: positions on the desktop in real pixels, not in scaled ones."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()


def _windows_displays() -> list[tuple[bool, int, int, int, int]]:
    import ctypes
    from ctypes import wintypes

    class Info(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("monitor", wintypes.RECT), ("work", wintypes.RECT),
                    ("flags", wintypes.DWORD)]
    user32 = ctypes.windll.user32
    found = []
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT),
                              wintypes.LPARAM)

    def one(handle, _dc, _rect, _data):
        i = Info(size=ctypes.sizeof(Info))
        if user32.GetMonitorInfoW(wintypes.HMONITOR(handle), ctypes.byref(i)):
            r = i.monitor
            found.append((bool(i.flags & 1), r.left, r.top, r.right - r.left, r.bottom - r.top))
        return True
    user32.EnumDisplayMonitors(None, None, proc(one), 0)
    return found


def projector_position(display: int | None, pos=None) -> tuple[int, int]:
    """Top-left corner of the projector's screen on the desktop. display: 0 main screen, 1 (default) the next."""
    _real_pixels()
    if pos is not None:
        return int(pos[0]), int(pos[1])
    display, found = 1 if display is None else display, displays()
    text = ", ".join(f"{i}: {w}x{h} at {x},{y}" for i, (x, y, w, h) in enumerate(found)) or "none"
    print(f"screens found: {text}. The projector is screen {display}; if not: --display N or --display-pos X,Y")
    if not 0 <= display < len(found):
        raise ValueError(f"there is no screen {display} (found: {text}). Is the projector on, and set to \"Extend\", "
                         "not \"Duplicate\"?")
    return found[display][:2]


def screen_size(position) -> tuple[int, int] | None:
    """Width and height of the screen whose top left corner is there; None if no known screen starts there. In the
    pixels that `displays` reports: the screen's own ones, except where Windows scales two screens differently."""
    try:
        return next((r[2:] for r in displays() if r[:2] == tuple(position)), None)
    except ValueError:
        return None


def open_windows(a) -> tuple[int, int]:
    """The laptop's window, and the projector's: black, full screen on the screen of --display or --display-pos. Returns
    where that screen starts."""
    instead = app.NO_WINDOW if hasattr(a, "headless") else ""
    app.require_gui(instead)
    position = projector_position(a.display, a.display_pos)
    app.open_window(LAPTOP, instead=instead)
    enlarge(*WINDOW_PX)
    app.open_window(PROJECTOR, instead=instead)
    cv2.moveWindow(PROJECTOR, position[0] + 40, position[1] + 40)       # full screen fills the screen it is on
    cv2.imshow(PROJECTOR, np.zeros((PROJ_H, PROJ_W, 3), np.uint8))
    cv2.waitKey(50)
    app.set_fullscreen(PROJECTOR, True)
    return position


# With the Vietnamese layout, and Telex and VNI off, the row 1 2 3 4 ... 0 types these letters. As waitKeyEx gives them:
# the X11 names of keys, or their low byte (Qt), or a byte of code page 1258, on Windows not tried. In 1252, the English
# Windows, the first and the last do not exist: so everything that asks for a digit also takes a letter.
NUMBER_ROW = {code: digit for digit, codes in {"1": (0x1E3, 0x1C3, 0xE3), "2": (0xE2, 0xC2), "3": (0xEA, 0xCA),
                                               "4": (0xF4, 0xD4), "0": (0x1F0, 0x1D0, 0xF0)}.items() for code in codes}


def number_row(code: int) -> str:
    """The digit printed on the key, if a Vietnamese keyboard typed its letter instead, else "". code: of cv2.waitKeyEx,
    not waitKey: in its 8 bits Alt and Ctrl alone look like two of these letters."""
    return NUMBER_ROW.get(code & (0xFF if code < 0 else 0xFFFF), "")          # Qt: a byte with a sign


def letter(code: int) -> str:
    """The small letter, digit or sign that was struck, or "" for nothing and for other keys. code: of cv2.waitKeyEx. In
    the 8 bits of waitKey the key that changes the screen is a Y, and the arrow to the left a Q."""
    return number_row(code) or (chr(code & 0xFF).lower() if code >= 0 and 0 < code & 0xFFFF < 128 else "")


LOOK_MS = 1100               # a key that is held down begins to repeat itself after 0.25 to 1 s, set in the desktop
GAP_MS = 200                 # ... and then does so every 30 to 40 ms


def answers(ms: int = 20, look_ms: int = LOOK_MS):
    """For a question that is on the screen now: for every turn of waitKeyEx(ms) what was struck, or "". A key from
    before is no answer. It waits in the queue, and somebody who struck it while the window was still black has not seen
    what he answers. If he still holds it down, it comes again and again: so nothing counts in the first look_ms, and
    later nothing that comes within GAP_MS after another key."""
    waited = quiet = 0                                                  # only turns without a key surely took their ms
    while True:
        code = cv2.waitKeyEx(ms)
        key = letter(code)
        yield key if waited >= look_ms and quiet >= GAP_MS else ""
        if key:
            quiet = 0
        elif code == -1:
            waited, quiet = waited + ms, quiet + ms


def enlarge(width: int, height: int) -> None:
    """Fit the laptop's window to a picture of this shape. Windows opens it with 320 x 320 px and leaves it so: too
    small to click a mark or to read the status."""
    s = min(WINDOW_PX[0] / width, WINDOW_PX[1] / height)
    cv2.resizeWindow(LAPTOP, round(width * s), round(height * s))


def closed(seen: set, names=(PROJECTOR, LAPTOP)) -> str | None:
    """The name of a window that was closed with the mouse. To be asked before every imshow that follows a waitKey: it
    opens the window again, the projector's not in full screen. `seen` collects the windows that were there: some
    desktops never say so, and there a window that is not there means nothing."""
    for name in names:
        try:
            there = cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            there = False
        if there:
            seen.add(name)
        elif name in seen:
            return name
    return None


def draw_region(picture, where: str, then: str = "then press Enter") -> tuple[int, int, int, int]:
    """Let the user draw a rectangle `where` ("round the LED") in the laptop window."""
    print(f"draw a rectangle {where} in the window \"{LAPTOP}\", {then}")
    enlarge(picture.shape[1], picture.shape[0])
    r = tuple(int(v) for v in cv2.selectROI(LAPTOP, picture, True, False))
    if min(r[2:]) <= 0:
        raise ValueError(f"no region drawn {where}")
    print("next time: " + ",".join(map(str, r)))
    return r


# ---------------------------------------------------------------- camera
def open_source(a):
    """(cap, live, frames) of --webcam or --video."""
    live, index = getattr(a, "video", None) is None, a.webcam or 0
    cap = cv2.VideoCapture(index if live else str(a.video))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"cannot open {f'webcam {index}' if live else f'video {a.video}'}")
    if live:
        app.request_camera(cap, a.width, a.height)
    fps = cap.get(cv2.CAP_PROP_FPS)
    return cap, live, app.capture_frames(cap, live, float(fps) if np.isfinite(fps) and fps > 1 else 30.0, clock)


# ---------------------------------------------------------------- calibrate
def pattern_capture(frames, settle_s: float):
    """capture(pattern) for calibrate_report: show it, let the camera see it, return the camera picture. A frame
    counts when more than SKIP_FRAMES frames and `settle_s` have passed: projector delay, exposure, buffers."""
    seen: set = set()

    def wait():
        cv2.waitKey(1)
        if name := closed(seen):
            raise Refused(f"the window \"{name}\" was closed")

    def capture(pattern):
        cv2.imshow(PROJECTOR, pattern)
        wait()
        shown, n = clock(), 0
        for t, frame in frames:
            n += 1
            if n > SKIP_FRAMES and t - shown >= settle_s:
                return frame
            wait()
        raise CameraStopped("the camera stopped")
    return capture


def slower(settle_ms: float) -> str:
    """The option to try when pictures came late."""
    return f"--settle-ms {500 if settle_ms < 500 else 2 * settle_ms:g}"


def marks_problem(px) -> str | None:
    """Why four points cannot be the MARKS in their order. The picture must not be mirrored, and the lower and the upper
    side together must run more across than up: else the order that starts at the next corner looks just as good. A
    camera that is rolled far, or high up and far to the side, can break that with the right order."""
    px = np.asarray(px, float)
    if px.shape != (4, 2) or not np.isfinite(px).all():
        return "four marks are needed"
    side, after = np.roll(px, -1, 0) - px, np.roll(px, -2, 0) - np.roll(px, -1, 0)
    turn = side[:, 0] * after[:, 1] - side[:, 1] * after[:, 0]              # all the same sign: not crossed
    bl, br, tr, tl = px
    if not (turn.max() < 0 and (br + tr)[0] > (bl + tl)[0] and (bl + br)[1] > (tl + tr)[1]
            and (br + tr - bl - tl)[0] > abs((br + tr - bl - tl)[1])):
        return (f"the marks are crossed, mirrored or in another order. The order is {MARKS[0]} first, then "
                + ", ".join(MARKS[1:]) + ". If that was the order: put the camera upright and nearer the middle")
    if np.linalg.norm(side, axis=1).min() < MIN_MARK_SIDE_PX:
        return f"the marks are less than {MIN_MARK_SIDE_PX} px apart in the picture: too close for a wall scale"
    return None


def click_marks(picture) -> np.ndarray:
    """The four marks clicked in the laptop window: u takes the last click back, Enter accepts, q gives up."""
    pts: list = []
    seen: set = set()
    wrong = None                                              # why the last four clicks were not taken
    enlarge(picture.shape[1], picture.shape[0])

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((float(x), float(y)))
    cv2.setMouseCallback(LAPTOP, on_mouse)
    while True:
        img, why = picture.copy(), marks_problem(pts) if len(pts) == 4 else None
        wrong = why if len(pts) == 4 else wrong
        for i, p in enumerate(pts):
            cv2.drawMarker(img, (round(p[0]), round(p[1])), (0, 0, 255), cv2.MARKER_CROSS, 20, 1)
            app.label(img, MARKS[i], (round(p[0]) + 8, round(p[1]) - 8))
        app.draw_hud(img, (why or (f"click the centre of the {MARKS[len(pts)]} mark" if len(pts) < 4 else
                                   "Enter: accept")).split(". ") + ["u take the last click back  q give up"])
        cv2.imshow(LAPTOP, img)
        key = cv2.waitKey(20) & 0xFF
        if closed(seen, (LAPTOP,)):
            raise Refused(f"the window \"{LAPTOP}\" was closed")
        if key in (ord("u"), 8) and pts:
            pts.pop()
        elif key in (10, 13) and len(pts) == 4 and why is None:
            return np.array(pts)
        elif key in (ord("q"), 27):
            raise Refused("given up at the marks" + (f": {wrong}" if wrong else ""))


def check_inside(px, size) -> None:
    if not ((np.asarray(px) >= 0) & (np.asarray(px) <= np.array(size) - 1)).all():
        raise Refused(f"a mark is outside the camera's picture of {size[0]}x{size[1]} px")


def make_room(report, size, marks_m, marks_px, webcam: int = 0) -> dict:
    """The content of room.json from an accepted calibration; Refused with the reason if it cannot be used."""
    marks_m, marks_px = np.asarray(marks_m, float), np.asarray(marks_px, float)
    check_inside(marks_px, size)
    room = {"image_size": list(size), "webcam": webcam,
            "H_img_from_world": estimate_homography(marks_m, marks_px).tolist(),
            "width_m": float(np.ptp(marks_m[:, 0])), "height_m": float(np.ptp(marks_m[:, 1])),
            "H_cam_from_proj": report.H_cam_from_proj.tolist(), "reprojection_rms_px": report.rms_proj_px,
            "marks_m": marks_m.tolist(), "marks_px": marks_px.tolist(), "made": time.strftime("%Y-%m-%d %H:%M")}
    try:
        ProjectorRenderer(*room_at(room, *size))
    except ValueError as e:
        raise Refused(str(e)) from e
    return room


def read_room(path) -> dict:
    """room.json, checked; ValueError with the reason."""
    size = app.read_calibration(path)["image_size"]
    room = json.loads(Path(path).read_text())
    if "H_cam_from_proj" not in room or not room.get("image_size"):
        raise ValueError(f"{path} has no projector calibration: make it with `python -m livewall calibrate`")
    try:
        if not isinstance(room.setdefault("webcam", 0), int):
            raise ValueError("\"webcam\" must be a camera index")
        room["image_size"] = size = [round(v) for v in size]
        room_at(room, *size)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e
    return room


def room_at(room: dict, width: int, height: int):
    """(H_cam_from_proj, WallCamera) for camera pictures of width x height; ValueError if it is not the same view."""
    wall = app.wall_from_calibration({**room, "H": room["H_img_from_world"]}, width, height)
    try:
        H = np.asarray(room["H_cam_from_proj"], float)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f"H_cam_from_proj must be a 3x3 matrix of numbers: {e}") from e
    if H.shape != (3, 3):
        raise ValueError("H_cam_from_proj must be a 3x3 matrix")
    w0, h0 = room["image_size"]
    return np.diag([width / w0, height / h0, 1.0]) @ H, wall


def projected_size(room: dict) -> tuple[float, float]:
    """Width and height (m) of the projected picture on the wall: means of its opposite edges."""
    H, wall = room_at(room, *room["image_size"])
    c = wall.to_world(apply_h(H, [[0, 0], [PROJ_W, 0], [PROJ_W, PROJ_H], [0, PROJ_H]]))
    top, right, bottom, left = np.linalg.norm(np.roll(c, -1, 0) - c, axis=1)
    return float(top + bottom) / 2, float(left + right) / 2


def check_writable(path) -> None:
    """ValueError if this file cannot be written at the end. It is left as it is, or not there."""
    p = Path(path)
    if not p.parent.is_dir():
        raise ValueError(f"cannot write {p}: there is no folder {p.parent}")
    try:
        file = p.resolve()                                    # unlink would remove a link, not what it made
        try:
            file.open("x").close()
        except FileExistsError:                               # also if it appeared just now: then it is not ours
            file.open("a").close()
        else:
            file.unlink()
    except OSError as e:
        raise ValueError(f"cannot write {p}: {e.strerror}") from e


def check_new(path) -> None:
    """ValueError if a result or its manifest cannot get its name after the work. To be asked before a window opens."""
    if not str(path):
        raise ValueError("cannot write a file without a name")
    check_writable(evidence.refuse_taken(path))
    evidence.refuse_taken(evidence.manifest_path(path))


def save(path, data) -> str | None:
    """Write a finished result as JSON under a name that is still free. None, or why it is not there: said at once too,
    so that a command can go on to its end."""
    try:
        print(f"saved {evidence.write_new(path, evidence.to_json(data))}")
        return None
    except (OSError, ValueError) as e:
        print(f"WARNING: {path} was not written: {e}")
        return f"{path} was not written: {e}"


def unfinished(log) -> Path:
    """Where the presses are kept while the session of this --log runs, e.g. presses1.unfinished.json."""
    p = Path(log)
    return p.with_name(f"{p.stem}.unfinished{p.suffix}")


class Visit:
    """The names of the files of one command (--run: numbered in the folder of the visit) and their manifests. A command
    asks for the names, checks what it can, opens its windows and the camera, and calls `begin` before the work."""
    of_this_command: Visit | None = None                      # for `_exit`

    def __init__(self, run: str | None):
        Visit.of_this_command = self
        self.folder, self.trial, self.started = None, evidence.new_id(), evidence.utc()
        self._new, self._earlier = run == "new", []
        if self._new:
            self.folder = Path("runs") / evidence.new_id()    # only the name, until `begin`
        elif run == "last":
            self.folder, self._earlier = self._last()
            print(f"visit {self.folder}")
        elif run is not None:
            self.folder = Path(run)
            if not self.folder.is_dir():
                raise ValueError(f"there is no folder {run}: `--run new` makes one in runs")
        self.session = self.folder and self._id(self.folder) or evidence.new_id()      # never a name somebody gave

    def _last(self) -> tuple[Path, list[Path]]:
        """The newest visit, also if it is empty because its first command was refused, and those before it. One that
        somebody renamed ("<id> class 5A", "class 5A") is passed over, and that is said if it is the newest."""
        n = len(self.trial)
        found = sorted((p.name[:n] if evidence.is_id(p.name[:n]) else self._id(p) or "", p)
                       for p in Path("runs").glob("*") if p.is_dir())                                       # by time
        ours = [p for _, p in found if evidence.is_id(p.name)]
        if found and found[-1][0] > (ours[-1].name if ours else ""):
            print(f"WARNING: somebody renamed the newest visit, so `last` does not find it: --run \"{found[-1][1]}\"")
        if not ours:
            raise ValueError("there is no visit in the folder runs: begin with `calibrate --run new`")
        return ours[-1], ours[:-1]

    def begin(self) -> None:
        """Make the folder of --run new. Not earlier: a mistake in the command, or a projector that is off, would leave
        an empty visit, and that is `last` then. Not later: after a calibration that was refused, `last` must not be
        the visit of yesterday."""
        if self._new:
            self.folder.mkdir(parents=True)
            self._new = False
            print(f"the files of this visit are in {self.folder}: go on with --run last")

    def not_begun(self) -> str | None:
        """What `last` is after --run new that failed before `begin`: whoever goes on with it must know."""
        if not self._new:
            return None
        try:
            return f"no visit was begun: --run last is still the one before, {self._last()[0]}"
        except ValueError:
            return "no visit was begun, and there is none that --run last could be"

    @staticmethod
    def _id(folder: Path) -> str | None:
        """The id of a visit: the name of its folder, or if somebody gave it another one, that in its manifests."""
        if evidence.is_id(name := folder.resolve().name):
            return name
        for p in sorted(folder.glob("*.manifest.json")):
            try:
                if evidence.is_id(session := json.loads(p.read_text(encoding="utf-8"))["session"]):
                    return session
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return None

    def _numbers(self, stem: str) -> list[int]:
        """The numbers in use, also by what is left of a file: presses2.unfinished.json, presses3.json.manifest.json."""
        names = (p.name for p in (self.folder.iterdir() if self.folder and not self._new else ()))
        return sorted({int(m[1]) for n in names if (m := re.match(rf"{stem}(\d+)\.", n))})

    def name(self, given, stem: str, suffix: str = ".json"):
        """The name for a new file: the one given, else the next number, None without --run. ValueError if it cannot
        be used (check_new)."""
        if given is None and self.folder:
            given = self.folder / f"{stem}{1 + max(self._numbers(stem), default=0)}{suffix}"
            if self._new:                                     # nothing is in its way there, and nothing can be tried
                return given
        if given is not None:
            check_new(given)
        return given

    def made(self, stem: str) -> list[Path]:
        """The files of this kind in the folder, the first one first; of a killed session, what it kept."""
        names = [self.folder / f"{stem}{n}.json" for n in self._numbers(stem)]
        return [q for p in names if (q := p if p.is_file() else unfinished(p)).is_file()]

    def room(self, option: str, given=None):
        """The calibration of a command: the file given, else the last one of the visit."""
        if given is not None:
            return given
        if not self.folder:
            raise ValueError(f"{option} needs the file that `calibrate` wrote, or --run and a visit that has one")
        if self._new:
            raise ValueError("a new visit has no calibration yet: `calibrate --run new` begins one, --run last goes on "
                             "with the newest")
        if not (found := self.made("room")):
            other = next((p for p in reversed(self._earlier) if Visit(str(p)).made("room")), None)
            raise ValueError(f"the visit {self.folder} has no calibration yet: `calibrate --run {self.folder}`" + (
                f". The visit {other} has one: --run {other}, if camera and projector were not moved since" if other
                else ""))
        return found[-1]

    def record(self, path, kind: str, problem: str | None = None, files: dict | None = None, **more) -> None:
        """Write the manifest of a file that is finished. files: others that belong to it, {what: path}."""
        try:
            evidence.write_manifest(
                path, kind, session=self.session, trial=self.trial, started_utc=self.started, complete=problem is None,
                problem=problem and _no_folder(problem, Path(path)), versions=versions(), **more,
                **{k: evidence.describe(p) for k, p in (files or {}).items()})
        except Exception as e:                                # whatever it is: the file itself is there and stays
            print(f"WARNING: no manifest was written, so {path} is unverified: {e}")


def _no_folder(text: str, path) -> str:
    """The text without the folder of this path, which can be somebody's name. It must name the file as the Path does,
    not as it was typed: "Nguyen//b.csv", or on Windows "Nguyen/b.csv", would not be found."""
    return text.replace(str(path)[:-len(path.name)], "")


def versions() -> dict:
    """Of what made a file. "livewall" only in a git checkout, with a "+" if it was changed since the commit."""
    try:
        rev = subprocess.run(["git", "describe", "--always", "--abbrev=12", "--dirty=+"], cwd=Path(__file__).parent,
                             capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        rev = None
    return {"livewall": rev, "python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__,
            "system": sys.platform}


def origin(path) -> tuple[str, dict]:
    """(UNCHANGED | "unverified" | "mismatch", manifest) of a file from an earlier command. The last two are said. It
    says nothing about what the file fits to: that is evidence.calibration_link."""
    try:
        m = evidence.manifest_of(path)
    except (OSError, ValueError) as e:
        print(f"WARNING: {e}")
        return "mismatch", {}
    if m is None:
        print(f"{path} has no manifest: unverified, nobody can say what it was made with")
        return "unverified", {}
    return UNCHANGED, m


def calibrate_main(a) -> int:
    def run():
        visit = Visit(a.run)
        out = Path(visit.name(a.out, "room"))
        w, h = a.marks_m
        if not (w > 0 and h > 0):
            raise ValueError("--marks-m needs a width and a height in metres")
        if a.marks_px is not None and (why := marks_problem(np.reshape(a.marks_px, (4, 2)))):
            raise ValueError(why)
        position = open_windows(a)
        cap, _, frames = open_source(a)
        try:
            seen: dict = {}
            frames = app.watched(frames, seen)
            if a.marks_px is not None and (first := next(frames, None)):
                check_inside(np.reshape(a.marks_px, (4, 2)), first[1].shape[1::-1])
            visit.begin()
            capture = pattern_capture(frames, a.settle_ms / 1000)
            print("projecting 24 patterns: keep the camera still and stay out of the picture")
            report = calibrate_report(capture)
            print(app.camera_line(seen))
            if report.H_cam_from_proj is None:
                raise Refused(f"{report.reason}. Is the picture on the projector, the light dimmed and the whole "
                              "projected area in the camera's view? Did the camera move, or something shiny reflect? "
                              "Does the lens bend straight lines (wide angle)? Or did some pictures come late: try "
                              + slower(a.settle_ms))
            if report.n_lines_u < MIN_LINES[0] or report.n_lines_v < MIN_LINES[1]:
                raise Refused(f"only {report.n_lines_u} and {report.n_lines_v} of the projected lines were read, "
                              f"{MIN_LINES[0]} and {MIN_LINES[1]} are needed. Probably some pictures came late and "
                              f"still showed the pattern before: try {slower(a.settle_ms)}. Or a part of the "
                              "projected area is covered or outside the camera's view")
            picture = capture(np.full((PROJ_H, PROJ_W), 255, np.uint8))
        finally:
            cap.release()
        if a.marks_px is None:
            print(f"click the 4 tape marks in the window \"{LAPTOP}\": " + ", ".join(MARKS))
        px = click_marks(picture) if a.marks_px is None else np.reshape(a.marks_px, (4, 2))
        room = make_room(report, (picture.shape[1], picture.shape[0]), [[0, 0], [w, 0], [w, h], [0, h]], px,
                         a.webcam)
        room["projector_screen"] = screen_size(position)      # its pixels as `displays` reports them, or None
        lost = save(out, room)
        if not lost:
            visit.record(out, "calibration", settings={
                "webcam": a.webcam, "display": a.display, "display_pos": a.display_pos,
                "asked_size": [a.width, a.height], "picture": room["image_size"], "settle_ms": a.settle_ms,
                "marks_m": a.marks_m,
                "marks": "clicked" if a.marks_px is None else "given", "camera": app.camera_line(seen)})
        pw, ph = projected_size(room)
        print(f"fit: the projected lines agree within {report.rms_proj_px:.2f} projector px (RMS). They made the "
              "calibration, so this is not AC-6.1: `dot-check` gives the number for it, with dots it did not use\n"
              f"the marks were taken as the corners of a {w:g} x {h:g} m rectangle (other size: --marks-m W,H); "
              "x,y = 0,0 is the bottom left one\n"
              f"measure this with the tape: expected size of the projected picture {pw:.2f} x {ph:.2f} m")
        if not 1 / ASPECT_WARN < pw / ph / (PROJ_W / PROJ_H) < ASPECT_WARN:
            print("WARNING: that is far from 16:9. Are the marks really that far apart, and was each one hit?")
        print("the four marks fix the wall mapping exactly, so they cannot check it: for the registration error hold "
              "the ball at one or two other measured points, for example the middle of the rectangle")
        if lost:
            raise Refused(lost)
    return _exit("calibrate", run, projector="calibrate", new=a.run == "new")


# ---------------------------------------------------------------- app --projector, app --g2g
class PositionLog:
    """The file of --log-positions (module docstring), under a name that was checked (Visit.name). It is made with the
    first camera frame; if another program has taken the name by then, all rows go to evidence.kept_name.
    A row is one write, without a buffer: a session that is killed keeps them all. A write that fails (disk full, USB
    stick gone) ends the log. The projector goes on in both cases, `problem` says what happened, and the command ends
    with 1: the file that was asked for is not there, or not whole."""

    def __init__(self, path, motion_to_photon_ms: float, source: str, calibration: str):
        self.path, self.rows, self.problem, self.ended = Path(path), 0, None, False
        self._file, self._t0, self._mtp_s = None, 0.0, motion_to_photon_ms / 1000
        self._origin = f"{motion_to_photon_ms:g}", source, calibration

    def add(self, t: float, r, waited_s: float | None = None, note: str = "") -> None:
        """The row of the camera frame of time t, which the ProjectorRenderer r has just answered. waited_s: how long
        the app waited for it, None if that says nothing. note: what is not as in the calibration."""
        if self.ended:
            return
        try:
            head = ""
            if self._file is None:
                self._file, self._t0, head = self._open(), t, ",".join(LOG_COLUMNS) + "\n"
            at = t - self._t0
            ball = r.ball_m if r.status == "ball" and r.ball_m is not None else [None] * 2
            marker = [None] * 3 if r.marker_m is None else [at + self._mtp_s, *r.marker_m]
            numbers = ["" if v is None else f"{v:.4f}" for v in (*ball, *marker)]
            cells = [f"{self.rows}", f"{at:.4f}", "" if waited_s is None else f"{1000 * waited_s:.1f}", r.status,
                     *numbers, r.reason or "", *self._origin]
            row = ",".join(c.replace(",", ";") for c in cells) + note.replace(",", ";")
            row = (head + re.sub(r'["#\s]+', " ", row) + "\n").encode("ascii", "replace")
            end = self._file.tell()
            if self._file.write(row) < len(row):
                self._file.truncate(end)                      # half a row could look like a whole one
                raise OSError("the disk is full")
            self.rows += 1
        except OSError as e:
            self._end(f"ends after {self.rows} rows: {e.strerror or e}")

    def _open(self):
        try:
            return open(self.path, "xb", buffering=0)
        except FileExistsError:                               # since the check: this throw cannot be repeated
            taken, self.path = self.path, evidence.kept_name(self.path)
            self.problem = f"another program made {taken} in the meantime: the position log is {self.path}"
            return open(self.path, "xb", buffering=0)

    def _end(self, why: str) -> None:
        self.ended = True
        self.problem = "; ".join(filter(None, (self.problem, f"the position log {self.path} {why}")))

    def close(self) -> None:
        try:
            if self._file is not None:
                self._file.close()
                if self.rows:
                    os.stat(self.path)                        # somebody may have moved it away
                else:                                         # empty: the same command would be refused the next time
                    os.unlink(self.path)
        except OSError as e:
            if not self.ended:
                self._end(f"may be lost: {e.strerror or e}")
        if self.problem:
            print(f"WARNING: {self.problem}")
        if not self.ended:
            print(f"saved {self.path}: {self.rows} rows" if self.rows else f"no picture came: {self.path} was not made")


class ProjectorView:
    """`app --projector`: a ProjectorRenderer for the picture size the camera delivers, and what to say about it."""
    keys = ""
    slow = ("The latency test does not show this delay: no tracker runs there. Close other programs, or calibrate "
            "again with a smaller picture (--width 960 --height 540)")

    def __init__(self, room: dict, motion_to_photon_s: float, tracker: str, log: PositionLog | None = None):
        self.room, self.mtp, self.tracker, self.log = room, motion_to_photon_s, tracker, log
        self.n, self.lit, self.why = 0, 0, Counter()
        self._fit(tuple(round(v) for v in room["image_size"]))

    def _fit(self, size) -> None:
        self.size, made = size, tuple(round(v) for v in self.room["image_size"])
        self.r = ProjectorRenderer(*room_at(self.room, *size), motion_to_photon_s=self.mtp, tracker=self.tracker)
        self.note = "" if size == made else f"; pictures of {size[0]}x{size[1]} not {made[0]}x{made[1]}"
        if size != made:
            print(f"WARNING: the camera delivers {size[0]}x{size[1]}, the calibration was made at {made[0]}x{made[1]}. "
                  "That is right only if both sizes show the same part of the wall: hold the ball at a measured point")

    def check(self, t, frame) -> None:
        """ValueError if the calibration does not fit to such a picture."""
        if (frame.shape[1], frame.shape[0]) != self.size:
            self._fit((frame.shape[1], frame.shape[0]))

    def step(self, t, frame) -> np.ndarray:
        self.check(t, frame)
        out = self.r.render(t, frame)
        self.n, self.lit = self.n + 1, self.lit + (self.r.reason is None)
        if self.r.reason:
            self.why[re.split(r"[:(]", self.r.reason)[0].strip()] += 1
        return out

    def shown(self, t, waited_s) -> None:
        if self.log:
            self.log.add(t, self.r, waited_s, self.note)

    def key(self, k: str) -> None:
        pass

    def lines(self) -> list[str]:
        r = self.r
        at = "" if r.ball_m is None else f" at x {r.ball_m[0]:.3f} m, y {r.ball_m[1]:.3f} m"
        return [f"{r.status}{at} | " + (f"no marker: {r.reason}" if r.reason else "marker on"),
                *([f"WARNING: {self.log.problem}"] if self.log and self.log.problem else [])]

    def draw(self, picture) -> None:
        if self.r.ball_m is not None:
            c = self.r.cam.to_img(self.r.ball_m[None])[0]
            cv2.circle(picture, (round(c[0]), round(c[1])), 14, (255, 255, 0), 1, cv2.LINE_AA)

    def summary(self) -> str:
        why = "; ".join(f"{k} ({n})" for k, n in self.why.most_common(3))
        return f"marker on {self.lit} of {self.n} frames" + (f", else: {why}" if why else "")

    def close(self) -> None:
        if self.log:
            self.log.close()

    def made(self):
        """(file, kind, why it ends early) after close, or None."""
        log = self.log
        return (log.path, "position_log", log.problem if log.ended else None) if log and log.rows else None

    @property
    def lost(self) -> str | None:
        """Why what was asked for is not there, or not under its name."""
        return self.log.problem if self.log else None


class G2GView:
    """`app --g2g`: a G2GResponder and the list of the presses it answered. They get into the file `log` at the end.
    Until then `unfinished(log)` holds them: it is replaced as a whole after every press, so a killed program or a full
    disk loses the last press at most. It goes when the log is complete, and says of itself that it is none. Key n
    counts from 1 again; what was before it stays in both files as "before_n", which no evaluation reads: somebody who
    presses it after the film and not before has not lost the presses of that film."""
    keys = "r learn the dark level again (LED off, no hand near it)  n count from 1 again (before the film)"
    slow = "The film shows this delay too. Close other programs"

    def __init__(self, led_roi, log=None):
        self.r = G2GResponder(led_roi, barcode=True)
        self.log = log
        self.presses: list[dict] = []
        self.before_n: list[list[dict]] = []
        self._now = None
        self._new, self._held = False, None                   # something to keep? how many presses the checkpoint has
        self._over = False                                    # n was pressed in the middle of this press
        self.problem = self.lost = None                       # with the last checkpoint, with the log

    def check(self, t, frame) -> None:
        """ValueError if the region is not inside such a picture."""
        G2GResponder(self.r.led_roi).render(t, frame)

    def step(self, t, frame) -> np.ndarray:
        out = self.r.render(t, frame)
        self._over &= bool(self.r.led_on)                     # a picture that cannot be judged ends a press too
        if self.r.led_on and not self._over:
            if self._now is None:
                self._now = {"t": t, "frame": self.r.counter, "first": self.r.reason, "later": None, "counts": True}
            p = self._now
            p["lit_s"] = t - p["t"]
            p["later"] = self.r.reason or p["later"]
            p["counts"] &= DO_NOT_COUNT not in (self.r.reason or "")
        elif self._now is not None:
            self._end()
        return out

    def shown(self, t, waited_s) -> None:
        """The disk only now, with the picture out: the LED has just gone off, and the next press is 0.3 s away."""
        if not (self.log and self._new):
            return
        self._new, said, part, start = False, [], unfinished(self.log), clock()
        try:
            if self._held is None:
                evidence.refuse_taken(part)
            evidence.checkpoint(part, evidence.to_json({"unfinished": True, **self._all()}))
            self._held = self._count()
        except (OSError, ValueError) as e:
            said.append(f"WARNING: the last press is not in {part.name}: {e}")
        if (took := clock() - start) > SLOW_DISK_S:
            said.append(f"WARNING: the disk needed {1000 * took:.0f} ms for a press, so the answer to the next one "
                        "may be late: film again with --log on the disk of this computer")
            print(said[-1])
        self.problem = ". ".join(said) or None

    def _all(self) -> dict:
        return {"presses": self.presses, **({"before_n": self.before_n} if self.before_n else {})}

    def _count(self) -> int:
        return len(self.presses) + sum(map(len, self.before_n))

    def _end(self) -> None:
        p, self._now, self._new = self._now, None, True
        self.presses.append(p)
        note = "ok" if not (p["first"] or p["later"]) else ("" if p["counts"] else "NOT COUNTED: ") + (
            p["later"] if not p["counts"] or not p["first"] else p["first"])
        print(f"press {len(self.presses)} at {p['t'] - self.presses[0]['t']:.2f} s (camera frame {p['frame']}): "
              + self._words(note))

    @staticmethod
    def _words(reason: str) -> str:
        """The responder's text for somebody at the keyboard."""
        return reason.replace("relearn()", "press r")

    def key(self, k: str) -> None:
        if k == "r":
            self.r.relearn()
        elif k == "n":
            if self._now is not None:
                self._end()
                self._over = True                             # it belongs to those before, and is not one more
            if self.presses:
                self.before_n.append(self.presses)
                print(f"counting from 1 again: the {len(self.presses)} presses until now " + (
                    "stay in the file as \"before_n\", and `g2g` does not use them" if self.log else "do not count"))
            self.presses, self._new = [], self._held is not None

    def lines(self) -> list[str]:
        r, why = self.r, self._words(self.r.reason or "")
        out = sum(not p["counts"] for p in self.presses)
        text = [f"latency test: {len(self.presses)} presses, {out} not counted | no tracker runs"]
        text += [self.problem] if self.problem else []
        if r.led_on is None:                                  # this frame could not be judged: why
            return text + [f"not ready: {why}"]
        now = "the LED is on" if r.led_on else "ready for a press" if r.state == "ready" else "wait"
        return text + [now] + ([f"{'this' if r.led_on else 'last'} press: {why}"] if why else [])

    def draw(self, picture) -> None:
        x, y, w, h = self.r.led_roi
        cv2.rectangle(picture, (x - 1, y - 1), (x + w, y + h), (0, 255, 0) if self.r.led_on else (0, 200, 255), 1)

    def summary(self) -> str:
        n, out = len(self.presses), [i + 1 for i, p in enumerate(self.presses) if not p["counts"]]
        s = f"{n} presses answered" + (f" since the last n, {self._count() - n} before it" if self.before_n else "") + (
            f", not to be counted: {', '.join(map(str, out))}" if out else "")
        if len(out) > LEFT_OUT_WARN * n:
            s += ". Too many: move the button so that no finger comes near the LED, or the patch away from it"
        return s + " | no tracker runs in this mode: its time per frame is not in this latency"

    def close(self) -> None:
        if self._now is not None:
            self._end()
        if not self.log:
            return
        if self._count():
            self.lost = f"{self.log} was not written"         # Ctrl-C while it is: then it says where the presses are
            self.lost = save(self.log, self._all())
        else:                                                 # a file would be in the way of the same command
            print(f"no press was answered: nothing is written to {self.log}")
        if self._held is not None and self.lost:
            print(f"{unfinished(self.log)} holds {self._held} of the {self._count()} presses")
        elif self._held is not None:
            try:
                evidence.forget(unfinished(self.log))
            except OSError:                                   # it says of itself that it is no log
                pass
        if self.before_n and not self.presses:
            print("WARNING: no press came after the last n, so this log fits no film: n belongs before the film")
        elif self.presses and not self.lost:
            print("give it to `g2g --video` with --log")

    def made(self):
        return (self.log, "presses", None) if self.log and self._count() and not self.lost else None


class LoopTimes:
    """How long this program worked on each picture, ms: "all", and the stages of the ProjectorRenderer. NOT the
    latency: the camera, the operating system and the projector take time as well, and only the film (`g2g --video`)
    has it all. Every picture of a long session counts, in little memory: what is kept is how often each time was
    there, to 3 digits."""

    def __init__(self):
        self.pictures, self.not_used, self.slow = 0, 0, False
        self._often: defaultdict = defaultdict(Counter)

    def add(self, what: str, ms: float) -> None:
        self._often[what][float(f"{ms:.3g}")] += 1

    def _spread(self, what: str) -> dict:
        v, n = np.array(sorted(self._often[what].items())).T
        p50, p95 = v[np.searchsorted(np.cumsum(n), np.array([0.5, 0.95]) * n.sum())]
        return {"median": float(p50), "p95": float(p95), "max": float(v[-1])}

    def data(self) -> dict | None:
        """For the manifest of a log."""
        if not self.pictures:
            return None
        out = {"pictures": self.pictures, "ms": {k: self._spread(k) for k in self._often if k != BETWEEN},
               "slower_than_the_camera": self.slow, "not_used_too_soon_after_the_last": self.not_used,
               "ms_between_pictures": None, "gaps_over_1.5_pictures": None}
        if self._often[BETWEEN]:
            out["ms_between_pictures"] = usual = self._spread(BETWEEN)
            out["gaps_over_1.5_pictures"] = sum(
                often for ms, often in self._often[BETWEEN].items() if ms > 1.5 * usual["median"])
        return out

    def line(self) -> str:
        """The same for the user, without what the line before it says."""
        d = self.data()
        text = [f"{k} {v['median']:.1f}/{v['p95']:.1f}/{v['max']:.1f}" for k, v in d["ms"].items() if k != "all"]
        text = [f"of that, ms p50/p95/max: {', '.join(text)}"] if text else []
        if (gaps := d["gaps_over_1.5_pictures"]) is not None:
            text.append(f"{gaps or 'no'} gaps longer than 1.5 pictures ({1.5 * d['ms_between_pictures']['median']:.0f} ms)"
                        + (": pictures came late or were lost, which of the two is not known here" if gaps else ""))
        if self.not_used:
            text.append(f"{self.not_used} pictures not used: they came too soon after the one before, out of a buffer")
        return " | ".join(text)


def session(frames, view, headless: bool, max_frames=None, live: bool = True, rated_fps: float = 0.0,
            times: LoopTimes | None = None):
    """One projector frame per camera frame until q, a closed window, the end of the source or `max_frames`. Returns
    the timing, and why it ended too early (or None). rated_fps: what the camera says it delivers; if that is no
    sensible number, the 60 it was asked for. times: gets the times of every picture, also if this is broken off."""
    rated_fps = rated_fps if 5 <= rated_fps <= 240 else 60.0
    times = times or LoopTimes()
    seen, n, quit_, windows, before = {}, 0, False, set(), None
    idle, done, slow = deque(maxlen=120), None, False         # waiting times for the camera's next picture
    for t, frame in app.watched(frames, seen):
        waited = t - done if live and done is not None else None      # a recorded clip has times of its own
        if waited is not None:
            idle.append(waited)
        start = t if live else clock()
        out = view.step(t, frame)
        gone = None if headless else closed(windows)
        if not headless and not gone:
            cv2.imshow(PROJECTOR, out)
            key = cv2.waitKey(1)
            gone = closed(windows)
        took = (clock() - start) * 1000
        view.shown(t, waited)                                 # the picture is out: a slow disk cannot hold it back
        n += 1
        times.pictures = n
        times.add("all", took)
        r = getattr(view, "r", None)
        times.not_used += getattr(r, "status", "") == "no frame"
        for stage, ms in getattr(r, "stage_ms", {}).items():
            times.add(stage, ms)
        if live and before is not None:
            times.add(BETWEEN, 1000 * (t - before))
        before = t
        if live and not slow and n % idle.maxlen == 1 and n > 1:
            rate = (idle.maxlen - 1) / max(seen["t"][-1] - seen["t"][-idle.maxlen], 1e-9)
            slow = times.slow = bool(np.median(idle) < NO_WAIT / rated_fps and rate < RATE_KEPT * rated_fps)
            if slow:
                print("WARNING: this computer is slower than the camera: the next picture is already waiting when one "
                      f"is done, so they are old when they are used. {view.slow}")
        if gone:
            print(f"the window \"{gone}\" was closed")
            quit_ = True
        elif not headless:
            k = chr(key & 0xFF).lower() if key >= 0 else ""
            quit_ = k in ("q", "\x1b")
            view.key(k)
            if n % PREVIEW_EVERY == 0:
                picture = frame.copy()
                view.draw(picture)
                text, width = [*view.lines(), app.camera_line(seen), "q/Esc quit  " + view.keys], frame.shape[1] // 10
                app.draw_hud(picture, [s for line in text for s in textwrap.wrap(line, max(40, width))])
                cv2.imshow(LAPTOP, picture)
        if quit_ or n == max_frames:
            break
        done = clock()
    if not n:
        raise Refused("no frame from the camera")
    early = f"the camera stopped after {n} frames" if live and not quit_ and n != max_frames else None
    what = "software" if headless else "camera frame -> projector window"
    ms = times.data()["ms"]["all"]
    return (f"{n} frames | {what} ms p50 {ms['median']:.1f} p95 {ms['p95']:.1f} max {ms['max']:.1f}, NOT the latency "
            "(g2g --video measures that) | " + app.camera_line(seen)
            + (" | this computer was slower than the camera" if slow else "")), early


def say_for_compare(log) -> None:
    """The last line of `app --projector`: is this log any good for `compare`? The log and its manifest are finished, the
    projector is free, and why the session ended is said. Whatever goes wrong here, or Ctrl-C, costs only this line."""
    try:
        from livewall.compare import beforehand               # it needs this module
        print(beforehand.line(log))
    except (Exception, KeyboardInterrupt) as e:
        print(f"for compare: this log was not checked: {type(e).__name__}: {e}")


def app_main(a, lesson=None) -> int:
    """`app --projector FILE` and `app --g2g`. lesson: the Visit of a lesson, whose trial this is. The lesson has the
    projector already, before and after the throw too. Nothing else differs."""
    finished = []                                             # the log, for the line after everything else

    def run():
        live, visit = a.video is None, lesson or Visit(a.run)
        settings = {"webcam": a.webcam, "video": a.video and Path(a.video).name, "display": a.display,
                    "display_pos": a.display_pos, "asked_size": [a.width, a.height]}
        room_file = (visit.made("room") or [None])[-1]
        if a.projector:
            a.projector = room_file = visit.room("--projector", a.projector if isinstance(a.projector, str) else None)
            if a.tracker not in REGISTRY:
                raise ValueError(f"unknown tracker {a.tracker!r}; known: {', '.join(sorted(REGISTRY))}")
            ms = 1000 * MOTION_TO_PHOTON_S if a.motion_to_photon_ms is None else a.motion_to_photon_ms
            if not DELAY_MS[0] <= ms < DELAY_MS[1]:
                raise ValueError(f"--motion-to-photon-ms {ms:g}: it is in milliseconds, at least {DELAY_MS[0]} and "
                                 f"less than {DELAY_MS[1]}")
            room = read_room(a.projector)
            made = room.get("made", "at an unknown time")
            if live:
                a.webcam = room["webcam"] if a.webcam is None else a.webcam
            other = live and a.webcam != room["webcam"]
            source = "assumed" if a.motion_to_photon_ms is None else "given"
            path = visit.name(a.log_positions, "positions", ".csv")
            log = None if path is None else PositionLog(
                path, ms, source,
                f"{Path(a.projector).name} made {made}" + f"; webcam {a.webcam} not {room['webcam']}" * other)
            settings.update(webcam=a.webcam, motion_to_photon_ms=ms, motion_to_photon_source=source, tracker=a.tracker,
                            calibration_manifest=origin(a.projector)[0])
            try:
                view = ProjectorView(room, ms / 1000, a.tracker, log)
            except ValueError as e:
                raise ValueError(f"{a.projector}: {e}") from e
            print(f"calibration {a.projector}, made {made} with webcam {room['webcam']}"
                  + (f" | now webcam {a.webcam}" if live else ""))
            if other:
                print(OTHER_WEBCAM.format(a.webcam))
            if not (a.width or a.height):
                a.width, a.height = view.size
            if a.motion_to_photon_ms is None:
                print("WARNING: measure the delay from the camera to the wall first (`app --g2g`, then "
                      f"`g2g --video`) and give its median as --motion-to-photon-ms. Now {ms:g} ms is assumed. An "
                      "error of 10 ms puts the marker 3 cm off a ball at 3 m/s")
            print(f"motion-to-photon {ms:g} ms", *a.notes, sep="\n- ")
        else:
            a.log = visit.name(a.log, "presses")
            if a.log and os.path.lexists(left := unfinished(a.log)):
                raise ValueError(f"{left} is left from a session that did not end, and is not overwritten. `g2g "
                                 "--video` can read it with --log if you have the film. Else move it away, or give "
                                 "--log another name")
            view = G2GView(a.led_roi, a.log) if a.led_roi else None
            if view is None and a.headless:
                raise ValueError("--headless needs --led-roi x,y,w,h: nothing can be drawn")
        used = room_file and evidence.describe(room_file)     # the calibration as it is now, before the session
        if not a.headless:
            open_windows(a)
        cap, live, frames = open_source(a)
        seen, ended, times = {}, "the session was broken off", LoopTimes()
        try:
            if view is None:
                picture = None
                for _, picture in zip(range(30), (f for _, f in frames)):       # the exposure settles
                    pass
                if picture is None:
                    raise Refused("no frame from the camera")
                view = G2GView(draw_region(picture, "round the LED (on or off, no hand near it)",
                                           "and switch the LED off before you press Enter"), a.log)
            if a.g2g:
                print("no tracker runs in this mode. LED off and hands away until it says \"ready for a press\"; then "
                      "press at uneven intervals, 0.5 s apart or more")
                if max(view.r.led_roi[2:]) > MAX_ROI_SIDE:
                    print(f"WARNING: the LED region is wider than {MAX_ROI_SIDE} px: draw it closer round the LED")
            try:
                if (first := next(frames, None)) is None:
                    raise Refused("no frame from the camera")
                view.check(*first)
                visit.begin()
                timing, early = session(app.watched(chain([first], frames), seen), view, a.headless,
                                        a.max_frames or (300 if a.headless else None), live, cap.get(cv2.CAP_PROP_FPS),
                                        times)
                ended = early
            finally:
                view.close()
        finally:
            cap.release()
            if view and (made := view.made()):
                path, kind, problem = made
                if a.g2g:
                    settings["led_roi"] = view.r.led_roi
                visit.record(path, kind, problem or ended, calibration=used, settings={
                    **settings, "picture": seen.get("size"), "camera": app.camera_line(seen),
                    "loop_software_only_not_the_latency": times.data()})
        print(f"{timing} | {view.summary()} | no video kept\n{times.line()}")
        if a.projector and live and not lesson and view.made():
            finished.append(view.log.path)
        if early or view.lost:
            raise Refused("; ".join(filter(None, (early, view.lost))))
    code = _exit("app", run, projector=None if a.headless or lesson else "app --g2g" if a.g2g else "app --projector",
                 new=a.run == "new")
    for log in finished:
        say_for_compare(log)
    return code


# ---------------------------------------------------------------- g2g --video
def log_shift(log: dict, film_t) -> tuple[float, str | None]:
    """The film's clock minus the log's, and why the log cannot be used. The shift with the smallest mean distance from
    a press in the log to the nearest one in the film (times film_t). People press in a rhythm, so a shift by whole
    presses fits almost as well: refused unless every other shift is clearly worse."""
    lit = [p for p in log["presses"] if np.isfinite(p["t"])]
    film_t, t = np.asarray(film_t, float), np.array([p["t"] for p in lit], float)
    if len(lit) < 3 or len(film_t) < 3:
        return np.nan, "fewer than 3 presses to compare"
    shifts = (film_t[:, None] - t).ravel()
    off = np.abs(film_t[None, :, None] - t - shifts[:, None, None]).min(1)              # shift x press in the log
    cost = np.minimum(off, LOG_TOL_S).mean(1)
    best = int(np.argmin(cost))
    found = int((off[best] < LOG_TOL_S).sum())
    if found < LOG_MIN_SHARE * len(t):
        return np.nan, f"only {found} of its {len(t)} presses are found in the film"
    if cost[np.abs(shifts - shifts[best]) > 2 * LOG_TOL_S].min(initial=np.inf) < max(2 * cost[best], LOG_MIN_COST_S):
        return np.nan, EVENLY
    return float(shifts[best]), None


def _same_press(p: dict, x: float) -> bool:
    """Is the film's press at x, on the log's clock, the log's press p? A finger lights the wall before the LED does."""
    return p["t"] - LOG_TOL_S <= x <= p["t"] + p["lit_s"]


def left_out(log: dict, film_t) -> tuple[list[int], str | None]:
    """Indices of the film's presses (times film_t) that the app marked DO_NOT_COUNT, and why the log cannot be used."""
    shift, why = log_shift(log, film_t)
    return [j for j, t in enumerate(film_t) if any(not p["counts"] and _same_press(p, t - shift)
                                                   for p in log["presses"])], why


def without_partner(log: dict, film_t, latency_ms=None) -> tuple[list[int], list[float]]:
    """What one of the two saw and the other did not: indices of the film's presses that are not in the log, and the
    times in the film of the log's presses that are not in it. Presses that the app saw before the first one of the film
    or after the last one are normal. ([], []) if the log cannot be used.
    One press can be left over on both sides: the camera skipped pictures and the app saw it late, or it was so short
    that one picture has it. It is no contradiction if no other press lies between the two and the app saw it before
    the wall answered (latency_ms; without one, within a second). One that the app marked is never explained away."""
    shift, why = log_shift(log, film_t)
    if why:
        return [], []
    x, logged = [t - shift for t in film_t], sorted(log["presses"], key=lambda p: p["t"])
    unlogged = [j for j, v in enumerate(x) if not any(_same_press(p, v) for p in logged)]
    unfilmed = [p for p in logged if not any(_same_press(p, v) for v in x)]
    for j in list(unlogged):                                  # both left over, and next to each other: one press
        p, ms = next((p for p in logged if p["t"] > x[j] - LOG_TOL_S), None), latency_ms[j] if latency_ms else None
        answered = 1.0 if ms is None else ms / 1000
        if (p in unfilmed and p["counts"] and not any(min(x[j], p["t"]) < v < max(x[j], p["t"]) for v in x)
                and p["t"] - x[j] < answered + LOG_TOL_S):
            unlogged.remove(j)
            unfilmed.remove(p)
    return unlogged, [p["t"] + shift for p in unfilmed if min(x) < p["t"] < max(x)]


def latency_verdict(res: dict, made: int | None = None, log: dict | None = None, no_log: str | None = None) -> dict:
    """What the film is worth (module docstring), from analyze_video's result, the presses really made and the app's
    log. Plain data, ready for JSON: a number that JSON cannot hold is a word (evidence.tagged), None is not known.
    no_log: why there is none, if not because it was not given (log_of).
    `reasons`: all that keeps it from being complete, each {"code", "retake": only a new film helps, "text"}. `refused`
    counts all presses without a latency, `silent` those of them that the wall never answered. `met` stays None unless
    the measurement is complete."""
    s, clock, reasons = res["summary"], res["clock"] or {}, []
    rows = sorted([(e["t_event_s"], e["latency_ms"], None) for e in res["events"]]
                  + [(e["t_event_s"], None, e["reason"]) for e in res["refused"]], key=lambda r: r[0])
    film_t = [r[0] for r in rows]
    skip, why = left_out(log, film_t) if log is not None else ([], None)
    unlogged, unfilmed = ([], []) if log is None else without_partner(log, film_t, [r[1] for r in rows])
    counted = [r for j, r in enumerate(rows) if j not in skip]
    ms = np.array([r[1] for r in counted if r[1] is not None])
    silent, shown, refused = sum(r[2] == "no_response" for r in counted), s["n_presses"], bool(res["reason"])

    def because(code, text, retake=False):                    # a refused film cannot say what a new one would show
        reasons.append({"code": code, "retake": retake and not refused, "text": text})

    if refused:
        hint = {"capture_rate_unknown": ". The file does not say how fast it was filmed: give the phone's rate, for "
                "example --capture-fps 240", "led_never_lights_up": ". Is the LED region right?"}
        because(res["reason"], f"{res['reason']}: no latency can be told from this film" + hint.get(res["reason"], ""))
    looked = bool(rows) or not refused                        # else it was refused before anybody looked for presses
    if made is None:
        because("press_count_missing", "--presses N (how many were really made) was not given: whether the film "
                "misses some is not known")
    elif looked and made != shown:
        because("press_count_mismatch", f"{made} presses were made, the film shows {shown}")
    if looked and min(shown, shown if made is None else made) < MIN_PRESSES:
        because("too_few_presses", f"at least {MIN_PRESSES} presses are needed, made and seen in the film", True)
    if looked and not (clock.get("capture_fps") and clock.get("source")):
        because("clock_unknown", "how fast the film was made is not known")
    elif looked and not clock.get("confirmed"):
        because("clock_not_confirmed", "the film's clock is not confirmed: check the rate set on the phone")
    if log is None and (looked or not no_log):
        unknown = "whether the app said not to count some presses is not known"
        because("no_log_fits" if no_log else "log_missing",
                f"{unknown}: {no_log}" if no_log else f"--log was not given: {unknown}")
    if why and looked:
        because("log_ambiguous" if why == EVENLY else "log_does_not_fit",
                f"the log does not fit this film ({why}{_before(log)}): nothing was left out", why == EVENLY)
    if unlogged:
        because("presses_not_in_log", f"the log does not know {len(unlogged)} presses of the film (press "
                f"{_some(j + 1 for j in unlogged)}): whether the app said not to count them is not known. Was the app "
                "started, or n pressed, after the film had begun?")
    if unfilmed:
        at = _some(f"{t - film_t[0]:.2f}" for t in unfilmed)
        because("log_press_not_in_film", f"the log has {len(unfilmed)} presses that the film does not show, between "
                f"presses that it does show (at {at} s): did a hand hide the LED, or did the app take something else "
                "for a press?")
    if log and log.get("unfinished"):
        because("log_unfinished", "the log is what a session kept that did not end: its last press may be missing")
    if log and log.get("changed"):
        because("log_changed", "the log is not the file that the app wrote, or its manifest cannot be read")
    if len(skip) > LEFT_OUT_WARN * len(rows):
        because("too_many_left_out", f"too many presses left out, {len(skip)} of {len(rows)}: move the button or "
                "the patch and measure again", True)
    if silent:
        because("silent_presses", f"{silent} presses got no answer from the wall")
    if other := len(counted) - len(ms) - silent:
        because("refused_presses", f"{other} presses could not be timed, each has its reason above")
    if not len(ms) and not refused:
        because("nothing_timed", "no press was timed. Are the two regions right, and not swapped?")
    if len(ms) < 2 and not refused:
        because("no_sd", "fewer than 2 presses were timed: there is no SD")
    for w in s["may_be_too_good"]:
        because("may_be_too_good", w)
    status = ("refused" if refused else "retake" if any(r["retake"] for r in reasons)
              else "open" if reasons else "complete")
    num = dict.fromkeys(("median", "p95", "sd", "max", "p95_silent_as_infinite"))
    if len(ms):
        num.update(median=np.median(ms), p95=np.percentile(ms, 95, method="higher"), max=ms.max(),
                   sd=ms.std(ddof=1) if len(ms) > 1 else None,
                   p95_silent_as_infinite=np.percentile(np.r_[ms, np.full(silent, np.inf)], 95, method="higher"))
    return evidence.tagged({
        "format": "livewall.latency", "version": 1, "status": status, "reasons": reasons,
        "targets": {k: {"what": what, "ms": num[what], "limit_ms": limit,
                        "met": num[what] <= limit if status == "complete" else None}
                    for k, (what, limit) in TARGETS.items()},
        "latency_ms": num,
        "presses": {"made": made, "shown": shown, "left_out": len(skip), "timed": len(ms),
                    "refused": len(counted) - len(ms), "silent": silent},
        "log": None if log is None else {"presses": len(log["presses"]), "problem": why,
                                         "unfinished": bool(log.get("unfinished")),
                                         "not_to_count": sum(not p["counts"] for p in log["presses"]),
                                         "film_presses_not_in_it": [j + 1 for j in unlogged],
                                         "not_in_the_film_s": unfilmed},
        "clock": res["clock"], **{k: res.get(k) for k in ("transfer", "exposure_drift", "rolling_shutter_ms_max",
                                                          "unmatched_wall_rises", "warnings")},
        "each": [{"film_s": t, "latency_ms": m, "reason": r, "left_out": j in skip}
                 for j, (t, m, r) in enumerate(rows)]})


def _some(x) -> str:
    x = [str(v) for v in x]
    return ", ".join(x[:10]) + (", ..." if len(x) > 10 else "")


def latency_lines(v: dict) -> list[str]:
    """A latency_verdict for the owner. Nothing is decided here."""
    clock, each, n, ms = v["clock"] or {}, v["each"], v["presses"], v["latency_ms"]

    def text(x, unit="", unknown="?"):
        return unknown if x is None else x if isinstance(x, str) else f"{x:.1f}{unit}"
    out = [f"clock: {text(clock.get('capture_fps'))} fps ({clock.get('source') or 'not known'}), wall on a "
           f"{text(clock.get('refresh_hz'))} Hz grid, " + ("confirmed" if clock.get("confirmed") else "NOT confirmed")]
    out += [f"press {j + 1} at {p['film_s'] - each[0]['film_s']:.2f} s: "
            + (p["reason"] or text(p["latency_ms"], " ms"))
            + ("  left out: the app said " + DO_NOT_COUNT if p["left_out"] else "") for j, p in enumerate(each)]
    out.append(f"{n['shown']} presses in the film: {n['timed']} timed, {n['refused']} refused, "
               f"{n['left_out']} left out")
    if n["timed"]:
        out += [f"latency ms: median {text(ms['median'])}, p95 {text(ms['p95'])} (AC-6.2), SD "
                f"{text(ms['sd'], unknown='none')} (AC-6.3), max {text(ms['max'])}",
                f"p95 with the {n['silent']} unanswered presses as infinitely late: "
                + text(ms["p95_silent_as_infinite"], " ms")]
    out += {"complete": ["COMPLETE: nothing is open in this measurement"], "refused": [],
            "open": ["NOT A GATE RESULT YET:"], "retake": ["NOT A GATE RESULT, FILM AGAIN:"]}[v["status"]]
    out += [f"{k}: {t['what']} {t['ms']:.2f} ms, at most {t['limit_ms']:g} ms: " + (
            "met" if t["met"] else "MISSED. This is a result about the equipment, no reason to film again")
            for k, t in v["targets"].items() if t["met"] is not None]
    out += [("REFUSED: " if v["status"] == "refused" and not i else
             "MAY BE TOO GOOD: " if r["code"] == "may_be_too_good" else
             "- film again: " if r["retake"] else "- ") + r["text"] for i, r in enumerate(v["reasons"])]
    said = {r["text"] for r in v["reasons"]}
    return out + [f"warning: {w}" for w in v["warnings"] if w not in said] + [
        "measured in latency-test mode: no tracker ran, its time per frame comes on top"]


def film_line(v: dict, saved=None, lost: str | None = None) -> str:
    """May the film go? Only somebody who has looked at it all can say so. saved: the file that holds the verdict. lost:
    what went wrong with it."""
    if v["status"] != "complete":
        return "keep the film: this measurement is not complete"
    if saved is None:
        return "keep the film: " + ("the result is not in the file you asked for, see above" if lost else
                                    "this result is in no file (--out FILE)")
    return f"the film may be deleted after somebody has reviewed this result, if {saved} is kept"


def lit_picture(path) -> np.ndarray:
    """What the start of the film shows with LED and wall patch lit, to draw on: the brightest value of every pixel.
    In a single frame one of them is usually dark. Refused if nothing lights up: that would be drawn blindly."""
    cap = cv2.VideoCapture(str(path))
    try:
        ok, first = cap.read()
        if not ok:
            raise ValueError(f"cannot read {path}")
        high, low = first, first
        for i in range(1, LIT_FRAMES):
            if not cap.grab():
                break
            if i % LIT_STEP == 0:
                ok, frame = cap.retrieve()
                if ok and frame.shape == first.shape:
                    high, low = cv2.max(high, frame), cv2.min(low, frame)
    finally:
        cap.release()
    rise = cv2.blur(cv2.subtract(high, low), (5, 5)).max()    # low, not the first frame: it may show a press already
    if rise < LIT_RISE:
        raise Refused("no press was found in the first seconds of the film: nothing in it lights up there. Film again "
                      "with a press in the first 3 seconds, or give both regions with --led-roi and --wall-roi")
    return high


def _before(log: dict) -> str:
    n = sum(map(len, log.get("before_n", [])))
    return f"; {n} presses from before the key n are in it and are not used" if n else ""


def log_of(logs: dict, film_t) -> tuple[Path | None, str | None]:
    """The one of a visit's logs, {path: content}, that belongs to a film with presses at film_t, by their times; or
    None and why not. It must also know LOG_MIN_SHARE of the film's presses: the three of a trial fit three of fifty by
    chance."""
    if not logs:
        return None, None
    if not len(film_t):
        return None, "the film shows no press, so nothing tells which log of this visit belongs to it"
    why = {}
    for path, log in logs.items():
        why[path], known = log_shift(log, film_t)[1], len(film_t) - len(without_partner(log, film_t)[0])
        if not why[path] and known < LOG_MIN_SHARE * len(film_t):
            why[path] = f"it knows only {known} of the {len(film_t)} presses of the film"
    fits = [path for path, w in why.items() if not w]
    if len(fits) == 1:
        return fits[0], None
    if fits:
        return None, (f"{len(fits)} logs of this visit fit this film ({', '.join(p.name for p in fits)}). Give the "
                      "right one with --log")
    return None, ("no log of this visit fits this film, " + ", ".join(
        f"{p.name} ({w}{_before(logs[p])})" for p, w in why.items())
        + ". Give the right one with --log, or the folder of another visit with --run")


def g2g_main(a) -> int:
    def run():
        if not Path(a.video).is_file():
            raise ValueError(f"there is no file {a.video}")
        visit = Visit(a.run)
        a.out, logs = visit.name(a.out, "latency"), {}
        for path in [a.log] if a.log else visit.made("presses"):
            try:
                logs[path] = json.loads(Path(path).read_text())
                [(p["t"] + p["lit_s"], p["counts"]) for p in logs[path]["presses"]], _before(logs[path])
            except (OSError, ValueError, TypeError, KeyError) as e:
                raise ValueError(f"cannot read the log {path}: {e!r}") from e
        rois = {"LED": a.led_roi, "wall patch": a.wall_roi}
        if None in rois.values():
            app.open_window(LAPTOP, instead="give --led-roi and --wall-roi")
            print("looking for the lit patch (up to half a minute) ...")
            picture = lit_picture(a.video)
            rois = {k: v or draw_region(picture, where) for (k, v), where in
                    zip(rois.items(), ("round the LED", "inside the lit wall patch"))}
        visit.begin()
        made = a.presses
        if made is None and sys.stdin is not None and sys.stdin.isatty():
            reply = input("How many times did you press the button while filming? (Enter: I do not know) ").strip()
            made = int(reply) if reply.isdigit() else None
        film = None if a.out is None else evidence.describe(a.video)
        res = video.analyze_video(str(a.video), rois["LED"], rois["wall patch"], capture_fps=a.capture_fps,
                                  exposure_s=None if a.exposure_ms is None else a.exposure_ms / 1000,
                                  transfer=a.transfer, display_hz=a.display_hz)
        path, no_log = (a.log, None) if a.log else log_of(
            logs, [e["t_event_s"] for e in res["events"] + res["refused"]])
        if path:
            print(f"log: {path}")
        state, made_with = origin(path) if path else (None, {})
        v = latency_verdict(res, made, path and {**logs[path], "changed": state == "mismatch"}, no_log)
        fits = path and not (v["log"]["problem"] or v["log"]["film_presses_not_in_it"])
        print("\n".join(latency_lines(v)))
        used = {"led_roi": rois["LED"], "wall_roi": rois["wall patch"], "capture_fps": a.capture_fps,
                "exposure_ms": a.exposure_ms, "transfer": a.transfer, "display_hz": a.display_hz}
        lost = None if a.out is None else save(a.out, evidence.tagged(
            {**v, "made_from": {"film": film, "log": path and evidence.describe(path), **used}}))
        if a.out is not None and not lost:
            visit.record(a.out, "latency", film=film, files={"log": path} if path else {},
                         calibration=made_with.get("calibration") if fits else None, log_manifest=state,
                         log_trial=made_with.get("trial"), log_fits_film=fits, verdict=v["status"],
                         settings={"presses": made, **used})
        print(film_line(v, None if lost else a.out, lost))
        if res["reason"] or lost:
            raise Refused(res["reason"] or lost)
    return _exit("g2g", run, new=a.run == "new")


@contextmanager
def keep_projector(command: str | None):
    """No other LiveWall command gets the projector during the block. projector_lock.Busy, a ValueError, if one has it.
    The lock is there for the measurement and must not cost one: if the lock itself fails, that is said and the work
    goes on. command: the name that others are told. None: nothing is shown there. Not to be used inside itself."""
    lock = command and projector_lock.hold(command)
    try:
        if lock:
            lock.__enter__()
    except projector_lock.Busy:
        raise
    except (ValueError, OSError) as e:
        lock = None
        print(f"WARNING: the projector is not kept for this command ({e}). It goes on. Another LiveWall command may "
              "have the projector already: look, and start none now")
    try:
        yield
    finally:
        if lock:
            with suppress(OSError):                           # the file could not be emptied, but it is unlocked
                lock.__exit__(None, None, None)


def _exit(cmd: str, run, projector: str | None = None, new: bool = False) -> int:
    """Run a command and give its exit code. projector: its name for others, if it shows something there. new: it was
    asked to begin a visit; without the projector it does not come as far as the names for one."""
    Visit.of_this_command = None
    if hasattr(sys.stdout, "reconfigure"):                    # a letter that the terminal does not know ends no session
        sys.stdout.reconfigure(errors="replace")
    try:
        with keep_projector(projector):
            try:
                run()
            finally:                                          # first dark, then free for the next one
                for name in (PROJECTOR, LAPTOP):
                    app._close_window(name)
        return 0
    except Refused as e:
        print(f"livewall {cmd}: refused: {e}", file=sys.stderr)
        code = 1
    except (ValueError, OSError, app.GuiUnavailable, cv2.error) as e:
        print(f"livewall {cmd}: {str(e).strip()}", file=sys.stderr)
        code = 2
    except KeyboardInterrupt as e:
        print(f"livewall {cmd}: interrupted" + (f": {e}" if str(e) else ""), file=sys.stderr)
        code = 130
    if (visit := Visit.of_this_command or new and Visit("new")) and (text := visit.not_begun()):
        print(text, file=sys.stderr)
    return code
