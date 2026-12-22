"""Commands of the projector session (docs/HARDWARE_RUNBOOK.md, SPEC §4.2). Agent-owned (system side).

    python -m livewall calibrate --webcam 0 --display 1 --out room.json
    python -m livewall app --projector room.json --display 1 --log-positions positions.csv
    python -m livewall app --g2g --led-roi x,y,w,h --display 1
    python -m livewall g2g --video phone.mp4 --led-roi x,y,w,h --wall-roi x,y,w,h

What can be checked (files, regions, screens, windows) is checked before the camera opens. Exit codes: 0 done,
1 refused or stopped with a reason, 2 cannot start. The projector window gets the projector frame of a camera
frame first; the laptop window (camera picture, status, keys) comes after it and only every PREVIEW_EVERY frames.

calibrate. projector.calibrate gives camera <- projector. The metres come from four tape marks, clicked in the
camera picture (or --marks-px), in the order MARKS; by default the corners of a 3 x 1.5 m rectangle. Wall
origin = the first mark, X right, Y up. Four points fix the wall mapping exactly: they leave no residual to
check it with. So the command prints the size the projected picture must have, to be measured with the tape.
The file is also a calibration for `app --calib` (app.read_calibration).

Presses (`app --g2g` and `g2g --video`). The camera cannot tell that a finger lit the wall before the LED did, but
G2GResponder notices afterwards and says DO_NOT_COUNT. Only such a press is left out of the latencies; a late
answer is real delay and stays in. `app --g2g --log FILE` writes when each press lit the wall and whether it
counts; `g2g --log FILE` finds the time shift between the two clocks that fits most presses and leaves out
the marked ones. A log that does not fit the film leaves nothing out, and the output says so.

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
than their time says, by up to some camera intervals. No status shows that, but waited_for_picture_ms is near 0. For a
comparison with a film leave out the rows in which it is empty or below half of the column's median. If that median is
below a quarter of the time between two pictures (4.2 ms at 60 fps, 8.3 ms at 30), the app has too little time left,
and nobody can tell: take a smaller picture and repeat. All this needs a driver that hands out a kept picture at once.
Check it on every new computer: after a deliberate hiccup some waits must be near 0. A gap in picture_time_s with a
long wait: the camera sent nothing, or the computer was stuck and this row is late. A picture sent twice gives two
rows with two times.
marker_time_s = picture_time_s + motion-to-photon is the moment the marker is for: compare marker_x_m with the ball at
that time, not with measured_x_m of the same row. A film has a clock of its own, so it needs one time offset, which
takes in the camera delay too.
The last three columns say what the numbers rest on. They are columns and no comment lines, commas inside a text become
";" and letters that are not ASCII "?", so pandas.read_csv(f) and numpy.genfromtxt(f, delimiter=",", names=True) need
no more than that. A spreadsheet with a decimal comma must import it as English numbers, or 1.2345 becomes 12345.

Not tested on hardware: the positions of the screens (Windows API, xrandr) and full screen on a second one. The
screens found are printed; --display-pos X,Y sets the position by hand.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from livewall import app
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
LOG_MIN_SHARE = 0.8          # ... if this share of the presses in the log is found in the film ...
LOG_MIN_COST_S = 0.012       # ... and a wrong pairing is off by more than camera frames alone explain (30 fps)
LIT_FRAMES, LIT_STEP = 1500, 5       # the picture to draw regions on: 6 s of a film at 240 fps
LIT_RISE = 30                # grey levels between lit and dark; noise of SD 3 gives 18 over 300 pictures
LEFT_OUT_WARN = 0.1          # more presses than this left out: the set-up is wrong, not the presses
LOG_COLUMNS = ("frame", "picture_time_s", "waited_for_picture_ms", "status", "measured_x_m", "measured_y_m",
               "marker_time_s", "marker_x_m", "marker_y_m", "no_marker_reason", "motion_to_photon_ms",
               "motion_to_photon_source", "calibration")

clock = time.perf_counter


class Refused(Exception):
    """The command ran and has no result; the text says why."""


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


def open_windows(a) -> None:
    """The laptop's window, and the projector's: black, full screen on the screen of --display or --display-pos."""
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
        raise RuntimeError("the camera stopped")
    return capture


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


def calibrate_main(a) -> int:
    def run():
        out = Path(a.out)
        check_writable(out)
        w, h = a.marks_m
        if not (w > 0 and h > 0):
            raise ValueError("--marks-m needs a width and a height in metres")
        if a.marks_px is not None and (why := marks_problem(np.reshape(a.marks_px, (4, 2)))):
            raise ValueError(why)
        open_windows(a)
        cap, _, frames = open_source(a)
        try:
            seen: dict = {}
            frames = app.watched(frames, seen)
            if a.marks_px is not None and (first := next(frames, None)):
                check_inside(np.reshape(a.marks_px, (4, 2)), first[1].shape[1::-1])
            capture = pattern_capture(frames, a.settle_ms / 1000)
            print("projecting 24 patterns: keep the camera still and stay out of the picture")
            report = calibrate_report(capture)
            print(app.camera_line(seen))
            slower = f"--settle-ms {500 if a.settle_ms < 500 else 2 * a.settle_ms:g}"
            if report.H_cam_from_proj is None:
                raise Refused(f"{report.reason}. Is the picture on the projector, the light dimmed and the whole "
                              "projected area in the camera's view? Did the camera move, or something shiny reflect? "
                              "Does the lens bend straight lines (wide angle)? Or did some pictures come late: try "
                              + slower)
            if report.n_lines_u < MIN_LINES[0] or report.n_lines_v < MIN_LINES[1]:
                raise Refused(f"only {report.n_lines_u} and {report.n_lines_v} of the projected lines were read, "
                              f"{MIN_LINES[0]} and {MIN_LINES[1]} are needed. Probably some pictures came late and "
                              f"still showed the pattern before: try {slower}. Or a part of the projected area is "
                              "covered or outside the camera's view")
            picture = capture(np.full((PROJ_H, PROJ_W), 255, np.uint8))
        finally:
            cap.release()
        if a.marks_px is None:
            print(f"click the 4 tape marks in the window \"{LAPTOP}\": " + ", ".join(MARKS))
        px = click_marks(picture) if a.marks_px is None else np.reshape(a.marks_px, (4, 2))
        room = make_room(report, (picture.shape[1], picture.shape[0]), [[0, 0], [w, 0], [w, h], [0, h]], px,
                         a.webcam)
        out.write_text(json.dumps(room, indent=1))
        pw, ph = projected_size(room)
        print(f"saved {out}\n"
              f"reprojection error {report.rms_proj_px:.2f} px (RMS, projector pixels; AC-6.1)\n"
              f"the marks were taken as the corners of a {w:g} x {h:g} m rectangle (other size: --marks-m W,H); "
              "x,y = 0,0 is the bottom left one\n"
              f"measure this with the tape: expected size of the projected picture {pw:.2f} x {ph:.2f} m")
        if not 1 / ASPECT_WARN < pw / ph / (PROJ_W / PROJ_H) < ASPECT_WARN:
            print("WARNING: that is far from 16:9. Are the marks really that far apart, and was each one hit?")
        print("the four marks fix the wall mapping exactly, so they cannot check it: for the registration error hold "
              "the ball at one or two other measured points, for example the middle of the rectangle")
    return _exit("calibrate", run)


# ---------------------------------------------------------------- app --projector, app --g2g
class PositionLog:
    """The file of --log-positions (module docstring). ValueError if it is there already or cannot be written. It is
    made with the first camera frame. A row is one write, without a buffer: a session that is killed keeps them all. A
    write that fails (disk full, USB stick gone) ends the log: `problem` says why, the projector goes on."""

    def __init__(self, path, motion_to_photon_ms: float, source: str, calibration: str):
        if os.path.lexists(path):
            raise ValueError(f"{path} is there already and is not overwritten: give --log-positions another name")
        check_writable(path)
        self.path, self.rows, self.problem = path, 0, None
        self._file, self._t0, self._mtp_s = None, 0.0, motion_to_photon_ms / 1000
        self._origin = f"{motion_to_photon_ms:g}", source, calibration

    def add(self, t: float, r, waited_s: float | None = None, note: str = "") -> None:
        """The row of the camera frame of time t, which the ProjectorRenderer r has just answered. waited_s: how long
        the app waited for it, None if that says nothing. note: what is not as in the calibration."""
        if self.problem:
            return
        try:
            head = ""
            if self._file is None:
                self._file, self._t0, head = open(self.path, "xb", buffering=0), t, ",".join(LOG_COLUMNS) + "\n"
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
            self.problem = f"WARNING: the position log {self.path} ends after {self.rows} rows: {e.strerror or e}"

    def close(self) -> None:
        try:
            if self._file is not None:
                self._file.close()
                if self.rows:
                    os.stat(self.path)                        # somebody may have moved it away
                else:                                         # empty: the same command would be refused the next time
                    os.unlink(self.path)
        except OSError as e:
            self.problem = self.problem or f"WARNING: the position log {self.path} may be lost: {e.strerror or e}"
        print(self.problem or (f"saved {self.path}: {self.rows} rows" if self.rows else
                               f"no picture came: {self.path} was not made"))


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

    def step(self, t, frame) -> np.ndarray:
        if (frame.shape[1], frame.shape[0]) != self.size:
            self._fit((frame.shape[1], frame.shape[0]))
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
                *([self.log.problem] if self.log and self.log.problem else [])]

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


class G2GView:
    """`app --g2g`: a G2GResponder and the list of the presses it answered."""
    keys = "r learn the dark level again (LED off, no hand near it)  n count from 1 again (when the film starts)"
    slow = "The film shows this delay too. Close other programs"

    def __init__(self, led_roi, log=None):
        self.r = G2GResponder(led_roi, barcode=True)
        self.log = log
        self.presses: list[dict] = []
        self._now = None

    def step(self, t, frame) -> np.ndarray:
        out = self.r.render(t, frame)
        if self.r.led_on:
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
        pass

    def _end(self) -> None:
        p, self._now = self._now, None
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
            self.presses, self._now = [], None

    def lines(self) -> list[str]:
        r, why = self.r, self._words(self.r.reason or "")
        out = sum(not p["counts"] for p in self.presses)
        text = [f"latency test: {len(self.presses)} presses, {out} not counted | no tracker runs"]
        if r.led_on is None:                                  # this frame could not be judged: why
            return text + [f"not ready: {why}"]
        now = "the LED is on" if r.led_on else "ready for a press" if r.state == "ready" else "wait"
        return text + [now] + ([f"{'this' if r.led_on else 'last'} press: {why}"] if why else [])

    def draw(self, picture) -> None:
        x, y, w, h = self.r.led_roi
        cv2.rectangle(picture, (x - 1, y - 1), (x + w, y + h), (0, 255, 0) if self.r.led_on else (0, 200, 255), 1)

    def summary(self) -> str:
        n, out = len(self.presses), [i + 1 for i, p in enumerate(self.presses) if not p["counts"]]
        s = f"{n} presses answered" + (f", not to be counted: {', '.join(map(str, out))}" if out else "")
        if len(out) > LEFT_OUT_WARN * n:
            s += ". Too many: move the button so that no finger comes near the LED, or the patch away from it"
        return s + " | no tracker runs in this mode: its time per frame is not in this latency"

    def close(self) -> None:
        if self._now is not None:
            self._end()
        if self.log and not self.presses:                     # the file may hold the presses of the film just made
            print(f"no press was answered: nothing is written to {self.log}")
        elif self.log:
            Path(self.log).write_text(json.dumps({"presses": self.presses}, indent=1))
            print(f"saved {self.log}: give it to `g2g --video` with --log")


def session(frames, view, headless: bool, max_frames=None, live: bool = True, rated_fps: float = 0.0):
    """One projector frame per camera frame until q, a closed window, the end of the source or `max_frames`. Returns
    the timing, and why it ended too early (or None). rated_fps: what the camera says it delivers; if that is no
    sensible number, the 60 it was asked for."""
    rated_fps = rated_fps if 5 <= rated_fps <= 240 else 60.0
    seen, ms, n, quit_, windows = {}, [], 0, False, set()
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
        ms.append((clock() - start) * 1000)
        view.shown(t, waited)                                 # the picture is out: a slow disk cannot hold it back
        n += 1
        if live and not slow and n % idle.maxlen == 1 and n > 1:
            rate = (idle.maxlen - 1) / max(seen["t"][-1] - seen["t"][-idle.maxlen], 1e-9)
            slow = np.median(idle) < NO_WAIT / rated_fps and rate < RATE_KEPT * rated_fps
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
    p50, p95 = np.percentile(ms, (50, 95))
    return (f"{n} frames | {what} ms p50 {p50:.1f} p95 {p95:.1f} | {app.camera_line(seen)}"
            + (" | this computer was slower than the camera" if slow else "")), early


def app_main(a) -> int:
    """`app --projector FILE` and `app --g2g`."""
    def run():
        live = a.video is None
        if a.projector:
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
            log = None if a.log_positions is None else PositionLog(
                a.log_positions, ms, "assumed" if a.motion_to_photon_ms is None else "given",
                f"{Path(a.projector).name} made {made}" + f"; webcam {a.webcam} not {room['webcam']}" * other)
            try:
                view = ProjectorView(room, ms / 1000, a.tracker, log)
            except ValueError as e:
                raise ValueError(f"{a.projector}: {e}") from e
            print(f"calibration {a.projector}, made {made} with webcam {room['webcam']}"
                  + (f" | now webcam {a.webcam}" if live else ""))
            if other:
                print(f"WARNING: webcam {a.webcam} is not the one of the calibration. That is right only if it is the "
                      "same camera with a new number, and it was not moved")
            if not (a.width or a.height):
                a.width, a.height = view.size
            if a.motion_to_photon_ms is None:
                print("WARNING: measure the delay from the camera to the wall first (`app --g2g`, then "
                      f"`g2g --video`) and give its median as --motion-to-photon-ms. Now {ms:g} ms is assumed. An "
                      "error of 10 ms puts the marker 3 cm off a ball at 3 m/s")
            print(f"motion-to-photon {ms:g} ms", *a.notes, sep="\n- ")
        else:
            if a.log:
                check_writable(a.log)
            view = G2GView(a.led_roi, a.log) if a.led_roi else None
            if view is None and a.headless:
                raise ValueError("--headless needs --led-roi x,y,w,h: nothing can be drawn")
        if not a.headless:
            open_windows(a)
        cap, live, frames = open_source(a)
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
                timing, early = session(frames, view, a.headless, a.max_frames or (300 if a.headless else None), live,
                                        cap.get(cv2.CAP_PROP_FPS))
            finally:
                view.close()
        finally:
            cap.release()
        print(f"{timing} | {view.summary()} | no video kept")
        if early:
            raise Refused(early)
    return _exit("app", run)


# ---------------------------------------------------------------- g2g --video
def left_out(log: dict, film_t) -> tuple[list[int], str | None]:
    """Indices of the film's presses (times film_t) that the app marked DO_NOT_COUNT, and why the log cannot be used.
    The two clocks differ by a shift: the one with the smallest mean distance from a press in the log to the nearest
    one in the film. People press in a rhythm, so a shift by whole presses fits almost as well: refused unless
    every other shift is clearly worse."""
    lit = [p for p in log["presses"] if np.isfinite(p["t"])]
    film_t, t = np.asarray(film_t, float), np.array([p["t"] for p in lit], float)
    if len(lit) < 3 or len(film_t) < 3:
        return [], "fewer than 3 presses to compare"
    shifts = (film_t[:, None] - t).ravel()
    off = np.abs(film_t[None, :, None] - t - shifts[:, None, None]).min(1)              # shift x press in the log
    cost = np.minimum(off, LOG_TOL_S).mean(1)
    best = int(np.argmin(cost))
    found = int((off[best] < LOG_TOL_S).sum())
    if found < LOG_MIN_SHARE * len(t):
        return [], f"only {found} of its {len(t)} presses are found in the film"
    if cost[np.abs(shifts - shifts[best]) > 2 * LOG_TOL_S].min(initial=np.inf) < max(2 * cost[best], LOG_MIN_COST_S):
        return [], "the presses are too evenly spaced to tell which is which: press at uneven intervals"
    return [j for j, x in enumerate(film_t - shifts[best]) for p in lit
            if not p["counts"] and p["t"] - LOG_TOL_S <= x <= p["t"] + p["lit_s"]], None


def latency_lines(res: dict, made: int | None = None, log: dict | None = None) -> list[str]:
    """The report of analyze_video's result, for the owner."""
    s, clock = res["summary"], res["clock"] or {}
    rows = sorted([(e["t_event_s"], e["latency_ms"], None) for e in res["events"]]
                  + [(e["t_event_s"], None, e["reason"]) for e in res["refused"]], key=lambda r: r[0])
    fps, hz = (f"{v:.1f}" if (v := clock.get(k)) else "?" for k in ("capture_fps", "refresh_hz"))
    out = [f"clock: {fps} fps ({clock.get('source') or 'not known'}), wall on a {hz} Hz grid, "
           + ("confirmed" if clock.get("confirmed") else "NOT confirmed")]
    skip, why = left_out(log, [r[0] for r in rows]) if log is not None else ([], None)
    for j, (t, ms, reason) in enumerate(rows):
        out.append(f"press {j + 1} at {t - rows[0][0]:.2f} s: " + (f"{ms:.1f} ms" if ms is not None else reason)
                   + ("  left out: the app said " + DO_NOT_COUNT if j in skip else ""))
    counted = [r for j, r in enumerate(rows) if j not in skip]
    ms = np.array([r[1] for r in counted if r[1] is not None])
    silent = sum(r[2] == "no_response" for r in counted)
    out.append(f"{s['n_presses']} presses in the film: {len(ms)} timed, {len(counted) - len(ms)} refused, "
               f"{len(skip)} left out")
    if made is None:
        out.append("--presses N (how many were really made) was not given: whether the film misses some is not known")
    elif made != s["n_presses"]:
        out.append(f"WARNING: {made} presses were made, the film shows {s['n_presses']}")
    if why:
        out.append(f"WARNING: the log does not fit this film ({why}): nothing was left out")
    elif len(skip) > LEFT_OUT_WARN * len(rows):
        out.append("WARNING: too many presses left out: move the button or the patch and measure again")
    if len(ms):
        both = np.percentile(np.r_[ms, np.full(silent, np.inf)], 95, method="higher")
        out += [f"latency ms: median {np.median(ms):.1f}, p95 {np.percentile(ms, 95, method='higher'):.1f} (AC-6.2), "
                f"SD {ms.std(ddof=1) if len(ms) > 1 else float('nan'):.1f} (AC-6.3), max {ms.max():.1f}",
                f"p95 with the {silent} unanswered presses as infinitely late: "
                + (f"{both:.1f} ms" if np.isfinite(both) else "infinite")]
    final = len(ms) and made == s["n_presses"] and not (why or s["may_be_too_good"] or res["reason"])
    if not final and not res["reason"]:
        out.append("NOT A GATE RESULT YET: " + ("AC-6.2 and AC-6.3 need the number of presses really made, the same "
                   "number in the film, a log that fits the film (if there is one), and a check of every \"may be too "
                   "good\" below" if len(ms) else "no press was timed. Are the two regions right, and not swapped?"))
    if res["reason"]:
        out.append(f"REFUSED: {res['reason']}: no latency can be told from this film")
        if res["reason"] == "capture_rate_unknown":
            out.append("the file does not say how fast it was filmed: give the phone's rate, for example "
                       "--capture-fps 240")
        if res["reason"] == "led_never_lights_up":
            out.append("is the LED region right?")
    out += [f"MAY BE TOO GOOD: {w}" for w in s["may_be_too_good"]]
    out += [f"warning: {w}" for w in res["warnings"] if w not in s["may_be_too_good"]]
    return out + ["measured in latency-test mode: no tracker ran, its time per frame comes on top"
                  + (". Delete the film when you have noted these numbers" if final else "")]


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


def g2g_main(a) -> int:
    def run():
        if not Path(a.video).is_file():
            raise ValueError(f"there is no file {a.video}")
        log = None
        if a.log:
            try:
                log = json.loads(Path(a.log).read_text())
                [(p["t"] + p["lit_s"], p["counts"]) for p in log["presses"]]
            except (OSError, ValueError, TypeError, KeyError) as e:
                raise ValueError(f"cannot read the log {a.log}: {e!r}") from e
        rois = {"LED": a.led_roi, "wall patch": a.wall_roi}
        if None in rois.values():
            app.open_window(LAPTOP, instead="give --led-roi and --wall-roi")
            print("looking for the lit patch (up to half a minute) ...")
            picture = lit_picture(a.video)
            rois = {k: v or draw_region(picture, where) for (k, v), where in
                    zip(rois.items(), ("round the LED", "inside the lit wall patch"))}
        made = a.presses
        if made is None and sys.stdin is not None and sys.stdin.isatty():
            reply = input("How many times did you press the button while filming? (Enter: I do not know) ").strip()
            made = int(reply) if reply.isdigit() else None
        res = video.analyze_video(str(a.video), rois["LED"], rois["wall patch"], capture_fps=a.capture_fps,
                                  exposure_s=None if a.exposure_ms is None else a.exposure_ms / 1000,
                                  transfer=a.transfer, display_hz=a.display_hz)
        print("\n".join(latency_lines(res, made, log)))
        if res["reason"]:
            raise Refused(res["reason"])
    return _exit("g2g", run)


def _exit(cmd: str, run) -> int:
    if hasattr(sys.stdout, "reconfigure"):                    # a letter that the terminal does not know ends no session
        sys.stdout.reconfigure(errors="replace")
    try:
        run()
        return 0
    except Refused as e:
        print(f"livewall {cmd}: refused: {e}", file=sys.stderr)
        return 1
    except (ValueError, OSError, app.GuiUnavailable, cv2.error) as e:
        print(f"livewall {cmd}: {str(e).strip()}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(f"livewall {cmd}: interrupted", file=sys.stderr)
        return 130
    finally:
        for name in (PROJECTOR, LAPTOP):
            app._close_window(name)
