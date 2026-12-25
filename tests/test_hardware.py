"""Unit tests of the projector commands (livewall/hardware.py). No window and no camera: `Room` stands in for both, a
fake cv2 whose camera sees what the commands show on the projector window, a motion-to-photon delay later."""
import copy
import csv
import ctypes
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from livewall import app, evidence, hardware, projector_lock
from livewall.__main__ import build_parser, main
from livewall.projector import calibrate_report, patterns
from livewall.synth.projcam import PROJ_H, PROJ_W, ProjectorCameraSim
from livewall.synth.render import render_clip
from livewall.synth.scenes import default_scenes
from livewall.synth.suites import CLEAN

MTP = 0.06
MARKS_M = np.array([[0.5, 0.4], [3.5, 0.4], [3.5, 1.9], [0.5, 1.9]])      # 3 x 1.5 m, origin not the camera's


class Room:
    """A camera at 60 fps and a projector. picture(t, projector frame on the wall) -> what the camera sees."""

    def __init__(self, monkeypatch, picture, keys=None, frames=3000, delay=MTP, close=None):
        """It ends after `frames`, whatever the app does. close: {frame: window that is closed with the mouse}, in
        waitKey, or between two frames for a negative frame number."""
        self.picture, self.keys, self.left, self.delay = picture, dict(keys or {}), frames, delay
        self.i, self.wall, self.laptop, self.events = 0, [(-9.0, None)], [], []
        self.asked, self.released, self.close, self.gone = [], 0, dict(close or {}), set()
        monkeypatch.setattr(hardware, "clock", lambda: self.i / 60)
        monkeypatch.setattr(app, "gui_problem", lambda *a, **k: None)
        monkeypatch.setattr(hardware, "displays", lambda: [(0, 0, 1920, 1080), (1920, 0, 1280, 720)])
        for name, f in {"VideoCapture": self._open, "imshow": self._show, "waitKey": self._key,
                        "namedWindow": lambda n, *a: self.events.append(("open", n)),
                        "destroyWindow": lambda n: self.events.append(("close", n)),
                        "moveWindow": lambda *a: self.events.append(("move", *a)),
                        "setWindowProperty": lambda *a: self.events.append(("prop", *a)),
                        "resizeWindow": lambda *a: self.events.append(("size", *a)),
                        "getWindowProperty": lambda n, *a: 0.0 if n in self.gone else 1.0,
                        "setMouseCallback": lambda n, f, *a: self.events.append(("mouse", f))}.items():
            monkeypatch.setattr(cv2, name, f)

    def _open(self, index):
        self.events.append(("camera", index))
        return self

    def _show(self, name, img):
        self.gone.discard(name)                                        # imshow opens a closed window again
        if name == hardware.PROJECTOR:
            self.wall.append((self.i / 60 + self.delay, img.copy()))
        else:
            self.laptop = self.laptop[-49:] + [img.copy()]

    def _key(self, ms):
        if self.i in self.close:
            self.gone.add(self.close.pop(self.i))
        return ord(self.keys.pop(self.i)) if self.i in self.keys else -1

    # the camera
    def isOpened(self):
        return True

    def set(self, *a):
        self.asked.append(a)
        return False                                                   # a camera that refuses everything

    def get(self, prop):
        return 60.0

    def grab(self):
        self.i, self.left = self.i + 1, self.left - 1
        if -self.i in self.close:
            self.gone.add(self.close.pop(-self.i))
        return self.left >= 0

    def retrieve(self):
        t = self.i / 60
        while len(self.wall) > 1 and self.wall[1][0] <= t + 1e-9:
            self.wall.pop(0)
        return True, self.picture(t, self.wall[0][1])

    def release(self):
        self.released += 1


def _run(*args):
    with pytest.raises(SystemExit) as e:
        main(list(args))
    return e.value.code


def _ends(monkeypatch, room, how, at):
    """The session in this room ends like this in camera frame `at`: a key, a window, the camera, Ctrl-C or a bug."""
    key = room._key

    def wait(ms):
        if room.i == at and how in ("ctrl+c", "crash"):
            raise KeyboardInterrupt if how == "ctrl+c" else RuntimeError("a bug")
        return key(ms)
    monkeypatch.setattr(cv2, "waitKey", wait)
    room.keys.update({at: "q"} if how == "q" else {})
    room.close.update({at: hardware.PROJECTOR} if how == "window" else {})
    room.left = at if how == "camera" else room.left


def _code(how, *args):
    if how != "crash":
        return _run(*args)
    with pytest.raises(RuntimeError, match="a bug"):
        main(list(args))


ENDS = {"q": 0, "window": 0, "camera": 1, "ctrl+c": 130, "crash": None}


@pytest.fixture(scope="module")
def sim():
    return ProjectorCameraSim(11)


def _patterns(sim, last={}):
    """The simulator's camera, for a room in which the projector shows patterns."""
    def picture(t, out):
        key = b"" if out is None else out.tobytes()
        if last.get("key") != key:
            sim.captures = 0
            grey = np.zeros((PROJ_H, PROJ_W), np.uint8) if out is None else out if out.ndim == 2 else out[..., 0]
            last.update(key=key, img=cv2.cvtColor(sim.capture(grey), cv2.COLOR_GRAY2BGR))
        return last["img"].copy()
    return picture


@pytest.fixture(scope="module")
def room_file(sim, tmp_path_factory):
    """room.json as `calibrate` writes it."""
    path = tmp_path_factory.mktemp("room") / "room.json"
    px = ",".join(f"{v:.2f}" for v in sim.cam.to_img(MARKS_M).ravel())
    with pytest.MonkeyPatch.context() as mp:
        Room(mp, _patterns(sim))
        assert _run("calibrate", "--webcam", "0", "--display", "1", "--out", str(path), "--marks-px", px) == 0
    return path


# ---------------------------------------------------------------- the runbook
def test_the_runbooks_commands_parse():
    p = build_parser()
    a = p.parse_args("calibrate --webcam 0 --display 1 --out room.json".split())
    assert (a.webcam, a.display, a.out, a.marks_m, a.marks_px) == (0, 1, "room.json", (3.0, 1.5), None)
    a = p.parse_args("app --g2g --led-roi 610,330,40,40 --display 1".split())
    assert a.g2g and a.led_roi == (610, 330, 40, 40) and a.display == 1
    a = p.parse_args("app --projector room.json --display 1".split())
    assert a.projector == "room.json" and a.motion_to_photon_ms is None and a.log_positions is None
    a = p.parse_args("g2g --video phone.mp4 --led-roi 1,2,30,40 --wall-roi 5,6,70,80".split())
    assert a.led_roi == (1, 2, 30, 40) and a.wall_roi == (5, 6, 70, 80)


@pytest.mark.parametrize("args, why", [
    ("app --g2g --led-roi 1,2,3", "needs 4 numbers"), ("app --g2g --led-roi a,b,c,d", "needs 4 numbers"),
    ("app --g2g --led-roi 1,2,-3,4", "needs 4 numbers"), ("app --g2g --projector r.json", "not allowed with"),
    ("app --led-roi 1,2,30,40", "does not go with"), ("app --display 1", "does not go with"),
    ("app --projector r.json --calib c.json", "does not go with"),
    ("app --g2g --motion-to-photon-ms 50", "does not go"),
    ("app --log-positions p.csv", "--log-positions does not go"), ("app --g2g --log-positions p.csv", "does not go"),
    ("calibrate --webcam 0", "--out"), ("g2g --led-roi 1,2,30,40", "--video")])
def test_argument_errors(args, why, capsys):
    assert _run(*args.split()) == 2 and why in capsys.readouterr().err


# ---------------------------------------------------------------- calibrate
def test_calibrate_writes_a_room_that_puts_light_where_it_belongs(sim, room_file):
    room = hardware.read_room(room_file)
    H, wall = hardware.room_at(room, 960, 540)
    uv = np.array([[100.0, 100.0], [1200, 80], [640, 360], [90, 650], [1190, 640]])
    got = wall.to_world(cv2.perspectiveTransform(uv[None], H)[0])
    assert np.linalg.norm(got - (sim.world_from_proj(uv) - MARKS_M[0]), axis=1).max() < 0.003
    assert (wall.width_m, wall.height_m) == (3.0, 1.5)
    assert app.load_wall(room_file, 960, 540).H_img_from_world == pytest.approx(wall.H_img_from_world)    # for --calib
    big, wall2 = hardware.room_at(room, 1920, 1080)                    # the same view with other pixels
    assert np.allclose(wall2.to_world(cv2.perspectiveTransform(uv[None], big)[0]), got, atol=1e-6)
    with pytest.raises(ValueError, match="another aspect ratio"):
        hardware.room_at(room, 640, 480)


def test_calibrate_reports_and_opens_the_right_screen(sim, monkeypatch, tmp_path, capsys):
    room = Room(monkeypatch, _patterns(sim))
    px = ",".join(f"{v:.2f}" for v in sim.cam.to_img(MARKS_M).ravel())

    def fit(capture):
        report = calibrate_report(capture)
        room.i += 40                                                   # the fit takes time: not the camera's fault
        return report
    monkeypatch.setattr(hardware, "calibrate_report", fit)
    assert _run("calibrate", "--webcam", "2", "--display", "1", "--out", str(tmp_path / "r.json"),
                "--marks-px", px) == 0
    assert ("camera", 2) in room.events and json.loads((tmp_path / "r.json").read_text())["webcam"] == 2
    out = capsys.readouterr().out
    corners = sim.world_from_proj([[0, 0], [PROJ_W, 0], [PROJ_W, PROJ_H], [0, PROJ_H]])
    top, right, bottom, left = np.linalg.norm(np.roll(corners, -1, 0) - corners, axis=1)
    said = out.split("projected picture ")[1].split(" m")[0]
    assert [float(v) for v in said.split(" x ")] == pytest.approx([(top + bottom) / 2, (left + right) / 2], abs=0.011)
    assert "measure this with the tape" in out and "one or two other measured points" in out and "AC-6.1" in out
    assert "camera 960x540 at 60.0 fps, longest gap 17 ms" in out and "WARNING" not in out
    assert "1: 1280x720 at 1920,0" in out
    names = [e[0] for e in room.events]
    move, full = names.index("move"), room.events.index(("prop", hardware.PROJECTOR, cv2.WND_PROP_FULLSCREEN,
                                                         cv2.WINDOW_FULLSCREEN))
    assert room.events[move][1] == hardware.PROJECTOR and room.events[move][2] >= 1920 and full > move
    assert names.index("open") < names.index("camera") and room.released == 1
    assert ("close", hardware.PROJECTOR) in room.events and ("size", hardware.LAPTOP, 1280, 720) in room.events
    assert room.asked[0][0] == cv2.CAP_PROP_FOURCC                     # before size and rate


@pytest.mark.parametrize("where, size", [(("--display", "1"), [1280, 720]), (("--display", "0"), [1920, 1080]),
                                         (("--display-pos=5,5",), None)])
def test_calibrate_keeps_the_size_of_the_projectors_screen_and_no_number_changes(sim, monkeypatch, tmp_path, where,
                                                                                 size):
    Room(monkeypatch, _patterns(sim))
    kept, make = {}, hardware.make_room
    monkeypatch.setattr(hardware, "make_room", lambda *a: kept.update(make(*a)) or dict(kept))
    f = tmp_path / "r.json"
    px = ",".join(f"{v:.2f}" for v in sim.cam.to_img(MARKS_M).ravel())
    assert _run("calibrate", *where, "--out", str(f), "--marks-px", px) == 0
    room = json.loads(f.read_text())
    assert room.pop("projector_screen") == size and room == json.loads(json.dumps(kept))
    old = tmp_path / "old.json"                                        # as it was written before there was this key
    old.write_text(json.dumps(room))
    then, now = hardware.read_room(old), hardware.read_room(f)
    assert "projector_screen" not in then and {**then, "projector_screen": size} == now
    for a, b in zip(hardware.room_at(then, 960, 540), hardware.room_at(now, 960, 540)):
        assert np.array_equal(getattr(a, "H_img_from_world", a), getattr(b, "H_img_from_world", b))


def test_calibrate_takes_no_picture_of_the_pattern_before(sim, monkeypatch):
    """A slow projector: the picture of a pattern is taken when that pattern is on the wall."""
    room = Room(monkeypatch, _patterns(sim), delay=0.15)
    frames = app.capture_frames(room, True, 60.0, hardware.clock)
    good = calibrate_report(hardware.pattern_capture(frames, 0.2))
    assert good.H_cam_from_proj is not None and good.rms_proj_px < 0.5
    early = calibrate_report(hardware.pattern_capture(frames, 0.0))
    assert early.H_cam_from_proj is None and early.reason


@pytest.mark.parametrize("picture, frames, why", [
    (lambda t, out: np.full((540, 960, 3), 80, np.uint8), 3000, "projector light not seen"),
    (lambda t, out: np.full((540, 960, 3), 80, np.uint8), 40, "the camera stopped")])
def test_calibrate_refuses_and_writes_nothing(monkeypatch, tmp_path, capsys, picture, frames, why):
    room = Room(monkeypatch, picture, frames=frames)
    assert _run("calibrate", "--out", str(tmp_path / "r.json")) == 1
    err = capsys.readouterr().err
    assert why in err and "wide angle" in err and "--settle-ms 500" in err
    assert not any(tmp_path.iterdir()) and room.released == 1


def test_calibrate_checks_before_the_camera_opens(monkeypatch, tmp_path, capsys):
    for args, why in ((["--out", str(tmp_path / "no" / "r.json")], "no folder"),
                      (["--marks-m", "3,0"], "width and a height"),
                      (["--out", str(tmp_path)], f"{tmp_path} is there already"),
                      (["--marks-px", "0,0,9,9,0,9,9,0"], "crossed, mirrored"),
                      (["--display", "2"], "no screen 2")):
        room = Room(monkeypatch, None)
        assert _run("calibrate", *(["--out", str(tmp_path / "r.json")] + args)) == 2
        assert why in capsys.readouterr().err and not any(e[0] == "camera" for e in room.events)
    monkeypatch.setattr(app, "gui_problem", lambda *a, **k: "this OpenCV build has no GUI support")
    monkeypatch.setattr(hardware, "displays", lambda: (_ for _ in ()).throw(AssertionError()))
    assert _run("calibrate", "--out", str(tmp_path / "r.json")) == 2 and "pip install" in capsys.readouterr().err


def test_calibrate_does_not_write_over_an_earlier_calibration(sim, monkeypatch, tmp_path, capsys):
    """Refused before a window or the camera opens. A name that is taken while the patterns run: both files stay."""
    old, stale, late = tmp_path / "old.json", tmp_path / "stale.json", tmp_path / "late.json"
    old.write_text("the calibration of this morning")
    stale.symlink_to(tmp_path / "elsewhere.json")
    px = ",".join(f"{v:.2f}" for v in sim.cam.to_img(MARKS_M).ravel())
    for out in (old, stale):
        room = Room(monkeypatch, None)
        assert _run("calibrate", "--out", str(out), "--marks-px", px) == 2
        assert "is not overwritten" in capsys.readouterr().err and not any(
            e[0] in ("camera", "open") for e in room.events)
    picture = _patterns(sim)
    room = Room(monkeypatch, lambda t, out: (late.exists() or late.write_text("theirs")) and picture(t, out))
    assert _run("calibrate", "--out", str(late), "--marks-px", px) == 1 and room.released == 1
    got, (kept,) = capsys.readouterr(), tmp_path.glob("late.kept-*.json")
    assert late.read_text() == "theirs" and hardware.read_room(kept)["image_size"] == [960, 540]
    assert str(kept) in got.err and "saved" not in got.out and old.read_text() == "the calibration of this morning"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["late.json", kept.name, "old.json", "stale.json"])


@pytest.mark.parametrize("how, code", [("window", 1), ("camera", 1), ("ctrl+c", 130), ("crash", 1), ("full disk", 1)])
def test_calibrate_gives_camera_and_windows_back_and_leaves_no_half_file(sim, monkeypatch, tmp_path, capsys, how, code):
    room, px = Room(monkeypatch, _patterns(sim)), ",".join(f"{v:.2f}" for v in sim.cam.to_img(MARKS_M).ravel())
    _ends(monkeypatch, room, how, 100)
    if how == "full disk":
        monkeypatch.setattr(evidence.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError(28, "No space left")))
    assert _run("calibrate", "--out", str(tmp_path / "room.json"), "--marks-px", px) == code
    assert room.released == 1 and not any(tmp_path.iterdir()) and "saved" not in capsys.readouterr().out
    assert {("close", hardware.PROJECTOR), ("close", hardware.LAPTOP)} <= set(room.events)


def test_calibrate_refuses_when_pictures_come_late(sim, monkeypatch, tmp_path, capsys):
    """Two pictures that still show the pattern before leave few lines, and those fit a wrong mapping perfectly."""
    names, pats = zip(*patterns())
    late = {pats[i].tobytes(): pats[i - 1] for i, n in enumerate(names) if n in ("v3", "v3~")}
    seen = _patterns(sim)

    def picture(t, out):
        return seen(t, out if out is None else late.get(out.tobytes(), out))
    frames = app.capture_frames(Room(monkeypatch, picture), True, 60.0, hardware.clock)
    wrong = calibrate_report(hardware.pattern_capture(frames, 0.2))
    assert wrong.H_cam_from_proj is not None and wrong.rms_proj_px < 0.1       # what makes it dangerous
    Room(monkeypatch, picture)
    f = tmp_path / "r.json"
    px = ",".join(f"{v:.2f}" for v in sim.cam.to_img(MARKS_M).ravel())
    assert _run("calibrate", "--out", str(f), "--marks-px", px) == 1 and not f.exists()
    err = capsys.readouterr().err
    assert "lines were read" in err and "came late" in err and "--settle-ms 500" in err
    assert build_parser().parse_args(["calibrate", "--out", "r"]).settle_ms == 400


@pytest.mark.parametrize("window", [hardware.PROJECTOR, hardware.LAPTOP])
def test_calibrate_stops_when_a_window_is_closed(sim, monkeypatch, tmp_path, capsys, window):
    room = Room(monkeypatch, _patterns(sim), close={100: window})
    assert _run("calibrate", "--out", str(tmp_path / "r.json")) == 1
    assert f'"{window}" was closed' in capsys.readouterr().err and room.i < 110 and room.released == 1


def test_marks_must_be_upright_unmirrored_and_uncrossed():
    bl, br, tr, tl = (200, 400), (800, 420), (780, 100), (220, 90)
    assert hardware.marks_problem([bl, br, tr, tl]) is None
    for wrong in ([br, bl, tl, tr], [bl, tr, br, tl], [tl, bl, br, tr], [tr, tl, bl, br], [tl, tr, br, bl],
                  [bl, br, tl, tr]):
        assert "mirrored" in hardware.marks_problem(wrong)
    assert "too close" in hardware.marks_problem([(200, 130), (800, 130), (800, 100), (200, 100)])
    assert hardware.marks_problem([bl, br, tr]) and hardware.marks_problem([bl, br, tr, (np.nan, 3)])


def _marks_seen(rng, roll):
    """The marks in the picture of a camera somewhere in front of them, rolled by `roll` degrees."""
    a = np.radians(roll)
    while True:
        at = [2 + rng.uniform(-1.5, 1.5), 1.15 + rng.uniform(-0.8, 1.0), rng.uniform(1.5, 4.5)]
        z = np.array([2.0, 1.15, 0]) - at
        x = np.cross(z, [0, 1.0, 0])
        x, z = x / np.linalg.norm(x), z / np.linalg.norm(z)
        y = np.cross(z, x)
        p = np.c_[MARKS_M, np.zeros(4)] - at
        u, v = p @ (np.cos(a) * x + np.sin(a) * y), p @ (np.cos(a) * y - np.sin(a) * x)
        px = np.round(np.c_[u, v] / (p @ z)[:, None] * 900 + [640, 360])
        if (px > 0).all() and (px < [1280, 720]).all():
            return px


def test_marks_clicked_from_another_corner_are_refused():
    """They fit a wall with turned axes perfectly. A camera on a crooked tripod is no reason to refuse."""
    rng = np.random.default_rng(5)
    for roll in np.tile([-20, -10, 0, 10, 20], 20):
        px = _marks_seen(rng, roll)
        assert hardware.marks_problem(px) is None, (roll, px)
        for first in (1, 2, 3):
            why = hardware.marks_problem(np.roll(px, -first, 0))
            assert why and "bottom left first, then bottom right, top right, top left" in why, (roll, first, px)
    for px in ([(466, 599), (753, 303), (774, 80), (397, 243)],            # high up and far to the side, not rolled
               [(503, 439), (1035, 680), (1274, 511), (450, 234)],
               [(379, 593), (650, 494), (635, 141), (41, 329)]):
        assert hardware.marks_problem(px) is None
        for first in (1, 2, 3):
            assert "nearer the middle" in hardware.marks_problem(np.roll(px, -first, 0)), (first, px)


def test_a_mark_outside_the_picture_is_refused(sim, monkeypatch, tmp_path, capsys):
    px = sim.cam.to_img(MARKS_M)
    right, up = 959.6 - px[:, 0].max(), -0.4 - px[:, 1].min()
    for i, (shift, code) in enumerate((([0, 0], 0), ([right, 0], 1), ([0, up], 1))):
        f = tmp_path / f"r{i}.json"
        room = Room(monkeypatch, _patterns(sim))
        marks = ",".join(f"{v:.3f}" for v in (px + shift).ravel())
        assert _run("calibrate", "--out", str(f), "--marks-px", marks) == code
        assert f.exists() == (code == 0)
        assert ("outside the camera's picture of 960x540" in capsys.readouterr().err) == (code == 1)
        assert room.released == 1 and (room.i == 1) == (code == 1)         # at the first picture
    with pytest.raises(hardware.Refused, match="outside"):
        hardware.make_room(None, (960, 540), MARKS_M, px + [right, 0])


def test_marks_are_clicked_and_a_click_can_be_redone(monkeypatch):
    room = Room(monkeypatch, None)
    good = [(200, 400), (800, 420), (780, 100), (220, 90)]
    todo = [good[0], good[1], good[2], (500, 300), "\r", "u", good[3], (1, 1), "\r"]     # the 4th click misses

    def key(ms):
        step = todo.pop(0)
        if isinstance(step, tuple):
            [e[1] for e in room.events if e[0] == "mouse"][-1](cv2.EVENT_LBUTTONDOWN, *step, 0, None)
            return -1
        return ord(step)
    monkeypatch.setattr(cv2, "waitKey", key)
    picture = np.full((540, 960, 3), 90, np.uint8)
    assert hardware.click_marks(picture).tolist() == [list(map(float, p)) for p in good]
    assert not todo and (picture == 90).all()
    assert ("size", hardware.LAPTOP, 1280, 720) in room.events         # Windows opens it with 320 x 320 px
    turned = good[1:] + good[:1]
    for keys, why in ((["q"], None), ([*turned, "q"], "bottom left first"), ([*turned, "u", "q"], "bottom left first"),
                      ([*turned, *"uuuu", *good, "q"], None)):
        todo[:] = keys
        with pytest.raises(hardware.Refused, match="given up at the marks") as e:       # what the window said last
            hardware.click_marks(picture)
        assert (why in str(e.value)) if why else str(e.value) == "given up at the marks"
    todo[:] = [(1, 1), "x", "x"]
    monkeypatch.setattr(cv2, "getWindowProperty", lambda n, p: float(len(todo) > 1 or n != hardware.LAPTOP))
    with pytest.raises(hardware.Refused, match="was closed"):
        hardware.click_marks(picture)


def test_marks_of_another_size_are_noticed(sim, monkeypatch, tmp_path, capsys):
    Room(monkeypatch, _patterns(sim))
    px = ",".join(f"{v:.2f}" for v in sim.cam.to_img(MARKS_M).ravel())
    assert _run("calibrate", "--out", str(tmp_path / "r.json"), "--marks-px", px, "--marks-m", "2,1.5") == 0
    assert "WARNING: that is far from 16:9" in capsys.readouterr().out


# ---------------------------------------------------------------- app --projector
def _lit(img, out, sim, k):
    if out is None or not out.any():
        return img
    light = cv2.warpPerspective(out, sim.H_cam_from_proj, (960, 540)).astype(np.float32) / 255
    cross = 0.9 * np.eye(3, dtype=np.float32) + 0.1 / 3
    return np.clip(img * (1 + k * (light @ cross.T)), 0, 255).astype(np.uint8)


class _Nobody:
    duration = 1.0

    def pos(self, t):
        return np.full((np.atleast_1d(t).size, 2), -6.0)


def test_projector_mode_end_to_end(sim, room_file, monkeypatch, capsys):
    """calibrate's file, a wall and a ball that show our light, a swinging ball: the marker is round it."""
    scene, start = default_scenes(11)["pendulum"], 1.0
    wall = [f.image for f in render_clip(_Nobody(), sim.cam, 60.0, CLEAN, 11)]
    ball = [f.image for f in render_clip(scene, sim.cam, 60.0, CLEAN, 11)][:75]
    i0 = int(start * 60)

    def picture(t, out):
        i = round(t * 60)
        return _lit(wall[i % len(wall)] if i < i0 else ball[min(i - i0, len(ball) - 1)], out, sim, 1.5)
    room = Room(monkeypatch, picture, keys={i0 + 70: "q"})
    shown = room.wall
    kept = []                                                          # (camera frame, centre of the marker)

    def show(name, img):
        green = cv2.inRange(img, (0, 255, 0), (0, 255, 0)) if name == hardware.PROJECTOR else np.zeros(1)
        if green.any():
            kept.append((room.i, np.argwhere(green).mean(axis=0)[::-1]))
        room._show(name, img)
    monkeypatch.setattr(cv2, "imshow", show)
    assert _run("app", "--projector", str(room_file), "--display", "1") == 0
    err = []
    for i, centre in kept:
        if i >= i0 + 12:
            true = scene.pos(np.array([(i - i0) / 60 + MTP]))[0]
            err.append(100 * np.linalg.norm(sim.world_from_proj([centre])[0] - true))
    assert len(err) > 50 and np.median(err) < 1.0 and np.percentile(err, 95) < 2.5
    out = capsys.readouterr().out
    assert "marker on" in out and "no video kept" in out and "The marker is a ring round the ball" in out
    assert "measure the delay" in out and "60 ms is assumed" in out
    assert len(room.laptop) > 30 and shown[-1][1] is not None and room.released == 1
    assert (cv2.CAP_PROP_FRAME_WIDTH, 960) in room.asked                # the size it was calibrated at


def _still(size=(540, 960)):
    return np.full((*size, 3), 90, np.uint8)


def test_projector_view_says_what_happens(room_file):
    view = hardware.ProjectorView(hardware.read_room(room_file), MTP, "baseline")
    for i in range(20):
        out = view.step(i / 60, _still())
    assert view.size == (960, 540) and not out.any()
    assert "no marker: no ball" in " ".join(view.lines())
    assert view.summary() == "marker on 0 of 20 frames, else: no ball in the camera image (20)"
    view.r.ball_m = np.array([1.234, 0.5])                              # for the ball held at a mark (runbook 2.3)
    assert "x 1.234 m, y 0.500 m" in " ".join(view.lines())
    view.draw(_still())


def test_projector_view_follows_the_size_of_the_picture(room_file, capsys):
    view = hardware.ProjectorView(hardware.read_room(room_file), MTP, "baseline")
    view.step(0.0, _still())
    assert not capsys.readouterr().out
    view.step(1 / 60, _still((1080, 1920)))
    assert view.r.cam.width_px == 1920
    assert "delivers 1920x1080, the calibration was made at 960x540" in capsys.readouterr().out
    with pytest.raises(ValueError, match="another aspect ratio"):
        view.step(2 / 60, _still((480, 640)))


def test_projector_mode_checks_before_the_camera_opens(room_file, tmp_path, monkeypatch, capsys):
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"H_img_from_world": np.diag([100.0, -100, 1]).tolist(), "image_size": [960, 540]}))
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({**json.loads(room_file.read_text()), "H_cam_from_proj": np.zeros((3, 3)).tolist()}))
    for args, why in (([str(bare)], "no projector calibration"), ([str(broken)], "H_cam_from_proj"),
                      ([str(room_file), "--tracker", "nope"], "unknown tracker"),
                      ([str(room_file), "--motion-to-photon-ms", "0.06"], "in milliseconds"),
                      ([str(room_file), "--motion-to-photon-ms", "2000"], "in milliseconds, at least 5 and less than"),
                      ([str(room_file), "--motion-to-photon-ms", "nan"], "in milliseconds"),
                      ([str(room_file), "--display", "5"], "no screen 5")):
        room = Room(monkeypatch, None)
        assert _run("app", "--projector", *args) == 2
        assert why in capsys.readouterr().err and not any(e[0] == "camera" for e in room.events)


@pytest.mark.parametrize("key, value, why", [
    ("image_size", [0.4, 0.4], "image_size must be"), ("H_cam_from_proj", {"a": 1}, "H_cam_from_proj must be a 3x3"),
    ("H_cam_from_proj", [["abc"] * 3] * 3, "H_cam_from_proj must be a 3x3"), ("webcam", "front", "camera index"),
    ("H_img_from_world", [["abc"] * 3] * 3, "'abc'"), ("width_m", "abc", "width_m"),
    ("image_size", ["abc", 3], "'abc'"), ("image_size", [10 ** 400, 3], "too large"),
    ("H_cam_from_proj", [[10 ** 400] * 3] * 3, "too large"), ("H_img_from_world", [[10 ** 400] * 3] * 3, "too large"),
    ("H_cam_from_proj", [[float("nan")] * 3] * 3, "H_cam_from_proj"), ("H_cam_from_proj", None, "H_cam_from_proj"),
    ("H_cam_from_proj", [[0] * 3] * 3, "H_cam_from_proj"), (None, [1, 2], "JSON object"),
    (None, 3, "JSON object")])
def test_a_damaged_room_file_is_named_with_the_reason(room_file, tmp_path, monkeypatch, capsys, key, value, why):
    f = tmp_path / "damaged.json"
    f.write_text(json.dumps({**json.loads(room_file.read_text()), key: value} if key else value))
    room = Room(monkeypatch, None)
    assert _run("app", "--projector", str(f)) == 2 and not any(e[0] == "camera" for e in room.events)
    err = capsys.readouterr().err
    assert str(f) in err and why in err


def test_projector_mode_uses_the_calibrated_camera(room_file, tmp_path, monkeypatch, capsys):
    f = tmp_path / "room.json"
    made = json.loads(room_file.read_text())
    assert made["webcam"] == 0
    f.write_text(json.dumps({**made, "webcam": 2, "made": "2026-12-22 08:30"}))
    for args, opened, warned in (([], 2, False), (["--webcam", "2"], 2, False), (["--webcam", "0"], 0, True)):
        room = Room(monkeypatch, lambda t, out: _still(), keys={20: "q"})
        assert _run("app", "--projector", str(f), *args) == 0
        out = capsys.readouterr().out
        assert ("camera", opened) in room.events and f"now webcam {opened}" in out
        assert "made 2026-12-22 08:30 with webcam 2" in out and ("not the one of the calibration" in out) == warned
    f.write_text(json.dumps({**made, "webcam": "front"}))
    assert _run("app", "--projector", str(f)) == 2 and "camera index" in capsys.readouterr().err


@pytest.mark.parametrize("window", [hardware.PROJECTOR, hardware.LAPTOP])
def test_a_closed_window_ends_the_session(room_file, monkeypatch, capsys, window):
    """Whatever frame it is closed in: the next imshow would open it again, and nobody would know."""
    for i in (40, 41, 42, -40):
        room = Room(monkeypatch, lambda t, out: _still(), close={i: window})
        assert _run("app", "--projector", str(room_file)) == 0
        assert f'"{window}" was closed' in capsys.readouterr().out and room.i == abs(i)


def test_a_window_that_never_says_it_is_there_does_not_end_the_session(room_file, monkeypatch, capsys):
    room = Room(monkeypatch, lambda t, out: _still(), keys={50: "q"})
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: -1.0)
    assert _run("app", "--projector", str(room_file)) == 0 and room.i == 50


class _View(hardware.ProjectorView):
    """Work that only takes time."""
    def __init__(self, now, work_s):
        self.now, self.work_s, self.log = now, work_s, None

    def step(self, t, frame):
        self.now[0] += self.work_s


@pytest.mark.parametrize("work_ms, grab_ms, camera_fps, rated, slow", [
    (20, 0, 60, 60, True), (17.5, 0, 60, 60, True), (25, 3, 60, 60, True), (25, 3, 60, 0, True), (40, 3, 30, 30, True),
    (12, 0, 60, 60, False), (1, 2, 60, 60, False), (14, 2, 60, 60, False), (14, 2, 60, 0, False),
    (29, 2, 30, 30, False), (14, 0, 60, float("nan"), False), (14, 2, 30, 0, False), (14, 2, 30, 60, False)])
def test_a_computer_slower_than_the_camera_is_said(monkeypatch, capsys, work_ms, grab_ms, camera_fps, rated, slow):
    """The driver keeps a picture ready. If the work takes longer than the camera, it is always old. Fetching a picture
    takes time too, and the camera's pictures come up to 2 ms early or late. rated: what the camera reports, which may
    be nothing, or more than it delivers in the dark."""
    now, rng = [0.0], np.random.default_rng(0)
    monkeypatch.setattr(hardware, "clock", lambda: now[0])

    def frames():
        k = 0
        while k < 400:
            k = max(k + 1, int(now[0] * camera_fps + 1e-6))
            now[0] = max(now[0], k / camera_fps + rng.uniform(-0.002, 0.002)) + grab_ms / 1000
            yield now[0], _still((54, 96))
    text, early = hardware.session(frames(), _View(now, work_ms / 1000), True, rated_fps=rated)
    out = capsys.readouterr().out
    assert (out.count("slower than the camera") == 1) == slow == ("was slower than the camera" in text)
    assert ("The latency test does not show this delay" in out) == slow and "the camera stopped" in early


def test_the_time_of_every_picture_counts_in_little_memory():
    """Three hours at 60 fps. The film measures the latency; these numbers say what this program needs."""
    rng, times = np.random.default_rng(0), hardware.LoopTimes()
    ms = rng.lognormal(1.5, 0.6, 3 * 3600 * 60)
    for v in ms:
        times.add("track", v)
    times.pictures = len(ms)
    got = times.data()["ms"]["track"]
    assert [got["median"], got["p95"], got["max"]] == pytest.approx([*np.percentile(ms, (50, 95)), ms.max()], rel=0.005)
    assert len(times._often["track"]) < 4000


@pytest.mark.parametrize("how", ["q", "crash", "ctrl+c"])
def test_the_loops_own_time_and_the_gaps_are_kept_with_the_log(room_file, tmp_path, monkeypatch, capsys, how):
    """However the session ends. A gap can be a picture that came late or one that was lost: nobody knows that here, so
    it is not called a lost one."""
    room = Room(monkeypatch, lambda t, out: _still())
    _ends(monkeypatch, room, how, 200)
    grab = room.grab

    def with_gaps():
        room.i += 2 * (room.i in (50, 120))                    # the camera leaves two pictures out, twice
        return grab()
    monkeypatch.setattr(room, "grab", with_gaps)
    monkeypatch.setattr(app.ProjectorRenderer, "render", _with_stages(app.ProjectorRenderer.render))
    _code(how, "app", "--projector", str(room_file), "--log-positions", str(tmp_path / "p.csv"))
    loop = evidence.manifest_of(tmp_path / "p.csv")["settings"]["loop_software_only_not_the_latency"]
    assert loop["pictures"] == pytest.approx(196, abs=2) and loop["gaps_over_1.5_pictures"] == 2
    assert loop["ms_between_pictures"]["median"] == pytest.approx(1000 / 60, rel=0.005)
    assert loop["ms_between_pictures"]["max"] == pytest.approx(3000 / 60, rel=0.005)
    assert loop["ms"]["track"] == {"median": 3.0, "p95": 3.0, "max": 40.0} and not loop["slower_than_the_camera"]
    assert loop["not_used_too_soon_after_the_last"] == 0
    out = capsys.readouterr().out
    assert ("NOT the latency (g2g --video measures that) | camera " in out) == (how == "q")
    assert ("track 3.0/3.0/40.0, predict 0.1/0.1/0.1, draw 1.0/1.0/1.0 | 2 gaps longer than 1.5 pictures (25 ms): pic"
            in out) == (how == "q")


def test_no_gap_is_not_explained():
    times = hardware.LoopTimes()
    times.pictures = 3
    for what, ms in (("all", 5), ("track", 3), (hardware.BETWEEN, 16.7), (hardware.BETWEEN, 16.6)):
        times.add(what, ms)
    assert times.line() == "of that, ms p50/p95/max: track 3.0/3.0/3.0 | no gaps longer than 1.5 pictures (25 ms)"


def _with_stages(render):
    """The renderer with times that are known: the 30th picture took the tracker 40 ms."""
    n = iter(range(10 ** 6))

    def known(self, t, frame):
        out = render(self, t, frame)
        self.stage_ms = {"mask": 0.5, "track": 40.0 if next(n) == 30 else 3.0, "predict": 0.1, "draw": 1.0}
        return out
    return known


def test_pictures_out_of_a_buffer_are_counted(monkeypatch, room_file):
    """After a stall the driver hands over its pictures at once. The renderer does not use them, and says so."""
    now, times = [0.0], hardware.LoopTimes()
    monkeypatch.setattr(hardware, "clock", lambda: now[0])
    view = hardware.ProjectorView(hardware.read_room(room_file), 0.06, "baseline")

    def frames():
        for i in range(60):
            now[0] += 0.001 if 30 <= i < 34 else 1 / 60
            yield now[0], _still()
    hardware.session(frames(), view, True, times=times)
    assert times.data()["not_used_too_soon_after_the_last"] == 4
    assert "4 pictures not used: they came too soon after the one before" in times.line()


def test_a_driver_that_waits_after_the_time_was_taken_is_not_called_slow(monkeypatch, capsys):
    """There the time between two pictures all looks like work. The rate says that nothing is lost."""
    now = [0.0]
    monkeypatch.setattr(hardware, "clock", lambda: now[0])
    hardware.session(((now[0], _still((54, 96))) for _ in range(400)), _View(now, 1 / 30), True, rated_fps=30)
    assert "slower" not in capsys.readouterr().out


# ---------------------------------------------------------------- app --projector --log-positions
def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _state(status="no ball", ball=None, marker=None, reason=None):
    """What a renderer says after a camera frame."""
    xy = [None if p is None else np.array(p) for p in (ball, marker)]
    return SimpleNamespace(status=status, ball_m=xy[0], marker_m=xy[1], reason=reason)


class _FullDisk:
    """A file on a disk with room for `left` bytes more: as real ones do, it takes a part of the last write."""
    def __init__(self, file, left):
        self.file, self.left = file, left

    def write(self, data):
        n = self.file.write(data[:self.left])
        self.left -= n
        return n

    def __getattr__(self, name):
        return getattr(self.file, name)


def test_position_log_changes_nothing_and_holds_what_the_renderer_said(sim, room_file, tmp_path, monkeypatch, capsys):
    """The same session with and without it: the same light on the wall and the same positions, bit for bit."""
    wall = [next(iter(render_clip(_Nobody(), sim.cam, 60.0, CLEAN, 11))).image]
    pictures = render_clip(default_scenes(11)["pendulum"], sim.cam, 60.0, CLEAN, 11)
    pictures = wall * 10 + [f.image for f, _ in zip(pictures, range(35))] + wall * 20
    render, sessions, log = app.ProjectorRenderer.render, [], tmp_path / "positions.csv"

    def kept(r, t, frame):
        out = render(r, t, frame)
        sessions[-1].append((t, out.tobytes(), r.status, r.reason, *(None if p is None else tuple(p)
                                                                    for p in (r.ball_m, r.marker_m))))
        return out
    monkeypatch.setattr(app.ProjectorRenderer, "render", kept)
    for extra in ([], ["--log-positions", str(log)]):
        sessions.append([])
        Room(monkeypatch, lambda t, out: _lit(pictures[round(t * 60)], out, sim, 1.5), keys={60: "q"})
        assert _run("app", "--projector", str(room_file), "--motion-to-photon-ms", "60", *extra) == 0
    assert sessions[0] == sessions[1] and f"saved {log}: 60 rows" in capsys.readouterr().out
    rows = _rows(log)
    assert len(rows) == 60 and tuple(rows[0]) == hardware.LOG_COLUMNS
    assert {r["status"] for r in rows} == {"no ball", "ball", "ball (coasting)"}

    def near(text, v):
        return abs(float(text) - v) < 0.6e-4
    assert [r["waited_for_picture_ms"] for r in rows] == [""] + ["16.7"] * 59             # here work takes no time
    for i, (row, (t, _, status, reason, at, marker)) in enumerate(zip(rows, sessions[1])):
        time_s = t - sessions[1][0][0]
        assert int(row["frame"]) == i and near(row["picture_time_s"], time_s) and row["status"] == status
        assert (status == "ball") == (at is not None) and (marker is None) == bool(row["no_marker_reason"])
        for keys, p in ((("measured_x_m", "measured_y_m"), at),
                        (("marker_time_s", "marker_x_m", "marker_y_m"), marker and (time_s + 0.06, *marker))):
            cells = [row[k] for k in keys]
            assert not any(cells) if p is None else all(map(near, cells, p))
        assert (row["motion_to_photon_ms"], row["motion_to_photon_source"]) == ("60", "given")
        assert row["calibration"].startswith("room.json made 2")
    assert sum(r["marker_x_m"] != "" and r["measured_x_m"] == "" for r in rows) > 0      # predicted, not measured


def test_position_log_reads_as_numbers(tmp_path):
    """No text may split a cell or a line, or need an encoding. No ball and no marker do not read as 0."""
    f = tmp_path / "p.csv"
    log = hardware.PositionLog(f, 62.5, "given", 'phòng "học", #2\nroom\udcf2.json')         # \udcf2: no UTF-8 name
    for i, r in ((0, _state(reason="a yellow, orange or red wall")), (1, _state("ball", (1.0, 2.0), (1.5, -0.25))),
                 (2, _state("ball (coasting)", (7.0, 7.0), (1.6, 2.5))),              # not seen, whatever ball_m says
                 (5, _state("ball (half hidden, 12 px)", None, None, "no usable position"))):
        log.add(100 + i / 60, r, i / 1000, "; webcam 1, not 0")
    log.close()
    assert f.read_bytes().isascii()
    a = np.genfromtxt(f, delimiter=",", names=True)
    assert a.dtype.names == hardware.LOG_COLUMNS and len(a) == 4
    np.testing.assert_allclose(a["picture_time_s"], np.array([0, 1, 2, 5]) / 60, atol=1e-4)
    np.testing.assert_array_equal(a["waited_for_picture_ms"], [0, 1, 2, 5])
    np.testing.assert_array_equal(a["measured_x_m"], [np.nan, 1, np.nan, np.nan])
    np.testing.assert_array_equal(a["marker_y_m"], [np.nan, -0.25, 2.5, np.nan])
    np.testing.assert_allclose(a["marker_time_s"] - a["picture_time_s"], [np.nan, 0.0625, 0.0625, np.nan], atol=1e-4)
    rows = _rows(f)
    assert rows[0]["no_marker_reason"] == "a yellow; orange or red wall" and rows[1]["no_marker_reason"] == ""
    assert rows[3]["status"] == "ball (half hidden; 12 px)"
    assert {r["calibration"] for r in rows} == {"ph?ng h?c ; 2 room?.json; webcam 1; not 0"}


def test_the_log_says_when_the_camera_is_not_as_calibrated(room_file, tmp_path, monkeypatch):
    big, still = cv2.resize(_still(), (1280, 720)), _still()
    for i, (args, end) in enumerate((([], "; pictures of 1280x720 not 960x540"),
                                     (["--webcam", "3"], "; webcam 3 not 0; pictures of 1280x720 not 960x540"))):
        Room(monkeypatch, lambda t, out: big if t > 0.05 else still, keys={6: "q"})
        assert _run("app", "--projector", str(room_file), "--log-positions", str(tmp_path / f"{i}.csv"), *args) == 0
        first, last = (r["calibration"] for r in _rows(tmp_path / f"{i}.csv")[::5])
        assert last.endswith(end) and first == last.removesuffix("; pictures of 1280x720 not 960x540")


def test_the_log_shows_which_pictures_are_older_than_their_time(tmp_path, monkeypatch):
    """A driver that keeps 4 pictures, and work that takes 45 ms now and then: the pictures after it were waiting. The
    rule of the docstring finds them. measured_x_m holds the moment in which the camera delivered the picture."""
    now, arrived = [0.0], [0.0]
    monkeypatch.setattr(hardware, "clock", lambda: now[0])

    def frames():
        k = -1
        while k < 600:
            k = max(k + 1, int(now[0] * 60 + 1e-6) - 3)
            arrived[0] = k / 60
            now[0] = t = max(now[0], arrived[0]) + 0.0005
            now[0] += 0.002                                                # decoding comes after the time was taken
            yield t, _still((54, 96))
    for work_ms in (6, 10, 12):
        class View(_View):
            def step(self, t, frame):
                self.now[0] += 0.045 if self.log.rows % 40 == 20 else self.work_s
                self.r = _state("ball", (arrived[0], 0.0), (0.0, 0.0))
        view = View(now, work_ms / 1000)
        view.log, view.note = hardware.PositionLog(tmp_path / f"{work_ms}.csv", 60, "given", "room.json"), ""
        now[0] = 0.0
        hardware.session(frames(), view, True)
        rows = _rows(tmp_path / f"{work_ms}.csv")
        late = 1000 * np.array([float(r["picture_time_s"]) - float(r["measured_x_m"]) for r in rows])
        waited = np.array([float(r["waited_for_picture_ms"] or "nan") for r in rows])
        use = waited >= np.nanmedian(waited) / 2
        assert late.max() - late.min() > 28 and np.ptp(late[use]) < 0.2
        assert not use[0] and use.mean() > 0.6 and np.nanmin(waited) == 0.5


def test_a_recorded_clip_is_not_waited_for(tmp_path):
    view = _View([0.0], 0.0)
    view.log, view.note, view.r = hardware.PositionLog(tmp_path / "p.csv", 60, "given", "room.json"), "", _state()
    hardware.session(((i / 30, _still((54, 96))) for i in range(5)), view, True, live=False)
    assert [(r["picture_time_s"], r["waited_for_picture_ms"]) for r in _rows(tmp_path / "p.csv")][3:] == [
        ("0.1000", ""), ("0.1333", "")]


def test_an_assumed_delay_is_called_assumed_in_the_log(room_file, tmp_path, monkeypatch):
    Room(monkeypatch, lambda t, out: _still(), keys={5: "q"})
    assert _run("app", "--projector", str(room_file), "--log-positions", str(tmp_path / "p.csv")) == 0
    assert {(r["motion_to_photon_ms"], r["motion_to_photon_source"]) for r in _rows(tmp_path / "p.csv")} == {
        ("60", "assumed")}


def test_the_picture_is_out_before_its_row_is_written(room_file, tmp_path, monkeypatch):
    """A stick or a network drive can keep a write waiting. That must not hold back the marker."""
    class File(_FullDisk):
        def write(self, data):
            order.append("row")
            return super().write(data)
    room, order = Room(monkeypatch, lambda t, out: _still(), keys={8: "q"}), []
    monkeypatch.setattr(hardware, "open", lambda *a, **k: File(open(*a, **k), 10 ** 6), raising=False)
    monkeypatch.setattr(cv2, "imshow", lambda name, img: order.append(name) or room._show(name, img))
    assert _run("app", "--projector", str(room_file), "--log-positions", str(tmp_path / "p.csv")) == 0
    assert [e for e in order[1:] if e != hardware.LAPTOP] == [hardware.PROJECTOR, "row"] * 8        # [0]: a black one


@pytest.mark.parametrize("end, code, n", [("q", 0, 40), ("window", 0, 40), ("camera", 1, 40), ("ctrl+c", 130, 39),
                                          ("crash", None, 39)])
def test_position_log_is_complete_however_the_session_ends(room_file, tmp_path, monkeypatch, capsys, end, code, n):
    """And before it ends: a program that is killed closes nothing. The last two end it while frame 40 is shown."""
    f, on_disk = tmp_path / "p.csv", []
    room = Room(monkeypatch, lambda t, out: _still(), keys={40: "q"} if end == "q" else {},
                frames=40 if end == "camera" else 3000, close={40: hardware.LAPTOP} if end == "window" else None)
    key = room._key

    def wait(ms):
        on_disk.append((room.i, len(_rows(f)) if f.exists() else 0))
        if room.i == 40 and end in ("ctrl+c", "crash"):
            raise KeyboardInterrupt if end == "ctrl+c" else RuntimeError("a bug")
        return key(ms)
    monkeypatch.setattr(cv2, "waitKey", wait)
    if end == "crash":
        with pytest.raises(RuntimeError, match="a bug"):
            main(["app", "--projector", str(room_file), "--log-positions", str(f)])
    else:
        assert _run("app", "--projector", str(room_file), "--log-positions", str(f)) == code
    assert all(have == max(i - 1, 0) for i, have in on_disk) and len(_rows(f)) == n
    assert f"saved {f}: {n} rows" in capsys.readouterr().out


def test_position_log_is_checked_before_the_camera_opens(room_file, tmp_path, monkeypatch, capsys):
    """A session without its log is lost, so it does not start. A start that fails for another reason leaves no file:
    the same command would be refused the next time."""
    old, new, link = tmp_path / "old.csv", tmp_path / "new.csv", tmp_path / "link.csv"
    old.write_text("the last session")
    link.symlink_to(tmp_path / "gone.csv")
    for f, extra, why in ((old, [], "is there already and is not overwritten"), (link, [], "is there already"),
                          (tmp_path / "no" / "p.csv", [], "there is no folder"), ("", [], "cannot write"),
                          (new, ["--display", "5"], "no screen 5")):
        room = Room(monkeypatch, None)
        assert _run("app", "--projector", str(room_file), "--log-positions", str(f), *extra) == 2
        assert why in capsys.readouterr().err and not any(e[0] == "camera" for e in room.events)
    room = Room(monkeypatch, None, frames=0)
    assert _run("app", "--projector", str(room_file), "--log-positions", str(new)) == 1
    assert f"no picture came: {new} was not made" in capsys.readouterr().out
    assert old.read_text() == "the last session" and not new.exists() and room.released == 1


def test_a_full_disk_ends_the_log_and_not_the_projector(room_file, tmp_path, monkeypatch, capsys):
    f = tmp_path / "p.csv"
    monkeypatch.setattr(hardware, "open", lambda *a, **k: _FullDisk(open(*a, **k), 3000), raising=False)
    room = Room(monkeypatch, lambda t, out: _still(), keys={60: "q"})
    said = []
    lines = hardware.ProjectorView.lines
    monkeypatch.setattr(hardware.ProjectorView, "lines", lambda v: said.append(lines(v)) or said[-1])
    assert _run("app", "--projector", str(room_file), "--log-positions", str(f)) == 1 and room.i == 60
    rows, (out, err) = _rows(f), capsys.readouterr()
    assert 5 < len(rows) < 60 and f.read_bytes().endswith(b"\n") and None not in rows[-1].values()
    why = f"WARNING: the position log {f} ends after {len(rows)} rows: the disk is full"
    assert why in out and "saved" not in out and "marker on 0 of 60 frames" in out and f"refused: {why[9:]}" in err
    assert why in said[-1] and why not in said[0]                          # in the laptop's window, from then on


def test_a_position_log_whose_name_is_taken_in_the_meantime_keeps_the_throw(room_file, tmp_path, monkeypatch, capsys):
    """Another program made the file between the check and the first picture. The ball is thrown once."""
    f = tmp_path / "p.csv"
    room = Room(monkeypatch, lambda t, out: (f.exists() or f.write_text("theirs")) and _still(), keys={60: "q"})
    assert _run("app", "--projector", str(room_file), "--log-positions", str(f)) == 1 and room.i == 60
    (out, err), (kept,) = capsys.readouterr(), tmp_path.glob("p.kept-*.csv")
    assert f.read_text() == "theirs" and len(_rows(kept)) == 60 and evidence.manifest_of(kept)["complete"] is True
    assert f"saved {kept}: 60 rows" in out and f"refused: another program made {f}" in err and str(kept) in err


def test_a_disk_that_is_full_from_the_start_leaves_no_file(tmp_path, monkeypatch, capsys):
    """An empty one would be in the way of the same command later."""
    monkeypatch.setattr(hardware, "open", lambda *a, **k: _FullDisk(open(*a, **k), 100), raising=False)
    for _ in range(2):
        log = hardware.PositionLog(tmp_path / "p.csv", 60, "given", "room.json")
        for i in range(3):
            log.add(i / 60, _state())
        log.close()
        assert "ends after 0 rows: the disk is full" in capsys.readouterr().out and not any(tmp_path.iterdir())


def test_a_session_whose_position_log_was_not_saved_is_no_success(room_file, tmp_path, monkeypatch, capsys):
    """A script, or somebody who looks at the exit code, must see that the throw is not on the disk."""
    monkeypatch.setattr(hardware, "open", lambda *a, **k: _FullDisk(open(*a, **k), 0), raising=False)
    room = Room(monkeypatch, lambda t, out: _still(), keys={20: "q"})
    f = tmp_path / "p.csv"
    assert _run("app", "--projector", str(room_file), "--log-positions", str(f)) == 1 and room.i == 20
    assert "ends after 0 rows: the disk is full" in capsys.readouterr().err and not f.exists()


@pytest.mark.parametrize("gone, why", [
    ("folder", "ends after 0 rows: No such file"), ("file", "may be lost: No such file"),
    ("close", "may be lost: I/O error")])
def test_a_file_that_goes_away_is_not_called_saved(tmp_path, monkeypatch, capsys, gone, why):
    f = tmp_path / "stick" / "p.csv"
    f.parent.mkdir()
    log = hardware.PositionLog(f, 60, "given", "room.json")
    if gone == "folder":
        f.parent.rmdir()
    for i in range(3):
        log.add(i / 60, _state())
    if gone == "file":
        f.unlink()
    if gone == "close":
        def fail():
            raise OSError(5, "I/O error")
        log._file = SimpleNamespace(close=fail)
    log.close()
    out = capsys.readouterr().out
    assert f"WARNING: the position log {f} {why}" in out and "saved" not in out


def test_a_terminal_without_these_letters_does_not_end_the_session(room_file, tmp_path, monkeypatch):
    """Python writes cp1252 when the output of a Windows program goes to a file."""
    f, terminal = tmp_path / "vị trí.csv", io.BytesIO()
    f2 = tmp_path / "phòng học.json"
    f2.write_bytes(room_file.read_bytes())
    room = Room(monkeypatch, lambda t, out: _still(), keys={9: "q"})
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(terminal, encoding="cp1252", write_through=True))
    assert _run("app", "--projector", str(f2), "--log-positions", str(f)) == 0 and room.i == 9
    assert b"v? tr\xed.csv: 9 rows" in terminal.getvalue() and len(_rows(f)) == 9


# ---------------------------------------------------------------- app --g2g
ROI = (400, 200, 40, 40)


def _led_room(monkeypatch, on, finger=lambda i: False, **k):
    def picture(t, out):
        f, i = _still(), round(t * 60)
        if finger(i):
            f[200:240, 400:412] = 180
        if on(i):
            f[214:226, 414:426] = 250
        return f
    return Room(monkeypatch, picture, **k)


def test_g2g_mode_end_to_end(monkeypatch, tmp_path, capsys):
    """Six presses, a finger in the region four frames before the third: it lights the wall and is not counted."""
    start = [60 + 40 * k for k in range(6)]
    room = _led_room(monkeypatch, lambda i: any(s <= i < s + 10 for s in start),
                     lambda i: start[2] - 4 <= i < start[2] + 10, keys={320: "q"})
    lit = []
    monkeypatch.setattr(cv2, "imshow", lambda n, img: (lit.append((room.i, img[200:300].any()))
                                                       if n == hardware.PROJECTOR else None, room._show(n, img)))
    log = tmp_path / "presses.json"
    assert _run("app", "--g2g", "--led-roi", "400,200,40,40", "--display", "1", "--log", str(log)) == 0
    onsets = [i for (i, a), (_, b) in zip(lit[1:], lit) if a and not b]
    assert onsets == [s - 4 * (k == 2) for k, s in enumerate(start)]    # in the very frame
    out = capsys.readouterr().out
    third = out.split("press 3 at")[1].split("\n")[0]
    assert out.count("press ") >= 6 and "NOT COUNTED" in third and "press r" in third and "relearn()" not in out
    assert "0.5 s apart" in out
    assert "6 presses answered, not to be counted: 3" in out and "Too many" in out and "no tracker runs" in out
    p = json.loads(log.read_text())["presses"]
    assert [q["counts"] for q in p] == [True, True, False, True, True, True]
    assert [q["t"] for q in p] == pytest.approx([s / 60 for s in onsets])
    assert room.released == 1 and room.laptop


def test_g2g_keys_and_the_press_in_progress(capsys):
    view = hardware.G2GView(ROI)
    dark, led = _still(), _still()
    led[214:226, 414:426] = 250
    seq = [dark] * 40 + [led] * 5 + [dark] * 30 + [led] * 5
    for i, f in enumerate(seq):
        view.step(i / 60, f)
    assert len(view.presses) == 1
    view.close()
    assert len(view.presses) == 2 and "press 2 at 0.58 s" in capsys.readouterr().out
    view.key("n")
    assert view.presses == [] and view.summary().startswith("0 presses")
    view.key("r")
    assert view.r.state == "learn"


def test_ready_is_said_exactly_when_a_press_would_be_answered():
    """If the window says so, the next press is answered in its first frame and without a remark. If it does not, that
    is so for one frame at most (as it gets ready), or a hand is there. A remark on the last press stands apart."""
    def led(level):
        f = _still()
        f[214:226, 414:426] = level
        return f
    dark, hand = _still(), _still()
    hand[190:250, 390:450] = 40
    seq = ([dark] * 40 + [led(250)] * 6 + [dark] * 30 + [led(135)] * 6 + [dark] * 30 + [hand] * 20 + [dark] * 10
           + [led(250)] * 90 + [dark] * 30 + [None] * 3 + [dark] * 5)
    view, seen, unsaid = hardware.G2GView(ROI), set(), 0
    for i, f in enumerate(seq):
        view.step(i / 60, f)
        text = view.lines()
        assert "relearn()" not in " ".join(text)
        if view.r.led_on:
            assert text[1] == "the LED is on"
        else:
            r = copy.deepcopy(view.r)
            r.render((i + 1) / 60, led(250))
            clean, said = r.led_on is True and r.reason is None, text[1] == "ready for a press"
            unsaid = unsaid + 1 if clean and not said and f is dark else 0
            assert (clean or not said) and unsaid < 2, (i, text, r.reason)
        seen.add(tuple(s.split(":")[0] for s in text[1:]))
        if i == 100:
            assert text[1] == "ready for a press" and text[2].startswith("last press: the LED is only")
    assert {("not ready",), ("wait",), ("ready for a press",), ("the LED is on", "this press")} <= seen


def test_g2g_region_can_be_drawn(monkeypatch, capsys):
    room = _led_room(monkeypatch, lambda i: 100 <= i < 110, keys={150: "q"})
    monkeypatch.setattr(cv2, "selectROI", lambda *a: (400, 200, 130, 60))
    assert _run("app", "--g2g") == 0
    out = capsys.readouterr().out
    assert "switch the LED off before you press Enter" in out and "next time: 400,200,130,60" in out
    assert "wider than 120 px" in out and "1 presses answered" in out
    monkeypatch.setattr(cv2, "selectROI", lambda *a: (0, 0, 0, 0))
    assert _run("app", "--g2g") == 2 and "no region drawn" in capsys.readouterr().err and room.released == 2


def test_g2g_headless_on_a_recorded_clip(tmp_path, monkeypatch, capsys):
    f = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(f), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for i in range(80):
        im = np.full((240, 320, 3), 90, np.uint8)
        if 40 <= i < 46 or 60 <= i < 66:
            im[112:128, 152:168] = 255
        vw.write(im)
    vw.release()
    for name in ("imshow", "namedWindow", "waitKey"):
        monkeypatch.setattr(cv2, name, lambda *a: (_ for _ in ()).throw(AssertionError("window in headless mode")))
    assert _run("app", "--g2g", "--led-roi", "140,100,40,40", "--video", str(f), "--headless") == 0
    out = capsys.readouterr().out
    assert "2 presses answered" in out and "80 frames" in out and "at 30.0 fps" in out
    assert _run("app", "--g2g", "--headless") == 2 and "needs --led-roi" in capsys.readouterr().err
    assert _run("app", "--g2g", "--led-roi", "300,230,40,40", "--video", str(f), "--headless") == 2
    assert "is not inside the 320x240 camera frame" in capsys.readouterr().err


def test_g2g_log_is_checked_before_the_camera_opens(monkeypatch, tmp_path, capsys):
    """It is written after the last press: too late to find out. The check itself leaves nothing behind. A link to a
    file that is not there counts as taken, and so does what a session that was killed left behind."""
    left, stale = tmp_path / "left.json", tmp_path / "stale.json"
    hardware.unfinished(left).write_text("the presses of a session that was killed")
    stale.symlink_to(tmp_path / "elsewhere.json")
    before = sorted(p.name for p in tmp_path.iterdir())
    for log, why in ((tmp_path, "is there already"), (tmp_path / "no" / "p.json", "there is no folder"),
                     (stale, "is not overwritten"),
                     (left, "left.unfinished.json is left from a session that did not end")):
        room = _led_room(monkeypatch, lambda i: False, frames=5)
        assert _run("app", "--g2g", "--led-roi", "400,200,40,40", "--log", str(log)) == 2
        assert why in capsys.readouterr().err and not any(e[0] in ("camera", "open") for e in room.events)
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text("the last one")
    for f in (old, new):
        hardware.check_writable(f)
    assert old.read_text() == "the last one" and not new.exists()
    link = tmp_path / "link.json"
    link.symlink_to(new)                                                   # to a file that is not there yet
    hardware.check_writable(link)
    assert link.is_symlink() and not new.exists()
    opened = Path.open

    def appears(p, *a):                                                    # another program makes it during the check
        with open(new, "w") as f:
            f.write("not ours")
        return opened(p, *a)
    monkeypatch.setattr(Path, "open", appears)
    hardware.check_writable(new)
    assert open(new).read() == "not ours"


@pytest.mark.parametrize("how, code", [*ENDS.items(), ("no picture", 1), ("region", 2)])
def test_a_start_without_a_press_leaves_no_file(monkeypatch, tmp_path, capsys, how, code):
    """It would be in the way of the same command. Camera and windows are given back in every case."""
    room = _led_room(monkeypatch, lambda i: False)
    _ends(monkeypatch, room, "camera" if how == "no picture" else how, 0 if how == "no picture" else 20)
    roi = "5000,10,40,40" if how == "region" else "400,200,40,40"
    assert _code(how, "app", "--g2g", "--led-roi", roi, "--log", str(tmp_path / "p.json")) == code
    assert "nothing is written" in capsys.readouterr().out and not any(tmp_path.iterdir())
    assert room.released == 1 and {("close", hardware.PROJECTOR), ("close", hardware.LAPTOP)} <= set(room.events)


@pytest.mark.parametrize("how, code", ENDS.items())
def test_the_presses_are_saved_however_the_session_ends(monkeypatch, tmp_path, capsys, how, code):
    """The checkpoint holds every press that has ended, one frame later, and is gone when the log itself is there. The
    manifest says whether the session came to its end."""
    log, part, start = tmp_path / "p.json", tmp_path / "p.unfinished.json", (60, 100, 140)
    room, held = _led_room(monkeypatch, lambda i: any(s <= i < s + 10 for s in start)), {}
    get, on_disk = room.grab, lambda: len(json.loads(part.read_text())["presses"]) if part.exists() else 0
    monkeypatch.setattr(room, "grab", lambda: held.update({room.i: on_disk()}) or get())     # before the next picture
    _ends(monkeypatch, room, how, 145)                                                        # the LED is on
    assert _code(how, "app", "--g2g", "--led-roi", "400,200,40,40", "--log", str(log)) == code
    assert [held[i] for i in (69, 70, 109, 110, 144)] == [0, 1, 1, 2, 2]
    assert len(json.loads(log.read_text())["presses"]) == 3
    assert set(tmp_path.iterdir()) == {log, evidence.manifest_path(log)}
    m, why = evidence.manifest_of(log), {"q": None, "window": None, "camera": "the camera stopped"}
    assert m["complete"] == (how in ("q", "window")) and (m["problem"] is None) == m["complete"]
    assert (why.get(how, "broken off") or "") in (m["problem"] or "")
    assert f"saved {log}" in capsys.readouterr().out and room.released == 1
    assert {("close", hardware.PROJECTOR), ("close", hardware.LAPTOP)} <= set(room.events)


def test_ctrl_c_again_while_the_presses_are_saved_loses_none(monkeypatch, tmp_path, capsys):
    log, link = tmp_path / "p.json", evidence.os.link
    room = _led_room(monkeypatch, lambda i: 60 <= i < 70 or 100 <= i < 110)
    _ends(monkeypatch, room, "ctrl+c", 150)
    monkeypatch.setattr(evidence.os, "link", lambda *a: monkeypatch.setattr(evidence.os, "link", link) or (
        _ for _ in ()).throw(KeyboardInterrupt))
    assert _run("app", "--g2g", "--led-roi", "400,200,40,40", "--log", str(log)) == 130 and room.released == 1
    (out, err), (kept,) = capsys.readouterr(), tmp_path.glob("p.kept-*.json")
    assert len(json.loads(kept.read_text())["presses"]) == 2 and f"the whole result is in {kept}" in err
    assert "no manifest was written" not in out and not log.exists()


def test_a_second_session_does_not_write_over_the_presses_of_the_first(monkeypatch, tmp_path, capsys):
    log, roi = tmp_path / "p.json", ["--led-roi", "400,200,40,40"]
    _led_room(monkeypatch, lambda i: 60 <= i < 70 or 100 <= i < 110, keys={150: "q"})
    assert _run("app", "--g2g", *roi, "--log", str(log)) == 0
    first = log.read_bytes()
    room = _led_room(monkeypatch, lambda i: 60 <= i < 70, keys={150: "q"})
    assert _run("app", "--g2g", *roi, "--log", str(log)) == 2 and log.read_bytes() == first
    assert "is not overwritten" in capsys.readouterr().err and not any(e[0] in ("camera", "open") for e in room.events)


def test_a_name_that_is_taken_during_the_session_keeps_both(monkeypatch, tmp_path, capsys):
    log = tmp_path / "p.json"
    room = _led_room(monkeypatch, lambda i: i == 120 and log.write_text("theirs") and False or 60 <= i < 70,
                     keys={150: "q"})
    assert _run("app", "--g2g", "--led-roi", "400,200,40,40", "--log", str(log)) == 1 and room.released == 1
    got, (kept,) = capsys.readouterr(), tmp_path.glob("p.kept-*.json")
    assert log.read_text() == "theirs" and len(json.loads(kept.read_text())["presses"]) == 1 and str(kept) in got.out
    assert "is there already" in got.err


@pytest.mark.parametrize("full_from, held", [(1, 0), (3, 2)])
def test_a_full_disk_loses_no_press_that_was_on_it(monkeypatch, tmp_path, capsys, full_from, held):
    """The window says so while there is time to do something. What the disk took stays readable."""
    log, synced, sync = tmp_path / "p.json", [], evidence.os.fsync

    def fsync(fd):
        synced.append(fd)
        if len(synced) >= full_from:
            raise OSError(28, "No space left on device")
        sync(fd)
    monkeypatch.setattr(evidence.os, "fsync", fsync)
    said, lines = [], hardware.G2GView.lines
    monkeypatch.setattr(hardware.G2GView, "lines", lambda v: said.append(" ".join(lines(v))) or lines(v))
    room = _led_room(monkeypatch, lambda i: any(s <= i < s + 10 for s in (60, 100, 140, 180)), keys={220: "q"})
    assert _run("app", "--g2g", "--led-roi", "400,200,40,40", "--log", str(log)) == 1 and room.released == 1
    got, files = capsys.readouterr(), {p.name: p.read_text() for p in tmp_path.iterdir()}
    assert "4 presses answered" in got.out and "No space left" in got.out and "saved" not in got.out
    assert "No space left" in said[-1] and "No space left" not in said[0]
    if not held:
        assert files == {}
    else:
        d = json.loads(files.pop("p.unfinished.json"))
        assert files == {} and len(d["presses"]) == held and d["unfinished"] is True and "p.unfinished.json" in got.out


def test_a_disk_that_is_slow_and_fails_says_both(monkeypatch, tmp_path):
    now = [0.0]
    monkeypatch.setattr(hardware, "clock", lambda: now[0])

    def fsync(fd):
        now[0] = 0.5
        raise OSError(5, "I/O error")
    monkeypatch.setattr(evidence.os, "fsync", fsync)
    view = hardware.G2GView((80, 40, 30, 30), tmp_path / "p.json")
    view.presses, view._new = [{"t": 0.0, "counts": True, "lit_s": 0.1}], True
    view.shown(0, None)
    assert "the last press is not in p.unfinished.json: " in view.problem and "needed 500 ms" in view.problem


@pytest.mark.parametrize("n_at, before, after, n_during", [(240, 4, 0, 4), (130, 2, 2, 0), (65, 1, 3, 0)])
def test_the_key_n_loses_no_press(monkeypatch, tmp_path, capsys, n_at, before, after, n_during):
    """It belongs before the film. Pressed after it, the presses of the film are still there, though nothing uses them;
    also while the session goes on. Pressed while the LED is on, that press is one from before it and not two."""
    log, part, start = tmp_path / "p.json", tmp_path / "p.unfinished.json", (60, 107, 169, 210)
    room, held = _led_room(monkeypatch, lambda i: any(s <= i < s + 10 for s in start), keys={n_at: "n", 250: "q"}), {}
    get = room.grab
    monkeypatch.setattr(room, "grab", lambda: held.update({room.i: part.read_text() if part.exists() else ""}) or get())
    assert _run("app", "--g2g", "--led-roi", "400,200,40,40", "--log", str(log)) == 0
    d, out = json.loads(log.read_text()), capsys.readouterr().out
    assert [len(p) for p in d["before_n"]] == [before] and len(d["presses"]) == after
    assert f"counting from 1 again: the {before} presses until now stay in the file" in out
    assert f"{after} presses answered since the last n, {before} before it" in out
    assert ("no press came after the last n, so this log fits no film" in out) == (not after)
    if n_during:
        assert [len(p) for p in json.loads(held[n_at + 2])["before_n"]] == [n_during]
    why = hardware.latency_verdict(_clean()[0], 50, d)["reasons"][0]["text"]                # does not fit: say so
    assert f"; {before} presses from before the key n are in it and are not used" in why


@pytest.mark.parametrize("hand_until, odd", [(None, ()), (75, ()), (100, ()), (None, (64, 65))])
def test_n_during_a_press_costs_no_later_one(monkeypatch, hand_until, odd):
    """A hand at the LED from when it goes off until the next press: no picture in between can be judged. Or pictures
    that cannot be used in the middle of the press: its end is not one more press, with the key or without."""
    def presses(key_at):
        view = hardware.G2GView((400, 200, 40, 40))
        for i in range(170):
            f = _still()
            if hand_until and 70 <= i < hand_until:
                f[150:300, 380:398], f[205:215, 402:438] = 30, 25
            if any(s <= i < s + 10 for s in (60, 100, 140)):
                f[214:228, 412:428] = 250
            view.step(i / 60, f[:500] if i in odd else f)
            if i == key_at:
                view.key("n")
        return [len(p) for p in view.before_n], len(view.presses)
    assert presses(62) == ([1], 2) and presses(None) == ([], 3)


KILLED = """
import os, sys
import numpy as np
from livewall import evidence, hardware
view = hardware.G2GView((400, 200, 40, 40), sys.argv[1])
dark = np.full((540, 960, 3), 90, np.uint8)
led = dark.copy()
led[214:226, 414:426] = 250
for i in range(400):
    if i == 145:                                   # killed while the third press is on, or while it is written
        os._exit(9)
    view.step(i / 60, led if i in range(60, 70) or i in range(100, 110) or i >= 140 else dark)
    if sys.argv[2] == "writing" and len(view.presses) == 2:
        evidence.os.replace = lambda *a: os._exit(9)
    view.shown(i / 60, None)
"""


@pytest.mark.parametrize("when, held", [("between", 2), ("writing", 1)])
def test_a_killed_program_loses_the_last_press_at_most(tmp_path, capsys, when, held):
    """A real process that ends without any cleaning up. Its presses can still be used, but never as a finished log."""
    log = tmp_path / "p.json"
    done = subprocess.run([sys.executable, "-c", KILLED, str(log), when], cwd=Path(hardware.__file__).parents[1])
    left = json.loads(hardware.unfinished(log).read_text())
    assert done.returncode == 9 and not log.exists() and len(left["presses"]) == held and left["unfinished"] is True
    v = hardware.latency_verdict(_clean()[0], 50, {**_clean()[1], "unfinished": True})
    assert v["status"] == "open" and [r["code"] for r in v["reasons"]] == ["log_unfinished"]


def _buffered(now, shot, picture, n):
    """A 60 fps camera whose driver keeps 4 pictures, on the clock now[0]. shot[0]: when the picture was taken."""
    k = -1
    while k < n:
        k = max(k + 1, int(now[0] * 60 + 1e-6) - 3)
        shot[0] = k / 60
        now[0] = t = max(now[0], shot[0]) + 0.0005
        yield t, picture(k)


@pytest.mark.parametrize("flush_ms, late_ms, press_late_ms", [
    (5, 0, 0), (20, 5, 0), (50, 35, 0), (250, 52, 0), (320, 55, 25), (400, 52, 102)])
def test_a_slow_disk_is_paid_between_the_presses(monkeypatch, tmp_path, capsys, flush_ms, late_ms, press_late_ms):
    """Simulated: presses 0.3 s apart, the shortest that the guide allows. The pictures after a press pay what the wait
    for the camera does not cover, and the loop has caught up when the next press comes. A disk so slow that it has not
    is said: the film would show that delay, counted from the LED, as the wall's."""
    now, shot, seen = [0.0], [0.0], []
    monkeypatch.setattr(hardware, "clock", lambda: now[0])
    monkeypatch.setattr(evidence.os, "fsync", lambda fd: now.__setitem__(0, now[0] + flush_ms / 1000))
    dark, led = _still((108, 192)), _still((108, 192))
    led[48:60, 88:100] = 250

    class View(hardware.G2GView):
        def step(self, t, frame):
            out = super().step(t, frame)
            now[0] += 0.001
            seen.append((now[0] - 0.0015, 1000 * (now[0] - shot[0]) - 1.5, bool(self.r.led_on)))
            return out
    view = View((80, 40, 30, 30), tmp_path / "p.json")
    hardware.session(_buffered(now, shot, lambda k: led if k >= 60 and (k - 60) % 25 < 7 else dark, 600), view, True)
    answered = [60 * t for (t, _, on), (_, _, before) in zip(seen[1:], seen) if on and not before]
    lit = [1000 / 60 * ((k - 60 + 1e-6) % 25) for k in answered]                              # since the LED went on
    assert max(late for _, late, _ in seen) == pytest.approx(late_ms, abs=0.6) and len(lit) >= 22
    assert max(lit) == pytest.approx(press_late_ms, abs=0.6)
    out = capsys.readouterr().out
    assert ("the answer to the next one may be late" in out) == (flush_ms > 200) == bool(view.problem)
    view.close()
    assert len(json.loads((tmp_path / "p.json").read_text())["presses"]) == len(lit)


@pytest.mark.parametrize("row_ms, late_ms", [(1, 0), (5, 0), (20, 58), (50, 58)])
def test_a_disk_slower_than_the_camera_holds_the_marker_back(monkeypatch, tmp_path, capsys, row_ms, late_ms):
    """Simulated: 10 ms of work for a picture. A row is written after every picture: the next one pays for it as soon
    as both together take longer than the camera."""
    now, shot, late = [0.0], [0.0], []
    monkeypatch.setattr(hardware, "clock", lambda: now[0])

    class Slow(_FullDisk):
        def write(self, data):
            now[0] += row_ms / 1000
            return super().write(data)

    class View(_View):
        def step(self, t, frame):
            now[0] += 0.010
            late.append(1000 * (now[0] - shot[0]) - 10.5)
    monkeypatch.setattr(hardware, "open", lambda *a, **k: Slow(open(*a, **k), 10 ** 6), raising=False)
    view = View(now, 0.0)
    view.log, view.note, view.r = hardware.PositionLog(tmp_path / "p.csv", 60, "given", "room.json"), "", _state()
    hardware.session(_buffered(now, shot, lambda k: _still((54, 96)), 600), view, True)
    view.log.close()
    assert np.median(late) == pytest.approx(late_ms, abs=0.6) and len(_rows(tmp_path / "p.csv")) == len(late)
    assert ("this computer is slower than the camera" in capsys.readouterr().out) == bool(late_ms)


def test_the_disk_is_used_after_the_picture_is_out(monkeypatch, tmp_path):
    room, order, keep = _led_room(monkeypatch, lambda i: 60 <= i < 70, keys={90: "q"}), [], evidence.checkpoint
    monkeypatch.setattr(cv2, "imshow", lambda n, img: order.append((room.i, n)) or room._show(n, img))
    monkeypatch.setattr(evidence, "checkpoint", lambda *a: order.append((room.i, "disk")) or keep(*a))
    assert _run("app", "--g2g", "--led-roi", "400,200,40,40", "--log", str(tmp_path / "p.json")) == 0
    assert [e for e in order if e[0] == 70 and e[1] != hardware.LAPTOP] == [(70, hardware.PROJECTOR), (70, "disk")]
    assert sum(e[1] == "disk" for e in order) == 1


def test_a_camera_that_stops_is_said(monkeypatch, capsys):
    room = _led_room(monkeypatch, lambda i: False, frames=50)
    assert _run("app", "--g2g", "--led-roi", "400,200,40,40") == 1
    got = capsys.readouterr()
    assert "the camera stopped after 50 frames" in got.err and "0 presses answered" in got.out and room.released == 1
    for args in (["--led-roi", "400,200,40,40"], []):                  # without a region: nothing to draw on
        room = _led_room(monkeypatch, lambda i: False, frames=0)
        assert _run("app", "--g2g", *args) == 1 and "no frame" in capsys.readouterr().err and room.released == 1


def test_an_opencv_error_is_told_without_a_traceback(monkeypatch, capsys):
    room = _led_room(monkeypatch, lambda i: False)

    def fail(*a):
        raise cv2.error("OpenCV: the window system is gone")
    monkeypatch.setattr(cv2, "waitKey", fail)
    assert _run("app", "--g2g", "--led-roi", "400,200,40,40") == 2
    assert "livewall app: OpenCV: the window system is gone" in capsys.readouterr().err and room.i <= 1


# ---------------------------------------------------------------- g2g --video
def _film(lat, reasons=None, sd=0.04):
    """A result of analyze_video (its contract): latencies in ms, None for a press refused with reasons[i]. Pressed as
    people do when asked for one every half second."""
    t = (3.2 + np.cumsum(np.random.default_rng(3).normal(0.5, sd, len(lat)))).tolist()
    ev = [{"t_event_s": a, "latency_ms": m} for a, m in zip(t, lat) if m is not None]
    re = [{"t_event_s": a, "reason": (reasons or {}).get(i, "no_response")}
          for i, (a, m) in enumerate(zip(t, lat)) if m is None]
    return {"events": ev, "refused": re, "unmatched_wall_rises": 0, "reason": None,
            "warnings": ["w1", "too short maybe"],
            "clock": {"capture_fps": 240.0, "source": "tag", "refresh_hz": 60.0, "confirmed": True},
            "summary": {"n_presses": len(lat), "n": len(ev), "may_be_too_good": ["too short maybe"]}}, t


def _log(t, bad=(), clock=-1.7, lead=0.0):
    return {"presses": [{"t": x + clock - (lead if i in bad else 0), "lit_s": 0.2 + lead, "counts": i not in bad}
                        for i, x in enumerate(t)]}


def _lines(res, made=None, log=None):
    return "\n".join(hardware.latency_lines(hardware.latency_verdict(res, made, log)))


def test_latency_report_counts_unanswered_presses_as_infinitely_late():
    res, _ = _film([50.0] * 30 + [58.0, None])
    text = _lines(res, 33)
    assert "p95 50.0 (AC-6.2)" in text and "the 1 unanswered presses as infinitely late: 58.0 ms" in text
    assert "- 33 presses were made, the film shows 32" in text and "MAY BE TOO GOOD: too short maybe" in text
    assert text.count("too short maybe") == 1 and "warning: w1" in text and "no tracker ran" in text
    assert "clock: 240.0 fps (tag), wall on a 60.0 Hz grid, confirmed" in text
    text = _lines(_film([50.0] * 10 + [None])[0])
    assert "as infinitely late: infinite" in text and "--presses N" in text and "NOT A GATE RESULT YET" not in text
    assert "NOT A GATE RESULT, FILM AGAIN" in text and "- film again: at least 50 presses" in text
    text = _lines(_film([None] * 4)[0], 4)
    assert "no press was timed. Are the two regions right" in text and "latency ms" not in text
    text = _lines(_film([50.0] * 10 + [None], {10: "led_double_rise"})[0], 11)
    assert "the 0 unanswered presses as infinitely late: 50.0 ms" in text and "led_double_rise" in text
    assert "1 presses could not be timed" in text and "no answer from the wall" not in text


# A film with nothing to complain about: 50 presses at uneven intervals of 0.5 to 1.1 s, matched by the real left_out.
UNEVEN = np.cumsum([0.5 + 0.02 * ((7 * k * k + 3 * k) % 31) for k in range(60)]).tolist()


def _clean(n=50, ms=50.0, bad=0, refused=(), timed=None):
    """(result of analyze_video, log): n presses, `bad` of them marked by the app, reasons `refused` for the last."""
    t = UNEVEN[:n]
    lat = [ms + i % 3 for i in range(n - len(refused))][:timed]
    why = list(refused) + ["wall_low_snr"] * (n - len(refused) - len(lat))
    res = {"events": [{"t_event_s": a, "latency_ms": m} for a, m in zip(t, lat)],
           "refused": [{"t_event_s": a, "reason": r} for a, r in zip(t[len(lat):], why)], "unmatched_wall_rises": 0,
           "reason": None, "warnings": [], "transfer": "bt709", "exposure_drift": 1.01, "rolling_shutter_ms_max": 0.1,
           "clock": {"capture_fps": 240.0, "source": "file", "refresh_hz": np.float64(60.0), "confirmed": np.True_},
           "summary": {"n_presses": n, "n": len(lat), "may_be_too_good": []}}
    return res, _log(t, bad=set(range(3, 3 + 5 * bad, 5)))


def test_eight_presses_of_fifty_left_out_is_no_result_and_the_film_stays():
    """It said "too many left out" and, three lines later, "Delete the film"."""
    res, log = _clean(bad=8)
    assert hardware.left_out(log, UNEVEN[:50]) == ([3, 8, 13, 18, 23, 28, 33, 38], None)
    v = hardware.latency_verdict(res, 50, log)
    assert v["status"] == "retake" and [r["code"] for r in v["reasons"]] == ["too_many_left_out"]
    assert v["presses"] == {"made": 50, "shown": 50, "left_out": 8, "timed": 42, "refused": 0, "silent": 0}
    assert v["latency_ms"]["median"] == 51.0 and v["targets"]["AC-6.2"]["met"] is None       # kept, but judged no more
    assert "8 of 50" in "\n".join(hardware.latency_lines(v)) and "keep the film" in hardware.film_line(v, "r.json")


def _with(res, log, **change):
    for k, v in change.items():
        if k == "doubt":
            res["summary"]["may_be_too_good"] = res["warnings"] = [v]
        else:
            res["clock"] = v and {**res["clock"], **v}
    return res, log


@pytest.mark.parametrize("film, made, status, codes", [
    (_clean(), 50, "complete", []),
    (_clean(60, bad=6), 60, "complete", []),
    (_clean(bad=5), 50, "complete", []),                                        # one in ten is not more than that
    (_clean(bad=6), 50, "retake", ["too_many_left_out"]),
    (_clean(49), 49, "retake", ["too_few_presses"]),
    (_clean(50), 49, "retake", ["press_count_mismatch", "too_few_presses"]),
    (_clean(49), 50, "retake", ["press_count_mismatch", "too_few_presses"]),
    (_clean(51), 50, "open", ["press_count_mismatch"]),
    (_clean(), None, "open", ["press_count_missing"]),
    ((_clean()[0], None), 50, "open", ["log_missing"]),
    ((_clean()[0], _log(np.cumsum(np.random.default_rng(1).uniform(0.4, 1.2, 50)))), 50, "open", ["log_does_not_fit"]),
    ((_clean()[0], {"presses": []}), 50, "open", ["log_does_not_fit"]),
    (_clean(refused=["no_response"]), 50, "open", ["silent_presses"]),
    (_clean(refused=["wall_low_snr"] * 2 + ["no_response"]), 50, "open", ["silent_presses", "refused_presses"]),
    (_with(*_clean(), clock={"confirmed": False}), 50, "open", ["clock_not_confirmed"]),
    (_with(*_clean(), clock={"source": None, "confirmed": False}), 50, "open", ["clock_unknown"]),
    (_with(*_clean(), clock=None), 50, "open", ["clock_unknown"]),
    (_with(*_clean(), doubt="LED burnt out"), 50, "open", ["may_be_too_good"]),
    (_clean(timed=1), 50, "open", ["refused_presses", "no_sd"]),
    (_clean(timed=0), 50, "open", ["refused_presses", "nothing_timed", "no_sd"])])
def test_what_keeps_a_measurement_from_being_complete(film, made, status, codes):
    """Every reason by itself, on a film that has nothing else against it. Text and status come from the same place."""
    v = hardware.latency_verdict(film[0], made, film[1])
    text = "\n".join(hardware.latency_lines(v))
    assert (v["status"], [r["code"] for r in v["reasons"]]) == (status, codes)
    assert all(r["text"] in text for r in v["reasons"])
    assert ("COMPLETE: " in text, "NOT A GATE RESULT" in text, "FILM AGAIN" in text) == (
        status == "complete", status != "complete", status == "retake")
    assert ("may be deleted" in hardware.film_line(v, "r.json")) == (status == "complete")
    assert "may be deleted" not in hardware.film_line(v) and "delete" not in text.lower()
    assert all((t["met"] is None) == (status != "complete") for t in v["targets"].values())
    assert v == json.loads(evidence.to_json(v))                                  # nothing in it that JSON does not know


def test_presses_at_even_intervals_need_a_new_film():
    res, _ = _clean()
    t = [3 + 0.5 * i for i in range(50)]
    for e, a in zip(res["events"], t):
        e["t_event_s"] = a
    v = hardware.latency_verdict(res, 50, _log(t, bad={7}))
    assert v["status"] == "retake" and [r["code"] for r in v["reasons"]] == ["log_ambiguous"]
    assert v["log"] == {"presses": 50, "not_to_count": 1, "problem": hardware.EVENLY, "film_presses_not_in_it": [],
                        "not_in_the_film_s": [], "unfinished": False} and v["presses"]["left_out"] == 0


@pytest.mark.parametrize("keep", [49, 45, 40, 30])
def test_presses_that_the_log_does_not_know_keep_it_open(keep):
    """`n` pressed late, or the app started late: two fingers before that stayed in, and it said "COMPLETE"."""
    res, log = _clean(bad=5)
    v = hardware.latency_verdict(res, 50, {"presses": log["presses"][50 - keep:]})
    assert v["status"] == "open" and [r["code"] for r in v["reasons"]] == ["presses_not_in_log"]
    assert v["log"]["film_presses_not_in_it"] == list(range(1, 51 - keep)) and f"know {50 - keep} presses" in "\n".join(
        hardware.latency_lines(v))


def test_presses_that_only_the_log_has():
    """Before the first press of the film and after the last one that is normal. Between them, one of the two is
    wrong."""
    res, log = _clean(60, bad=5)
    for part, status in ((slice(0, 50), "complete"), (slice(10, 60), "complete"), (slice(5, 55), "complete")):
        cut = {**res, "events": res["events"][part], "summary": {**res["summary"], "n_presses": 50}}
        assert hardware.latency_verdict(cut, 50, log)["status"] == status
    cut = {**res, "events": res["events"][:20] + res["events"][21:51], "summary": {**res["summary"], "n_presses": 50}}
    v = hardware.latency_verdict(cut, 50, log)
    assert (v["status"], [r["code"] for r in v["reasons"]]) == ("open", ["log_press_not_in_film"])
    assert v["log"]["not_in_the_film_s"] == pytest.approx([UNEVEN[20]], abs=0.06)
    assert f"(at {v['log']['not_in_the_film_s'][0] - UNEVEN[0]:.2f} s)" in "\n".join(hardware.latency_lines(v))


def _late(ms, latency_ms, **change):
    """The verdict for a film whose press 21 the app saw this much later than the film."""
    res, log = _clean()
    res["events"][20]["latency_ms"] = latency_ms
    log["presses"][20] = {**log["presses"][20], "t": log["presses"][20]["t"] + ms / 1000, **change}
    return hardware.latency_verdict(res, 50, log)


@pytest.mark.parametrize("ms", [17, 60, 95])
def test_a_press_that_the_app_saw_late_is_one_slow_press(ms):
    """The webcam skipped pictures. It was missing on both sides, and a valid slow result was not final."""
    v = _late(ms, 50.0 + ms)
    assert v["status"] == "complete" and v["latency_ms"]["max"] == 50.0 + ms
    assert v["log"]["film_presses_not_in_it"] == v["log"]["not_in_the_film_s"] == []


@pytest.mark.parametrize("contradiction", [
    dict(ms=150, latency_ms=50.0),                                      # the wall answered before the app saw it
    dict(ms=95, latency_ms=145.0, counts=False)])                       # marked, and yet not left out
def test_two_presses_that_are_not_the_same_stay_a_contradiction(contradiction):
    v = _late(**contradiction)
    assert v["status"] == "open" and v["log"]["film_presses_not_in_it"] == [21]
    assert [r["code"] for r in v["reasons"]] == ["presses_not_in_log", "log_press_not_in_film"]


@pytest.mark.parametrize("late_s, alone", [(0.5, []), (1.5, [20])])
def test_a_press_that_nothing_answered_goes_with_a_log_press_within_a_second(late_s, alone):
    """Later than that it is another press, which the film does not show."""
    film = [t + 3.0 * (k > 20) for k, t in enumerate(UNEVEN[:50])]                          # time enough after press 21
    log = _log(film)
    log["presses"][20]["t"] += late_s
    unlogged, unfilmed = hardware.without_partner(log, film, [None if k == 20 else 50.0 for k in range(50)])
    assert unlogged == alone and unfilmed == pytest.approx([film[20] + late_s] * len(alone), abs=0.06)


def test_presses_so_short_that_one_picture_has_them():
    """A tap of 30 ms and a webcam with 30 pictures a second: the log's time can also be a little before the film's."""
    res, log = _clean()
    t = np.ceil(np.array(UNEVEN[:50]) * 30 + 0.3) / 30
    log = {"presses": [{"t": a, "lit_s": 0.0, "counts": True} for a in t.tolist()]}
    shift, _ = hardware.log_shift(log, UNEVEN[:50])
    alone = [j for j, x in enumerate(UNEVEN[:50])
             if not any(hardware._same_press(p, x - shift) for p in log["presses"])]
    assert len(alone) > 5 and hardware.latency_verdict(res, 50, log)["status"] == "complete"
    log["presses"][alone[0]]["counts"] = False
    v = hardware.latency_verdict(res, 50, log)
    assert v["status"] == "open" and v["log"]["film_presses_not_in_it"] == [alone[0] + 1]
    log["presses"][alone[0]]["counts"] = True
    del log["presses"][alone[1]]                                        # the camera missed this one altogether
    v = hardware.latency_verdict(res, 50, log)
    assert [r["code"] for r in v["reasons"]] == ["presses_not_in_log"]
    assert v["log"]["film_presses_not_in_it"] == [alone[1] + 1]


def test_a_press_that_the_app_saw_twice_is_left_out_once():
    """The contact opened for one webcam picture. It made 6 of 5, and with 50 presses that is a new film."""
    res, log = _clean(bad=5)
    p = log["presses"][8]
    log["presses"].insert(9, {**p, "t": p["t"] + 0.04, "lit_s": p["lit_s"] - 0.04})
    v = hardware.latency_verdict(res, 50, log)
    assert hardware.left_out(log, UNEVEN[:50])[0] == [3, 8, 13, 18, 23]
    assert v["status"] == "complete" and v["presses"]["left_out"] == 5 == sum(e["left_out"] for e in v["each"])


def test_a_refused_film_also_says_what_else_is_wrong():
    """Everything the operator can put right before the next film, not only the first thing."""
    res, log = _clean(bad=8)
    res = {**_with(res, None, doubt="LED burnt out")[0], "reason": "clock_jumps"}
    codes = lambda *a: [r["code"] for r in hardware.latency_verdict(res, *a)["reasons"]]                  # noqa: E731
    assert codes(49, log) == ["clock_jumps", "press_count_mismatch", "too_few_presses", "too_many_left_out",
                              "may_be_too_good"]
    assert codes(None, {"presses": []}) == ["clock_jumps", "press_count_missing", "log_does_not_fit", "may_be_too_good"]
    v = hardware.latency_verdict(res, 49, log)
    text = "\n".join(hardware.latency_lines(v))
    assert v["status"] == "refused" and text.count("REFUSED") == 1 and "film again" not in text
    assert "- 49 presses were made" in text and "MAY BE TOO GOOD: LED burnt out" in text


def test_a_film_refused_before_the_presses_were_looked_for_says_nothing_about_them():
    """It said that 50 presses were made and the film shows 0. Nobody had looked."""
    res, log = _clean(0)[0], _clean()[1]
    for reason, clock in (("capture_rate_unknown", None), ("capture_fps_contradicts", {"capture_fps": None})):
        v = hardware.latency_verdict({**res, "reason": reason, "clock": clock}, 50, log)
        assert v["status"] == "refused" and [r["code"] for r in v["reasons"]] == [reason]
        v = hardware.latency_verdict({**res, "reason": reason, "clock": clock})
        assert [r["code"] for r in v["reasons"]] == [reason, "press_count_missing", "log_missing"]
        assert "REFUSED: " + reason in "\n".join(hardware.latency_lines(v))


def test_a_slow_wall_is_a_complete_measurement():
    """The limits are the owner's (acceptance.yaml). To miss one is a finding, not a reason to film again."""
    gates = {g["id"]: g for g in yaml.safe_load(Path("acceptance.yaml").read_text())["gates"]}
    assert {k: v[1] for k, v in hardware.TARGETS.items()} == {k: gates[k]["value"] for k in ("AC-6.2", "AC-6.3")}
    for ms, met in ((57.0, True), (58.0, True), (58.01, False), (85.0, False)):            # p95 = ms + 2
        v = hardware.latency_verdict(_clean(ms=ms)[0], 50, _clean()[1])
        text = "\n".join(hardware.latency_lines(v))
        assert v["status"] == "complete" and v["targets"]["AC-6.2"]["met"] is met and v["targets"]["AC-6.3"]["met"]
        assert f"AC-6.2: p95 {ms + 2:.2f} ms, at most 60 ms: {'met' if met else 'MISSED'}" in text
        assert "film again" not in text.lower().replace("no reason to film again", "")
        assert "may be deleted after somebody has reviewed" in hardware.film_line(v, "r.json")


def test_unanswered_presses_stay_infinitely_late_in_the_file():
    v = hardware.latency_verdict(_clean(refused=["no_response"] * 5)[0], 50, _clean()[1])
    assert v["latency_ms"]["p95"] == 52.0 and v["latency_ms"]["p95_silent_as_infinite"] == "infinite"
    assert v["presses"]["silent"] == v["presses"]["refused"] == 5 and v["each"][-1]["latency_ms"] is None
    assert "as infinitely late: infinite" in "\n".join(hardware.latency_lines(v))


def test_every_doubt_and_the_reason_of_a_refused_film_are_printed():
    """The lists of analyze_video may grow: they are printed as they come."""
    res, _ = _film([50.0] * 5)
    res["warnings"] = [f"doubt {i}" for i in range(7)]
    res["summary"]["may_be_too_good"] = ["doubt 1", "doubt 3", "doubt 5", "doubt 6"]
    text = _lines(res, 5)
    assert all(f"{'MAY BE TOO GOOD' if i in (1, 3, 5, 6) else 'warning'}: doubt {i}" in text for i in range(7))
    res = {**_film([None] * 5)[0], "reason": "hdr_film", "clock": None, "warnings": ["film again without HDR"]}
    text = _lines(res, 5)
    assert "clock: ? fps (not known)" in text and "REFUSED: hdr_film" in text and "film again without HDR" in text
    assert "latency ms" not in text and "LED region" not in text
    res = {**_film([None] * 5)[0], "reason": "led_never_lights_up"}
    assert "Is the LED region right?" in _lines(res, 5) and "film again" not in _lines(res, 5)


def test_only_presses_marked_by_the_app_are_left_out():
    """A finger 0.1 s ahead made one latency too short. A late press (90 ms) is real delay and stays."""
    lat = [50.0] * 40
    lat[7], lat[20] = 12.0, 90.0
    res, t = _film(lat)
    skip, why = hardware.left_out(_log(t, bad={7}, lead=0.1), t)
    assert skip == [7] and why is None
    text = _lines(res, 40, _log(t, bad={7}, lead=0.1))
    assert "39 timed, 0 refused, 1 left out" in text and "max 90.0" in text and "press 8 at" in text
    assert text.split("press 8 at")[1].split("\n")[0].endswith("left out: the app said do not count this press")
    r = np.random.default_rng(0)
    for fps in (30, 60):                                               # the app knows its presses to a camera frame
        jitter = r.uniform(0, 1 / fps, 40)
        assert hardware.left_out(_log(np.array(t) + jitter, bad={3, 30}), t) == ([3, 30], None)
        late = _log((np.array(t) + jitter)[5:], bad={2})               # five presses before the app counted
        assert hardware.left_out(late, t) == ([7], None)
        some = _log((np.array(t) + jitter)[[i for i in range(40) if i not in (4, 9)]], bad={2})      # it missed two
        assert hardware.left_out(some, t) == ([2], None)
    many = _lines(res, 40, _log(t, bad=set(range(6))))
    assert "too many presses left out" in many


def test_presses_like_a_metronome_leave_nothing_out():
    """Shifted by one press the log fits as well: leaving out the neighbour would be worse than leaving out none."""
    for sd in (0.0, 0.004):
        t = np.array(_film([50.0] * 40, sd=sd)[1])
        for log in (_log(t, bad={7}), _log(t[1:], bad={7}), _log(t[:-3], bad={7})):
            skip, why = hardware.left_out(log, t)
            assert skip == [] and "evenly spaced" in why


def test_a_log_of_another_film_leaves_nothing_out():
    res, t = _film([50.0] * 40)
    other = np.cumsum(np.random.default_rng(1).uniform(0.4, 1.2, 40))
    skip, why = hardware.left_out(_log(other, bad={1, 2}), t)
    assert skip == [] and "found in the film" in why
    text = _lines(res, 40, _log(other, bad={1, 2}))
    assert "- the log does not fit" in text and "40 timed" in text
    assert hardware.left_out({"presses": []}, t) == ([], "fewer than 3 presses to compare")


def test_g2g_video_command(tmp_path, monkeypatch, capsys):
    f, log = tmp_path / "phone.mp4", tmp_path / "log.json"
    f.write_bytes(b"film")
    res, t = _film([50.0, 52.0, 54.0, 56.0])
    log.write_text(json.dumps(_log(t)))
    asked = {}

    def analyze(path, led, wall, **k):
        asked.update(k, path=path, led=led, wall=wall)
        return res
    monkeypatch.setattr(hardware.video, "analyze_video", analyze)
    base = ["g2g", "--video", str(f), "--led-roi", "1,2,30,40", "--wall-roi", "5,6,70,80"]
    assert _run(*base, "--presses", "4", "--log", str(log), "--capture-fps", "240", "--exposure-ms", "2") == 0
    assert asked == {"path": str(f), "led": (1, 2, 30, 40), "wall": (5, 6, 70, 80), "capture_fps": 240.0,
                     "exposure_s": 0.002, "transfer": None, "display_hz": 60.0}
    assert "max 56.0" in capsys.readouterr().out
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda q: "5" if "How many times did you press" in q else "")
    assert _run(*base) == 0 and "5 presses were made, the film shows 4" in capsys.readouterr().out
    res["reason"] = "unknown_capture_rate"
    res["events"] = []
    assert _run(*base, "--presses", "4") == 1
    got = capsys.readouterr()
    assert "REFUSED: unknown_capture_rate" in got.out and "refused: unknown_capture_rate" in got.err
    assert "keep the film" in got.out and "NOT A GATE" not in got.out


@pytest.fixture
def g2g(tmp_path, monkeypatch):
    """`g2g` on a film with nothing against it: call it with more arguments."""
    res, log = _clean()
    (tmp_path / "phone.mp4").write_bytes(b"film")
    (tmp_path / "log.json").write_text(json.dumps(log))
    monkeypatch.setattr(hardware.video, "analyze_video", lambda *a, **k: res)
    call = SimpleNamespace(res=res, out=tmp_path / "result.json", run=lambda *more: _run(
        "g2g", "--video", str(tmp_path / "phone.mp4"), "--led-roi", "1,2,30,40", "--wall-roi", "5,6,70,80",
        "--presses", "50", "--log", str(tmp_path / "log.json"), *more))
    return call


def test_the_verdict_is_written_and_only_then_the_film_may_go(g2g, capsys):
    assert g2g.run() == 0
    out = capsys.readouterr().out
    assert "COMPLETE" in out and "keep the film: this result is in no file (--out FILE)" in out
    assert g2g.run("--out", str(g2g.out)) == 0
    out, v = capsys.readouterr().out, json.loads(g2g.out.read_text())
    assert v["status"] == "complete" and len(v["each"]) == 50 and v["clock"]["refresh_hz"] == 60.0
    assert v["exposure_drift"] == 1.01 and v["reasons"] == [] and v["presses"]["made"] == 50
    folder = g2g.out.parent
    assert v["made_from"] == {
        "film": evidence.describe(folder / "phone.mp4"), "log": evidence.describe(folder / "log.json"),
        "led_roi": [1, 2, 30, 40], "wall_roi": [5, 6, 70, 80], "capture_fps": None, "exposure_ms": None,
        "transfer": None, "display_hz": 60.0} and str(folder) not in g2g.out.read_text()
    assert out.rstrip().endswith(f"may be deleted after somebody has reviewed this result, if {g2g.out} is kept")
    g2g.res.update(reason="hdr_video", events=[])                             # refused: the file says why
    other = g2g.out.with_name("2.json")
    assert g2g.run("--out", str(other)) == 1 and json.loads(other.read_text())["reasons"][0]["code"] == "hdr_video"


def test_a_result_that_cannot_be_written_is_still_printed_and_the_film_stays(g2g, monkeypatch, capsys):
    def full(fd):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(evidence.os, "fsync", full)
    assert g2g.run("--out", str(g2g.out)) == 1
    got = capsys.readouterr()
    assert "p95 52.0 (AC-6.2)" in got.out and "COMPLETE" in got.out and f"WARNING: {g2g.out} was not written" in got.out
    assert "may be deleted" not in got.out and "keep the film" in got.out and "No space left" in got.err
    assert sorted(p.name for p in g2g.out.parent.iterdir()) == ["log.json", "phone.mp4"]


def test_an_earlier_result_is_not_written_over(g2g, monkeypatch, capsys):
    """Refused before the film is read; and if the name is taken while it is read, both files stay."""
    g2g.out.write_text("the first one")
    analyze = hardware.video.analyze_video
    monkeypatch.setattr(hardware.video, "analyze_video", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    assert g2g.run("--out", str(g2g.out)) == 2 and "is not overwritten" in capsys.readouterr().err
    late = g2g.out.with_name("late.json")
    monkeypatch.setattr(hardware.video, "analyze_video", lambda *a, **k: late.write_text("theirs") and analyze())
    assert g2g.run("--out", str(late)) == 1
    got = capsys.readouterr().out
    kept, = g2g.out.parent.glob("late.kept-*.json")
    assert late.read_text() == "theirs" and json.loads(kept.read_text())["status"] == "complete"
    assert str(kept) in got and "may be deleted" not in got and g2g.out.read_text() == "the first one"
    assert "in no file" not in got and "keep the film: the result is not in the file you asked for" in got


def test_ctrl_c_says_where_the_result_is(g2g, monkeypatch, capsys):
    monkeypatch.setattr(evidence, "_publish", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert g2g.run("--out", str(g2g.out)) == 130
    kept, = g2g.out.parent.glob("result.kept-*.json")
    assert json.loads(kept.read_text())["status"] == "complete" and f"interrupted: the whole result is in {kept}" in (
        capsys.readouterr().err)


def _phone_film(path, lit, n=400):
    """A film of an LED and, 14 frames later, the wall patch; both are dark in all other frames."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 240, (160, 90))
    rng = np.random.default_rng(0)
    for i in range(n):
        f = np.full((90, 160, 3), 57.0) + rng.normal(0, 2, (90, 160, 1))
        f[24:54, 70:110] = 216 if i - 14 in lit else 46
        f[30:46, 10:26] = 218 if i in lit else 50
        vw.write(np.clip(f, 0, 255).astype(np.uint8))
    vw.release()
    return str(path)


@pytest.mark.parametrize("lit", [range(300, 340), range(-20, 40)])      # late, and both lit in the first frame
def test_regions_are_drawn_on_a_picture_that_shows_both_lit(tmp_path, monkeypatch, capsys, lit):
    shown = []

    def draw(name, picture, *a):
        shown.append(picture)
        return (10, 30, 16, 16) if len(shown) == 1 else (70, 24, 40, 30)
    monkeypatch.setattr(app, "gui_problem", lambda *a, **k: None)
    for name in ("namedWindow", "setWindowProperty", "destroyWindow"):
        monkeypatch.setattr(cv2, name, lambda *a: None)
    sizes = []
    monkeypatch.setattr(cv2, "resizeWindow", lambda *a: sizes.append(a))
    monkeypatch.setattr(cv2, "selectROI", draw)
    asked = []
    monkeypatch.setattr(hardware.video, "analyze_video", lambda p, *r, **k: asked.append(r) or _film([50.0])[0])
    assert _run("g2g", "--video", _phone_film(tmp_path / "a.mp4", lit), "--presses", "1") == 0
    out = capsys.readouterr().out
    assert asked == [((10, 30, 16, 16), (70, 24, 40, 30))] and "looking for the lit patch" in out
    assert "a rectangle round the LED in" in out and "a rectangle inside the lit wall patch in" in out
    assert sizes[0] == (hardware.LAPTOP, 1280, 720)
    for p in shown:
        assert p[34:42, 14:22].min() > 180 and p[30:48, 76:104].min() > 180 and p[60:85, 20:150].max() < 90


def test_no_region_is_drawn_blindly(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(app, "gui_problem", lambda *a, **k: None)
    for name in ("namedWindow", "setWindowProperty", "destroyWindow"):
        monkeypatch.setattr(cv2, name, lambda *a: None)
    monkeypatch.setattr(cv2, "selectROI", lambda *a: (_ for _ in ()).throw(AssertionError("nothing to draw round")))
    assert _run("g2g", "--video", _phone_film(tmp_path / "a.mp4", ())) == 1
    err = capsys.readouterr().err
    assert "no press was found in the first seconds" in err and "--led-roi and --wall-roi" in err


def test_g2g_video_argument_errors(tmp_path, monkeypatch, capsys):
    f, log = tmp_path / "phone.mp4", tmp_path / "log.json"
    f.write_bytes(b"film")
    log.write_text('{"presses": [{"t": 1}]}')
    odd = tmp_path / "odd.json"
    odd.write_text('{"presses": [], "before_n": 3}')
    monkeypatch.setattr(hardware.video, "analyze_video", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    rois = ["--led-roi", "1,2,30,40", "--wall-roi", "5,6,70,80"]
    assert _run("g2g", "--video", str(tmp_path / "no.mp4"), *rois) == 2 and "no file" in capsys.readouterr().err
    for bad in (log, odd):
        assert _run("g2g", "--video", str(f), *rois, "--log", str(bad)) == 2
        assert f"cannot read the log {bad}" in capsys.readouterr().err
    assert _run("g2g", "--video", str(f)) == 2                          # no region, and no window to draw one in
    err = capsys.readouterr().err
    assert "window" in err and "Or give --led-roi and --wall-roi." in err and "--headless" not in err
    assert _run("calibrate", "--out", str(tmp_path / "r.json")) == 2    # no way without a window
    assert "--headless" not in capsys.readouterr().err


# ---------------------------------------------------------------- the files of a visit
@pytest.fixture
def visit(sim, tmp_path, monkeypatch):
    """A folder in which commands run: calibrate, app and g2g without a file name."""
    monkeypatch.chdir(tmp_path)

    def calibrate(run, off_px=0.0):
        Room(monkeypatch, _patterns(sim))
        px = ",".join(f"{v + off_px:.2f}" for v in sim.cam.to_img(MARKS_M).ravel())
        return _run("calibrate", "--run", run, "--marks-px", px)

    def g2g(*more, starts=(60, 107, 169, 210), how="q"):
        room = _led_room(monkeypatch, lambda i: any(s <= i < s + 10 for s in starts))
        _ends(monkeypatch, room, how, starts[-1] + 30)
        return _run("app", "--g2g", "--led-roi", "400,200,40,40", *more)

    def film(starts, *more, start=3.0):
        res, _ = _clean(4)
        for e, i in zip(res["events"], starts):
            e["t_event_s"] = start + i / 60
        (tmp_path / "phone.mp4").write_bytes(bytes(starts))
        monkeypatch.setattr(hardware.video, "analyze_video", lambda *a, **k: copy.deepcopy(res))
        return _run("g2g", "--video", str(tmp_path / "phone.mp4"), "--led-roi", "1,2,30,40", "--wall-roi", "5,6,70,80",
                    "--presses", "4", *more)

    def projector(*more, keys=None, **k):
        Room(monkeypatch, lambda t, out: _still(), keys={20: "q"} if keys is None else keys, **k)
        return _run("app", "--projector", *more)
    return SimpleNamespace(calibrate=calibrate, g2g=g2g, film=film, projector=projector, root=tmp_path,
                           folder=lambda: max((tmp_path / "runs").iterdir()))


FIRST, SECOND = (60, 107, 169, 210), (60, 130, 171, 239)                   # frames in which the LED goes on


def test_a_whole_visit_without_a_file_name(visit, capsys):
    """calibrate, two latency tests and their films, copied and read in the other order, then the marker."""
    assert visit.calibrate("new") == 0 and "go on with --run last" in capsys.readouterr().out
    assert visit.g2g("--run", "last", starts=FIRST) == visit.g2g("--run", "last", starts=SECOND) == 0
    assert visit.film(SECOND, "--run", "last") == 0 and "presses2.json" in capsys.readouterr().out
    assert visit.film(FIRST, "--run", "last") == 0 and "presses1.json" in capsys.readouterr().out
    assert visit.projector("--run", "last", "--motion-to-photon-ms", "70") == 0
    assert visit.calibrate("last", 1.0) == 0 and visit.projector("--run", str(visit.folder())) == 0
    files = {p.name for p in visit.folder().iterdir()}
    names = {"room1.json", "room2.json", "presses1.json", "presses2.json", "latency1.json", "latency2.json",
             "positions1.csv", "positions2.csv"}
    assert files == names | {n + ".manifest.json" for n in names} and len(list((visit.root / "runs").iterdir())) == 1
    m = {n: evidence.manifest_of(visit.folder() / n) for n in names}
    assert {v["session"] for v in m.values()} == {visit.folder().name} and len({v["trial"] for v in m.values()}) == 8
    assert all(v["complete"] and v["problem"] is None and v["started_utc"] <= v["written_utc"] for v in m.values())
    hashes = [evidence.sha256_of(visit.folder() / f"room{i}.json") for i in (1, 2)]
    used = {n: v["calibration"] and hashes.index(v["calibration"]["sha256"]) + 1 for n, v in m.items()}
    assert used == dict.fromkeys(names, 1) | {"room1.json": None, "room2.json": None, "positions2.csv": 2}
    assert evidence.calibration_link(visit.folder() / "positions2.csv", visit.folder() / "room2.json")[0] == "verified"
    r, p = m["latency1.json"], m["positions1.csv"]["settings"]
    assert r["log"]["sha256"] == evidence.sha256_of(visit.folder() / "presses2.json")
    assert r["log_manifest"] == p["calibration_manifest"] == "unchanged since it was written" and r["log_fits_film"]
    assert r["log_trial"] == m["presses2.json"]["trial"] and r["verdict"] == "retake"
    assert r["film"] == {"name": "phone.mp4", "bytes": 4, "sha256": hashlib.sha256(bytes(SECOND)).hexdigest()}
    assert (p["motion_to_photon_ms"], p["motion_to_photon_source"], p["webcam"]) == (70, "given", 0)
    assert p["picture"] == [960, 540]
    assert "60.0 fps" in p["camera"] and m["positions2.csv"]["settings"]["motion_to_photon_source"] == "assumed"
    assert m["presses1.json"]["settings"]["led_roi"] == [400, 200, 40, 40]
    for n in names:                                                         # no folder, no user, no computer
        text = evidence.manifest_path(visit.folder() / n).read_text()
        assert str(visit.root) not in text and "/" not in text.replace("n/a", "") and visit.root.name not in text


def test_files_without_a_manifest_work_and_are_called_unverified(visit, room_file, capsys):
    (visit.root / "old.json").write_bytes(room_file.read_bytes())
    assert visit.projector("old.json", "--log-positions", "p.csv") == 0
    assert "old.json has no manifest: unverified" in capsys.readouterr().out
    m = evidence.manifest_of("p.csv")                                       # it says so, and which file it was
    assert m["settings"]["calibration_manifest"] == "unverified" and m["calibration"] == evidence.describe("old.json")
    loop = m["settings"]["loop_software_only_not_the_latency"]
    assert loop["pictures"] > 0 and set(loop["ms"]) == {"all", "mask", "track", "predict", "draw"}
    assert all(0 <= v["median"] <= v["p95"] <= v["max"] for v in loop["ms"].values())
    assert visit.g2g("--log", "a.json") == 0 and evidence.manifest_of("a.json")["calibration"] is None
    evidence.manifest_path("a.json").unlink()
    assert visit.film(FIRST, "--log", "a.json", "--out", "r.json") == 0
    assert "a.json has no manifest: unverified" in capsys.readouterr().out
    assert evidence.manifest_of("r.json")["log_manifest"] == "unverified"


def test_a_log_belongs_to_the_calibration_as_it_was_before_the_session(visit, room_file, monkeypatch):
    room = visit.root / "room.json"
    room.write_bytes(room_file.read_bytes())
    before, step = evidence.sha256_of(room), hardware.ProjectorView.step
    monkeypatch.setattr(hardware.ProjectorView, "step", lambda *a: room.write_text("{}") and step(*a))
    assert visit.projector("room.json", "--log-positions", "p.csv") == 0
    assert evidence.manifest_of("p.csv")["calibration"]["sha256"] == before
    assert evidence.calibration_link("p.csv", room)[0] == "mismatch"


def test_a_log_that_was_changed_is_no_evidence(visit, capsys):
    assert visit.g2g("--log", "a.json") == 0
    Path("a.json").write_text(Path("a.json").read_text().replace("true", "false", 1))
    assert visit.film(FIRST, "--log", "a.json", "--out", "r.json") == 0
    assert "WARNING: a.json is not the file" in capsys.readouterr().out
    assert "log_changed" in [r["code"] for r in json.loads(Path("r.json").read_text())["reasons"]]
    assert evidence.manifest_of("r.json")["log_manifest"] == "mismatch"


@pytest.mark.parametrize("starts, said", [
    ((60, 90, 185, 215), "no log of this visit fits this film, presses1.json (only "),
    (FIRST, "2 logs of this visit fit this film (presses1.json, presses2.json). Give the right one with --log")])
def test_a_log_is_not_guessed(visit, capsys, starts, said):
    """Each log says why not, in the file too: the film may be of another visit."""
    for _ in range(2):
        assert visit.g2g("--run", "new" if not (visit.root / "runs").exists() else "last") == 0
    assert visit.film(starts, "--run", "last") == 0 and said in capsys.readouterr().out
    r, = [r for r in json.loads((visit.folder() / "latency1.json").read_text())["reasons"] if "log" in r["code"]]
    assert r["code"] == "no_log_fits" and said in r["text"] and "--log was not given" not in r["text"]
    m = evidence.manifest_of(visit.folder() / "latency1.json")
    assert "log" not in m and m["calibration"] is m["log_manifest"] is m["log_fits_film"] is None


def test_the_log_of_a_trial_is_not_taken_for_a_film_that_it_fits_by_chance():
    """Three presses find three of fifty at their distances, here in 7 of 100 trials: no such log is taken."""
    r = np.random.default_rng(7)
    t = np.cumsum(r.uniform(0.5, 2, 50))
    trial, right = Path("presses1.json"), Path("presses2.json")
    random = [_log(np.cumsum(r.uniform(0.5, 2, 3)), bad={1}) for _ in range(100)]
    lucky = [log for log in random if hardware.log_shift(log, t)[1] is None]
    assert len(lucky) == 7
    for log in lucky:
        path, why = hardware.log_of({trial: log}, t)
        assert path is None and "presses1.json (it knows only 3 of the 50 presses of the film)" in why
        assert hardware.log_of({trial: log, right: _log(t)}, t) == (right, None)
    assert hardware.log_of({trial: random[0], right: _log(t[10:])}, t) == (right, None)    # 40 of 50: it is this film
    assert "knows only 39 of the 50" in hardware.log_of({right: _log(t[11:])}, t)[1]


def test_a_film_that_the_log_given_does_not_fit_proves_nothing_about_the_calibration(visit):
    assert visit.calibrate("new") == visit.g2g("--run", "last") == 0
    log = str(visit.folder() / "presses1.json")
    assert visit.film((60, 90, 185, 215), "--run", "last", "--log", log) == 0
    m = evidence.manifest_of(visit.folder() / "latency1.json")
    assert m["log"]["name"] == "presses1.json" and m["log_manifest"] == "unchanged since it was written"
    assert m["log_fits_film"] is False and m["calibration"] is None


def test_a_film_that_cannot_be_read_does_not_blame_the_logs(visit, monkeypatch, capsys):
    assert visit.calibrate("new") == visit.g2g("--run", "last") == visit.g2g("--run", "last") == 0
    refused = {**_clean(0)[0], "reason": "unreadable_file"}
    monkeypatch.setattr(hardware.video, "analyze_video", lambda *a, **k: refused)
    (visit.root / "phone.mp4").write_bytes(b"no film")
    assert _run("g2g", "--video", "phone.mp4", "--led-roi", "1,2,30,40", "--wall-roi", "5,6,70,80",
                "--run", "last") == 1
    out = capsys.readouterr()
    assert "logs of this visit" not in out.out and "unreadable_file" in out.err
    v = json.loads((visit.folder() / "latency1.json").read_text())
    assert v["status"] == "refused" and [r["code"] for r in v["reasons"]] == ["unreadable_file",
                                                                                             "press_count_missing"]


def test_a_session_that_ended_early_says_so_in_its_manifest(visit, room_file, monkeypatch, capsys):
    room = str(room_file)
    assert visit.projector(room, "--log-positions", "a.csv", frames=30, keys={}) == 1
    assert visit.g2g("--log", "b.json", how="ctrl+c") == 130 and visit.g2g("--log", "c.json", how="window") == 0
    monkeypatch.setattr(hardware, "open", lambda *a, **k: _FullDisk(open(*a, **k), 1500), raising=False)
    full = visit.root / "d.csv"
    assert visit.projector(room, "--log-positions", str(full)) == 1
    m = {n: evidence.manifest_of(n) for n in ("a.csv", "b.json", "c.json", "d.csv")}
    assert [v["complete"] for v in m.values()] == [False, False, True, False]
    assert "stopped after 30 frames" in m["a.csv"]["problem"] and "broken off" in m["b.json"]["problem"]
    assert m["d.csv"]["problem"].startswith("the position log d.csv ends after")
    assert "disk is full" in m["d.csv"]["problem"]


def test_a_manifest_that_fails_changes_nothing_for_its_file(visit, monkeypatch, capsys):
    monkeypatch.setattr(evidence, "write_manifest", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("a bug")))
    assert visit.calibrate("new") == 0 and visit.g2g("--run", "last") == 0
    out = capsys.readouterr().out
    assert out.count("is unverified: a bug") == 2 and out.count("saved ") == 2
    assert {p.name for p in visit.folder().iterdir()} == {"room1.json", "presses1.json"}


def test_a_visit_that_is_not_there_or_a_manifest_that_is_left(visit, room_file, capsys):
    for args, why in ((["calibrate", "--run", "last"], "begin with `calibrate --run new`"),
                      (["app", "--g2g", "--run", "nowhere"], "no folder nowhere"),
                      (["app", "--projector"], "needs the file that `calibrate` wrote"),
                      (["scale-check"], "needs the file that `calibrate` wrote"),
                      (["app", "--projector", "--run", "."], "visit . has no calibration yet: `calibrate --run .`")):
        assert _run(*args) == 2 and why in capsys.readouterr().err
    evidence.manifest_path("p.csv").write_text("{}")                        # its file was moved away
    evidence.manifest_path("p.json").write_text("{}")
    assert visit.projector(str(room_file), "--log-positions", "p.csv") == 2
    assert visit.g2g("--log", "p.json") == 2 and capsys.readouterr().err.count(".manifest.json is there already") == 2
    assert _run("app", "--run", "last") == 2 and "--run does not go with this mode" in capsys.readouterr().err


def test_last_is_the_visit_just_begun_also_when_its_first_command_failed(visit, sim, monkeypatch, capsys):
    """The program says "go on with --run last". An empty folder that is passed over leads into yesterday's visit."""
    old = visit.root / "runs" / "20200101T080000-abcdef"
    old.mkdir(parents=True)
    (old / "room1.json").write_text("yesterday")
    for name in ("Test-1", "zz20990101T080000-abcdef", "20990101T080000-ABCDEF"):          # not of this program
        (visit.root / "runs" / name).mkdir()
        (visit.root / "runs" / name / "room1.json").write_text("{}")
    (visit.root / "runs" / "20990101T080000-abcdef").write_text("a file")
    Room(monkeypatch, lambda t, out: _still())
    assert _run("calibrate", "--run", "new", "--marks-px", "100,500,800,500,800,100,100,100") == 1
    new, = [p for p in (visit.root / "runs").iterdir() if p.is_dir() and not any(p.iterdir())]
    capsys.readouterr()
    assert visit.projector("--run", "last") == 2
    assert f"the visit runs/{new.name} has no calibration yet: `calibrate --run" in capsys.readouterr().err
    assert visit.calibrate("last") == 0 and (new / "room1.json").is_file()
    assert [p.name for p in old.iterdir()] == ["room1.json"] and visit.projector("--run", "last") == 0


def test_a_mistake_in_the_command_leaves_no_empty_visit(visit, room_file, capsys):
    """It would be `last`, and hide the visit that has the calibration."""
    assert visit.calibrate("new") == 0
    first, taken = visit.folder(), visit.root / "taken.json"
    taken.write_text("{}")
    px, room = ["--marks-px", "100,500,800,500,800,100,100,100"], str(room_file)
    cv2.imwrite(str(visit.root / "wall.png"), _still())
    capsys.readouterr()
    for args, why in ((["calibrate", *px, "--marks-m", "3,0"], "--marks-m needs"),
                      (["calibrate", "--marks-px", "1,2,3,4,5,6,7,8"], "marks"),
                      (["app", "--projector"], "a new visit has no calibration yet: `calibrate --run new` begins one"),
                      (["app", "--projector", room, "--motion-to-photon-ms", "0.06"], "it is in milliseconds"),
                      (["app", "--projector", room, "--log-positions", "taken.json"], "is there already"),
                      (["app", "--g2g", "--log", "taken.json"], "is there already"),
                      (["app", "--g2g", "--log", ""], "without a name"),
                      (["app", "--g2g", "--headless"], "needs --led-roi"),
                      (["scale-check"], "a new visit has no calibration yet"),
                      (["dot-check"], "a new visit has no calibration yet"),
                      (["dot-check", "--calib", room, "--out", "taken.json"], "is there already"),
                      (["scale-check", "--calib", room, "--image", "none.png"], "cannot read the picture"),
                      (["g2g", "--video", "none.mp4"], "there is no file"),
                      (["calibrate", *px, "--display", "7"], "Is the projector on, and set to"),
                      (["app", "--g2g", "--led-roi", "1,1,9,9", "--display", "7"], "Is the projector on, and set to")):
        assert _run(*args, "--run", "new") == 2 and why in capsys.readouterr().err, args
        assert list((visit.root / "runs").iterdir()) == [first], args
    assert _run("calibrate", "--marks-px", "100,2500,800,2500,800,100,100,100", "--run", "new") == 1
    assert "outside the camera's picture" in capsys.readouterr().err
    with pytest.MonkeyPatch.context() as m:
        m.setattr(Room, "isOpened", lambda self: False)
        for args in (["calibrate", *px], ["app", "--g2g", "--led-roi", "1,1,9,9"], ["scale-check", "--calib", room],
                     ["dot-check", "--calib", room]):
            assert _run(*args, "--run", "new") == 2 and "cannot open webcam" in capsys.readouterr().err, args
    with pytest.MonkeyPatch.context() as m:
        m.setattr(app, "gui_problem", lambda *a, **k: "no windows here")
        for args in (["calibrate", *px], ["app", "--g2g"], ["g2g", "--video", str(taken)],
                     ["scale-check", "--calib", room, "--image", str(visit.root / "wall.png")],
                     ["dot-check", "--calib", room]):
            assert _run(*args, "--run", "new") == 2 and "no windows here" in capsys.readouterr().err, args
    with projector_lock.hold("replay"):
        assert visit.calibrate("new") == visit.g2g("--run", "new") == 2
    assert _run("app", "--g2g", "--led-roi", "900,500,900,90", "--run", "new") == 2                # not in the picture
    assert "is not inside the 960x540 camera frame" in capsys.readouterr().err
    cv2.imwrite(str(visit.root / "wall.png"), np.zeros((400, 400, 3), np.uint8))                   # of another shape
    assert _run("scale-check", "--calib", room, "--image", str(visit.root / "wall.png"), "--sheets-px",
                "1,1,2,1,2,2,1,2", "--run", "new") == 2
    assert list((visit.root / "runs").iterdir()) == [first] and visit.projector("--run", "last") == 0


def test_a_visit_that_did_not_begin_is_said_and_what_last_is_then(visit, monkeypatch, capsys):
    """Whoever goes on with --run last after an error would write into the visit before."""
    assert _run("calibrate", "--marks-m", "3,0", "--run", "new") == 2
    assert "no visit was begun, and there is none that --run last could be" in capsys.readouterr().err
    assert visit.calibrate("new") == 0 and "no visit was begun" not in "".join(capsys.readouterr())
    first = f"runs/{visit.folder().name}"
    for args, code in ((["calibrate", "--marks-px", "100,2500,800,2500,800,100,100,100"], 1),
                       (["app", "--g2g", "--led-roi", "1,1,9,9", "--display", "7"], 2), (["scale-check"], 2),
                       (["g2g", "--video", "none.mp4"], 2)):
        assert _run(*args, "--run", "new") == code
        assert f"no visit was begun: --run last is still the one before, {first}" in capsys.readouterr().err
    with projector_lock.hold("replay"):                                        # refused before the visit has a name
        for args in ["calibrate"], ["app", "--g2g"], ["app", "--projector"], ["scale-check"], ["dot-check"]:
            assert _run(*args, "--run", "new") == 2
            err = capsys.readouterr().err
            assert "in use by `livewall replay`" in err, args
            assert f"no visit was begun: --run last is still the one before, {first}" in err, args
            assert _run(*args, "--run", "last") == 2 and "no visit was begun" not in capsys.readouterr().err
    assert _run("calibrate", "--marks-m", "3,0", "--run", "last") == _run("calibrate", "--marks-m", "3,0", "--out",
                                                                          "x.json") == 2
    assert "no visit was begun" not in capsys.readouterr().err
    Room(monkeypatch, lambda t, out: _still())
    assert _run("calibrate", "--run", "new", "--marks-px", "100,500,800,500,800,100,100,100") == 1
    assert "no visit was begun" not in capsys.readouterr().err                 # refused, but begun: it is `last` now


def test_an_empty_visit_names_the_one_before_that_has_a_calibration(visit, capsys):
    runs = visit.root / "runs"
    for day in (1, 2, 3, 4):
        (runs / f"2020010{day}T080000-aaaaaa").mkdir(parents=True)
    (runs / "20200101T080000-aaaaaa" / "room1.json").write_text("{}")
    (runs / "20200102T080000-aaaaaa" / "room2.json").write_text("{}")
    (runs / "20200103T080000-aaaaaa" / "room1.json.manifest.json").write_text("{}")            # its file is gone
    assert visit.projector("--run", "last") == 2
    err = capsys.readouterr().err
    assert "the visit runs/20200104T080000-aaaaaa has no calibration yet: `calibrate --run runs/20200104" in err
    assert "The visit runs/20200102T080000-aaaaaa has one: --run runs/20200102T080000-aaaaaa, if camera and pro" in err
    assert visit.projector("--run", "runs/20200103T080000-aaaaaa") == 2                        # asked for by its name
    assert "has one" not in capsys.readouterr().err


@pytest.mark.parametrize("name", ["{} class 5A", "class 5A"])
def test_a_visit_that_somebody_renamed_is_not_passed_over_without_a_word(visit, capsys, name):
    """With another name altogether, the manifests in it say when it was."""
    assert visit.calibrate("new") == 0
    old, name = visit.folder(), name.format(visit.folder().name)
    old.rename(old.with_name(name))
    capsys.readouterr()
    assert visit.projector("--run", "last") == 2
    out, err = capsys.readouterr()
    assert f"so `last` does not find it: --run \"runs/{name}\"" in out and "there is no visit" in err
    (visit.root / "runs" / "photos").mkdir()                                                   # no visit at all
    (visit.root / "runs" / "20200101T080000-aaaaaa").mkdir()                                   # an older one is there
    assert visit.projector("--run", "last") == 2 and "class 5A" in capsys.readouterr().out
    assert visit.projector("--run", f"runs/{name}") == 0
    (visit.root / "runs" / "20990101T080000-aaaaaa").mkdir()                                   # and now a newer one
    (visit.root / "runs" / "20990101T080000-aaaaaa - Copy").mkdir()
    capsys.readouterr()
    assert visit.projector("--run", "last") == 2 and "WARNING" not in capsys.readouterr().out


@pytest.mark.parametrize("typed", ["Nguyen//class/b.csv", "./Nguyen/class/b.csv", "Nguyen/class/../class/b.csv"])
def test_no_folder_gets_into_the_manifest_however_the_path_was_typed(visit, room_file, monkeypatch, typed):
    (visit.root / "Nguyen" / "class").mkdir(parents=True)
    monkeypatch.setattr(hardware, "open", lambda *a, **k: _FullDisk(open(*a, **k), 1500), raising=False)
    assert visit.projector(str(room_file), "--log-positions", typed) == 1
    problem = evidence.manifest_of(typed)["problem"]
    assert re.fullmatch(r"the position log b\.csv ends after \d+ rows: the disk is full", problem)


@pytest.mark.parametrize("typed", ["C:/Users/Nguyen/b.csv", "C:\\Users\\Nguyen\\b.csv", "Nguyen/b.csv", "b.csv",
                                   "//server/Nguyen/b.csv", "C:b.csv"])
def test_no_folder_gets_into_the_manifest_on_windows(monkeypatch, typed):
    """There / works too, and a Path writes it as \\."""
    monkeypatch.setattr(hardware, "Path", PureWindowsPath)
    log = hardware.PositionLog(typed, 60, "given", "room.json")
    log._end("ends after 3 rows")
    assert hardware._no_folder(log.problem, log.path) == "the position log b.csv ends after 3 rows"


def test_a_name_that_somebody_gave_a_folder_is_not_in_the_manifests(visit):
    d = visit.root / "Somebody at home"
    d.mkdir()
    assert visit.calibrate(str(d)) == visit.g2g("--run", str(d)) == visit.projector("--run", str(d)) == 0
    text = [p.read_text() for p in d.glob("*.manifest.json")]
    assert len(text) == 3 and not any("Somebody" in t for t in text)
    session, = {json.loads(t)["session"] for t in text}                     # one visit, and it can be told
    assert evidence.is_id(session)
    (d / "x.csv").write_text("rows")
    hardware.Visit(str(d)).record(d / "x.csv", "position_log", f"a program made {d / 'y.csv'}: {d / 'x.csv'} ends")
    assert evidence.manifest_of(d / "x.csv")["problem"] == "a program made y.csv: x.csv ends"
    (d / "a.json.manifest.json").write_text('{"session": "Somebody"}')
    (d / "b.json.manifest.json").write_text("[]")
    assert hardware.Visit(str(d)).session == session


def test_the_next_number_is_never_one_that_was_used(visit):
    """A killed session, a file that was moved away and left its manifest: their numbers are gone."""
    assert visit.calibrate("new") == 0
    for name in ("presses1.unfinished.json", "presses3.json.manifest.json"):
        (visit.folder() / name).write_text("{}")
    assert visit.g2g("--run", "last") == 0 and (visit.folder() / "presses4.json").is_file()


# ---------------------------------------------------------------- one command at a time has the projector
@pytest.fixture
def commands(sim, room_file, tmp_path, monkeypatch):
    """{name for the lock: start(how it ends) -> (room, exit code)} of the commands that show something there."""
    def start(picture, args, how="q", at=60):
        room = Room(monkeypatch, picture)
        _ends(monkeypatch, room, how, at)
        return room, _run(*args) if args[0] == "calibrate" else _code(how, *args)
    px = ",".join(f"{v:.2f}" for v in sim.cam.to_img(MARKS_M).ravel())
    calibrate = ["calibrate", "--out", str(tmp_path / "new.json"), "--marks-px", px]
    dots = ["dot-check", "--calib", str(room_file), "--out", str(tmp_path / "dots.json")]
    return {"calibrate": lambda how="q": start(_patterns(sim), calibrate, "" if how == "q" else how),
            "dot-check": lambda how="q": start(_patterns(sim), dots, "" if how == "q" else how),
            "app --projector": lambda how="q", *more: start(lambda t, out: _still(), [
                "app", "--projector", str(room_file), "--log-positions", str(tmp_path / "p.csv"), *more], how),
            "app --g2g": lambda how="q", *more: start(lambda t, out: _still(), [
                "app", "--g2g", "--led-roi", "400,200,40,40", "--log", str(tmp_path / "p.json"), *more], how)}


COMMANDS = pytest.mark.parametrize("name", ["calibrate", "dot-check", "app --projector", "app --g2g"])


@COMMANDS
def test_a_projector_in_use_is_left_alone(commands, tmp_path, capsys, name):
    with projector_lock.hold("replay"):
        before = projector_lock.path().read_text()
        room, code = commands[name]()
        assert code == 2 and not room.events and not any(tmp_path.iterdir())
        assert projector_lock.path().read_text() == before
    err = capsys.readouterr().err
    assert f"the projector is in use by `livewall replay`, process {os.getpid()}, since" in err
    assert "Close that command first" in err
    assert commands[name]()[1] == 0


@COMMANDS
@pytest.mark.parametrize("how", ENDS)
def test_the_projector_is_kept_until_the_last_window_is_closed(commands, monkeypatch, name, how):
    """However it ends. From before the first window: a replay that starts in between would be on the film."""
    free, had = [], []

    def look(event):
        def act(*a):
            try:
                with projector_lock.hold("replay"):
                    free.append((event, a))
            except projector_lock.Busy as e:
                had.append(event)
                assert f"`livewall {name}`" in str(e)
        return act
    real = Room.__init__

    def init(room, *a, **k):
        real(room, *a, **k)
        for f, event in (("namedWindow", "open"), ("destroyWindow", "close")):
            monkeypatch.setattr(cv2, f, look(event))
        monkeypatch.setattr(cv2, "VideoCapture", lambda i: look("camera")() or room._open(i))
        release = room.release
        monkeypatch.setattr(room, "release", lambda: (look("release")(), release()))
    monkeypatch.setattr(Room, "__init__", init)
    code = {**ENDS, **({"window": 1} if name in ("calibrate", "dot-check") else {}),
            **({"crash": 1} if name == "calibrate" else {})}[how]
    assert commands[name](how)[1] == code and not free
    assert had == ["open", "open", "camera", "release", "close", "close"]
    with projector_lock.hold("replay"):
        pass
    assert projector_lock.path().read_text() == ""


def test_a_command_that_shows_nothing_there_needs_no_projector(commands, monkeypatch, capsys):
    with projector_lock.hold("replay"):
        for name in ("app --projector", "app --g2g"):
            assert commands[name]("", "--headless", "--max-frames", "5")[1] == 0
        assert _run("g2g", "--video", "nothing.mp4") == 2 and "there is no file" in capsys.readouterr().err


@pytest.mark.parametrize("fails", ["no folder", "full disk", "no locks", "not given back"])
def test_a_lock_that_fails_costs_no_measurement(commands, tmp_path, monkeypatch, capsys, fails):
    if fails == "no folder":
        monkeypatch.setattr(projector_lock, "path", lambda: tmp_path / "gone" / "x.lock")
    elif fails == "no locks":
        monkeypatch.setattr(projector_lock, "_lock", lambda fd: (_ for _ in ()).throw(ValueError("no locks here")))
    else:
        write = projector_lock._write

        def fail(fd, text):
            if bool(text) is (fails == "full disk"):
                raise OSError(28, "No space left on device")
            write(fd, text)
        monkeypatch.setattr(projector_lock, "_write", fail)
    room, code = commands["app --projector"]()
    out = capsys.readouterr().out
    assert code == 0 and room.i == 60 and len(_rows(tmp_path / "p.csv")) == 60
    assert ("WARNING: the projector is not kept for this command" in out) is (fails in ("no folder", "no locks"))
    assert ("Another LiveWall command may have the projector already" in out) is (fails in ("no folder", "no locks"))
    monkeypatch.undo()
    with projector_lock.hold("replay"):                                 # and it is not locked for ever
        pass


def test_what_a_killed_command_left_does_not_block_the_next_one(commands, capsys):
    """A real process, killed with SIGKILL in the middle: the operating system gives its lock back."""
    code = "import time\nfrom livewall import hardware as h\nh._exit('app', lambda: print('has it', flush=True) or " \
           "time.sleep(60), projector='app --g2g')"
    other = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                             cwd=Path(hardware.__file__).parents[1])
    try:
        assert other.stdout.readline() == "has it\n"
        room, code = commands["calibrate"]()
        assert code == 2 and not room.events and f"process {other.pid}" in capsys.readouterr().err
    finally:
        other.kill()
        other.wait()
        other.stdout.close()
    assert commands["calibrate"]()[1] == 0 and "did not end cleanly" in capsys.readouterr().out


# ---------------------------------------------------------------- screens
def test_positions_on_windows_are_real_pixels(monkeypatch):
    """Also with --display-pos, else the numbers differ from the list of screens when the desktop is scaled."""
    calls = []
    user32 = SimpleNamespace(SetProcessDPIAware=lambda: calls.append(1))
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=user32), raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(hardware, "displays", lambda: [(0, 0, 1920, 1080)])
    assert hardware.projector_position(None, (-1280, 0)) == (-1280, 0) and calls == [1]
    assert hardware.projector_position(0) == (0, 0) and calls == [1, 1]


def test_screens_main_one_first_then_left_to_right(monkeypatch):
    text = ("Screen 0: minimum 8 x 8, current 4480 x 1440, maximum 32767 x 32767\n"
            "HDMI-1 connected 1280x720+0+0 (normal left inverted right x axis y axis) 930mm x 520mm\n"
            "   1280x720 60.00*+\n"
            "eDP-1 connected primary 1920x1080+1280+0 (normal left inverted) 344mm x 194mm\n   1920x1080 60.02*+\n"
            "DP-1 disconnected (normal left inverted right)\nDP-2 connected (normal left inverted)\n"
            "DP-3 connected 1280x1440+3200+0 (normal) 0mm x 0mm\n")
    monkeypatch.setattr(hardware.sys, "platform", "linux")
    monkeypatch.setattr(hardware.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=text))
    assert hardware.displays() == [(1280, 0, 1920, 1080), (0, 0, 1280, 720), (3200, 0, 1280, 1440)]
    assert hardware.projector_position(1) == hardware.projector_position(None) == (0, 0)


def test_screen_not_found_says_what_to_do(monkeypatch, capsys):
    monkeypatch.setattr(hardware, "displays", lambda: [(0, 0, 1920, 1080)])
    with pytest.raises(ValueError, match="Extend"):
        hardware.projector_position(None)
    assert "0: 1920x1080 at 0,0" in capsys.readouterr().out
    assert hardware.projector_position(None, (-1280, 0)) == (-1280, 0)
    assert build_parser().parse_args(["app", "--g2g", "--display-pos=-1280,0"]).display_pos == (-1280, 0)
    monkeypatch.undo()
    monkeypatch.setattr(hardware.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("xrandr")))
    monkeypatch.setattr(hardware.sys, "platform", "linux")
    with pytest.raises(ValueError, match="--display-pos"):
        hardware.displays()
