"""`python -m livewall lesson`: the lesson "Đoán đỉnh quỹ đạo". Agent-owned (system side).

    python -m livewall lesson --run last --display 1 --motion-to-photon-ms 62     guess, throw, look at it
    python -m livewall lesson --log throw.csv --calib room.json                   a throw that was recorded before
    python -m livewall lesson --example                                           a synthetic throw, no hardware
    python -m livewall lesson --run last --display 1 --preset pendulum            where is a pendulum fastest?

With --run: the operator puts the guess of the class into the diagram on his own screen and freezes it. Then the native
session of `app --projector` runs, exactly as that command does, until q. When it has given back the camera, its log and
its windows, the throw is there at once: nothing is typed or edited. lesson.py says what the class sees when, and
flight.py what a score needs.

The projector. The operator is asked once, at the start, for the whole lesson. Until the recording ends no window of
this file is on it: while the throw is measured, the wall gets the ring of `app --projector` and nothing else, no guess,
no diagram. Afterwards a black window of the lesson takes its place, until the next recording or the end.

Files, in the folder of the visit, none ever changed or written over:
- guess<N>.json   the frozen guess: wall position, or "left", "middle" or "right" of a pendulum, UTC time, trial,
                  calibration (SHA-256). It is on the disk before the camera opens. No name of a person. "made" is
                  "before" the throw or "afterwards".
- positions<N>.csv and its manifest, from the session, with the same trial.
- lesson<N>.json  which guess, log and calibration belong together (SHA-256).
What is shown as the guess is read back from its file, and only if that is still the file that was frozen and names this
trial and this calibration.
With --log the guess comes after the throw. It is called that in its file and in every picture, and lies beside the log.
"""
from __future__ import annotations

import json
import sys
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import cv2

from livewall import app, evidence, hardware, projector_lock
from livewall.hardware import PROJECTOR, Refused
from livewall.replay import board, draw, lesson, timeline
from livewall.replay.main import EXAMPLE, LINE_PX, STRIP_PX, ask, full_screen, letter, say, with_strip
from livewall.replay.timeline import NotEnough

OPERATOR = "LiveWall lesson"
FAILED = "Không ghi được lần này"
QUIT, HELD_S = ("q", "\x1b"), 1.0             # q ends the recording too: one that is still held must not end the lesson
CUT, FOREIGN = "Bản ghi bị ngắt giữa chừng", "Dự đoán không thuộc về bản ghi này"
CHANGED, UNKNOWN = "Tệp dự đoán đã bị thay đổi hoặc hỏng", "Bản ghi thiếu tệp mô tả đi kèm"

clock = time.perf_counter


def main(a) -> int:
    def run():
        if sum(map(bool, (a.run, a.log, a.example))) != 1 or bool(a.log and not a.calib) or bool(a.example and a.calib):
            raise ValueError("give --run (with a throw now), or --log and --calib, or --example")
        app.require_gui("")
        shown = a.display is not None or a.display_pos is not None
        if a.run and not shown:
            raise ValueError("a throw needs the projector: give --display N")
        if a.motion_to_photon_ms is not None and not a.run:
            raise ValueError("--motion-to-photon-ms goes with --run")
        if a.preset and a.example:
            raise ValueError("--example is a throw: give --run or --log with --preset")
        make = Throws(a) if a.run else Recorded(*(EXAMPLE if a.example else (Path(a.log), Path(a.calib))), a.example)
        with projector_lock.hold("lesson") if shown else nullcontext():
            what = "with the ring on the ball while a throw is recorded, with the diagram afterwards" if a.run else \
                "with the diagram of a throw that is there already"
            at, size, _ = ask(a, f"for the lesson: {what}") if shown else (None, draw.SIZE, None)
            try:
                _teach(make, at, size, a.preset or "")
            finally:
                if shown:
                    print("the projector is free again")
        if make.no:
            raise make.no if isinstance(make.no, timeline.Damaged) else Refused(str(make.no))
    return hardware._exit("lesson", run)


def _teach(make, at, size, preset: str) -> None:
    """The windows of the lesson, and between two of them the recording, which has the projector for itself."""
    s = replace(make.begin(), preset=preset)
    on_wall = None if s.capture else at                       # nothing of ours on it before a throw was recorded
    while (s := windows(s, make, on_wall, size)).phase == "frozen":
        s, on_wall = make.look(s), at


class Recorded:
    """The lesson with a log that is there."""

    def __init__(self, log: Path, calib: Path, example: bool):
        self.log, self.calib, self.example = log, calib, example
        self.trial = self.no = self.unfit = None
        try:
            self.trial = timeline.load(log, calib)
        except NotEnough as e:
            self.no = e
            print(f"cannot show {log.name}: {e}")
            return
        say(self.trial, log, calib)
        text = evidence.manifest_of(log)
        if text and not text["complete"]:
            self.unfit = f"the log ends early: {text['problem']}", CUT
        self.made_in = text or {"session": None, "trial": None}
        print("the log was there before the guess: the lesson calls it a guess after the throw")

    def begin(self) -> lesson.State:
        if self.no:
            return lesson.loaded(lesson.begin((0, 0, 3, 1.5), False), None, self.no)
        return lesson.begin(self.trial.rect, False, draw.origin(self.trial))

    def freeze(self, s: lesson.State) -> lesson.State:
        if self.example:
            print("the guess is not kept: this is the example")
            return replace(s, kept="")
        name = hardware.Visit(str(self.log.parent)).name(None, "guess")
        hardware.save(name, guess_file(s.target, self.made_in, self.calib, log=evidence.describe(self.log)))
        return replace(s, kept=str(name))

    def look(self, s: lesson.State) -> lesson.State:
        return lesson.loaded(s, self.trial, unfit=self.unfit)


class Throws:
    """The lesson with a throw now."""
    no = None                                                 # a failed recording ends no lesson: one more can follow

    def __init__(self, a):
        if a.run == "new":                                    # without a calibration of its own it would be `last` then
            raise ValueError("--run new: a visit begins with its calibration: `calibrate --run new` first, then "
                             "`lesson --run last`")
        self.a, self.visit = a, hardware.Visit(a.run)
        self.calib = a.calib or (self.visit.made("room") or [None])[-1]
        if self.calib is None:
            raise ValueError("this visit has no calibration yet: `calibrate --run last`, or give one with --calib")
        self.room = hardware.read_room(self.calib)
        ms = a.motion_to_photon_ms
        if ms is not None and not hardware.DELAY_MS[0] <= ms < hardware.DELAY_MS[1]:
            raise ValueError(f"--motion-to-photon-ms {ms:g}: it is in milliseconds, e.g. 62")

    def begin(self) -> lesson.State:
        return lesson.begin(timeline.rect_of(self.room), True, draw.SYNTHETIC if self.room.get("synthetic") else "")

    def freeze(self, s: lesson.State) -> lesson.State:
        """A new trial begins with its guess. ValueError if it cannot be written: then there is no throw."""
        if s.kept is not None:                                # the recording failed: once more with the same guess
            return s
        self.visit.trial = evidence.new_id()
        name = self.visit.name(None, "guess")
        who = {"session": self.visit.session, "trial": self.visit.trial}
        if problem := hardware.save(name, guess_file(s.target, who, self.calib)):
            raise ValueError(f"no throw without a frozen guess: {problem}")
        return replace(s, kept=str(name), seal=evidence.describe(name))

    def look(self, s: lesson.State) -> lesson.State:
        """Record a throw with the unchanged session of `app --projector`, and load it."""
        from livewall.__main__ import build_parser            # not at the top: it is what loads this file
        log = self.visit.name(None, "positions", ".csv")
        args = ["app", "--projector", str(self.calib), "--log-positions", str(log)]
        for flag, v in (("--display", self.a.display), ("--motion-to-photon-ms", self.a.motion_to_photon_ms)):
            args += [] if v is None else [flag, str(v)]
        args += [f"--display-pos={self.a.display_pos[0]},{self.a.display_pos[1]}"] if self.a.display_pos else []
        self.visit.started = evidence.utc()
        print(f"\nthe camera starts. {'Let it swing three times or more' if s.preset else 'Throw'} when "
              "the ring is on the ball; q ends the recording")
        if hardware.app_main(build_parser().parse_args(args), self.visit) == 130:
            raise KeyboardInterrupt
        if not log.is_file():                                 # no camera, for example: the guess is still a guess
            return lesson.loaded(s, None, NotEnough("nothing was recorded, the reason is in the terminal", FAILED))
        try:
            hardware.save(self.visit.name(None, "lesson"), {
                "format": "livewall.lesson", "version": 1, "session": self.visit.session, "trial": self.visit.trial,
                "written_utc": evidence.utc(), "guess": s.seal, "log": evidence.describe(log),
                "calibration": evidence.describe(self.calib)})
        except OSError as e:                                  # one of the three is gone: `load` says what that means
            print(f"WARNING: no lesson file: {e}")
        return load(s, log, self.calib)


def guess_file(target, who: dict, calib, **more) -> dict:
    """The content of guess<N>.json. more: the log, if there was one already."""
    return {"format": "livewall.guess", "version": 1, "made": "afterwards" if more else "before",
            "session": who["session"], "trial": who["trial"], "utc": evidence.utc(),
            **({"preset": "pendulum", "fastest": target} if isinstance(target, str) else
               {"apex_m": [round(v, 4) for v in target]}), "calibration": evidence.describe(calib), **more}


def load(s: lesson.State, log: Path, calib) -> lesson.State:
    """The recorded throw, with the guess as its file has it."""
    try:
        trial = timeline.load(log, calib)
        text = evidence.manifest_of(log)
    except NotEnough as e:
        return lesson.loaded(s, None, e)
    except ValueError as e:
        return lesson.loaded(s, None, NotEnough(str(e), FAILED))
    target, unfit = guess_of(s.kept, s.seal, text, calib)
    if not unfit and not text["complete"]:
        unfit = f"the log ends early: {text['problem']}", CUT
    return lesson.loaded(replace(s, target=target or s.target), trial, unfit=unfit)


def guess_of(path, seal: dict, manifest: dict | None, calib):
    """(the guess in the file, None), or (None, (why there is no score with it: for the operator, for the class)).
    seal: evidence.describe of the file when it was frozen. manifest: that of the log."""
    name = Path(path).name
    try:
        if evidence.describe(path) != seal:
            return None, (f"{name} is not as it was frozen before the throw: changed or exchanged", CHANGED)
        g = json.loads(Path(path).read_text(encoding="utf-8"))
        target = g["fastest"] if g.get("preset") else (float(g["apex_m"][0]), float(g["apex_m"][1]))
        if g["format"] != "livewall.guess" or g["made"] != "before":
            return None, (f"{name} is no guess from before a throw", FOREIGN)
        if manifest is None:
            return None, (f"the log has no manifest: nothing says that {name} is the guess of this throw", UNKNOWN)
        if g["trial"] != manifest["trial"]:
            return None, (f"{name} is the guess of another throw", FOREIGN)
        if g["calibration"]["sha256"] != evidence.sha256_of(calib):
            return None, (f"{name} was made with another calibration", FOREIGN)
        return target, None
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, (f"cannot use {name}: {type(e).__name__}: {e}", CHANGED)


def windows(s: lesson.State, make, at, size) -> lesson.State:
    """The lesson's windows until the guess is frozen and a throw is due, or until the end. at: the projector's screen,
    or None. A log that is there already is looked at without closing them."""
    clicks, shown, seen, held_until = [], None, set(), clock() + HELD_S

    def mouse(event, u, v, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((u, v))
    with full_screen(at) if at else nullcontext():
        app.open_window(OPERATOR)
        try:
            cv2.resizeWindow(OPERATOR, size[0], size[1] + STRIP_PX + LINE_PX)
            cv2.setMouseCallback(OPERATOR, mouse)
            while s.phase != "quit":
                if s.phase == "frozen":
                    s = make.freeze(s)
                    if s.capture:
                        break
                    s = make.look(s)
                now = clock()
                while clicks:
                    s = lesson.click(s, board.clicked(s.rect, clicks.pop(0), size))
                s = lesson.tick(s, now)
                if (view := lesson.view(s, now)) != shown:
                    shown, text = view, lesson.help_lines(s, now)
                    if at:
                        cv2.imshow(PROJECTOR, lesson.wall(s, now, size))
                    cv2.imshow(OPERATOR, with_strip(lesson.desk(s, now, size), text))
                key = letter(cv2.waitKeyEx(5 if s.play and s.play.running(now) else 30))
                if gone := hardware.closed(seen, (PROJECTOR, OPERATOR) if at else (OPERATOR,)):
                    print(f"the window \"{gone}\" was closed")
                    return replace(s, phase="quit")
                if key in QUIT and clock() < held_until:
                    held_until = clock() + HELD_S
                    continue
                s = lesson.press(s, key, clock())
            return s
        finally:
            app._close_window(OPERATOR)
