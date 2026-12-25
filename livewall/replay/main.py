"""`python -m livewall replay`: show a recorded throw again. Agent-owned (system side).

    python -m livewall replay --example                                          a synthetic throw, no hardware needed
    python -m livewall replay --log throw.csv --calib room.json --speed 0.25     a window on this screen
    python -m livewall replay --log throw.csv --calib room.json --display 1      ... and the projector, after a yes
    python -m livewall replay --log throw.csv --calib room.json --display 1 --on-wall 0,0.75,3,0.75
    python -m livewall replay --log throw.csv --calib room.json --png out --at 0.9,1.4
    python -m livewall replay --log throw.csv --calib room.json --renderer penumbra      ... and to Penumbra, port 7000

The log is the one of `app --projector --log-positions`, the calibration the one it was made with. It starts paused.

By default only one window opens, on the operator's screen: the picture of the class, and below it a strip with the
file, the time, the speed and the keys. That strip is never in the picture of the class. The projector is taken only
with --display or --display-pos, after a yes at the keyboard, and if no other command holds projector_lock.py. A command
that does not take that lock is not noticed: so the operator is asked whether another one needs the projector. It gets
the picture only. Its window is closed and the projector is free again when the command ends, however it ends.

--on-wall draws the path at its real place on the wall instead, without the frame. First it projects two crosses, at the
two points given in wall metres, and asks the operator whether they are on the tape marks there (check.py): key 1 or a
is the yes for cross 1, key 2 or k for cross 2. Without two yes it is the diagram, and the terminal says why. With --run
the answers are kept in the visit. No camera is open. It must not run while something is measured: light on the wall
misleads the camera.

--png writes pictures at chosen times of the log into a folder, a new one if need be, and opens no window. No camera, in
any mode, and nothing leaves this computer.

--renderer penumbra also sends every state to a Penumbra project on this computer (integrations/penumbra, udp.py). The
window here keeps the keys and shows the same throw. Penumbra has its own choice of the screen, so --display is refused.
That may be the projector: so no other command gets it meanwhile, as with --display.

If the log cannot be shown, the terminal says why, the picture says "Chưa đủ dữ liệu" with the reason in Vietnamese, and
the exit code is 1. It is 2 if the log or its manifest was changed or is damaged.
"""
from __future__ import annotations

import sys
import time
from contextlib import contextmanager, nullcontext
from itertools import chain, count
from pathlib import Path

import cv2
import numpy as np

from livewall import app, evidence, hardware, projector_lock
from livewall.hardware import PROJECTOR, Refused
from livewall.replay import check, draw, glyphs, playback, timeline

OPERATOR = "LiveWall replay"
EXAMPLE = tuple(Path(__file__).resolve().parent / "example" / f for f in ("synthetic_throw.csv", "synthetic_room.json"))
SPEEDS = 0.05, 4.0
STRIP_PX, LINE_PX = 64, 26    # for two lines of the operator's text; each one more
KEYS = ("space play/pause   1/f full speed   4/s quarter speed   left/right 0.1 s   up/down 1 s   r restart   "
        "b black   q quit")
SECOND = {"1": "a", "2": "k"}         # for the crosses, because not every keyboard types digits (hardware.NUMBER_ROW):
                                      # letters that do nothing afterwards, if one is still held down
ARROWS = {0xFF51: "left", 0xFF52: "up", 0xFF53: "right", 0xFF54: "down",                          # X11: GTK and Qt
          0x250000: "left", 0x260000: "up", 0x270000: "right", 0x280000: "down",                  # Windows
          0xF702: "left", 0xF700: "up", 0xF703: "right", 0xF701: "down"}                          # macOS
SEEK_S = {"left": -0.1, "right": 0.1, "down": -1.0, "up": 1.0}

clock = time.perf_counter


def main(a) -> int:
    def run():
        if a.example == bool(a.log or a.calib) or bool(a.log) != bool(a.calib):
            raise ValueError("give --log and --calib, or --example")
        if not SPEEDS[0] <= a.speed <= SPEEDS[1]:
            raise ValueError(f"--speed {a.speed:g}: 1 is the speed of the throw, 0.25 a quarter; "
                             f"{SPEEDS[0]:g} to {SPEEDS[1]:g}")
        if a.at and not a.png:
            raise ValueError("--at goes with --png")
        if a.png and (a.display is not None or a.display_pos is not None):
            raise ValueError("--png opens no window: leave out --display")
        if a.renderer == "penumbra" and (a.png or a.on_wall or a.display is not None or a.display_pos is not None):
            raise ValueError("--renderer penumbra: leave out --png, --display and --on-wall. The projector is chosen in "
                             "Penumbra, by its name on the node `projector`")
        if a.port is not None and a.renderer != "penumbra":
            raise ValueError("--port goes with --renderer penumbra")
        if a.on_wall and a.display is None and a.display_pos is None:
            raise ValueError("--on-wall needs the projector: --display N")
        if a.run and not a.on_wall:
            raise ValueError("--run goes with --on-wall: only its answers are kept")
        if a.run == "new":
            raise ValueError("--run new: the answers belong in the visit that has the throw, --run last or its folder")
        log, calib = EXAMPLE if a.example else (Path(a.log), Path(a.calib))
        trial = no = None
        try:
            trial = timeline.load(log, calib)
            say(trial, log, calib)
        except timeline.NotEnough as e:
            no = e
            print(f"cannot show {log.name}: {e}")
        options, at, lost = draw.Options(marker=a.show_marker), None, None
        if a.png:
            pictures(trial, no, options, Path(a.png), a.at)
        else:
            app.require_gui("write pictures with --png")
            wanted = a.display is not None or a.display_pos is not None
            visit = hardware.Visit(a.run) if a.run else None
            if visit and a.log and visit.folder.resolve() != log.resolve().parent:
                print(f"WARNING: the answers go into the visit {visit.folder}, but the log is in {log.parent}. To keep "
                      f"them together, answer n and give --run {log.parent}")
            sending = a.renderer == "penumbra" and trial
            with projector(a) if wanted else nullcontext((None, draw.SIZE, None)) as (corner, size, screen), \
                    penumbra(a.port, trial) if sending else nullcontext() as each:
                if a.on_wall and trial:
                    at, lost = check.on_wall(trial, log, calib, screen, a.on_wall, question, visit, a.show_marker,
                                             lambda: hardware.screen_size(corner))
                windows(trial, no, options, a.speed, log.name, at.size if at else size, wanted, each, at)
        if lost:
            raise Refused(lost)
        if no:
            raise no if isinstance(no, timeline.Damaged) else Refused(str(no))
    return hardware._exit("replay", run)


def say(trial, log: Path, calib: Path) -> None:
    """What the operator should know about the files."""
    if trial.synthetic:
        print("SYNTHETIC: this throw was calculated, nothing was measured")
    elif trial.video:
        print("FROM A VIDEO: this log was made from a film, not with the camera at the wall. The picture says so. It "
              "is good for a demonstration and measures nothing here")
    print(f"{log.name}: {len(trial.t)} pictures at {1 / trial.frame_s:.0f} per second, the ball measured in "
          f"{int(np.isfinite(trial.xy[:, 0]).sum())} of them, in {len(trial.runs)} unbroken runs; "
          f"played from {trial.start_s:.2f} s to {trial.end_s:.2f} s")
    print(f"calibration {calib.name}: {trial.link}" + ("" if trial.link == "verified" else f": {trial.link_why}"))
    text = evidence.manifest_of(log)
    if text and not text["complete"]:
        print(f"WARNING: the log ends early: {text['problem']}")


def pictures(trial, no, options, folder: Path, at) -> None:
    """--png: one file for each time, or the one that says why there is nothing. Makes the folder if it is not there."""
    if no:                                                    # beside those of other logs: the reason still counts
        names = (f"replay_refused{n}.png" for n in chain([""], count(2)))
        made = {next(n for n in names if not (folder / n).exists()): draw.refusal(no.vi)}
    else:
        times = at or (trial.end_s,)
        if bad := [t for t in times if not trial.t[0] <= t <= trial.t[-1] + trial.frame_s]:
            raise ValueError(f"--at {bad[0]:g}: the log goes from {trial.t[0]:.2f} s to {trial.t[-1]:.2f} s")
        made = {f"replay_{t:07.3f}s.png": draw.diagram(trial, trial.at(t), options) for t in times}
    folder.mkdir(parents=True, exist_ok=True)
    for name in made:
        evidence.refuse_taken(folder / name)
    for name, img in made.items():
        evidence.write_new(folder / name, cv2.imencode(".png", img)[1].tobytes())
        print(f"saved {folder / name}")


# ---------------------------------------------------------------- windows
def ask(a, what: str) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int] | None]:
    """(position of the projector's screen, size of the pictures for it, size of the screen or None), after a yes to
    `what`. The pictures have the shape of that screen, so that nothing is stretched."""
    at = hardware.projector_position(a.display, a.display_pos)
    screen = hardware.screen_size(at)                             # None: no known screen starts there
    (w, h), whole = screen or draw.SIZE, "screen of {}x{}".format(*screen) if screen else "screen"
    if sys.stdin is None or not sys.stdin.isatty():
        raise Refused("the projector is taken only after a yes at the keyboard")
    try:
        reply = input(f"Cover the whole {whole} at {at[0]},{at[1]} {what}? Is it the projector, and does no other "
                      "program need it now? (y/N) ")
    except EOFError:
        reply = ""
    if reply.strip().lower() not in ("y", "yes"):
        raise Refused("the projector was not taken")
    return at, (max(round(draw.SIZE[1] * w / h), 1), draw.SIZE[1]), screen


@contextmanager
def full_screen(at):
    """The projector's window: black, over the whole screen that starts at `at`."""
    try:
        app.open_window(PROJECTOR)
        cv2.moveWindow(PROJECTOR, at[0] + 40, at[1] + 40)             # full screen fills the screen it is on
        cv2.imshow(PROJECTOR, draw.black())
        cv2.waitKey(50)
        app.set_fullscreen(PROJECTOR, True)
        yield
    finally:
        app._close_window(PROJECTOR)


@contextmanager
def projector(a):
    """The projector for the replay. Gives what `ask` found."""
    with projector_lock.hold("replay"):
        found = ask(a, "with the replay")
        try:
            with full_screen(found[0]):
                yield found
        finally:
            print("the projector is free again")


@contextmanager
def penumbra(port: int | None, trial):
    """Gives the hook for `windows` that sends every state to Penumbra. It has the projector meanwhile: Penumbra may show
    the picture there, and light on the wall misleads a measurement."""
    from livewall.replay import udp
    with projector_lock.hold("replay --renderer penumbra"):
        say, sender, told = udp.teller(trial), udp.Sender(udp.PORT if port is None else port, clock), []

        def each(*now):
            sender.show(**say(*now))
            if sender.seq >= 50 and not told:                         # after a second: does anybody listen at all?
                told.append(print(sender.report()))
        print("the picture for the class is Penumbra's. It must run already, with a new copy of "
              "integrations/penumbra/project")
        try:
            with sender:
                yield each
        finally:
            print(sender.report())
            print("Penumbra goes on: turn `active` of the node `projector` off there, or quit Penumbra, before the "
                  "next recording")


def question(img, text: str, yes: str) -> bool | None:
    """Show a picture on the projector, and below it the question, only to the operator. True or False for the key `yes`
    (or its SECOND) or n in one of the two windows, None for q, Esc or a closed window of the operator. Other keys do
    nothing, so with another `yes` for each question a key that is held down or struck twice answers only one. Not at
    the terminal: the windows would not be served meanwhile, and Windows greys out one that does not answer, also on the
    projector."""
    keys, seen = f"{yes} or {SECOND[yes]} yes   n no   q no answer: show the diagram", set()
    app.open_window(OPERATOR)
    cv2.resizeWindow(OPERATOR, draw.SIZE[0], draw.SIZE[1] + STRIP_PX)
    cv2.imshow(PROJECTOR, img)
    cv2.imshow(OPERATOR, with_strip(cv2.resize(img, draw.SIZE, interpolation=cv2.INTER_AREA), [text, keys]))
    print(f"{text}   (with one of the windows in front: {keys})")
    while True:
        key = letter(cv2.waitKeyEx(30))
        if gone := hardware.closed(seen, (PROJECTOR, OPERATOR)):
            if gone == PROJECTOR:
                app._close_window(OPERATOR)
                raise Refused(f"the window \"{gone}\" was closed")
            return None
        if key in (yes, SECOND[yes], "n", "q", "\x1b"):
            return {yes: True, SECOND[yes]: True, "n": False}.get(key)


def windows(trial, no, options, speed: float, name: str, size, on_wall: bool, each=None, at=None) -> None:
    """Show it until q or a closed window. trial None: only the reason `no`. each(playback, now, dark) is called in
    every turn, also while nothing moves: for a second receiver that must know that we are still here. on_wall: also on
    the projector; at: the spatial.OnWall if it is drawn at its real place there."""
    p, own = None if no else playback.begin(trial.start_s, trial.end_s, speed), draw.SIZE if at else size
    app.open_window(OPERATOR)
    cv2.resizeWindow(OPERATOR, own[0], own[1] + STRIP_PX)                 # Windows opens it with 320 x 320 px
    print(f"keys, with one of the windows in front: {KEYS}")
    dark, shown, seen = False, None, set()
    try:
        while True:
            now = clock()
            if each and p:
                each(p, now, dark)
            view = dark, p and (p.at(now), p.speed, p.running(now))
            if view != shown:
                shown = view
                img = draw.black(size) if dark else draw.refusal(no.vi, size) if no else \
                    draw.diagram(trial, trial.at(p.at(now)), options, size, at)
                if on_wall:
                    cv2.imshow(PROJECTOR, img)
                if size != own:
                    img = cv2.resize(img, own, interpolation=cv2.INTER_AREA)
                cv2.imshow(OPERATOR, with_strip(img, [status(name, p, now, dark, trial), KEYS]))
            key = letter(cv2.waitKeyEx(5 if p and p.running(now) else 30))
            if gone := hardware.closed(seen, (PROJECTOR, OPERATOR) if on_wall else (OPERATOR,)):
                print(f"the window \"{gone}\" was closed")
                return
            if key in ("q", "\x1b"):
                return
            dark ^= key == "b"
            p = p and press(p, key, clock())
    finally:
        app._close_window(OPERATOR)


def letter(code: int) -> str:
    """What was pressed: a small letter, "left", "right", "up", "down", or "" for nothing. code: of cv2.waitKeyEx."""
    if digit := hardware.number_row(code):
        return digit
    if code < 0:
        return ""
    name = ARROWS.get(code) or ARROWS.get(code & 0xFFFF)                 # X11 adds bits for Num Lock and Shift
    return name or (chr(code & 0xFF).lower() if code & 0xFFFF < 128 and code & 0xFFFF else "")


def press(p: playback.Playback, key: str, now: float) -> playback.Playback:
    if key == " ":
        return p.toggle(now)
    if key in playback.SPEED_KEYS:
        return p.at_speed(playback.SPEED_KEYS[key], now)
    if key in SEEK_S:
        return p.seek(p.at(now) + SEEK_S[key], now)
    return p.restart(now) if key == "r" else p


def status(name: str, p, now: float, dark: bool, trial) -> str:
    """The first line of the strip."""
    text = [name] if p is None else [
        name, f"{p.at(now) - p.start_s:.2f} s of {p.end_s - p.start_s:.2f} s (in the log {p.at(now):.2f} s)",
        f"speed {p.speed:g}",
        "playing" if p.running(now) else "at the end" if p.ended(now) else "paused",
        f"calibration {trial.link}"]
    return "   |   ".join(text + ["BLACK: b shows the picture again"] * dark)


def with_strip(img: np.ndarray, lines) -> np.ndarray:
    """The picture with the operator's lines below it, not in it. The first two are always there; a third one is there
    for what he must not miss."""
    strip = np.full((STRIP_PX + LINE_PX * (len(lines) - 2), img.shape[1], 3), 40, np.uint8)
    for i, line in enumerate(lines):
        if line:
            cap = min(11, 11 * (img.shape[1] - 24) / glyphs.width(line, 11))
            glyphs.put(strip, line, (12, 24 + LINE_PX * i), cap, draw.WHITE if i < 2 else draw.PATH)
    return np.vstack([img, strip])
