"""The lesson "Đoán đỉnh quỹ đạo" as a state and what a key, a click and the time make of it. Agent-owned (system side).

    s = begin(rect, capture=True)                                   phase "guess"
    s = click(s, (1.5, 1.2)); s = press(s, "\\r", now)               phase "frozen": the caller writes the guess down,
                                                                    and records a throw or not
    s = loaded(s, trial)                                            phase "choose", or "failed" with s.no
    s = press(s, "\\r", now)                                         phase "show"; press(s, " ", now) plays
    s = tick(s, now)                                                in every turn: playback stops at the top
    wall(s, now), desk(s, now), help_lines(s, now)                  the class's picture, the operator's, his text

Pure: no clock, no window, no file. lesson_main.py has those.

What the class sees, in this order. While the guess is placed, the ball is thrown and the operator chooses the flight:
nothing. Then the guess, dashed, and the measured path up to its highest measured point. There it stops by itself and
asks. The next key gives the measured velocity there, the next one lets the ball fall, and at the end the distance from
the guess is said, with what it is worth. If the log has no such point, there is no stop, no question and no distance,
but "Chưa đủ dữ liệu" and why.

A score needs all of this: the operator chose the part, it looks like a free flight, the ball was measured on both sides
of its highest point (flight.py), that point is in the diagram, the log was not cut short, and the guess belongs to this
throw. A guess that was made after the throw is called that in every picture.

The operator can go back and choose another part of the same throw (p). The projector is black then, and his own text
says what the class has already seen: a part that is chosen after the distance was read is not the same as one before.

A guess can be used once more only if the recording failed and nothing of a throw was shown, also not to the operator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from livewall.replay import board, draw, flight, playback
from livewall.replay.board import board as picture
from livewall.replay.flight import G, Flight
from livewall.replay.timeline import NotEnough, Trial

TITLE, QUESTION = "Đoán đỉnh quỹ đạo", "Ở đỉnh, bóng có dừng lại không?"
ASK = "Đỉnh sẽ ở đâu?"
NO_SPEED, OUTSIDE = "Không đo được vận tốc ở đỉnh", "Đỉnh nằm ngoài sơ đồ"
HIGHER_M = 0.05              # a measurement this much above the top of the chosen part is no noise
STILL_X = 0.15               # m/s; a horizontal velocity below this may be noise (simulated: 0.16 for 95 % at 4 mm)
ENTER = ("\r", "\n")
SEEN = "nothing", "the path", "the question", "the velocity", "the fall", "the result"
MOVES = {"left": (-1, 0), "right": (1, 0), "down": (0, -1), "up": (0, 1)}


@dataclass(frozen=True)
class State:
    rect: tuple[float, float, float, float]       # Trial.rect
    capture: bool                                 # throws are recorded here; else the log was there before the guess
    origin: str                                   # draw.origin: what the class must know about the data
    phase: str = "guess"                          # -> "frozen" -> "choose" -> "show", or "failed"; "quit"
    target: tuple[float, float] | None = None     # the guess, wall metres
    kept: str | None = None                       # name of the file with the frozen guess
    seal: dict | None = None                      # evidence.describe of it when it was written
    trial: Trial | None = None
    no: NotEnough | None = None                   # "failed": why
    unfit: tuple[str, str] | None = None          # why this log gets no score at all: (for the operator, for the class)
    parts: tuple = ()                             # flight.propose
    at: int = 0                                   # which of them
    flight: Flight | None = None                  # the chosen part
    play: playback.Playback | None = None
    step: str = "up"                              # "show": "up", "asked", "told", "down"
    speed: float = 0.25
    dark: bool = False
    seen: int = 0                                 # SEEN: what of this throw the class has seen at most


def begin(rect, capture: bool, origin: str = "", speed: float = 0.25) -> State:
    return State(tuple(rect), capture, origin, speed=speed)


def loaded(s: State, trial: Trial | None, no: NotEnough | None = None, unfit=None) -> State:
    """The log of the throw, or why there is none."""
    if trial is None:
        return replace(s, phase="failed", trial=None, no=no)
    parts = flight.propose(trial) or (max(trial.runs, key=lambda r: r[1] - r[0]),)
    s = replace(s, phase="choose", trial=trial, no=None, unfit=unfit, parts=parts, at=0)
    return _part(s, parts[0])


def click(s: State, xy_m) -> State:
    """xy_m: board.clicked."""
    return replace(s, target=tuple(xy_m)) if s.phase == "guess" and xy_m else s


def press(s: State, key: str, now: float) -> State:
    """key: as replay's letter() names it."""
    if key in ("q", "\x1b"):
        return replace(s, phase="quit")
    if key == "b":
        return replace(s, dark=not s.dark)
    if key == "c" and s.capture and s.phase in ("choose", "show", "failed"):
        return replace(begin(s.rect, True, s.origin, s.speed), dark=s.dark)
    if s.phase == "guess" and key in ENTER and s.target:
        return replace(s, phase="frozen")
    if s.phase == "failed" and key == "a" and s.capture:
        return replace(s, phase="frozen")
    if s.phase == "choose":
        return _choose(s, key, now)
    return _show(s, key, now) if s.phase == "show" else s


def _choose(s: State, key: str, now: float) -> State:
    if key in ENTER:
        return replace(s, phase="show", step="up", play=playback.begin(*_ends(s), s.speed))
    if key == "n":
        at = (s.at + 1) % len(s.parts)
        return _part(replace(s, at=at), s.parts[at])
    if key not in MOVES:
        return s
    rows = np.flatnonzero(~np.isnan(s.trial.xy[:, 0]))
    ends = np.searchsorted(rows, (s.flight.first, s.flight.stop - 1)) + MOVES[key]
    if not 0 <= ends[0] < ends[1] < len(rows):
        return s
    return _part(s, (int(rows[ends[0]]), int(rows[ends[1]]) + 1))


def _part(s: State, part) -> State:
    f = flight.examine(s.trial, *part)
    if f.top is not None and not board.shows(s.rect, s.trial.xy[f.top]):
        f = replace(f, top=None, why="the highest point is outside the diagram, where no guess can be", vi=OUTSIDE)
    if s.unfit:
        f = replace(f, top=None, why=s.unfit[0], vi=s.unfit[1])
    return replace(s, flight=f)


def _ends(s: State) -> tuple[float, float]:
    """The first piece to play: up to the top, or all of it."""
    f = s.flight
    return float(s.trial.t[f.first]), float(s.trial.t[f.stop - 1 if f.top is None else f.top])


def _show(s: State, key: str, now: float) -> State:
    s = tick(s, now)
    if key == "p":
        return replace(s, phase="choose", play=None, step="up")
    if key in ("1", "4"):
        return replace(s, speed=1 / int(key), play=s.play.at_speed(1 / int(key), now))
    if key == "r" or key == " " and s.step == "down" and s.play.ended(now):
        return replace(s, step="up", play=s.play.until(_ends(s)[1], now).restart(now, playing=key == " "))
    if key == " " and s.step == "asked":
        return replace(s, step="told")
    if key == " " and s.step == "told":
        return replace(s, step="down", play=s.play.until(float(s.trial.t[s.flight.stop - 1]), now).play(now))
    return replace(s, play=s.play.toggle(now)) if key == " " else s


def tick(s: State, now: float) -> State:
    """At the top, playback has reached its end and stands: that is the moment for the question."""
    if s.phase != "show":
        return s
    if s.step == "up" and s.play.ended(now):
        s = replace(s, step="down" if s.flight.top is None else "asked")
    seen = 5 if s.step == "down" and s.play.ended(now) else ("up", "asked", "told", "down").index(s.step) + 1
    return replace(s, seen=max(s.seen, seen))


# ---------------------------------------------------------------- what is seen
def velocity(s: State) -> tuple[float, float] | None:
    """At the highest measured point, None if it is not known. The vertical part is 0.0 if it is as small as it can be
    by chance: the ball is slower than G times the time in which it could have been at the top."""
    x, y = s.trial.v[s.flight.top].tolist()
    if s.trial.v_why[s.flight.top]:
        return None
    return 0.0 if abs(x) < STILL_X else x, 0.0 if abs(y) <= G * s.flight.spread_s else y


def words(s: State, now: float) -> tuple[str, ...]:
    """The top line of the class picture."""
    if s.step == "asked":
        return (QUESTION,)
    if s.step == "told":
        v = velocity(s)
        return (NO_SPEED,) if v is None else (f"Vận tốc ngang: {_speed(v[0])}", f"Vận tốc thẳng đứng: {_speed(v[1])}")
    if s.step == "down" and s.play.ended(now):
        if s.flight.top is None:
            return draw.NOT_ENOUGH, s.flight.vi
        off = np.linalg.norm(np.subtract(s.target, s.trial.xy[s.flight.top]))
        return board.HIGHEST, f"cách điểm đoán {100 * off:.0f} cm (±{math.ceil(100 * s.flight.spread_m)} cm)"
    return (draw.LOST if s.play.running(now) and s.trial.at(s.play.at(now)).row is None else TITLE,)


def _speed(v: float) -> str:
    return f"{abs(v):.1f} m/s".replace(".", ",") if v else "gần 0"


def wall(s: State, now: float, size=draw.SIZE) -> np.ndarray:
    """What the class sees."""
    if s.phase == "failed" and not s.dark:
        return draw.refusal(s.no.vi, size)
    return desk(s, now, size) if s.phase == "show" else draw.black(size)


def desk(s: State, now: float, size=draw.SIZE) -> np.ndarray:
    """What the operator sees above his text."""
    common = {"target": s.target, "later": not s.capture, "origin": s.origin, "size": size}
    if s.dark:
        return draw.black(size)
    if s.phase == "failed":
        return draw.refusal(s.no.vi, size)
    if s.phase == "choose":
        return picture(s.rect, trial=s.trial, part=(s.flight.first, s.flight.stop), whole=True,
                       top=None if s.flight.top is None else s.flight, **common)
    if s.phase != "show":
        return picture(s.rect, lines=(ASK,), **common)
    told = velocity(s) if s.step == "told" else None
    return picture(s.rect, trial=s.trial, part=(s.flight.first, s.flight.stop), t=s.play.at(now), lines=words(s, now),
                   top=s.flight if s.step != "up" and s.flight.top is not None else None, arrows=told or (0.0, 0.0),
                   reach=s.step == "down" and s.play.ended(now), **common)


def help_lines(s: State, now: float) -> tuple[str, str]:
    """For the operator: where we are, and which keys there are."""
    end = ("   c new throw" if s.capture and s.phase != "guess" else "") + "   b black   q quit"
    dark = "   |   BLACK: b shows the picture again" * s.dark
    if s.phase == "failed":
        return f"no lesson: {s.no}" + dark, ("a record again with the same guess" if s.capture else "") + end
    if s.phase == "choose":
        f, t = s.flight, s.trial.t
        begins, ends = t[f.first], t[f.stop - 1]
        runs = [r for r in s.trial.runs if r[0] < f.stop and r[1] > f.first]
        found = f"THE CLASS HAS SEEN {SEEN[s.seen].upper()} of this throw   |   " if s.seen else ""
        found += (f"part {s.at + 1} of {len(s.parts)}: {begins:.2f} s to {ends:.2f} s, {ends - begins:.2f} s of the "
                  f"{t[runs[-1][1] - 1] - t[runs[0][0]]:.2f} s measured there   |   ")
        what = f"NO SCORE: {f.why}" if f.top is None else (
            f"free flight, highest measured point at {s.trial.xy[f.top][0]:.2f} m, {s.trial.xy[f.top][1]:.2f} m")
        row = int(np.nanargmax(s.trial.xy[:, 1]))
        if f.top is not None and (more := s.trial.xy[row, 1] - s.trial.xy[f.top, 1]) > HIGHER_M:
            what += f"   |   THE BALL WAS MEASURED {more:.2f} m HIGHER, at {t[row]:.2f} s: is this only a bounce?"
        return found + what + dark, "n next part   left/right start   down/up end   Enter show it to the class" + end
    if s.phase == "show":
        p, begins = s.play, float(s.trial.t[s.flight.first])
        going = {"asked": "the question: space for the velocity", "told": "space lets it fall"}.get(
            s.step, "playing" if p.running(now) else "at the end: space plays it again" if p.ended(now) else "paused")
        return (f"{p.at(now) - begins:.2f} s   |   speed {p.speed:g}   |   {going}   |   calibration {s.trial.link}"
                + "   |   ± is only the noise and the time between two pictures" * (words(s, now)[0] == board.HIGHEST)
                + dark,
                "space play/pause/next   1 full speed   4 quarter speed   r from the start   p another part" + end)
    where = "click where the top will be" if s.target is None else f"{s.target[0]:.2f} m, {s.target[1]:.2f} m"
    return (("The guess" if s.capture else "A guess after the throw") + f": {where}" + dark,
            "click again to move it   Enter keeps it" + (", then the camera starts" if s.capture else "") + end)


def view(s: State, now: float):
    """Changes when a picture must be drawn again."""
    return s, s.play and (s.play.at(now), s.play.running(now))
