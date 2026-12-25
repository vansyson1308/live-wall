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

"Nếu trọng lực yếu hơn?" is asked after that, if the operator wants: gravity.py, step "model". The throw runs again from
the highest measured point, or from its beginning, and beside it what the same ball would do there. The curve is called
"Mô phỏng" as long as it is in the picture, and says what it leaves out. There is no distance and no score for it, and
nothing of it is written to a file.

State.preset "pendulum" is another question with the same phases: pendulum.py. The guess is one of three places. The
whole swing is played, then the dots are asked about (step "asked"), then the speeds are said (step "told").

The operator can go back and choose another part of the same throw (p). The projector is black then, and his own text
says what the class has already seen: a part that is chosen after the distance was read is not the same as one before.

A guess can be used once more only if the recording failed and nothing of a throw was shown, also not to the operator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from livewall.replay import board, draw, flight, gravity, pendulum, playback
from livewall.replay.board import board as picture
from livewall.replay.flight import G, Flight
from livewall.replay.pendulum import Swing
from livewall.replay.timeline import NotEnough, Trial

TITLE, QUESTION = "Đoán đỉnh quỹ đạo", "Ở đỉnh, bóng có dừng lại không?"
ASK = "Đỉnh sẽ ở đâu?"
NO_SPEED, OUTSIDE = "Không đo được vận tốc ở đỉnh", "Đỉnh nằm ngoài sơ đồ"
WEAKER, ASSUMED = "Nếu trọng lực yếu hơn?", "Giả sử bay dọc tường, bỏ qua sức cản không khí"
NO_MODEL, BEGIN_OUT = "Chưa đủ dữ liệu để mô phỏng", "Điểm bắt đầu nằm ngoài sơ đồ"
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
    target: tuple[float, float] | str | None = None  # the guess: wall metres, or one of pendulum.PLACES
    kept: str | None = None                       # name of the file with the frozen guess
    seal: dict | None = None                      # evidence.describe of it when it was written
    trial: Trial | None = None
    no: NotEnough | None = None                   # "failed": why
    unfit: tuple[str, str] | None = None          # why this log gets no score at all: (for the operator, for the class)
    parts: tuple = ()                             # flight.propose, or that of the preset
    at: int = 0                                   # which of them
    flight: Flight | Swing | None = None          # the chosen part
    top: int | None = None                        # its highest point, also if `unfit` leaves no score: for the curve
    play: playback.Playback | None = None
    step: str = "up"                              # "show": "up", "asked", "told", "down"; "model"
    model: gravity.Model | None = None            # "model": what is shown, None: not possible, `no` says why
    from_top: bool = True                         # where it begins; else with the throw
    preset: str = ""                              # "pendulum": the other question
    speed: float = 0.25
    dark: bool = False
    seen: int = 0                                 # SEEN: what of this throw the class has seen at most


def begin(rect, capture: bool, origin: str = "", speed: float = 0.25) -> State:
    return State(tuple(rect), capture, origin, speed=speed)


def loaded(s: State, trial: Trial | None, no: NotEnough | None = None, unfit=None) -> State:
    """The log of the throw, or why there is none."""
    if trial is None:
        return replace(s, phase="failed", trial=None, no=no)
    parts = (pendulum if s.preset else flight).propose(trial) or (max(trial.runs, key=lambda r: r[1] - r[0]),)
    s = replace(s, phase="choose", trial=trial, no=None, unfit=unfit, parts=parts, at=0)
    return _part(s, parts[0])


def click(s: State, xy_m) -> State:
    """xy_m: board.clicked."""
    if s.phase != "guess" or not xy_m:
        return s
    return replace(s, target=pendulum.place_of(s.rect, xy_m) if s.preset else tuple(xy_m))


def press(s: State, key: str, now: float) -> State:
    """key: as replay's letter() names it."""
    if key in ("q", "\x1b"):
        return replace(s, phase="quit")
    if key == "b":
        return replace(s, dark=not s.dark)
    if key == "c" and s.capture and s.phase in ("choose", "show", "failed"):
        return replace(begin(s.rect, True, s.origin, s.speed), dark=s.dark, preset=s.preset)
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
    f = (pendulum if s.preset else flight).examine(s.trial, *part)
    if s.preset:
        return replace(s, flight=replace(f, places=(), why=s.unfit[0], vi=s.unfit[1]) if s.unfit else f)
    if f.top is not None and not board.shows(s.rect, s.trial.xy[f.top]):
        f = replace(f, top=None, why="the highest point is outside the diagram, where no guess can be", vi=OUTSIDE)
    top = f.top
    if s.unfit:
        f = replace(f, top=None, why=s.unfit[0], vi=s.unfit[1])
    return replace(s, flight=f, top=top)


def _ends(s: State) -> tuple[float, float]:
    """The first piece to play: up to the top of a throw, or all of the part."""
    f = s.flight
    return float(s.trial.t[f.first]), float(s.trial.t[f.stop - 1 if f.top is None or s.preset else f.top])


def _over(s: State, now: float) -> bool:
    """Everything was shown: the next key plays it again."""
    return s.step == ("told" if s.preset and s.flight.top is not None else "down") and s.play.ended(now)


def _show(s: State, key: str, now: float) -> State:
    s = tick(s, now)
    if key == "p":
        return replace(s, phase="choose", play=None, step="up", model=None, no=None)
    if speed := playback.SPEED_KEYS.get(key):
        return replace(s, speed=speed, play=s.play.at_speed(speed, now))
    if key == "r" and s.step == "model":
        return replace(s, play=s.play.restart(now, playing=False))
    if key == "r" or key == " " and _over(s, now):
        return replace(s, step="up", play=s.play.until(_ends(s)[1], now).restart(now, playing=key == " "))
    if key == "g" and not s.preset and (s.step == "model" or s.step == "down" and s.play.ended(now)):
        gs = [g for _, g in gravity.WEAKER]
        i = gs.index(s.model.g) + 1 if s.model else 0 if s.step == "down" else len(gs)
        if i < len(gs):
            return _model(s, gs[i], now)
        begins, ends = s.trial.t[[s.flight.first, s.flight.stop - 1]].tolist()
        return replace(s, step="down", model=None, no=None, play=s.play.another(begins, ends, now).seek(ends, now))
    if key == "t" and s.model:
        return _model(replace(s, from_top=not s.from_top), s.model.g, now)
    if key == " " and s.step == "asked":
        return replace(s, step="told")
    if key == " " and s.step == "told":
        return replace(s, step="down", play=s.play.until(float(s.trial.t[s.flight.stop - 1]), now).play(now))
    return replace(s, play=s.play.toggle(now)) if key == " " else s


def _model(s: State, g: float, now: float) -> State:
    f, t = s.flight, s.trial.t
    try:
        m = gravity.fitted(s.trial, f.first, f.stop).model(
            float(t[f.first if s.top is None or not s.from_top else s.top]), g)
        if not board.shows(s.rect, m.xy_m):
            raise NotEnough("the model would begin outside the diagram", BEGIN_OUT)
    except NotEnough as e:
        return replace(s, step="model", model=None, no=e, from_top=True)         # another place would stay refused
    return replace(s, step="model", model=m, no=None, play=s.play.another(m.t0, float(t[f.stop - 1]), now))


def tick(s: State, now: float) -> State:
    """At the top, playback has reached its end and stands: that is the moment for the question."""
    if s.phase != "show":
        return s
    if s.step == "up" and s.play.ended(now):
        s = replace(s, step="down" if s.flight.top is None else "asked")
    seen = 5 if s.step == "model" or s.step == "down" and s.play.ended(now) else \
        ("up", "asked", "told", "down").index(s.step) + 1
    return replace(s, seen=max(s.seen, seen))


# ---------------------------------------------------------------- what is seen
def velocity(s: State) -> tuple[float, float] | None:
    """At the highest measured point, None if it is not known or does not agree with the flight. The vertical part is
    0.0 if it is as small as it can be by chance: the ball is slower than G times the time in which it could have been
    at the top."""
    x, y = s.trial.v[s.flight.top].tolist()
    if s.flight.no_speed(s.trial):
        return None
    return 0.0 if abs(x) < STILL_X else x, 0.0 if abs(y) <= G * s.flight.spread_s else y


def words(s: State, now: float) -> tuple[str, ...]:
    """The top line of the class picture."""
    if s.step == "model":
        if not s.model:
            return NO_MODEL, s.no.vi
        what = f"{next(name for name, g in gravity.WEAKER if g == s.model.g)}, {s.model.g} m/s²".replace(".", ",")
        waits = s.play.at(now) <= s.model.t0                  # no curve yet
        return (WEAKER, f"Trọng lực {what}") if waits else (f"Mô phỏng: trọng lực {what}", ASSUMED)
    if s.preset and s.step == "told":
        return pendulum.result(s.trial, s.flight)
    if s.step == "asked":
        return (pendulum.QUESTION if s.preset else QUESTION,)
    if s.step == "told":
        v = velocity(s)
        return (NO_SPEED,) if v is None else (f"Vận tốc ngang: {_speed(v[0])}", f"Vận tốc thẳng đứng: {_speed(v[1])}")
    if s.step == "down" and s.play.ended(now):
        if s.flight.top is None:
            return draw.NOT_ENOUGH, s.flight.vi
        off = np.linalg.norm(np.subtract(s.target, s.trial.xy[s.flight.top]))
        return board.HIGHEST, f"cách điểm đoán {100 * off:.0f} cm (±{math.ceil(100 * s.flight.spread_m)} cm)"
    lost = s.play.running(now) and s.trial.at(s.play.at(now)).row is None
    return (draw.LOST if lost else pendulum.TITLE if s.preset else TITLE,)


def _speed(v: float) -> str:
    return f"{abs(v):.1f} m/s".replace(".", ",") if v else "gần 0"


def wall(s: State, now: float, size=draw.SIZE) -> np.ndarray:
    """What the class sees."""
    if s.phase == "failed" and not s.dark:
        return draw.refusal(s.no.vi, size)
    return desk(s, now, size) if s.phase == "show" else draw.black(size)


def desk(s: State, now: float, size=draw.SIZE) -> np.ndarray:
    """What the operator sees above his text."""
    common = {"target": s.target, "guessed": board.GUESSED if s.capture else board.LATER, "origin": s.origin,
              "size": size}
    rect, t = s.rect, s.play.at(now) if s.play else 0.0
    if s.preset and s.phase == "show":                        # large, and at the question no ring on the dots
        rect, t = pendulum.near(s.trial, s.flight), t if s.step == "up" else s.trial.end_s + 1
    if s.preset and s.target:
        common |= {"target": pendulum.position(rect, s.target, s.trial, s.flight),
                   "guessed": pendulum.guessed(s.target, s.capture)}
    if s.dark:
        return draw.black(size)
    if s.phase == "failed":
        return draw.refusal(s.no.vi, size)
    if s.phase == "choose":
        return picture(s.rect, trial=s.trial, part=(s.flight.first, s.flight.stop), whole=True,
                       top=None if s.flight.top is None or s.preset else s.flight, **common)
    if s.phase != "show":
        return picture(s.rect, lines=(pendulum.TITLE,) if s.preset else (ASK,),
                       places=pendulum.PLACES.values() if s.preset else (), **common)
    if s.model:
        return picture(s.rect, trial=s.trial, part=(s.flight.first, s.flight.stop), t=s.play.at(now),
                       lines=words(s, now), model=s.model, origin=s.origin, size=size)
    told = velocity(s) if s.step == "told" and not s.preset else None
    return picture(rect, trial=s.trial, part=(s.flight.first, s.flight.stop), t=t, lines=words(s, now),
                   top=s.flight if s.step != "up" and s.flight.top is not None and not s.preset else None,
                   arrows=told or (0.0, 0.0), reach=s.step == "down" and s.play.ended(now), **common)


def help_lines(s: State, now: float) -> tuple[str, str, str]:
    """For the operator: where we are, which keys there are, and what he must not miss. That has a line of its own: a long
    line is written small."""
    what = "swing" if s.preset else "throw"
    end = (f"   c new {what}" if s.capture and s.phase != "guess" else "") + "   b black   q quit"
    dark = "   |   BLACK: b shows the picture again" * s.dark
    if s.phase == "failed":
        return f"no lesson: {s.no}" + dark, ("a record again with the same guess" if s.capture else "") + end, ""
    if s.phase == "choose":
        f, t = s.flight, s.trial.t
        begins, ends = t[f.first], t[f.stop - 1]
        runs = [r for r in s.trial.runs if r[0] < f.stop and r[1] > f.first]
        found = (f"part {s.at + 1} of {len(s.parts)}: {begins:.2f} s to {ends:.2f} s, {ends - begins:.2f} s of the "
                  f"{t[runs[-1][1] - 1] - t[runs[0][0]]:.2f} s measured there")
        mind = [f"THE CLASS HAS SEEN {SEEN[s.seen].upper()} of this {what}"] if s.seen else []
        if f.top is None:
            mind.append(f"NO {'ANSWER' if s.preset else 'SCORE'}: {f.why}")
        elif s.preset:
            found += "   |   one clean swing. Was it really a ball on a string? A hand can pass for one"
            if none := pendulum.speeds(s.trial, f)[1]:
                mind.append(f"NO ANSWER, take another part: {none}")
        else:
            x, y = s.trial.xy[f.top]
            found += f"   |   free flight, highest measured point at {x:.2f} m, {y:.2f} m"
            row = int(np.nanargmax(s.trial.xy[:, 1]))
            if (more := s.trial.xy[row, 1] - y) > HIGHER_M:
                mind.append(f"THE BALL WAS MEASURED {more:.2f} m HIGHER, at {t[row]:.2f} s: is this the right part?")
            elif none := f.no_speed(s.trial):
                mind.append(f"NO VELOCITY AT THE TOP: {none}")
        return (found + dark, "n next part   left/right start   down/up end   Enter show it to the class" + end,
                "   |   ".join(mind))
    if s.phase == "show":
        p, begins = s.play, float(s.trial.t[s.flight.first])
        if s.step == "model" and not s.model:
            return f"no model: {s.no}" + dark, "g back to the throw" + end, ""
        going = "playing" if p.running(now) else "at the end: space plays it again" if p.ended(now) else "paused"
        if s.step == "asked" or s.step == "told" and not s.preset:
            going = "the question: space for the velocity" if s.step == "asked" else "space lets it fall"
        return (f"{p.at(now) - begins:.2f} s   |   speed {p.speed:g}   |   {going}   |   calibration {s.trial.link}"
                + "   |   ± is only the noise and the time between two pictures" * (words(s, now)[0] == board.HIGHEST)
                + "   |   a speed may be wrong by 0.2 m/s" * bool(s.preset and s.step == "told" and s.flight.top)
                + (f"   |   CALCULATED: {s.model.g} m/s^2 from {s.model.t0 - begins:.2f} s on" if s.model else "")
                + dark,
                "space play/pause/next   1/f full speed   4/s quarter speed   r from the start   p another part" + (
                    "   g next gravity" + "   t other beginning" * (s.top is not None) if s.model else
                    "   g weaker gravity" if s.step == "down" and p.ended(now) and not s.preset else "") + end, "")
    where = ("click left, middle or right" if s.preset else "click where the top will be") if s.target is None else \
        s.target if s.preset else f"{s.target[0]:.2f} m, {s.target[1]:.2f} m"
    return (("The guess" if s.capture else f"A guess after the {what}") + f": {where}" + dark,
            "click again to move it   Enter keeps it" + (", then the camera starts" if s.capture else "") + end,
            "the ball must swing at least three times" if s.preset and s.capture else "")


def view(s: State, now: float):
    """Changes when a picture must be drawn again."""
    return s, s.play and (s.play.at(now), s.play.running(now))
