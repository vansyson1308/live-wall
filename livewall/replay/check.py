"""Does light still land where the wall coordinates say? Agent-owned (system side).

    at, lost = on_wall(trial, log, calib, screen, points, question, visit)
    draw.diagram(trial, state, options, at.size, at)            at None: the diagram, the reason was printed

The path of a throw may be drawn at its real place on the wall only after the operator has seen two crosses there. Each
is projected at a point that was measured with the tape and not used for the calibration, with a ring of RING_M round
it: is the middle of the tape mark inside the ring? Two yes, each with a key of its own, and the path is drawn at its
place. Anything else, and it is the diagram. The answers hold for this one run of the command: the next one asks again.
They are evidence, what the operator said and not a measurement, and with a visit they are kept in it.

Where the two points may be (all numbers here are simulated: a picture of 4 x 2.25 m, the marks 3 x 1.5 m apart)
- Not near one of the 4 marks, by MARK_SHARE of the rectangle's shorter side. If one mark was measured wrong, or clicked
  beside, one of the two crosses is off by at least 44 % of that error with the points in the middles of the left and
  the right side, 28 % if they are 0.5 m from a mark on these sides, 5 % if 0.1 m. On a diagonal of the rectangle it
  can be next to nothing, wherever the points are.
- Far apart, compared with the path. A picture that was only shifted, turned or made larger since then has moved by at
  most 2 cm x (distance to the one point + distance to the other) / (distance between them) at any place: `off_by`.
  More than WORST_M of that somewhere on the path is refused.
So the middles of the left and the right side are good ones: on a throw between them that is 2.1 cm.

What two crosses cannot show
- A projector that was moved and then aimed back at the two points. Moved by up to 10 cm and turned by up to 2 degrees
  in every direction, with both tape marks inside the rings, it can put a throw between them 4 cm off, and a corner of
  the picture 9 cm. By up to 30 cm and 6 degrees: 8 cm and 23 cm. A keystone setting that was changed alone is noticed
  before the throw is more than 2.1 cm off.
- That the webcam was moved between the calibration and the throw: then the measured positions are wrong, and the
  crosses are not. Or that the ball was not at the wall: the camera sees it at another place of the wall then.
"""
from __future__ import annotations

import cv2
import numpy as np

from livewall import evidence, hardware
from livewall.poslog import read_log
from livewall.replay import draw, glyphs, spatial
from livewall.replay.timeline import Trial

RING_M = 0.02                # the ring round a cross: its outer edge, to one pixel of the projector (2 mm)
LINE_M = 0.005               # the ring's line lies inside that, so that "inside the ring" is never more than RING_M
WORST_M = 0.04               # off_by, on the path: twice the ring
MARK_SHARE = 1 / 3           # of the shorter side of the marked rectangle, 0.5 m in the runbook's
ARM_M, NUMBER_M = 0.05, 0.07      # from the middle of a cross to its ends, and to its number
SAID = {True: "yes", False: "no", None: "no answer"}


def on_wall(trial: Trial, log, calib, screen, points, question, visit: hardware.Visit | None = None, marker=False,
            look=None):
    """(the spatial.OnWall after two yes, or None; why the answers could not be kept, or None). screen: (width, height)
    of the projector's screen, None: not known. question(picture, text, yes) -> True, False or None shows the picture on
    the projector and asks the operator; `yes` is the key for it, the number of the cross. marker: draw.Options.
    look() -> the size of the screen now. If it has changed after the answers, nobody knows which crosses were seen."""
    room, points = hardware.read_room(calib), np.reshape(np.asarray(points, float), (2, 2))
    at, lost, answers = None, None, []
    notes = read_log(log).calibration
    why = unfit_files(trial, room, notes, screen)
    if not why:
        at = spatial.on_wall(trial, room, spatial.picture_size(screen), marker)
        why = unfit_points(trial, at, points)
    if not why:
        if any("; webcam " in n for n in notes):                  # app wrote it
            print("WARNING: the log was made with another webcam number than the calibration. The crosses cannot show "
                  "whether it was the same webcam at the same place: if you are not sure, answer n")
        try:
            for i, p in enumerate(points, 1):
                said = question(crosses(at, points),
                                f"Cross {i} of 2, at {_where(p)}: is the middle of the tape mark inside the ring?",
                                str(i))
                answers.append({"cross": i, "xy_m": p.tolist(), "operator_said": SAID[said], "utc": evidence.utc()})
                if not said:
                    why = f"cross {i} is not on its tape mark" if said is False else f"no answer about cross {i}"
                    break
            else:
                if look and (now := look()) != screen:
                    why = (f"the projector's screen had {screen[0]}x{screen[1]} pixels at the start, and now "
                           + (f"it has {now[0]}x{now[1]}" if now else "its size is not known") + ": start again")
        finally:                                              # an answer is kept also if a window was closed then
            if answers:
                off = why or ("" if len(answers) == 2 else "it was broken off")
                lost = _keep(answers, off, trial, log, calib, points, screen, visit)
    if why:
        print(f"shown as a diagram, not at its place on the wall: {why}")
        return None, lost
    print("at its place on the wall, checked by the operator at two points. If the picture was only shifted, turned or "
          f"resized since the calibration, the path is at most {100 * off_by(points, _measured(trial)):.1f} cm off. "
          "The crosses do not show a projector that was moved and aimed back at them, or a webcam that was moved "
          "before the throw. This holds for this run only, and until somebody touches the projector")
    if n := int(np.isnan(at.px(_measured(trial))[:, 0]).sum()):
        print(f"{n} of the {len(_measured(trial))} measured positions are outside the projected picture and not drawn")
    if at.letters is None:
        print("no corner of the picture is free of the path, so the class sees no time and no words")
    return at, lost


def unfit_files(trial: Trial, room: dict, notes, screen) -> str | None:
    """Why this log or this screen cannot be used, whatever the crosses would show. notes: PositionRows.calibration."""
    made = room.get("projector_screen")
    if trial.synthetic:
        return "this throw was calculated, it belongs to no wall"
    if trial.video:                                           # by another camera, or from another place
        return "the log was made from a film, not with the webcam at the wall"
    if trial.link != "verified":
        return f"it is not known that the throw was measured with this calibration: {trial.link_why}"
    if any("; pictures of " in n for n in notes):             # ProjectorView._fit had to scale the calibration
        return "the camera's pictures did not have the size of the calibration, so the positions may be off"
    if not isinstance(made, list):
        return "the calibration does not say how large the projector's screen was: calibrate again, with --display N"
    if screen is None:
        return "the size of the projector's screen is not known: use --display N"
    if made != list(screen):
        return (f"the projector's screen has {screen[0]}x{screen[1]} pixels now, at the calibration it was "
                f"{'x'.join(map(str, made))}: set it back, or calibrate again with --display N")
    return None


def unfit_points(trial: Trial, at: spatial.OnWall, points) -> str | None:
    """Why these two points would show too little."""
    x, y, w, h = trial.rect
    marks, far = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]), MARK_SHARE * min(w, h)
    for i, p in enumerate(points, 1):
        if not np.isfinite(at.px(_ring(p))).all():
            return f"cross {i}, at {_where(p)}, is not inside the projected picture"
        if (d := np.hypot(*(marks - p).T).min()) < far:
            return (f"cross {i}, at {_where(p)}, is {d:.2f} m from a mark of the calibration, at least {far:.2f} m are "
                    "needed: so near, it would be right even if the marks were measured wrong")
    if np.hypot(*(points[1] - points[0])) < 2 * RING_M:
        return "the two crosses are at the same place. Take points to the left and to the right of the path"
    if (off := off_by(points, _measured(trial))) > WORST_M:
        return (f"the two crosses are too close together for this path: both could be right with the path "
                f"{100 * off:.0f} cm off. Take points to the left and to the right of it")
    return None


def off_by(points, places) -> float:
    """How far (m) a picture can be off at the worst of these places, if both tape marks are inside the rings and the
    picture was only shifted, turned and resized. Such a change is linear in complex numbers: known at two points, it is
    known everywhere."""
    a, b = points
    apart = float(np.hypot(*(b - a)))
    if apart < 1e-6:
        return np.inf
    return RING_M * float((np.hypot(*(places - a).T) + np.hypot(*(places - b).T)).max()) / apart


def crosses(at: spatial.OnWall, points) -> np.ndarray:
    """The picture for the projector: both crosses with their rings, round and 2 cm on the wall, and their numbers."""
    img, s = draw.black(at.size), at.size[1] / draw.SIZE[1]
    for i, p in enumerate(points, 1):
        for radius, colour in (RING_M, draw.WHITE), (RING_M - LINE_M, (0, 0, 0)):
            cv2.fillPoly(img, [draw._sub(at.px(_ring(p, radius)))], colour, cv2.LINE_AA, draw.SUB)
        for arm in np.array([[ARM_M, 0], [0, ARM_M]]):
            if np.isfinite(px := at.px([p - arm, p + arm])).all():
                cv2.polylines(img, [draw._sub(px)], False, draw.WHITE, max(1, round(s)), cv2.LINE_AA, draw.SUB)
        (u, v), (right, _) = at.px([p, p + [NUMBER_M, 0]])
        size, beside = 34 * s, (right if np.isfinite(right) else u) - u
        left = u + beside if u < at.size[0] / 2 else u - beside - glyphs.width(str(i), size)
        glyphs.put(img, str(i), (left, v + size / 2), size, draw.WHITE)
    return img


def _ring(p, radius=RING_M) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    return p + radius * np.c_[np.cos(a), np.sin(a)]


def _measured(trial: Trial) -> np.ndarray:
    return trial.xy[np.isfinite(trial.xy[:, 0])]


def _where(p) -> str:
    return f"x {p[0]:.2f} m, y {p[1]:.2f} m"


def _keep(answers, why: str, trial: Trial, log, calib, points, screen, visit) -> str | None:
    """The answers, printed, and with a visit in a new file of it. Why they are not in it, or None."""
    used = evidence.describe(calib)
    for a in answers:
        print(f"operator said {a['operator_said']}: cross {a['cross']}, at {_where(a['xy_m'])} ({a['utc']})")
    print(f"calibration {used['name']}, SHA-256 {used['sha256']}")
    if visit is None:
        return None
    path = visit.name(None, "wallcheck")
    text = {"answers": answers, "points_m": points.tolist(), "ring_m": RING_M, "projector_screen": list(screen),
            "at_most_off_m": round(off_by(points, _measured(trial)), 4), "off_if": "only shifted, turned or resized",
            "shown": "diagram" if why else "at its place on the wall", "why_diagram": why or None,
            "valid_for": "one run of the replay"}
    if not (lost := hardware.save(path, text)):
        visit.record(path, "wall_check", calibration=used, files={"log": log})
    return lost
