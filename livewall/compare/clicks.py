"""The clicks in a film: what the operator did, in order, until it is sealed. No window and no log in here. Pure functions,
except read_sealed, seal, save and resume, which use files.

A Clicks is a `head` (which film, which clock, which calibration, which rule) and `events`, a list of what was done:

    marks     end "first" or "last", frame, px (4 points)         the tape marks at the beginning and end of the film
    visible   first, last                                         the ball can be seen in these frames
    freeze                                                        the visible parts are complete: the list of frames is fixed
    click     frame, px                                           the ball's centre
    ring      frame, px                                           the centre of the green ring in the same frame (optional)
    unusable  frame, why                                          no click possible here: the reserve gives another frame
    undo                                                          takes back the last event (not the freeze)

Nothing is ever taken out of `events`, also not by undo or by a second click on the same frame. `state(events)` says what
counts. So the sealed file shows every correction.

Two files. The unfinished one (`save`) is rewritten after every event and is no result; `resume` continues it, if film,
clock, calibration and rule are the same as now. The sealed one (`seal`) is written once, under its own name, when all
frames are clicked. It holds everything that the comparison needs, with a SHA-256 over its content, and only after that
does anybody look at the log. The hash tells an accident or an edit in a text editor. It cannot stop somebody who
wants to cheat and computes a new one.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from livewall import evidence
from livewall.compare import marks as mk
from livewall.compare import selection
from livewall.hardware import Refused

SEALED, UNFINISHED = "livewall.clicks", "livewall.clicks.unfinished"
VERSION = 1                  # goes up with every change of what is clicked, chosen or computed in here: no older file is taken
ENDS = "first", "last"


@dataclass(frozen=True, eq=False)
class State:
    marks: dict = field(default_factory=dict)        # end -> (frame, 4 x 2 px)
    visible: list = field(default_factory=list)      # [first, last] of each part
    frozen: bool = False
    clicks: dict = field(default_factory=dict)       # frame -> [u, v]
    rings: dict = field(default_factory=dict)
    unusable: dict = field(default_factory=dict)     # frame -> why


def live(events) -> list:
    """The events that were not taken back."""
    out: list = []
    for e in events:
        if e["do"] != "undo":
            out.append(e)
        elif out and out[-1]["do"] != "freeze":
            out.pop()
    return out


def state(events) -> State:
    """What counts of the events."""
    count = live(events)
    s = State(frozen={"do": "freeze"} in count)
    for e in count:
        if e["do"] == "marks":
            s.marks[e["end"]] = e["frame"], np.array(e["px"], float)
        elif e["do"] == "visible":
            s.visible.append([e["first"], e["last"]])
        elif e["do"] in ("click", "ring"):
            (s.clicks if e["do"] == "click" else s.rings)[e["frame"]] = e["px"]
            s.unusable.pop(e["frame"], None)
        elif e["do"] == "unusable":
            s.unusable[e["frame"]] = e["why"]
            s.clicks.pop(e["frame"], None)
            s.rings.pop(e["frame"], None)
    return s


def head_of(film, room: dict, room_path) -> dict:
    """What clicks belong to. film: film.Film; room: the calibration as hardware.read_room gives it."""
    return {"film": evidence.describe(film.path) | {"size": list(film.size), "frames": len(film.t),
                                                    "seconds": float(film.t[-1])},
            "clock": film.clock,
            "calibration": evidence.describe(room_path) | {"marks_m": mk.check_marks_m(room.get("marks_m")).tolist()},
            "rule": selection.RULE}


# ---------- the unfinished file
def save(path, head: dict, events: list) -> None:
    evidence.checkpoint(path, evidence.to_json({"format": UNFINISHED, "version": VERSION, "head": head, "events": events}))


def resume(path, head: dict) -> list:
    """The events of the unfinished file; ValueError if it is damaged, Refused if it belongs to something else than `head`."""
    d = _read(path, UNFINISHED)
    for part, name in (("film", "another film"), ("clock", "another clock of the film (--capture-fps)"),
                       ("calibration", "another calibration"), ("rule", "another version of this program")):
        if d["head"].get(part) != head[part]:
            raise Refused(f"{Path(path).name} was begun with {name}. Go on with the same one, or begin again under another name "
                          "(--clicks)")
    try:
        state(d["events"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{Path(path).name} is damaged: {e!r}") from e
    return d["events"]


def _read(path, form: str) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        found = d["format"], d["version"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"cannot read {path}: {type(e).__name__}: {e}") from e
    if found != (form, VERSION):
        raise ValueError(f"{path} is a {found[0]} of version {found[1]}, not a {form} of version {VERSION}")
    return d


# ---------- the sealed file
def content(head: dict, events: list, times) -> dict:
    """What the sealed file says; Refused with what is missing or wrong. times(frame) -> (time in the file, time on the
    phone's clock), s."""
    s = state(events)
    if set(s.marks) != set(ENDS):
        raise Refused("the four marks must be clicked at the beginning and at the end of the film")
    (f0, px0), (f1, px1) = (s.marks[e] for e in ENDS)
    if f1 - f0 < mk.MARKS_APART * (head["film"]["frames"] - 1):
        raise Refused("the marks were not clicked near the beginning and near the end of the film: nobody can say that the phone "
                      "stood still in between")
    marks_m = head["calibration"]["marks_m"]
    H = mk.film_to_wall(px0, marks_m)
    moved = moved_or_refused(H, px1, marks_m)
    if not s.frozen:
        raise Refused("the visible parts of the film are not complete")
    first, reserve = selection.choose(s.visible)
    frames = sorted(selection.asked(first, reserve, s.unusable))
    if left := [f for f in frames if f not in s.clicks]:
        raise Refused(f"{len(left)} of {len(frames)} frames are not clicked yet")
    mk.to_wall(H, [s.clicks[f] for f in frames])
    return {"format": SEALED, "version": VERSION, **head,
            "marks": {e: {"frame": s.marks[e][0], "px": s.marks[e][1].tolist()} for e in ENDS},
            "film_to_wall": {"from": f"the four marks clicked in frame {f0} of the film and the metres marks_m of the "
                                     "calibration; nothing of the webcam", "H_wall_from_film": H.tolist(),
                             "one_px_on_a_mark_cm": mk.click_effect_cm(px0, marks_m), "marks_moved_cm": moved},
            "visible": s.visible,
            "selection": {"list": first, "reserve": reserve,
                          "unusable": [{"frame": f, "why": s.unusable[f]} for f in (*first, *reserve) if f in s.unusable]},
            "frames": [{"frame": f, "file_s": times(f)[0], "t_s": times(f)[1], "px": s.clicks[f], "ring_px": s.rings.get(f)}
                       for f in frames],
            "events": events}


def moved_or_refused(H, px, marks_m) -> float:
    if why := mk.marks_problem(px):
        raise Refused(f"marks at the end of the film: {why}")
    moved = mk.moved_cm(H, px, marks_m)
    if moved > mk.MOVED_CM:
        raise Refused(f"the marks at the end of the film are {moved:.1f} cm from where they were at the beginning. Click both "
                      "sets again, zoomed in. If it stays, the phone has moved: film again with the phone on a tripod")
    return moved


def seal(path, head: dict, events: list, film) -> Path:
    """Write the sealed file, once."""
    c = content(head, events, lambda f: (float(film.file_s[f]), float(film.t[f])))
    c |= {"made_with": {"opencv": cv2.__version__, "numpy": np.__version__}, "sealed_utc": evidence.utc()}
    return evidence.write_new(path, evidence.to_json(c | {"sha256": _hash(c)}))


def _hash(c: dict) -> str:
    return hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_sealed(path, film_path, room_path) -> dict:
    """The content of a sealed file; ValueError if it is damaged or was changed, Refused if it belongs to another film or
    calibration."""
    d = _read(path, SEALED)
    name = Path(path).name
    if d.pop("sha256", None) != _hash(d):
        raise ValueError(f"{name} was changed after it was sealed: its content does not fit its SHA-256")
    for part, p in (("film", film_path), ("calibration", room_path)):
        if d[part]["sha256"] != evidence.sha256_of(p):
            raise Refused(f"{name} was made with another {part} ({d[part]['name']}) than {Path(p).name}")
    times = {f["frame"]: (f["file_s"], f["t_s"]) for f in d["frames"]}
    again = content({k: d[k] for k in ("film", "clock", "calibration", "rule")}, d["events"], times.__getitem__)
    if any(again[k] != d[k] for k in ("marks", "visible", "selection", "frames")) \
            or not np.all(np.diff([times[f] for f in sorted(times)], axis=0) > 0):
        raise ValueError(f"{name} contradicts itself")
    return d
