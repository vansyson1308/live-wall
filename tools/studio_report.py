"""How fast and how steady the Studio is on this computer. Development only; not a gate, and nothing about the measurements.

    .venv-studio/bin/python tools/studio_report.py response                     is a hand answered within two pictures?
    .venv-studio/bin/python tools/studio_report.py pace [--renderer cpu]        pictures per second of every scene
    .venv-studio/bin/python tools/studio_report.py profile [--webcam 0]         where the time of a picture goes, stage by stage
    .venv-studio/bin/python tools/studio_report.py silence                      how long a hand stays that nobody reports any more
    .venv-studio/bin/python tools/studio_report.py keys [--times 10]            how long a dark wall and the way out wait for a question
    .venv-studio/bin/python tools/studio_report.py commits [--times 200]        pinches that make something, and those that must not
    .venv-studio/bin/python tools/studio_report.py cycles --times 20            every scene again and again, faster than real time
    .venv-studio/bin/python tools/studio_report.py soak --minutes 30            the whole program, in real time, with an unquiet operator
    .venv-studio/bin/python tools/studio_report.py camera --picture hand.jpg    a still picture played as a webcam
    .venv-studio/bin/python tools/studio_report.py camera --webcam 0            a real one (it is opened only if you write this)
    .venv-studio/bin/python tools/studio_report.py pilot --display 1            three trials of 120 s of each core scene, judged
    .venv-studio/bin/python tools/studio_report.py pilot --display 1 --webcam 0 --hands 2        the same with two moving hands

Every part writes one JSON file into --out (default: studio-report, a new name for each run) with a note about the program, the
machine, what drew it, the screens and the camera (livewall/studio/record.py), the command and the clock that was used. A number
that has too few samples is null, with the reason ("why"). A run that somebody or something ended before its time says so
("complete": false); "seconds" is the time from its first picture to its last. What changed on the way is in "what changed" and
"quality". pace, profile, keys, soak, camera and pilot open a window on this screen, and with --display N, after a question, also the
wall. No picture of a camera is kept. The keys of `keys` are put where the window's own are taken from: how long the system needs
from a real key to there is not in it. "Submission" is the moment at which a picture is handed to the system: when it is on a
screen, and when a person sees it, is not known here. docs/studio/REPORT.md has the numbers of the computer on which the Studio
was made.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import random
import sys
import tempfile
import threading
import time
from contextlib import nullcontext, suppress
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from livewall.studio import app, product, record, selftest, tours, wall  # noqa: E402
from livewall.studio.contract import CAMERA, Hand, Observation  # noqa: E402
from livewall.studio.engine import EXPLORE, PREDICT, Look, Session  # noqa: E402
from livewall.studio.hub import AGE, STALE  # noqa: E402
from livewall.studio.ledger import FATES, SHOWN  # noqa: E402
from livewall.studio.pace import TIERS, Governor, Pace, spread  # noqa: E402
from livewall.studio.pace import WARMUP as WARMING  # noqa: E402
from livewall.studio.reach import Reach  # noqa: E402
from livewall.studio.scenes import ORDER  # noqa: E402

METRIC = ("since round 6: a camera picture counts once, when a hand or body that was seen in it is in one of our pictures for the first "
          "time, and only if a step used it; an empty answer, one that was too old, a dark picture or one that stands still count nothing. "
          "Up to 853c0ad the newest answer counted, used or not: it is another number")

WARM = 2.0                                                    # seconds
KINDS = "Texture", "Buffer", "Framebuffer", "Renderbuffer", "VertexArray", "Program"


# ------------------------------------------------ what the system says about this process
def memory() -> float:
    """Megabytes of memory in use."""
    if os.name == "nt":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
                "peak", "now", "a", "b", "c", "d", "pagefile", "pagefile_peak")]
        c = Counters(cb=ctypes.sizeof(Counters))
        me = ctypes.windll.kernel32.GetCurrentProcess
        me.restype = wintypes.HANDLE
        ask = ctypes.windll.psapi.GetProcessMemoryInfo
        ask.argtypes = wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD
        ask(me(), ctypes.byref(c), c.cb)
        return c.now / 1e6
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6


def handles() -> int:
    if os.name == "nt":
        from ctypes import wintypes
        me = ctypes.windll.kernel32.GetCurrentProcess
        me.restype = wintypes.HANDLE
        n, ask = wintypes.DWORD(), ctypes.windll.kernel32.GetProcessHandleCount
        ask.argtypes = wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)
        ask(me(), ctypes.byref(n))
        return n.value
    return len(os.listdir("/proc/self/fd"))


def graphics(find) -> dict | None:
    """How many objects the graphics card holds for the current context, asked of itself. find(name): address of a function."""
    out = {}
    for kind in KINDS:
        address = find(f"glIs{kind}")
        if not address:
            return None
        there = ctypes.CFUNCTYPE(ctypes.c_ubyte, ctypes.c_uint)(address)
        out[kind] = sum(1 for i in range(1, 4096) if there(i))
    return out


def state(windows=None) -> dict:
    gc.collect()
    gl = None
    if getattr(windows, "name", "") == "gl":
        import glfw
        gl = graphics(lambda name: ctypes.cast(glfw.get_proc_address(name), ctypes.c_void_p).value)
    return {"MB": round(memory(), 1), "threads": threading.active_count(), "handles": handles(), "graphics": gl}


# ------------------------------------------------ the parts
def response(a) -> dict:
    from livewall.studio.render_cpu import CPU
    renderer, out = CPU((960, 540)), {}
    for key in _scenes(a):
        out[key] = [selftest.response(key, renderer, seed) for seed in range(1, a.times + 1)]
        print(key, [(x["picture"], x["pixels"], x["distance"]) for x in out[key]])
    return {"clock": "scene time, 60 pictures per second", "input": "written trace", "picture": "960x540", "renderer": "cpu",
            "what": "first picture after the hand came in that differs from the run of the same seed without a hand",
            "seeds": list(range(1, a.times + 1)), "scenes": out}


def pace(a) -> dict:
    out = a.sofar
    for tier in a.tiers:
        for key in _scenes(a):
            studio = _studio(a, key, tier - 1)
            studio.pace = Pace(warm=WARM)                     # shaders are made, memory is taken
            studio.tour = tours.Loop(studio.session)
            studio.run(WARM + a.seconds)
            n = _whole(studio, WARM + a.seconds) | {"scene seconds dropped": round(studio.session.clock.dropped, 2)}
            out[f"{key} {TIERS[tier - 1].name}"] = n
            w = n["after the warm-up"]
            print(f"{key:9} {TIERS[tier - 1].name:9} {w['fps']} fps, p50 {w['p50']} p95 {w['p95']} p99 {w['p99']} max {w['max']} ms, "
                  f"{w['over 40 ms %']} % over 40 ms; steady p95 {n['steady']['p95']}, changes max {n['changes']['max']}"
                  + ("" if n["complete"] else "; NOT COMPLETE"))
            _end(studio)
    return {"clock": "wall time", "input": "written trace, in real time", "seconds": a.seconds, "warm-up s": WARM, "scenes": out, "picture": "1280x720",
            "renderer": a.renderer, "what": "ms between two submissions; the whole program, with the panel of the operator"}


def _whole(studio, wanted: float) -> dict:
    """Everything from the first picture to the last, and whether it went on until its time was over: nobody closed it, and no
    picture was left out."""
    run = studio.pace.run
    return {"complete": bool(run.at) and not studio.done and not run.left_out, "wanted s": wanted} | run.numbers()


class Stages:
    """Times what one picture is made of, by wrapping what does it. Only `profile` has these clocks: the card is waited for after
    its work, which costs a little that the program otherwise saves."""
    ORDER = "keys and pointer", "simulation", "picture as data", "panel", "drawing", "hand-over", "rest"

    def __init__(self, studio):
        self.studio, self.rows, self.now = studio, [], dict.fromkeys(self.ORDER, 0.0)
        windows, self.panel = studio.windows, app.panel.draw
        finish = getattr(getattr(windows, "ctx", None), "finish", None)
        self._around(windows, "poll", "keys and pointer")
        self._around(studio.session, "advance", "simulation")
        self._around(studio.session, "frame", "picture as data")
        self._around(app.panel, "draw", "panel")
        self._around(windows.renderer, "draw", "drawing", finish)
        self._around(windows, "present", "hand-over")         # with the drawing in it, which is taken off in turn()

    def _around(self, thing, name: str, stage: str, after=None) -> None:
        do = getattr(thing, name)

        def timed(*args, **more):
            begin = time.perf_counter()
            try:
                out = do(*args, **more)
                if after:
                    after()
                return out
            finally:
                self.now[stage] += time.perf_counter() - begin
        setattr(thing, name, timed)

    def turn(self, now: float, elapsed: float) -> None:
        self.now = dict.fromkeys(self.ORDER, 0.0)
        begin = time.perf_counter()
        self.studio.turn(now, elapsed)
        whole, t = time.perf_counter() - begin, self.now
        t["hand-over"] -= t["drawing"]
        t["rest"] = whole - sum(t.values())
        self.rows.append([1000 * t[k] for k in self.ORDER] + [1000 * whole])

    def close(self) -> None:
        app.panel.draw = self.panel

    def numbers(self) -> dict:
        rows = np.array(self.rows)
        return {k: {"p50": round(float(np.median(c)), 2), "p95": round(float(np.percentile(c, 95)), 2),
                    "share %": round(100 * float(c.sum() / rows[:, -1].sum()), 1)} for k, c in zip((*self.ORDER, "one turn"), rows.T)}


def profile(a) -> dict:
    """Where does the time go? The window's thread stage by stage, and beside it the way of a camera's picture."""
    out, eyes = a.sofar, a.webcam is not None or a.picture is not None
    if eyes:
        _needs_eyes(a)
    from livewall.studio.inputs import camera as cam
    make = cam._detector
    for tier in a.tiers:
        for key in _scenes(a):
            detect, reads, name = [], [], f"{key} {TIERS[tier - 1].name}"

            def timed(what):
                look = make(what)

                def one(picture, at):
                    begin = time.perf_counter()
                    try:
                        return look(picture, at)
                    finally:
                        detect.append(time.perf_counter() - begin)
                one.close = getattr(look, "close", lambda: None)
                return one
            source = None
            if eyes:
                cam._detector = timed
                try:
                    source, _, why = _eyes(a, key, reads)
                finally:
                    cam._detector = make
                if why:
                    out[name] = {"not measured": why}
                    continue
            studio = _studio(a, key, tier - 1, source)
            studio.pace = Pace(warm=WARM)
            if not source:
                studio.tour = tours.Loop(studio.session)
            stages = Stages(studio)
            last = begin = time.perf_counter()
            try:
                while last < begin + WARM + a.seconds and not studio.done:
                    now = time.perf_counter()
                    if last <= begin + WARM < now:
                        stages.rows.clear()
                        detect.clear(), reads.clear()
                    stages.turn(now, now - last)
                    last = now
            finally:
                stages.close()
            n = {"window's thread, ms a picture": stages.numbers(), "pictures": len(stages.rows)}
            if source:
                uses = studio.pace.run.uses
                n["a camera picture, ms"] = {
                    "reading it, mostly the wait for the camera": spread(reads), "the detector alone": spread(detect), "from its arrival to the answer": spread(list(source.took)),
                    "from its arrival to the step that uses it": spread([u[1] for u in uses]),
                    "from that step to the submission": spread([u[2] - u[1] for u in uses]),
                    "from its arrival to the submission": spread([u[2] for u in uses])}
                n["camera, since it was opened"] = dict(source.count)
            out[name] = n
            w = n["window's thread, ms a picture"]
            print(f"{key:9} {TIERS[tier - 1].name:9} " + ", ".join(f"{k} {v['p50']}" for k, v in w.items())
                  + (f"; detector {n['a camera picture, ms']['the detector alone']['p50']}" if source else ""), flush=True)
            _end(studio)
    return {"clock": "wall time", "input": _input(a) if eyes else "written trace, in real time", "seconds": a.seconds, "warm-up s": WARM,
            "picture": "1280x720", "renderer": a.renderer, "scenes": out,
            "what": "ms; the card is waited for after every drawing, so the rates of `pace` are a little better than one turn here says"}


class Held:
    """A camera that sees one pinched hand, with an answer every 1/30 s about a picture that came `late` seconds before, until
    it stops."""
    kind, name, reason, lost, what, mirror = CAMERA, "Held", None, False, "hands", False
    shape, alive = 16 / 9, False

    def __init__(self, late: float):
        self.on, self.seq, self.last, self.late, self.reach = True, 0, None, late, Reach()

    def poll(self, now):
        if self.on and (self.last is None or now - self.last.result >= 1 / 30):
            self.seq += 1
            self.last = Observation(self.seq, now - self.late, now, CAMERA, (Hand(1, (0.7, 0.5), pinch=True),))
        return self.last

    def slow(self):
        return None

    def silent(self, now):
        return now - self.last.result if self.last else 0.0

    def picture(self):
        return None

    def close(self):
        pass

    stop = close


class Paper:
    """Windows without a screen: the picture is drawn, and that is all. draw None: not even that, one every 1/60 s."""
    name, wall, wall_box, lost_wall, gone, size, hertz = "none", None, None, False, False, (1240, 680), 60.0

    def __init__(self, draw=None):
        self.draw, self.next = draw, 0.0

    def poll(self):
        return [], None, []

    def present(self, frame, image, box, sheet=None):
        if self.draw:
            self.draw.draw(frame)
        else:
            self.next = max(self.next + 1 / 60, time.perf_counter())
            time.sleep(max(self.next - time.perf_counter(), 0))

    def set_tier(self, tier):
        pass

    def close(self):
        pass


PATIENCE = 10.0                                               # s


def silence(a) -> dict:
    """The source says nothing any more, not even that the hand is gone. The whole program, without a screen."""
    from livewall.studio.render_cpu import CPU
    out = a.sofar
    for name, draw in (("60 pictures per second", None), ("as fast as this renderer draws", CPU((960, 540)))):
        for late in (0.05, 0.15):
            took, ages, never = [], [], []
            for key in _scenes(a):
                if key == "symmetry":                         # its body: tests/test_studio_symmetry.py
                    continue
                source = Held(late)
                studio = app.Studio(Session(key, 1, Look(0.17)), source, Paper(draw), setup=False, governor=Governor(3, True))
                begin = last = time.perf_counter()
                while True:
                    now = time.perf_counter()
                    studio.turn(now, now - last)
                    last, end = now, time.perf_counter()
                    if source.on and now - begin > 1.0:       # on a busy computer a hand comes and goes: it stops when there is one
                        if studio.session.last_controls.hands:
                            source.on = False
                        elif now - begin > PATIENCE:
                            never.append(key)
                            break
                    if not source.on and not studio.session.last_controls.hands:
                        took.append(1000 * (end - source.last.result))
                        break
                ages += [1000 * u[1] for u in studio.pace.run.uses]
            out[f"{name}, answers {round(1000 * late)} ms after the picture"] = n = {"ms": [round(t) for t in took], "most": round(max(took)) if took else None,
                                                                                    "oldest at first use": round(max(ages)) if ages else None}
            if never:
                n["not measured"] = {key: f"no hand was in use between 1 and {PATIENCE:.0f} s: this computer was too slow or too busy for one" for key in never}
            print(name, late, n)
    return {"clock": "wall time", "input": "a source that stops in the middle of a pinch", "limits ms": {"after the answer": 1000 * STALE, "after the picture": 1000 * AGE},
            "renderer": "none; cpu 960x540", "what": "last answer of the source -> the first picture without its hand was handed over", "result": out}


class Struck:
    """The windows of a studio, with a key that comes at a time that was set, from another thread: as a real one, whatever the
    program does just then. Notes when the first dark picture was handed over, and whether it was dark."""

    def __init__(self, windows):
        self.windows, self.keys, self.when, self.dark, self.light = windows, [], None, None, None
        self._poll, self._present = windows.poll, windows.present
        windows.poll, windows.present = self.poll, self.present

    def strike(self, key: str, after: float) -> None:
        def now():
            self.when, self.dark = time.perf_counter(), None
            self.keys.append(key)
        threading.Timer(after, now).start() if after else now()

    def poll(self):
        keys, self.keys = self.keys, []
        struck, *rest = self._poll()
        return [*struck, *keys], *rest

    def present(self, frame, *rest) -> None:
        self._present(frame, *rest)
        if frame.dark and self.dark is None:
            self.dark = time.perf_counter()
            self.light = int(self.windows.renderer.read().max())


def keys(a) -> dict:
    """E, and B while the question is made: at the same moment, or up to 0.6 s later. Q in the same way."""
    out = a.sofar
    for key in _scenes(a):
        waits, ends, asked = {"with E": [], "after E": []}, [], []
        for i in range(a.times):
            studio = _studio(a, key, 3)
            struck, loop = Struck(studio.windows), tours.Loop(studio.session)

            def turns(until, most=10.0):
                last = end = time.perf_counter()
                while not until() and not studio.done:
                    now = time.perf_counter()
                    assert now - end < most, f"{key}: nothing after {most} s"
                    studio.turn(now, now - last)
                    last = now
            studio.tour, begin = loop, time.perf_counter()
            turns(lambda: time.perf_counter() > begin + 1.0 + 0.2 * i)
            studio.tour, studio.source = None, app.Mouse()    # the trace would go on by itself
            for name in waits:
                studio.do("reset")
                turns(lambda: studio.session.time > 1.0)
                t = time.perf_counter()
                struck.strike("e", 0.0)
                struck.strike("b", 0.0 if name == "with E" else 0.6 * (i + 0.5) / a.times)
                turns(lambda: struck.dark)
                assert struck.light == 0, key
                waits[name].append(struck.dark - struck.when)
                turns(lambda: studio.session.state == PREDICT)
                asked.append(time.perf_counter() - t)
                turns(lambda t=time.perf_counter(): time.perf_counter() > t + 1.2)
                studio.do("black")
            studio.do("reset")
            turns(lambda: studio.session.time > 1.0)
            struck.strike("e", 0.0)
            struck.strike("q", 0.6 * (i + 0.5) / a.times)
            turns(lambda: False)
            _end(studio)                                      # the windows first
            ends.append(time.perf_counter() - struck.when)
        out[key] = {"B " + n: spread(v) for n, v in waits.items()} | {"Q after E": spread(ends), "E to the question": spread(asked)}
        print(f"{key:9}", ", ".join(f"{n} {v['p50']} most {v['max']}" for n, v in out[key].items()))
    return {"clock": "wall time", "input": "keys at times that were set", "renderer": a.renderer, "scenes": out,
            "what": "ms from the key to the end of the hand-over of the first dark picture; Q: until all windows are closed; E: until the "
                    "question is there"}


def _attempt(kind: str, dice, fps: float = 30.0):
    """Pictures of one attempt: (seconds, raw hands). A hand is open, pinches, moves with the fingers together, and opens. Written,
    with the trembling and the wrong numbers of a detector, no recording. Returns them with the time of the real letting go."""
    from livewall.studio.tracking import Raw
    out, begin, close, hold = [], dice.uniform(.3, .6), dice.uniform(.05, .20), dice.uniform(.25, .9)
    let_go, way = begin + close + hold, (dice.uniform(-.6, .6), dice.uniform(-.3, .3))
    end, at = let_go + close + .6, dice.uniform(0, 1 / fps)
    gap_from, gap_long = dice.uniform(begin + close, let_go + .5 * close), dice.choice((1, 2, 3, 4)) / fps
    miss = {"a hand that is missing in 5 % of the pictures": .05, "a hand that is missing in 15 % of the pictures": .15}.get(kind, 0.0)
    apart, near, middle = dice.uniform(-.06, .06), dice.uniform(.03, .20), let_go - hold / 2
    far, turn, stays = dice.uniform(.08, .45), dice.uniform(0, 2 * math.pi), kind in ("two hands meet quickly and part", "another hand is found in its place")
    while at < end:
        k = min(max((at - begin) / close, 0), 1) - min(max((at - let_go) / close, 0), 1)                # 0 open, 1 pinched
        if kind == "it comes in pinched, and opens":
            k = float(at < let_go)
        elif kind == "never quite closed":
            k = .45 * k
        elif stays:                                           # it stays pinched
            k = min(max((at - begin) / close, 0), 1)
        t = min(max(at - begin - close, 0), hold)
        xy = .9 + way[0] * (t - hold / 2) + dice.gauss(0, .003), .5 + way[1] * (t - hold / 2) + dice.gauss(0, .003)
        raw = [Raw(xy, xy, max(.85 - .75 * k + dice.gauss(0, .03), 0.0), .10)]
        if dice.random() < miss or kind == "gone at the end of the pinch, back open" and gap_from <= at < max(gap_from + gap_long, let_go + close):
            raw = []
        elif kind == "gone for good while pinched" and at > gap_from:
            raw = []
        elif kind == "two hands meet quickly and part":       # each goes back to its own side; 2 units a second at most
            s = near / 2 + .30 * (1 - math.cos(min(abs(at - middle) * 2 / .30, math.pi)))
            one, other = ((.9 + q + dice.gauss(0, .003), .5 + p + dice.gauss(0, .003)) for q, p in ((-s, 0), (s, apart)))
            raw = [Raw(one, one, raw[0].gap, .10), Raw(other, other, .85 + dice.gauss(0, .03), .10)]
            dice.shuffle(raw)
        elif kind == "another hand is found in its place" and at > gap_from:
            other = xy[0] + far * math.cos(turn), xy[1] + far * math.sin(turn)
            raw = [Raw(other, other, .85 + dice.gauss(0, .03), .10)]
        out.append((at, raw))
        at += dice.uniform(.8, 1.2) / fps
    return out, math.inf if stays else let_go


GOOD = "clear", "a hand that is missing in 5 % of the pictures", "a hand that is missing in 15 % of the pictures"
BAD = ("gone at the end of the pinch, back open", "gone for good while pinched", "it comes in pinched, and opens", "never quite closed",
       "two hands meet quickly and part", "another hand is found in its place")


def commits(a) -> dict:
    """Of attempts in which a hand really lets go: done, missed. Of all: made without a letting go that was seen from its beginning, and
    how often a pinch that had been told was called off, because its hand went out of sight or was in doubt."""
    from livewall.studio.hub import Hub
    from livewall.studio.scenes import make
    from livewall.studio.tracking import Tracker
    out = a.sofar
    for key in ("orbits", "garden"):
        for kind in (*GOOD, *BAD):
            n = dict.fromkeys(("attempts", "done", "missed", "false", "called off"), 0)
            for i in range(a.times):
                dice = random.Random(f"{a.seed} {kind} {i}")
                pictures, let_go = _attempt(kind, dice, a.fps)
                late, t, h, scene, step = dice.uniform(.04, .09), Tracker(), Hub(), make(key, seed=1), 0
                answers = [Observation(j + 1, at, at + late, CAMERA, t.update(raw, at)) for j, (at, raw) in enumerate(pictures)]
                before, off, holds = scene.count, False, set()
                done = false = 0
                while answers or step / 120 < pictures[-1][0] + late + .3:
                    now = step / 120
                    while answers and answers[0].result <= now:
                        h.take(answers.pop(0))
                    had = scene.count
                    c = h.step(now, 1 / 120)
                    scene.step(c)
                    off = off or bool(holds & (getattr(c, "broken", frozenset()) | c.lost))
                    holds = holds - {h.id for h in c.hands if not h.pinch} - c.lost | c.pressed
                    if scene.count > had:
                        if kind in GOOD and now >= let_go:
                            done += 1
                        else:
                            false += 1
                    step += 1
                assert scene.count - before == done + false
                n["attempts"] += 1
                n["done"] += done > 0
                n["false"] += false + max(done - 1, 0)
                n["missed"] += kind in GOOD and not done
                n["called off"] += off
            out[f"{key}: {kind}"] = n
            print(f"{key:7} {kind:45} {n}")
    return {"clock": "scene time", "input": f"written hands with trembling, {a.fps:g} pictures a second, answers 40 to 90 ms late; no recording", "result": out,
            "what": "attempts to launch (orbits) and to plant (garden). false: something was made although the hand had not let go, or was not "
                    "seen from the pinch to the open hand. called off: attempts in which a pinch that had been told ended because its hand was out of "
                    "sight or in doubt; the hand may try again"}


def cycles(a) -> dict:
    """Every scene is begun, played to its end and left, `times` times. Every third time it is left in the middle of a hand."""
    from livewall.studio.render_cpu import CPU
    renderer, out, dice = CPU((480, 270)), {}, random.Random(5)
    for key in _scenes(a):
        s, marks, begin = Session(ORDER[0], 1, Look(0.17)), [], time.perf_counter()
        for i in range(a.times):
            s.switch(key)
            script = s.scene.rehearsal()
            script.begin = s.time
            s.hub.new_source()
            stop = s.time + (script.length if i % 3 else dice.uniform(0.2, 0.8) * script.length)
            pictures = 0
            while s.time < stop and not script.over(s.time):
                s.advance(script, 1 / 60, 0.0)
                pictures += 1
                if pictures % 15 == 0:
                    renderer.draw(s.frame())
            assert selftest._finite(s.scene.facts()), (key, i)
            s.switch(ORDER[(ORDER.index(key) + 1) % len(ORDER)])
            s.advance(None, 1 / 120, 0.0)                     # one step
            c = s.last_controls                               # a hand that is still there is a new one, and does nothing by itself
            assert not (c.pressed or c.released) and c.began == {h.id for h in c.hands}, key
            marks.append(state())
        warm = marks[min(3, len(marks) - 1)]
        out[key] = {"times": a.times, "MB after 4": warm["MB"], "MB at the end": marks[-1]["MB"], "most MB": max(m["MB"] for m in marks),
                    "threads": marks[-1]["threads"], "handles": [warm["handles"], marks[-1]["handles"]],
                    "seconds": round(time.perf_counter() - begin, 1)}
        print(key, out[key])
    return {"clock": "ACCELERATED: scene time, as fast as the processor can", "input": "written traces", "renderer": "cpu 480x270, every 15th picture",
            "scenes": out}


def _lost(studio, faults: list, minute: float) -> None:
    """A wall or a camera that went away while nobody looked: said once each, the run goes on."""
    for what, gone in (("wall", studio.windows.lost_wall), ("camera", getattr(studio.source, "lost", False))):
        if gone and not any(x.startswith(f"the {what} ") for x in faults):
            faults.append(f"the {what} was lost at minute {minute:.2f}: what comes after that is a run without it")
            print(faults[-1], flush=True)


def soak(a) -> dict:
    """The whole program with its window, tour after tour, while keys are pressed that a class would press."""
    source = None
    if a.webcam is not None:                                  # the camera and its detector work all the time, whoever stands there
        source, _, why = _eyes(a, ORDER[0])
        if why:
            raise SystemExit(f"Chưa đo được gì, không ghi báo cáo. {why}")
    studio, dice = _studio(a, ORDER[0], None, source), random.Random(a.seed)
    studio.tour = None if source else tours.Tour(studio.session)
    keys = ["pause", "black", "calm", "help", "pin", "brighter", "darker", "reset", "wall", "retry", "scene", "mouse"]
    keys += ["next", "next", "skip"] if source else []
    log, pressed, seen, faults, undo = [], {}, set(), [], []
    a.sofar.update(log=log, keys=pressed, faults=faults)
    begin = marked = time.perf_counter()
    strike, last = begin + 5, begin
    end = begin + 60 * a.minutes
    pictures = 0
    while time.perf_counter() < end and not studio.done:
        now = time.perf_counter()
        studio.turn(now, now - last)
        last = now
        seen.add(studio.session.key)
        _lost(studio, faults, (now - begin) / 60)
        for item in [x for x in undo if now >= x[0]]:
            undo.remove(item)
            studio.do(item[1])
        if now >= strike:
            strike = now + dice.uniform(2, 9)
            key = dice.choice(keys)
            pressed[key] = pressed.get(key, 0) + 1
            if key in ("pause", "black", "help", "calm"):     # and again after a while
                undo.append((now + dice.uniform(0.3, 3), key))
            if key == "scene":
                studio.do(f"scene:{dice.choice(ORDER)}")
            else:
                studio.do(key)
            if source and key == "mouse":                     # and back to the camera after a while
                undo.append((now + dice.uniform(3, 20), "retry"))
            if studio.tour is None and not source:            # a scene was chosen, or the mouse: the traces go on after that
                studio.tour = tours.Tour(studio.session)
        if now - marked >= a.every:
            marked = now
            n = studio.pace.numbers()
            log.append({"minute": round((now - begin) / 60, 2), "scene": studio.session.key, "tier": studio.governor.tier + 1,
                        "fps": n["fps"], "p95": n["p95"], "p99": n["p99"],
                        "pictures": studio.pace.pictures - pictures} | state(studio.windows))
            pictures = studio.pace.pictures
            if not selftest._finite(studio.session.scene.facts()):
                faults.append(f"{studio.session.key}: a number that is not finite at minute {log[-1]['minute']}")
            print(json.dumps(log[-1]), flush=True)
            studio.pace.looked()
            last = time.perf_counter()                           # that is no time of the scene
    whole = _whole(studio, 60 * a.minutes)
    before = threading.active_count()
    name = _end(studio)
    warm = [x for x in log if x["minute"] >= min(a.warm, a.minutes / 2)]
    t, mb = np.array([x["minute"] for x in warm]), np.array([x["MB"] for x in warm])
    slope = float(np.polyfit(t, mb, 1)[0] * 60) if len(warm) > 2 else None
    result = {"minutes": a.minutes, "window": name, "pace": whole,
              "tiers": [x["tier"] for x in log],
              "scenes seen": sorted(seen), "keys": pressed, "faults": faults, "log every s": a.every,
              "MB": {"after warm-up": warm[0]["MB"], "end": warm[-1]["MB"], "most": max(x["MB"] for x in log), "trend per hour": slope and round(slope, 1)},
              "threads": sorted({x["threads"] for x in warm}), "threads after the end": [before, threading.active_count()],
              "handles": [warm[0]["handles"], warm[-1]["handles"], max(x["handles"] for x in warm)],
              "graphics": [warm[0]["graphics"], warm[-1]["graphics"]], "log": log}
    print(json.dumps({k: v for k, v in result.items() if k != "log"} | {"pace": {k: v for k, v in whole.items() if k != "what changed"}}, indent=1))
    first = f"{_input(a)}; whether somebody stood there is not known" if source else "written traces in real time"
    return {"clock": "wall time", "input": f"{first}, keys by chance (seed {a.seed})", "picture": "1280x720", "renderer": a.renderer,
            "result": result}


def camera(a) -> dict:
    """Every scene with the real detector: does it get the hands or the body, and how long after the camera's picture is ours
    submitted?"""
    _needs_eyes(a)
    out = a.sofar
    for key in _scenes(a):
        source, what, why = _eyes(a, key)
        if why:
            if not out:
                raise SystemExit(f"Chưa đo được gì, không ghi báo cáo. {why}")
            out[key] = {"model": what, "not measured": why}
            print(key, out[key])
            continue
        out[key] = {"model": what, "tier": TIERS[a.tiers[-1] - 1].name} | _seen(a, key, a.tiers[-1] - 1, source, 4.0, a.seconds)
        print(key, {k: v for k, v in out[key].items() if k in ("complete", "pictures with somebody %", "held up", "answers", "a second", "detector ms",
                                                                "camera picture to submission")})
    return {"clock": "wall time", "input": _input(a), "seconds": a.seconds, "warm-up s": 4.0, "picture": "1280x720", "renderer": a.renderer,
            "metric": METRIC, "what": "ms from the arrival of the camera's picture to the step that uses it, and to the submission of ours",
            "result": out}


def _needs_eyes(a) -> None:
    if (a.webcam is None) == (a.picture is None):
        raise SystemExit(f"{a.part}: --picture FILE or --webcam N")
    if a.picture:
        _Still(a.picture)                                     # no picture, no result


def _input(a) -> str:
    return "a STILL PICTURE played as a webcam with 30 pictures per second" if a.picture else "a real webcam"


class _Timed:
    """A camera whose reads are timed. Most of it is the wait for its next picture."""
    def __init__(self, camera, seconds: list):
        self.camera, self.seconds = camera, seconds

    def read(self):
        begin = time.perf_counter()
        got = self.camera.read()
        self.seconds.append(time.perf_counter() - begin)
        return got

    def __getattr__(self, name):
        return getattr(self.camera, name)


def _eyes(a, key: str, reads: list | None = None):
    """(camera that has answered, what it looks for, None), or (None, what, why there is none). reads: seconds of every read"""
    from livewall.studio.inputs import camera as cam
    from livewall.studio.inputs.camera import Camera, Unavailable
    what = Session(key, 1, Look(0.17)).scene.needs

    def opened(index, size):
        found = _Still(a.picture) if a.picture else cam._open(index, size)
        return found if found is None or reads is None else _Timed(found, reads)
    source = Camera(0 if a.picture else a.webcam, what, capture=opened)
    try:
        source.start()
        while source.reason and not source.lost and source.silent(time.perf_counter()) < 60:
            time.sleep(0.02)                                  # its first answer, or why there is none
        why = source.reason if source.lost or not source.reason else "Camera không trả lời trong 60 giây"
    except Unavailable as e:                                  # no hand model yet
        why = str(e)
    if why:
        source.close()
    return (None if why else source), what, why


def _seen(a, key: str, tier: int | None, source, warm: float, seconds: float, watch=None) -> dict:
    """One scene with this camera: warm-up, then so many seconds that count. watch: what else happens (Watch)."""
    studio = _studio(a, key, tier, source)
    studio.pace = Pace(warm=warm)
    watch = watch(studio) if watch else None
    last = begin = time.perf_counter()
    end, joints, count = begin + warm + seconds, [], dict(source.count)
    while last < end and not studio.done:
        now = time.perf_counter()
        studio.turn(now, now - last)
        last = now
        if watch:
            watch.look(now)
        joints.append(len(c.body.joints) if (c := studio.session.last_controls).body else 0)
    run = studio.pace.run
    n, seen = _whole(studio, warm + seconds), np.array(run.seen)[np.array(run.phase) != 0]
    came = {"pictures with somebody %": round(100 * float(np.mean(seen > 0)), 1) if len(seen) else None,
            "held up": run.coverage(begin + warm, last, a.hands) if a.hands else
            {"all hands %": None, "why": "--hands N was not given: nobody said how many hands were in view all the time"},
            "oldest answer at a step ms": round(1000 * max(u[1] for u in run.uses)) if run.uses else None}
    if source.what == "pose":
        came["joints"] = float(np.median(joints))
        came["not seen"] = list(c.body.missing) if (c := studio.session.last_controls).body else None
    took = n["seconds"] or 1.0
    fates = studio.session.hub.ledger.totals(CAMERA)
    stopped = {"complete": False, "stopped before its end": source.reason} if source.lost else {}
    if watch:
        stopped |= watch.said(begin + warm, last)
    since = {k: source.count[k] - count[k] for k in count}
    out = n | stopped | came | {
        "camera, since it was opened": dict(source.count), "answers": {k: fates[k] for k in ("answers", *FATES, *SHOWN, "again", "waiting")},
        "a second": {"pictures of the camera": round(since["pictures"] / took, 1), "answers": round(since["answers"] / took, 1),
                     "used": round(fates["used"] / took, 1), "in a picture of ours": round(fates["presented"] / took, 1)},
        "detector ms": [round(1000 * float(np.percentile(source.took, q)), 1) for q in (50, 95)] if source.took else None}
    _end(studio)
    return out


# ------------------------------------------------ may a class count on it?
CORE = "light", "field", "waves"                              # the order of the first demonstration
WARMUP = 10.0                                                 # seconds of a trial that do not count, but are told
SIXTY = 59.5                                                  # a screen with "60" pictures a second shows 59.94
LIMITS = {"fps": 30.0, "p95 ms": 40.0, "delay p95 ms": 80.0, "all hands %": 90.0, "answers a second and hand": 10.0, "oldest ms": 1000 * AGE}
# What the order says without a number, "sustain", "no hangs" and "real moving hands", with numbers of ours:
OURS = {"slowest 10 s": 30.0, "slowest 2 s": 20.0, "late %": 5.0, "standing %": 1.0, "longest ms": 500.0, "all hands, % of the time": 90.0,
        "moving %": 75.0}
STEP, REST, SMOOTH = 0.03, 5.0, 0.15                          # of the wall's height: less is trembling, s without such a step: this hand rests; s


def covers(window, box) -> bool:
    """Does the wall's window fill its screen? A small one costs less, and nobody at the back of the room can read it. 2 % for borders.
    It knows the place and the size only: a window that another one covers, or that was minimized, still counts. Somebody has to look at the wall."""
    if window is None:
        return False
    w, h = (min(window[i] + window[i + 2], box[i] + box[i + 2]) - max(window[i], box[i]) for i in (0, 1))
    return w > 0 and h > 0 and w * h >= 0.98 * box[2] * box[3]


class Watch:
    """A trial says how fast one scene is with one input, on the screens it was started for. This notes whatever else happened in
    it: a dark wall or a pause is fast on every computer, and what somebody does with a key is no longer the same trial."""

    def __init__(self, studio, box, hands: int | None = None):
        self.studio, self.box, self.hands, self.first = studio, box, hands, None
        self.key, self.source, self.tour = studio.session.key, studio.source, studio.tour
        self.found: dict[str, float] = {}                     # what, and at which second it was seen first
        self.lost, self._filled = None, -math.inf             # when the size of the wall's window was looked at last
        self.moving = [0.0, 0.0]                              # seconds with all hands in which so many of them moved, and all seconds with all hands
        self._steps, self._last = {}, None                    # of every hand its place without the trembling, and where and when it last went a step
        poll, struck = studio.windows.poll, self._struck

        def polled():
            keys, pointer, buttons = poll()
            if keys or any(down for _, down in buttons):
                struck()
            return keys, pointer, buttons
        studio.windows.poll = polled

    def _struck(self) -> None:
        self._note("a key or a button was used", time.perf_counter())

    def _note(self, what: str, now: float) -> None:
        self.found.setdefault(what, round(now - self.first, 1) if self.first is not None else 0.0)

    def look(self, now: float) -> None:
        """After every turn."""
        self.first = now if self.first is None else self.first
        x, s = self.studio, self.studio.session
        other = x.tour is not self.tour if self.tour else x.source is not self.source
        for what, so in (("the picture was dark", s.black), ("it was paused", s.paused), ("another scene", s.key != self.key), ("another input", other),
                         ("no picture on the wall", bool(self.box) and not x.windows.wall), ("the way of the hands was being set up", bool(x.setup))):
            if so and now - self.first >= x.pace.run.warm:
                self._note(what, now)
        if self.box and x.windows.wall and now - self.first >= x.pace.run.warm and now - self._filled >= 1.0:
            self._filled = now
            if not covers(real := x.windows.wall_window(), self.box):
                size = "of unknown size" if real is None else "{2}x{3} at {0},{1}".format(*real)
                self._note(f"the wall's window did not fill its screen, {size} instead of " + "{2}x{3} at {0},{1}".format(*self.box), now)
        if getattr(self.source, "lost", False) and self.lost is None:                      # also if another one was opened after it
            self.lost = f"{self.source.reason} (second {now - self.first:.1f})"
        hands = {h.id: h.xy for h in s.last_controls.hands}
        new = 1.0 if self._last is None else 1 - math.exp(-(now - self._last) / SMOOTH)
        for i, xy in hands.items():                           # one that has just come has not moved yet: a thing may come again and again
            calm, at, when = self._steps.get(i, (xy, xy, -math.inf))
            calm = tuple(c + new * (x - c) for c, x in zip(calm, xy))
            self._steps[i] = (calm, calm, now) if math.dist(calm, at) >= STEP else (calm, at, when)
        self._steps = {i: self._steps[i] for i in hands}
        if self.hands and len(hands) >= self.hands and now - self.first >= x.pace.run.warm:
            self.moving[1] += now - self._last
            self.moving[0] += (now - self._last) * (sum(now - t < REST for *_, t in self._steps.values()) >= self.hands)
        self._last = now

    def said(self, begin: float, end: float) -> dict:
        run, (moving, there) = self.studio.pace.run, self.moving
        exact = run.exact(begin, end, self.hands) | ({"moving %": 100 * moving / there if there else None} if self.hands else {})
        fps = exact["fps"]
        best = bool(run.tier) and not any(t for t, p in zip(run.tier, run.phase) if p != WARMING)
        return {"exact": exact, "disturbed": [f"{what} (second {at})" for what, at in self.found.items()],
                "goal of 60 pictures a second at the highest quality": {
                    "reached": None if fps is None else best and fps >= SIXTY, "fps": fps and round(fps, 2), "highest quality all the time": best,
                    "note": "no part of the verdict"}} | ({"complete": False, "stopped before its end": self.lost} if self.lost else {})


def judge(n: dict, hands: int | None) -> dict[str, str]:
    """{check: PASS | FAIL | INCONCLUSIVE, with the number and what it needs} of one trial. hands: so many were held up all the
    time; None: the profile without a camera. These are goals of the studio, no gate of acceptance.yaml."""
    out, w, exact = {}, n["after the warm-up"], n["exact"]

    def check(name, value, limit, least: bool, why=None, otherwise="FAIL"):
        if value is None:
            out[name] = f"INCONCLUSIVE: {why or 'no number'}"
            return
        told = value if round(value, 2) == limit else round(value, 2)                      # 40.004 is not told as 40
        out[name] = f"{'PASS' if (value >= limit if least else value <= limit) else otherwise}: {told}, needs {'>=' if least else '<='} {limit:g}"
    long = f"{n['seconds']} of {n['wanted s']} s"
    out["whole trial"] = (f"FAIL: {n.get('stopped before its end') or 'it ended before its time'}, {long}" if not n["complete"] else
                          f"INCONCLUSIVE: its first picture came late, {long}" if n["seconds"] < n["wanted s"] - 1 else "PASS")
    out["nothing else in it"] = f"INCONCLUSIVE: {'; '.join(n['disturbed'])}" if n["disturbed"] else "PASS"
    check("pictures a second", exact["fps"], LIMITS["fps"], True)
    check("ms between two pictures, p95", exact["p95 ms"], LIMITS["p95 ms"], False, w.get("why"))
    check("pictures a second, slowest 10 s", exact["slowest 10 s"], OURS["slowest 10 s"], True)     # the two above do not see one bad minute,
    check("pictures a second, slowest 2 s", exact["slowest 2 s"], OURS["slowest 2 s"], True)        # this one not what the seconds around it hide,
    check("time in pictures that stood for more than 60 ms, %", exact["late %"], OURS["late %"], False)                     # nor how often it is so,
    check("time in pictures that stood for more than 100 ms, %", exact["standing %"], OURS["standing %"], False)            # nor many hangs,
    check("ms between two pictures, longest", exact["longest ms"], OURS["longest ms"], False)       # nor one long one
    if hands:
        held = n["held up"].get("why")
        check("ms from the camera's picture to ours, p95", exact["delay p95 ms"], LIMITS["delay p95 ms"], False, n["camera picture to submission"].get("why"))
        check("oldest answer that a step used, ms", exact["oldest ms"], LIMITS["oldest ms"], False, "no hand was used")
        check("pictures with all hands, %", exact["all hands %"], LIMITS["all hands %"], True, held)
        check("time with all hands, %", exact["all hands, % of the time"], OURS["all hands, % of the time"], True, held)
        check("answers used a second and hand", exact["answers a second and hand"], LIMITS["answers a second and hand"], True, held)
        check("of that, time in which as many hands as promised moved, %", exact["moving %"], OURS["moving %"], True, "all hands were never seen", "INCONCLUSIVE")
    return out


def verdict(a, judged: list[dict], box) -> tuple[str, list[str]]:
    """PASS only for the whole pilot, with nothing missing and nothing that failed; and why it is not whole."""
    results = [v.split(":")[0] for one in judged for v in one.values()]
    lack = [w for w, so in (
        (f"{a.trials} trials of {a.seconds:g} s: the pilot needs 3 of 120 s", a.trials < 3 or a.seconds < 120),
        (f"only the scene {a.scene}: the pilot needs {', '.join(CORE)}", a.scene != "all"),
        ("no picture on a wall: the pilot needs --display N", not box),
        ("a still picture is no hand and no webcam", a.picture is not None)) if so]
    whole = not lack and len(judged) == len(CORE) * a.trials and set(results) == {"PASS"}
    return "FAIL" if "FAIL" in results else "PASS" if whole else "INCONCLUSIVE", lack


def pilot(a) -> dict:
    """Three separate trials of each core scene as a class sees it: the program chooses the quality, the panel is there, and with
    --display N the wall. Without a camera the lesson goes round by itself, which is the profile of the mouse. With --webcam N
    --hands H somebody moves H hands in view from the warm-up to the end of every trial."""
    eyes = a.webcam is not None or a.picture is not None
    if a.hands and not eyes:
        raise SystemExit("pilot: --hands cần thêm --webcam N. Không có hai lựa chọn này là đo chuột và bàn phím")
    if eyes:
        _needs_eyes(a)
        if not a.hands:
            raise SystemExit("pilot: --hands 1 hoặc --hands 2, số bàn tay được giơ lên suốt mỗi lượt đo")
    profile = f"{a.hands} bàn tay" if eyes else "chuột và bàn phím, không có bàn tay"
    print(f"Đo cấu hình: {profile}", flush=True)
    out = a.sofar
    for key in CORE if a.scene == "all" else (a.scene,):
        for trial in range(1, a.trials + 1):
            name = f"{key} {trial}"
            if eyes:
                source, _, why = _eyes(a, key)
                if why:
                    out[name] = {"not measured": why, "judged": {"whole trial": f"INCONCLUSIVE: {why}"}}
                else:
                    if not a.picture and a.ask:
                        input(f"\n{name}: giơ {a.hands} bàn tay trong hình của camera và dời qua lại suốt {WARMUP + a.seconds:.0f} giây, "
                              "mỗi lần khoảng một phần tư chiều cao của tường, 2 đến 4 giây một lần. Sẵn sàng thì Enter: ")
                    out[name] = _seen(a, key, None, source, WARMUP, a.seconds, lambda studio: Watch(studio, a.box, a.hands))
            else:
                studio = _studio(a, key, None)
                studio.pace = Pace(warm=WARMUP)
                studio.tour = tours.Loop(studio.session)
                if LED:
                    studio.banner = (f"Đang đo tốc độ, lượt {len(out) + 1} trên {LED[0]}. Đừng chạm vào chuột và bàn phím. "
                                     "Muốn dừng thì bấm Q: các lượt đã đo vẫn được giữ.")
                watch = Watch(studio, a.box)
                last = begin = time.perf_counter()
                while last < begin + WARMUP + a.seconds and not studio.done:
                    now = time.perf_counter()
                    studio.turn(now, now - last)
                    last = now
                    watch.look(now)
                out[name] = (_whole(studio, WARMUP + a.seconds) | {"scene seconds dropped": round(studio.session.clock.dropped, 2)}
                             | watch.said(begin + WARMUP, last))
                stopped = studio.done
                _end(studio)
            if "judged" not in out[name]:
                out[name]["judged"] = judge(out[name], a.hands if eyes else None)
            if LED and not eyes and stopped:
                out[name]["stopped by hand"] = True           # no fault of the computer
                raise KeyboardInterrupt
            print(name, *(f"\n    {v}   ({k})" for k, v in out[name]["judged"].items()), flush=True)
            if gap := (out[name].get("held up") or {}).get("longest without ms"):
                print(f"    {gap} ms: lâu nhất không thấy đủ số bàn tay (không tính riêng vào kết luận)", flush=True)
            if goal := out[name].get("goal of 60 pictures a second at the highest quality"):
                print(f"    {goal['fps']} hình mỗi giây; mục tiêu 60 ở mức cao: {'có' if goal['reached'] else 'chưa'} (không tính vào kết luận)", flush=True)
    end, lack = verdict(a, [n["judged"] for n in out.values()], a.box)
    results = [v.split(":")[0] for n in out.values() for v in n["judged"].values()]
    print(f"\nKẾT LUẬN cho cấu hình {profile}: {end}. {len(results)} phép kiểm: {results.count('PASS')} PASS, {results.count('FAIL')} FAIL, "
          f"{results.count('INCONCLUSIVE')} INCONCLUSIVE" + "".join(f". {w}" for w in lack) + ". Chỉ nói về tốc độ và camera của máy này")
    return {"clock": "wall time", "input": f"{_input(a)}, {a.hands} hands moving in view all the time, says who started this" if eyes else "written trace, in real time",
            "profile": "hands" if eyes else "mouse", "seconds": a.seconds, "warm-up s": WARMUP, "picture": "1280x720", "renderer": a.renderer,
            "metric": METRIC, "limits of the order": LIMITS, "limits of our own": OURS, "verdict": end, "why": lack, "trials": out,
            "what": "every trial opens the windows and, if there is one, the camera anew. A trial that fails stays in the file"}


class _Still:
    def __init__(self, file):
        import cv2
        try:
            img = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error):
            img = None
        if img is None:
            raise SystemExit(f"{file}: not a picture")
        self.img = cv2.resize(img, (round(img.shape[1] * 720 / img.shape[0]), 720))
        self.n, self.next = 0, time.perf_counter()

    def read(self):
        self.next = max(self.next + 1 / 30, time.perf_counter() - 0.1)
        time.sleep(max(self.next - time.perf_counter(), 0))
        self.n += 1
        out = np.full((720, 1280, 3), 70, np.uint8)
        x = int(100 + 80 * np.sin(self.n / 15))               # it moves a little, as a person does
        w = min(self.img.shape[1], 1280 - x)
        out[:, x:x + w] = self.img[:, :w]
        return True, out

    def release(self):
        pass


# ------------------------------------------------ help
def _scenes(a):
    return ORDER if a.scene == "all" else (a.scene,)


def _studio(a, key: str, tier: int | None, source=None):
    """The program as `python -m livewall studio` puts it together. tier None: it chooses by itself."""
    from livewall.studio.inputs.mouse import Mouse
    if a.renderer == "gl":
        from livewall.studio.window_gl import Windows
    else:
        from livewall.studio.window_cv import Windows
    first = 0 if a.renderer == "gl" else 3
    windows = Windows("LiveWall Studio: đo", wall=a.box, tier=TIERS[first if tier is None else tier])
    s = Session(key, 1, Look(TIERS[first if tier is None else tier].amount))

    def again(what: str):
        from livewall.studio.inputs.camera import Camera
        return Camera(a.webcam, what).start(True)
    OPEN[:] = [app.Studio(s, source or Mouse(), windows, setup=False, governor=Governor(first if tier is None else tier, tier is not None),
                          reopen=again if a.webcam is not None else None)]
    return OPEN[0]


NOTE = {"windows": record.windows(None), "camera": None}      # of the last studio that was open
OPEN = []                                                     # the studio that runs now


def _end(studio) -> str:
    name = studio.windows.name
    OPEN.clear()
    NOTE.update(windows=record.windows(studio.windows), camera=record.camera(studio.source) or NOTE["camera"])
    studio.windows.close()
    studio.close()
    return name


WRITTEN = []                                                  # the file of the last run
LED = []                                                      # the program's own check runs this: [trials that there will be]


def found(argv: list[str], box) -> dict | None:
    """For livewall/studio/check.py: the same run on a wall that somebody has just agreed to, and what it wrote."""
    WRITTEN.clear()
    LED[:] = [len(CORE) * int(argv[argv.index("--trials") + 1])]
    try:
        main(argv, box)
    except Exception as e:                                    # noqa: BLE001  the trials before it are in the file
        if not WRITTEN:
            raise
        print(f"stopped: {type(e).__name__}: {e}")
    finally:
        LED.clear()
    planned = [f"{key} {n}" for key in CORE for n in range(1, int(argv[argv.index("--trials") + 1]) + 1)]
    return json.loads(WRITTEN[0].read_text(encoding="utf-8")) | {"planned": planned} if WRITTEN else None


PARTS = {f.__name__: f for f in (response, pace, profile, silence, keys, commits, cycles, soak, camera, pilot)}


def main(argv=None, box=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")              # into a file, an old Windows writes letters that are not Vietnamese
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=PARTS)
    p.add_argument("--scene", choices=("all", *ORDER), default="all")
    p.add_argument("--renderer", choices=("gl", "cpu"), default="gl")
    p.add_argument("--tiers", type=lambda t: [int(x) for x in t.split(",")], default=[1, 4], help="1 (most lights) to 4 (fewest)")
    p.add_argument("--seconds", type=float, default=None, help="that count, of each scene (default 15; pilot 120)")
    p.add_argument("--trials", type=int, default=3, help="pilot: of each scene")
    p.add_argument("--display", type=int, default=None, metavar="N", help="pace, profile, keys, soak, camera, pilot: also full screen on screen N, the projector, "
                                                                           "after a question")
    p.add_argument("--times", type=int, default=3)
    p.add_argument("--minutes", type=float, default=30.0)
    p.add_argument("--every", type=float, default=15.0, help="soak: seconds between two lines of the log")
    p.add_argument("--warm", type=float, default=5.0, help="soak: minutes that do not count for the trend")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--fps", type=float, default=30.0, help="commits: pictures of the camera a second")
    p.add_argument("--picture", default=None, metavar="FILE")
    p.add_argument("--webcam", type=int, default=None, metavar="N")
    p.add_argument("--hands", type=int, choices=(1, 2), default=None, help="camera, pilot: so many hands (or one body) are in view all the time, says who "
                                                                           "started this. Without it the share of the pictures that have them is not told")
    p.add_argument("--out", default="studio-report", metavar="FOLDER")
    a = p.parse_args(argv)
    a.wall = box
    if a.display is not None and a.part not in ("pace", "profile", "keys", "soak", "camera", "pilot"):
        p.error(f"{a.part} needs no projector")
    said = {k: v for k, v in vars(a).items() if k not in ("part", "out") and v != p.get_default(k)}
    a.seconds = a.seconds or (120.0 if a.part == "pilot" else 15.0)
    folder = Path(a.out)
    file = folder / f"{a.part}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    try:                                                      # before anybody has stood there for 20 minutes
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError as e:
        raise SystemExit(f"Chưa đo gì. Không ghi được vào thư mục {folder}: {e.strerror or e}") from None
    while file.exists():                                      # two in the same second
        file = file.with_name(f"{file.stem}-2.json")
    said |= {"picture": "<picture>"} if a.picture else {}     # no name and no folder of anybody
    words = [w for k, v in said.items() for w in (f"--{k}", ",".join(map(str, v)) if isinstance(v, list) else str(v))]
    about = record.about(" ".join(["tools/studio_report.py", a.part, *words]))              # of the program that is loaded now
    begin, a.box, a.ask = time.perf_counter(), None, bool(sys.stdin and sys.stdin.isatty())
    a.sofar, ended = {}, None                                 # what a part has measured until now
    try:
        with product.awake(), (wall.taken(None, box, agreed=True) if box else wall.taken(a.display) if a.display is not None else nullcontext()) as a.box:
            result = PARTS[a.part](a)
    except wall.Refused as e:
        raise SystemExit(f"Chưa đo gì. {e}") from None
    except (KeyboardInterrupt, Exception) as e:               # noqa: BLE001  what was measured before is kept, and it is said
        ended = e
        result = {"complete": False, "ended by": "Ctrl+C" if isinstance(e, KeyboardInterrupt) else type(e).__name__, "until then": a.sofar}
        if OPEN:                                              # in the middle of something
            result["what was running"] = OPEN[0].pace.run.numbers()
            with suppress(Exception):
                _end(OPEN[0])
        if a.part == "pilot":
            result["verdict"] = "FAIL" if any(v.startswith("FAIL") for n in a.sofar.values() for v in n.get("judged", {}).values()) else "INCONCLUSIVE"
    about |= NOTE | {"took s": round(time.perf_counter() - begin, 1)}
    if record.code() != about["revision"]["code"]:
        about["changed while it ran"] = "a file of the program is another one now than when this began: nobody can say what was measured"
        print("Tệp của Studio đã bị sửa trong lúc đo: số này không nói về bản nào" + (", KẾT LUẬN không còn là PASS mà là INCONCLUSIVE" if result.get("verdict") == "PASS" else ""))
        result |= {"verdict": "INCONCLUSIVE"} if result.get("verdict") == "PASS" else {}
    file.write_text(json.dumps(record.nowhere(about | result), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {file}")
    WRITTEN[:] = [file]
    if ended is not None and not isinstance(ended, KeyboardInterrupt):
        raise ended
    return 0 if ended is None else 130


if __name__ == "__main__":
    sys.exit(main())
