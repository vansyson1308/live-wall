"""How fast and how steady the Studio is on this computer. Development only; not a gate, and nothing about the measurements.

    .venv-studio/bin/python tools/studio_report.py response                     is a hand answered within two pictures?
    .venv-studio/bin/python tools/studio_report.py pace [--renderer cpu]        pictures per second of every scene
    .venv-studio/bin/python tools/studio_report.py silence                      how long a hand stays that nobody reports any more
    .venv-studio/bin/python tools/studio_report.py keys [--times 10]            how long a dark wall and the way out wait for a question
    .venv-studio/bin/python tools/studio_report.py commits [--times 200]        pinches that make something, and those that must not
    .venv-studio/bin/python tools/studio_report.py cycles --times 20            every scene again and again, faster than real time
    .venv-studio/bin/python tools/studio_report.py soak --minutes 30            the whole program, in real time, with an unquiet operator
    .venv-studio/bin/python tools/studio_report.py camera --picture hand.jpg    a still picture played as a webcam
    .venv-studio/bin/python tools/studio_report.py camera --webcam 0            a real one (it is opened only if you write this)

Every part writes one JSON file into --out (default: studio-report, a new name for each run) with the machine, the versions,
the command and the clock that was used. A number that has too few samples is null, with the reason ("why"). A run that somebody
or something ended before its time says so ("complete": false); "seconds" is the time from its first picture to its last. What
changed on the way is in "what changed" and "quality". pace, soak and camera open a window on this screen, never on the wall.
No picture of a camera is kept. The keys of `keys` are put where the window's own are taken from: how long the system needs from
a real key to there is not in it. "Submission" is the moment at which a picture is handed to the system: when it is on a screen,
and when a person sees it, is not known here. docs/studio/REPORT.md has the numbers of the computer on which the Studio was made.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import platform
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from livewall.studio import app, selftest, tours  # noqa: E402
from livewall.studio.contract import CAMERA, Hand, Observation  # noqa: E402
from livewall.studio.engine import EXPLORE, PREDICT, Look, Session  # noqa: E402
from livewall.studio.hub import AGE, STALE  # noqa: E402
from livewall.studio.ledger import FATES, SHOWN  # noqa: E402
from livewall.studio.pace import TIERS, Governor, Pace, spread  # noqa: E402
from livewall.studio.reach import Reach  # noqa: E402
from livewall.studio.scenes import ORDER  # noqa: E402

METRIC = ("since round 6: a camera picture counts once, when a hand or body that was seen in it is in one of our pictures for the first "
          "time, and only if a step used it; an empty answer, one that was too old, a dark picture or one that stands still count nothing. "
          "Up to 853c0ad the newest answer counted, used or not: it is another number")

WARM = 2.0                                                    # seconds
KINDS = "Texture", "Buffer", "Framebuffer", "Renderbuffer", "VertexArray", "Program"


def machine() -> dict:
    import importlib.metadata as meta

    def version(name):
        try:
            return meta.version(name)
        except meta.PackageNotFoundError:
            return None
    return {"system": f"{platform.system()} {platform.release()}", "processor": platform.machine(), "cores": os.cpu_count(),
            "python": platform.python_version(),
            "packages": {n: version(n) for n in ("numpy", "opencv-contrib-python", "moderngl", "glfw", "mediapipe")}}


def revision() -> str | None:
    """The commit of this folder, with a + if files were changed after it. None: this is no checkout (a ZIP file)."""
    try:
        said = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--abbrev=12", "--dirty=+"], capture_output=True, text=True)
    except OSError:
        return None
    return said.stdout.strip() or None if (ROOT / ".git").exists() else None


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
    out = {}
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


def silence(a) -> dict:
    """The source says nothing any more, not even that the hand is gone. The whole program, without a screen."""
    from livewall.studio.render_cpu import CPU
    out = {}
    for name, draw in (("60 pictures per second", None), ("as fast as this renderer draws", CPU((960, 540)))):
        for late in (0.05, 0.15):
            took, ages = [], []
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
                    if source.on and now - begin > 1.0:
                        assert studio.session.last_controls.hands, key
                        source.on = False
                    if not source.on and not studio.session.last_controls.hands:
                        took.append(1000 * (end - source.last.result))
                        break
                ages.append(1000 * max(u[1] for u in studio.pace.run.uses))
            out[f"{name}, answers {round(1000 * late)} ms after the picture"] = n = {"ms": [round(t) for t in took], "most": round(max(took)),
                                                                                    "oldest at first use": round(max(ages))}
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
    out = {}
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
    out = {}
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


def soak(a) -> dict:
    """The whole program with its window, tour after tour, while keys are pressed that a class would press."""
    studio, dice = _studio(a, ORDER[0], None), random.Random(a.seed)
    studio.tour = tours.Tour(studio.session)
    keys = ["pause", "black", "calm", "help", "pin", "brighter", "darker", "reset", "wall", "retry", "scene", "mouse"]
    log, pressed, seen, faults, undo = [], {}, set(), [], []
    begin = marked = time.perf_counter()
    strike, last = begin + 5, begin
    end = begin + 60 * a.minutes
    pictures = 0
    while time.perf_counter() < end and not studio.done:
        now = time.perf_counter()
        studio.turn(now, now - last)
        last = now
        seen.add(studio.session.key)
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
            if studio.tour is None:                           # a scene was chosen, or the mouse: the traces go on after that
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
    return {"clock": "wall time", "input": f"written traces in real time, keys by chance (seed {a.seed})", "picture": "1280x720",
            "result": result}


def camera(a) -> dict:
    """Every scene with the real detector: does it get the hands or the body, and how long after the camera's picture is ours
    submitted?"""
    from livewall.studio.inputs.camera import Camera, Unavailable
    if (a.webcam is None) == (a.picture is None):
        raise SystemExit("camera: --picture FILE or --webcam N")
    if a.picture:
        _Still(a.picture)                                     # no picture, no result
    out = {}
    for key in _scenes(a):
        what = Session(key, 1, Look(0.17)).scene.needs
        if a.picture:
            source = Camera(0, what, capture=lambda i, size: _Still(a.picture))
        else:
            source = Camera(a.webcam, what)
        try:
            source.start()
            while source.reason and not source.lost and source.silent(time.perf_counter()) < 60:
                time.sleep(0.02)                              # its first answer, or why there is none
            why = source.reason if source.lost or not source.reason else "Camera không trả lời trong 60 giây"
        except Unavailable as e:                              # no hand model yet
            why = str(e)
        if why:
            source.close()
            if not out:
                raise SystemExit(f"Chưa đo được gì, không ghi báo cáo. {why}")
            out[key] = {"model": what, "not measured": why}
            print(key, out[key])
            continue
        studio = _studio(a, key, a.tiers[-1] - 1, source)
        studio.pace = Pace(warm=4.0)
        last = begin = time.perf_counter()
        end, joints, count = begin + 4.0 + a.seconds, [], dict(source.count)
        while last < end and not studio.done:
            now = time.perf_counter()
            studio.turn(now, now - last)
            last = now
            joints.append(len(c.body.joints) if (c := studio.session.last_controls).body else 0)
        n, seen = _whole(studio, 4.0 + a.seconds), np.array(studio.pace.run.seen)[np.array(studio.pace.run.phase) != 0]
        came = {"pictures with somebody %": round(100 * float(np.mean(seen > 0)), 1) if len(seen) else None,
                "held up": studio.pace.run.coverage(begin + 4.0, last, a.hands) if a.hands else
                {"all hands %": None, "why": "--hands N was not given: nobody said how many hands were in view all the time"}}
        if what == "pose":
            came["joints"] = float(np.median(joints))
            came["not seen"] = list(c.body.missing) if (c := studio.session.last_controls).body else None
        took = n["seconds"] or 1.0
        fates = studio.session.hub.ledger.totals(CAMERA)
        stopped = {"complete": False, "stopped before its end": source.reason} if source.lost else {}
        since = {k: source.count[k] - count[k] for k in count}
        out[key] = {"model": what, "tier": TIERS[a.tiers[-1] - 1].name} | n | stopped | came | {
            "camera, since it was opened": dict(source.count), "answers": {k: fates[k] for k in ("answers", *FATES, *SHOWN, "again", "waiting")},
            "a second": {"pictures of the camera": round(since["pictures"] / took, 1), "answers": round(since["answers"] / took, 1),
                         "used": round(fates["used"] / took, 1), "in a picture of ours": round(fates["presented"] / took, 1)},
            "detector ms": [round(1000 * float(np.percentile(source.took, q)), 1) for q in (50, 95)] if source.took else None}
        print(key, {k: v for k, v in out[key].items() if k in ("complete", "pictures with somebody %", "held up", "answers", "a second", "detector ms",
                                                                "camera picture to submission")})
        _end(studio)
    return {"clock": "wall time", "input": "a STILL PICTURE played as a webcam with 30 pictures per second" if a.picture else "a real webcam",
            "seconds": a.seconds, "warm-up s": 4.0, "picture": "1280x720", "renderer": a.renderer, "metric": METRIC,
            "what": "ms from the arrival of the camera's picture to the step that uses it, and to the submission of ours", "result": out}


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
    """The program as `python -m livewall studio` puts it together, without a wall. tier None: it chooses by itself."""
    from livewall.studio.inputs.mouse import Mouse
    if a.renderer == "gl":
        from livewall.studio.window_gl import Windows
    else:
        from livewall.studio.window_cv import Windows
    first = 0 if a.renderer == "gl" else 3
    windows = Windows("LiveWall Studio: đo", tier=TIERS[first if tier is None else tier])
    s = Session(key, 1, Look(TIERS[first if tier is None else tier].amount))
    return app.Studio(s, source or Mouse(), windows, setup=False, governor=Governor(first if tier is None else tier, tier is not None))


def _end(studio) -> str:
    name = studio.windows.name
    studio.windows.close()
    studio.close()
    return name


PARTS = {f.__name__: f for f in (response, pace, silence, keys, commits, cycles, soak, camera)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=PARTS)
    p.add_argument("--scene", choices=("all", *ORDER), default="all")
    p.add_argument("--renderer", choices=("gl", "cpu"), default="gl")
    p.add_argument("--tiers", type=lambda t: [int(x) for x in t.split(",")], default=[1, 4], help="1 (most lights) to 4 (fewest)")
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--times", type=int, default=3)
    p.add_argument("--minutes", type=float, default=30.0)
    p.add_argument("--every", type=float, default=15.0, help="soak: seconds between two lines of the log")
    p.add_argument("--warm", type=float, default=5.0, help="soak: minutes that do not count for the trend")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--fps", type=float, default=30.0, help="commits: pictures of the camera a second")
    p.add_argument("--picture", default=None, metavar="FILE")
    p.add_argument("--webcam", type=int, default=None, metavar="N")
    p.add_argument("--hands", type=int, choices=(1, 2), default=None, help="camera: so many hands (or one body) are in view all the time, says who "
                                                                           "started this. Without it the share of the pictures that have them is not told")
    p.add_argument("--out", default="studio-report", metavar="FOLDER")
    a = p.parse_args()
    folder = Path(a.out)
    file = folder / f"{a.part}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    result = PARTS[a.part](a)
    folder.mkdir(parents=True, exist_ok=True)
    said = {k: v for k, v in vars(a).items() if k not in ("part", "out") and v != p.get_default(k)}
    said |= {"picture": "<picture>"} if a.picture else {}     # no name and no folder of anybody
    words = [w for k, v in said.items() for w in (f"--{k}", ",".join(map(str, v)) if isinstance(v, list) else str(v))]
    about = {"command": " ".join(["tools/studio_report.py", a.part, *words]), "revision": revision(), "machine": machine()}
    file.write_text(json.dumps(about | result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
