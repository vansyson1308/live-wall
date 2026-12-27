"""The project of this folder in the real Penumbra, without a window, with the real sender of the Studio. Agent-owned.

    PENUMBRA=/path/to/penumbra python -m pytest -s integrations/penumbra/studio        (PowerShell: $env:PENUMBRA = "C:\\...")

Without PENUMBRA every test here is skipped. The rest is as in ../test_engine.py, whose runner is used: PENUMBRA_PICTURES
keeps the pictures, PENUMBRA_ARGS and PENUMBRA_WARM_S are the same.

Software rendering is far too slow for the picture of the project, 1920 x 1080. So these tests use a copy with 640 x 360 and
nothing else different. Speed with a graphics card, Direct3D, a real window and a projector are not tested here.
"""
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

KIT = Path(__file__).resolve().parent
sys.path[:0] = [str(KIT.parent), str(KIT.parents[2])]
import test_engine as engine  # noqa: E402  (../test_engine.py)

from livewall.studio import paint, penumbra  # noqa: E402
from livewall.studio.engine import Look, Session  # noqa: E402
from livewall.studio.inputs.script import Move, Script  # noqa: E402
from livewall.studio.render_cpu import CPU  # noqa: E402
from livewall.studio.scenes.field import CORE, PULL  # noqa: E402

pytestmark = engine.pytestmark
W, H = 640, 360
RECEIVER = (KIT / "project" / "receiver.wgsl").read_text(encoding="utf-8")
STALE, HOLD = (float(re.search(rf"{k} float = ([\d.]+)", RECEIVER)[1]) for k in ("stale", "hold"))
FRAME_S = engine.FRAME_S


@pytest.fixture(scope="module", autouse=True)
def small(tmp_path_factory):
    """The project with a small picture, for the runner of ../test_engine.py."""
    here = tmp_path_factory.mktemp("small")
    shutil.copytree(KIT / "project", here / "project")
    ron = here / "project" / "project.ron"
    text = ron.read_text(encoding="utf-8")
    for old, new in (('"width": 1920', f'"width": {W}'), ('"height": 1080', f'"height": {H}'), ('"width": 480', f'"width": {W // 4}'),
                     ('"height": 270', f'"height": {H // 4}'), *((f'"file": "{f}.wgsl"', f'"file": "{f}.wgsl", "high": {H}.0') for f in ("dots", "streaks"))):
        assert old in text, old
        text = text.replace(old, new)
    ron.write_text(text, encoding="utf-8")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(engine, "HERE", here)
        yield here


class Lesson(threading.Thread):
    """The Studio without its windows: a session and the sender, about 60 times a second."""

    def __init__(self, port):
        super().__init__(daemon=True)
        self.session, self.sender = Session("field", 1, Look(0.17)), penumbra.Sender(port)
        self.script, self.alive, self.lock, self.kept = Script([]), True, threading.Lock(), {}

    def run(self):
        last = time.perf_counter()
        while self.alive:
            now = time.perf_counter()
            with self.lock:
                self.session.advance(self.script, now - last, now)
                self.sender.picture(self.session, now)
            last = now
            time.sleep(1 / 60)

    def hands(self, *places, pinch=()):
        def act():
            with self.lock:
                self.script = Script([Move(0.0, 9999.0, (p, p), pinch if i == 0 else ()) for i, p in enumerate(places)], begin=self.session.time)
                self.session.hub.new_source()
        return act

    def key(self, *names):
        def act():
            with self.lock:
                for name in names:
                    self.session.do(name)
        return act

    def keep(self, name):
        """What the Studio itself would show at this moment."""
        def act():
            with self.lock:
                s = self.session
                sources = [(tuple(x.xy), x.strength) for x in s.scene.sources.values() if x.held]
                self.kept[name] = {"frame": s.frame(), "sources": sources, "lesson": s.scene.lesson and dict(s.scene.lesson),
                                   "marks": s.scene.marks(s.page if s.state == "explain" else None, 3.0) if s.scene.lesson else None}
        return act

    def die(self):
        self.alive = False
        self.join()


# ---------------------------------------------------------------- one whole lesson
A, B = (0.60, 0.55), (1.20, 0.45)


@pytest.fixture(scope="module")
def story(tmp_path_factory, small):
    run = engine.Run(tmp_path_factory.mktemp("story"))
    s = run.lesson = Lesson(run.port)
    run.ask("app.about", "about")
    for kind in engine.project_uses():
        run.ask("node.kinds", kind, kind=kind)
    run.ask("project.info", "project")
    run.wait(8)                                                                  # it compiles its own shaders first

    def show(name, wait, *acts):
        for act in acts:
            run.do(act, 0)
        run.wait(wait)
        run.do(s.keep(name), 0)
        run.picture(name, "/wall")
    run.picture("nobody yet", "/wall")
    run.do(s.start, 3)
    show("idle", 2)
    run.ask("net.status", "net")
    show("one hand", 6, s.hands(A))
    show("one hand later", 3)
    show("two hands", 6, s.hands(A, B))
    show("one is stronger", 6, s.hands(A, B, pinch=((0.5, 9999.0),)))
    show("paused", 3, s.key("pause"))
    show("still paused", 3)
    show("question", 6, s.key("pause"), s.hands((1.9, 1.9)), s.hands(A, B), lambda: time.sleep(1.5), s.key("next"))
    show("chosen", 2, s.key("choose:1"))
    for page in range(4):
        show(f"page {page}", 4, s.key("next"))
    show("beside", 7, s.hands((1.9, 1.9)), s.key("next", "next"))
    show("beside, why", 2, s.key("choose:0"))
    show("beside, answer", 5, s.key("next"))
    show("black", 2, s.key("black"))
    show("light again", 3, s.key("black", "reset"))
    run.ask("chan.read", "last", path="/packets")
    run.do(s.die, 2.5)
    run.picture("killed", "/wall")
    run.ask("output.list", "outputs")
    run.ask("node.list", "problems", problems=True)
    run.ask("cook.meter", "meter")
    run.go()
    return run


def ring(img, at, strength=1.0) -> bool:
    """The bright edge of a source and its darker middle."""
    a = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    r = CORE * (0.72 + 0.28 * math.sqrt(strength)) * H
    x, y = at[0] * H, at[1] * H
    on = [(int(x + r * math.cos(t)), int(y + r * math.sin(t))) for t in a]
    edge = [img[j - 1:j + 2, i - 1:i + 2].max() for i, j in on]
    inside = [img[int(y + r / 3 * math.sin(t)), int(x + r / 3 * math.cos(t))].max() for t in a]                # beside a grain in the middle
    return bool(np.mean(np.array(edge) > 0.45) > 0.85 and np.mean(inside) < 0.75 * np.mean(edge))


def fine(img) -> np.ndarray:
    """What a picture has at the size of words. The letters themselves are up to 3 pixels apart in so small a picture."""
    img = np.float32(img)
    return (cv2.GaussianBlur(img, (0, 0), 2.0) - cv2.GaussianBlur(img, (0, 0), 8.0))[:round(0.19 * H)].ravel()


def letters(run, name, of, foot=False) -> float:
    """How much the head of the picture `name` of Penumbra looks like the sentence that the Studio itself writes at `of`. foot: the
    line under the choices, what was built for the question."""
    f = paint.Frame()
    f.over = [o for o in run.lesson.kept[of]["frame"].over if isinstance(o, paint.Text) and (o.at[1] > 0.93 if foot else o.at[1] < 0.19)]
    assert f.over, (of, foot)
    r = CPU((W, H))
    r.draw(f)
    at = (lambda img: fine(img[-round(0.09 * H):])) if foot else fine
    return float(np.corrcoef(at(r.read().max(2)), at(run.image(name).max(2)))[0, 1])


def test_the_project_loads_whole_and_opens_no_display(story):
    p = story.replies["project"]
    assert not p["broken"] and not p["left_out"], p
    log = [line for line in story.log.read_text(errors="replace").splitlines() if "Software rasterizer" not in line]
    assert not [line for line in log if re.search("WARN|ERROR|panic", line)], log
    outputs = {o["path"]: (o["active"], o["display"], o["has_input"]) for o in story.replies["outputs"]["projectors"]}
    assert outputs == {"/preview": (True, "", True), "/projector": (False, "", True)}


def test_no_node_has_a_problem_and_the_packets_come_in(story):
    assert {n["path"]: n.get("error") or n["warning"] for n in story.replies["problems"]["nodes"]} == {
        "/preview": "this process opens no output windows (headless)"}
    link, = story.replies["net"]["links"]
    assert link["open"] and link["local"] == f"127.0.0.1:{story.port}" and link["bytes_in"] > 5000, link
    assert not link["error"] and not link["refused"], link


def test_this_version_has_the_nodes_and_params_that_the_project_uses(story):
    print("Penumbra", *(story.replies["about"][k] for k in ("version", "commit")), "median picture", story.replies["meter"]["median_ms"], "ms")
    used = engine.project_uses()
    assert {"chan.data_in", "tex.shader", "tex.scatter", "tex.feedback", "out.projector"} <= used.keys()
    own = {name for f in (KIT / "project").glob("*.wgsl") for name in re.findall(r"@param (\w+)", f.read_text(encoding="utf-8"))}
    for kind, params in used.items():
        have = own | {p["name"] for p in story.replies[kind]["kinds"][0]["params"]}
        assert params <= have, f"{kind} has no {params - have}"


def test_black_before_somebody_sends_and_on_the_key_and_after_the_sender_was_lost(story):
    assert [story.image(n).max() for n in ("nobody yet", "black", "killed")] == [0, 0, 0]
    last = {c["name"]: c["value"] for c in story.replies["last"]["channels"]}
    assert last["end"] == 0 and last["dark"] == 0, "nobody said goodbye, and the last packet still wants a picture"
    assert story.image("light again").max() > 0.5


def test_the_sky_is_there_without_a_hand_and_a_hand_changes_it(story):
    idle, one = story.image("idle"), story.image("one hand")
    assert idle.max() > 0.5 and not ring(idle, A) and ring(one, A) and not ring(one, B)
    near = np.hypot(*(np.mgrid[0:H, 0:W][::-1] / H - np.array(A)[:, None, None])) < 0.2
    assert one[near].mean() > 1.5 * idle[near].mean()


def test_the_lights_are_moved_here_and_not_in_the_packets(story):
    """The hand has not moved between the two pictures. Penumbra gets places and strengths, never a picture or a light."""
    a, b = story.image("one hand"), story.image("one hand later")
    assert (np.abs(a - b).max(2) > 0.1).mean() > 0.03 and ring(b, A)


def test_two_hands_are_two_sources_and_a_pinch_makes_one_stronger(story):
    for name in ("two hands", "one is stronger"):
        img, sources = story.image(name), story.lesson.kept[name]["sources"]
        assert len(sources) == 2 and all(ring(img, at, k) for at, k in sources), (name, sources)
    assert max(k for _, k in story.lesson.kept["one is stronger"]["sources"]) > 2


def test_a_pause_of_the_lesson_stands_still_and_is_not_silence(story):
    a, b = story.image("paused"), story.image("still paused")
    assert a.max() > 0.5 and np.abs(a - b).max() < 0.02


def test_the_question_and_every_page_stand_on_the_wall_as_in_the_studio(story):
    pages = ["question", "chosen", *(f"page {i}" for i in range(4)), "beside", "beside, answer"]
    seen = np.array([[letters(story, name, of) for of in pages] for name in pages])
    others = seen - 2 * np.eye(len(pages))
    assert (np.diag(seen) > 0.8).all() and (np.diag(seen) > others.max(1) + 0.1).all(), seen.round(2)
    for name in pages:
        w = story.lesson.kept[name]["lesson"]
        img = story.image(name)
        assert ring(img, w["a"], w["s"][0] / PULL) and ring(img, w["b"], w["s"][1] / PULL), name


def test_the_arrows_are_the_ones_of_the_studio(story):
    for page in (0, 1, 2):
        img, marks = story.image(f"page {page}"), story.lesson.kept[f"page {page}"]["marks"]
        for name, warm in (("a", False), ("b", True)):
            (x0, y0), (x1, y1) = marks[name]
            r, g, _ = img[round((y0 + 0.6 * (y1 - y0)) * H), round((x0 + 0.6 * (x1 - x0)) * H)]
            assert max(r, g) > 0.3 and (r > g) == warm, (page, name, r, g)


def test_the_question_beside_the_middle_marks_the_middle_and_says_what_was_built(story):
    lesson, img = story.lesson.kept["beside"]["lesson"], story.image("beside")
    (ax, ay), (bx, by) = lesson["a"], lesson["b"]
    (mx, my), length = ((ax + bx) / 2, (ay + by) / 2), math.dist((ax, ay), (bx, by))
    u = (ay - by) / length, (bx - ax) / length                                   # across the line between the sources
    mark = [img[round((my + k * u[1]) * H), round((mx + k * u[0]) * H)].max() for k in (-0.02, 0.0, 0.02)]
    assert min(mark) > 0.4 and math.dist(lesson["probe"], (mx, my)) > 0.08, mark
    assert letters(story, "beside, why", "beside, why") > 0.8
    for name in ("beside", "beside, answer"):
        assert letters(story, name, name, foot=True) > 0.7, name


def test_the_choice_is_marked(story):
    q = story.lesson.kept["chosen"]["frame"]
    assert q is not None
    change = np.abs(story.image("chosen") - story.image("question")).max(2)[round(0.8 * H):] > 0.1
    _, x = np.nonzero(change)
    assert len(x) > 500 and np.mean(abs(x / H - 16 / 18) < 0.26) > 0.9, "the plate in the middle and nothing else down there"


# ---------------------------------------------------------------- which packets count, and for how long
LAST = penumbra.COUNT - 1
DRIFT_S = 40                                                                     # how long the sender with the slow clock is watched
STEPS = [                        # packets (session, seq, x, more), one after another; the x that must be believed then
    ("the first packet only says where the count stands", [(5, 10, 0.1)], None),
    ("the second one counts", [(5, 11, 0.25)], 0.25),
    ("the same one again does not", [(5, 11, 0.9)], 0.25),
    ("late ones do not", [(5, 9, 0.9), (5, 10, 0.9)], 0.25),
    ("one that waited a second on the way does not", [(5, 12, 0.9, {"waited": 1.0})], 0.25),
    ("the next one does", [(5, 13, 0.375)], 0.375),
    ("an older session does not while this one sends", [(4, 100, 0.9), (4, 101, 0.9)], 0.375),
    ("one packet of a later session does not", [(6, 1, 0.9)], 0.375),
    ("its second one takes over", [(6, 2, 0.5)], 0.5),
    ("and the session before is too old now", [(5, 14, 0.9), (5, 15, 0.9)], 0.5),
    ("another version of the format does not count", [(6, 3, 0.9, {"studio": 3}), (6, 4, 0.9, {"studio": 3})], 0.5),
    ("a packet whose sum is wrong does not", [(6, 5, 0.9, {"check": 77})], 0.5),
    ("a place that there cannot be does not", [(6, 6, 0.9, {"b_y": 40.0})], 0.5),
    ("the count and the clock go on at 0 after their end", [(7, LAST - 1, 0.6), (7, LAST, 0.6), (7, 0, 0.75)], 0.75),
    ("and what was before it is late", [(7, LAST, 0.9)], 0.75),
    ("after the goodbye there is nothing", [(7, 1, 0.9, {"end": 1})], None),
    ("late packets do not bring it back", [(7, 0, 0.9), (6, 9, 0.9)], None),
    ("somebody else who really sends is shown", [(LAST, 7, 0.3), (LAST, 8, 0.375)], 0.375),
    ("session 0 comes after the last one", [(0, 1, 0.6), (0, 2, 0.625)], 0.625),
    ("a reset of the node believes no packet that was there before", "reset", None),
    ("nor the same one again", [(0, 2, 0.9)], None),
    ("but the next one", [(0, 3, 0.125)], 0.125)]
BAD = [json.loads(line) for line in (KIT / "fixtures" / "refused.jsonl").read_text(encoding="utf-8").splitlines()]
CHILD = """import sys, time                                     # port, the repository, then: a pause, or a clock that runs at this rate
sys.path.insert(0, sys.argv[2])
from livewall.studio.engine import Look, Session
from livewall.studio.inputs.script import Move, Script
from livewall.studio.penumbra import Sender
rate = next((float(x[5:]) for x in sys.argv if x.startswith("rate=")), 1.0)
s, send, last = Session("field", 1, Look(0.17)), Sender(int(sys.argv[1]), lambda: time.perf_counter() * rate), time.perf_counter()
hand = Script([Move(0.0, 9999.0, ((0.6, 0.5), (0.6, 0.5)))])
while True:
    now = time.perf_counter()
    s.advance(hand, now - last, now)
    if s.time > 1.0 and not s.paused and "pause" in sys.argv:
        s.do("pause")
    send.picture(s, now)
    last = now
    time.sleep(1 / 60)
"""


class Post:
    """Packets as no sender makes them by itself. Every session has a clock of its own; that of session 7 is near its end."""

    def __init__(self, port):
        self.port, self.born = port, {}

    def say(self, session, seq, x, more=None):
        more = dict(more or {})
        now = time.perf_counter() - more.pop("waited", 0.0)
        start = self.born.setdefault(session, now - 1.0 if session != 7 else now - (penumbra.COUNT - 150) / 1000)
        p = penumbra.packet(session=session, seq=seq, epoch=1, t_ms=round((now - start) * 1000) % penumbra.COUNT, bright=1.0,
                            moving=1, hands=1, a_on=1, a_s=1.0, a_x=x, a_y=0.5, end=bool(more.pop("end", 0)))
        if set(more) - {"check"}:
            p |= more
            p["check"] = penumbra.check(p)
        self.send(p | more)

    def bad(self, row, session, seq):
        """A packet that does not fit the schema, otherwise in order: seq and time are right, and `check` is that of a whole one."""
        p = {k: v for k, v in row.items() if k != "why"}
        now = time.perf_counter() - self.born[session]
        p |= {"session": session, "seq": seq, "t_ms": round(now * 1000) % penumbra.COUNT} | ({"session": 1 << 24} if "session" in row["why"] else {})
        whole = {k: p.get(k, 1) for k in penumbra.FIELDS}                       # one that is missing: not what the channel still has
        whole = {k: v if type(v) in (int, float) else 0 for k, v in whole.items()}
        try:
            p["check"] = penumbra.check(whole)
        except OverflowError:
            pass
        self.send(p)

    def send(self, p):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.sendto(json.dumps(p).encode(), ("127.0.0.1", self.port))
        time.sleep(0.1)


@pytest.fixture(scope="module")
def quick(tmp_path_factory, small):
    """Only the receiver of the project and what feeds it: without the rest, software rendering makes 60 turns per second too."""
    here = tmp_path_factory.mktemp("receiver")
    shutil.copytree(small / "project", here / "project")
    ron = here / "project" / "project.ron"
    keep = "black packets receiver remembered".split()
    lines = [line for line in ron.read_text(encoding="utf-8").splitlines()
             if not (m := re.match(r'\s+"/(\w+)": \(kind', line)) or m[1] in keep]
    ron.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(engine, "HERE", here)
        yield _quick(engine.Run(tmp_path_factory.mktemp("quick")))


def _quick(run):
    post = Post(run.port)
    run.ask("node.set", path="/receiver", params={"hold": 60.0, "stale": 60.0})                    # not about time yet
    names = ["-"] * (30 * 4)
    for name, at in {"seen_seq": 1, "going": 11, "live": 12, "a_x": 28, "a_on": 32}.items():
        names[at] = name
    run.ask("node.create", path="/look", kind="chan.from_tex", params={"layout": "texels", "names": " ".join(names)})
    run.ask("node.create", path="/both", kind="chan.merge")
    run.ask("node.create", path="/count", kind="chan.select", params={"channels": "seq end paused"})
    run.ask("node.create", path="/watch", kind="chan.trail", params={"length": 5.0, "rate": 60.0})
    for a, b in (("/receiver", "/look"), ("/packets", "/count"), ("/look", "/both"), ("/count", "/both"), ("/both", "/watch")):
        run.ask("node.connect", **{"from": a, "to": b})
    run.wait(float(os.environ.get("PENUMBRA_WARM_S", 15)))
    for i, (_, packets, _) in enumerate(STEPS):
        if packets == "reset":
            run.ask("node.reset", paths=["/remembered"])
            run.wait(0.5)
        else:
            run.do(lambda packets=packets: [post.say(*p) for p in packets], 0.1 * len(packets) + 0.5)
        run.ask("chan.read", i, path="/look")
    run.ask("chan.read", "silent", path="/look")
    for i, row in enumerate(BAD):
        run.do(lambda row=row, i=i: (post.say(0, 10 + 3 * i, 0.125), post.bad(row, 0, 11 + 3 * i)), 0.8)
        run.ask("chan.read", ("bad", i), path="/look")

    run.ask("node.set", path="/receiver", params={"hold": HOLD, "stale": STALE})
    run.wait(1)
    victim = []

    def start(*more):
        return lambda: victim.append(subprocess.Popen([sys.executable, "-c", CHILD, str(run.port), str(KIT.parents[2]), *more]))

    def kill():
        victim[-1].kill()                                                       # by the system, while it sends
        victim[-1].wait()
    for name, more in (("killed", ()), ("killed in a pause", ("pause",))):
        run.do(start(*more), 6)
        run.do(kill, 1.2)
        run.ask("chan.read", name, path="/watch", samples=True)
        run.ask("chan.read", name + ": packets", path="/packets")
    run.do(start("rate=0.99"), 5)                                                # like a display that makes 60.6 pictures per second
    for i in range(DRIFT_S // 4):
        run.wait(4)
        run.ask("chan.read", ("drift", i), path="/watch", samples=True)
    run.do(kill, 1.2)
    s = Lesson(run.port)
    s.script = Script([Move(0.0, 9999.0, (A, A))])
    run.do(s.start, 3)
    run.ask("chan.read", "a new one", path="/look")
    run.ask("cook.play", playing=False)                                         # the show clock stands still
    run.wait(4)
    run.ask("chan.read", "stopped", path="/look")
    run.ask("cook.play", playing=True)
    run.wait(1)
    run.ask("chan.read", "goes on", path="/look")
    run.do(lambda: (s.die(), s.sender.close()), 1.2)
    run.ask("chan.read", "ended", path="/watch", samples=True)
    run.ask("cook.meter", "meter")
    try:
        run.go()
    finally:
        for p in victim:
            p.kill()
    return run


def test_only_new_whole_packets_of_one_session_count(quick):
    for i, (what, _, x) in enumerate(STEPS):
        got = engine.channels(quick.replies[i])
        assert (got["a_x"] if got["live"] else None) == (None if x is None else pytest.approx(x, abs=1e-4)), (what, got)


def test_a_malformed_packet_changes_nothing(quick):
    for i, row in enumerate(BAD):
        got = engine.channels(quick.replies["bad", i])
        assert (got["live"], got["a_x"]) == (1, 0.125), (row["why"], got)


def times(run, tag):
    """Seconds from the last packet that Penumbra got until no hand is there, and until the wall is black; and how many
    turns the wall was live before without a break."""
    record = {c["name"]: np.array(c["samples"]) for c in run.replies[tag]["channels"]}
    last = np.flatnonzero(np.diff(record["seq"]))[-1] + 1
    hand, live = (np.flatnonzero(record[k] > 0)[-1] + 1 for k in ("a_on", "live"))
    gaps = np.flatnonzero(record["live"][:live] == 0)
    return (hand - last) * FRAME_S, (live - last) * FRAME_S, live - (gaps[-1] + 1 if len(gaps) else 0)


@pytest.mark.parametrize("tag", ["killed", "killed in a pause"])
def test_silence_lets_the_hands_go_and_then_makes_the_wall_black(quick, tag):
    """A real process, ended by the system while it sends. Its last packet still says that a hand is there."""
    said = engine.channels(quick.replies[tag + ": packets"])
    assert (said["a_on"], said["end"], said["reset"], said["paused"]) == (1, 0, 0, "pause" in tag)
    hand, black, live = times(quick, tag)
    print(f"{tag}: hands gone {hand * 1000:.0f} ms, black {black * 1000:.0f} ms after the last packet; "
          f"median turn {quick.replies['meter']['median_ms']:.1f} ms")
    assert live > 2 / FRAME_S, "it was live as long as somebody sent, also in a pause"
    assert STALE - FRAME_S <= hand <= 0.25 and HOLD - FRAME_S <= black <= HOLD + 3 * FRAME_S


def test_a_clock_that_runs_faster_than_the_one_of_the_studio_does_not_make_the_wall_blink(quick):
    """1 % for 40 s are 0.4 s, more than `max_lag` allows a packet to wait."""
    for i in range(DRIFT_S // 4):
        got = {c["name"]: np.array(c["samples"]) for c in quick.replies["drift", i]["channels"]}
        assert len(got["live"]) > 4 / FRAME_S and got["live"].all() and got["a_on"].all(), (i, got["live"].mean(), got["a_on"].mean())


def test_a_goodbye_makes_it_black_at_once(quick):
    _, black, live = times(quick, "ended")
    assert live > 0.5 / FRAME_S and black <= 2 * FRAME_S


def test_a_new_sender_is_shown_after_a_killed_one(quick):
    got = engine.channels(quick.replies["a new one"])
    assert (got["live"], got["a_on"]) == (1, 1) and got["a_x"] == pytest.approx(A[0], abs=1e-3)


def test_with_a_stopped_show_clock_the_wall_is_black_although_somebody_sends(quick):
    """The age of the last packet is measured with that clock: else a dead sender would leave its picture there for ever."""
    assert [engine.channels(quick.replies[k])["live"] for k in ("a new one", "stopped", "goes on")] == [1, 0, 1]
