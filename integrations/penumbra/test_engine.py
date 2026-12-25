"""The project of this folder in the real Penumbra, without a window, with the real sender. Agent-owned.

    PENUMBRA=/path/to/penumbra python -m pytest -s integrations/penumbra        (PowerShell: $env:PENUMBRA = "C:\\...")

Without PENUMBRA every test here is skipped; the normal test run does not come to this folder. PENUMBRA_PICTURES keeps the
pictures, PENUMBRA_ARGS replaces the arguments (default --software --size 640x360: no graphics card is needed, and it is
slow).

Penumbra ends with 0 also when a node failed. So every reply, `node.list` with problems, `net.status`, the log and the
pictures are checked. A picture is compared with where the position must be by the calibration of the diagram, and the words
in it with the pictures of the words.
"""
import itertools
import json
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

from livewall.replay import udp

HERE = Path(__file__).parent
BINARY = os.environ.get("PENUMBRA")
pytestmark = pytest.mark.skipif(not BINARY, reason="set PENUMBRA to the program to test the project with it")

RECT = (0.0, 0.0, 3.0, 1.5)
BOX = 240.0, 180.0, 1440.0, 720.0                # the frame of that rectangle in the picture: left, top, width, height
CURSOR, FRAME, PATH = (1.0, 1.0, 1.0), (0.58, 0.58, 0.58), (1.0, 0.75, 0.0)        # linear RGB, as in diagram.wgsl
WORDS = {"diagram": (60, 27), "paused": (510, 27), "outside": (510, 27), "lost": (510, 27), "not_yet": (510, 27),
         "waiting": (260, 430), "synthetic": (960, 943), "video": (960, 943)}                  # their top left corners


# ---------------------------------------------------------------- the engine
class Run:
    """One headless run. The script is fixed when it starts, so what happens outside is tied to its `ping` lines: the
    n-th reply to a ping starts the n-th action."""

    def __init__(self, folder: Path):
        self.folder, self.lines, self.actions = folder, [], []
        self.pictures = Path(os.environ.get("PENUMBRA_PICTURES") or folder / "pictures")
        self.pictures.mkdir(parents=True, exist_ok=True)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.ask("node.set", path="/packets", params={"port": self.port})

    def ask(self, method, tag=None, **params):
        self.lines.append(({"method": method, "params": params}, tag))

    def wait(self, seconds):
        self.lines.append(({"wait": seconds}, None))

    def do(self, action, wait):
        self.actions.append(action)
        self.lines.append(({"method": "ping"}, None))
        self.wait(wait)

    def picture(self, name, path="/diagram"):
        self.ask("node.snapshot", "picture " + name, path=path, file=str(self.pictures / f"{name}.png"))

    def go(self) -> dict:
        project = self.folder / "project"
        shutil.copytree(HERE / "project", project)
        script = self.folder / "script.jsonl"
        script.write_text("\n".join(json.dumps(line) for line, _ in self.lines) + "\n", encoding="utf-8")
        args = os.environ.get("PENUMBRA_ARGS", "--software --size 640x360").split()
        asked = [(line["method"], tag) for line, tag in self.lines if "method" in line]
        self.log = self.folder / "log.txt"
        self.replies, actions = {}, iter(self.actions)
        with self.log.open("wb") as log:
            p = subprocess.Popen([BINARY, "--headless", str(script), "--project", str(project), *args],
                                 stdout=subprocess.PIPE, stderr=log, stdin=subprocess.DEVNULL)
            try:
                for (method, tag), line in zip(asked, p.stdout):
                    said, _, reply = line.decode("utf-8").partition(": ")
                    assert said == method, f"expected the reply to {method}, got {line[:200]!r}"
                    reply = json.loads(reply)
                    assert reply.get("ok", True), f"{method}: {reply}"
                    if method == "ping":
                        next(actions)()
                    elif tag is not None:
                        self.replies[tag] = reply.get("result", reply)
                assert p.wait(60) == 0
                (self.folder / "replies.json").write_text(json.dumps({str(k): v for k, v in self.replies.items()}))
            finally:
                p.kill()
                p.wait()
        return self.replies

    def image(self, name) -> np.ndarray:
        """Linear RGB, 0 to 1."""
        img = cv2.imread(str(self.pictures / f"{name}.png"), cv2.IMREAD_COLOR)[..., ::-1] / 255.0
        return np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)


class Talker(threading.Thread):
    """A replay as the command runs it: a loop at about 60 Hz that shows the state of the moment."""
    born = itertools.count()

    def __init__(self, port, **state):
        super().__init__(daemon=True)
        self.state = {"t_s": 0.0, "playing": True, "rect": RECT, "run": 1, "epoch": 1, "seen": True} | state
        self.sender, self.alive = udp.Sender(port), True
        self.sender.session += next(self.born)                    # each like a later start of the command

    def run(self):
        while self.alive:
            state = self.state
            self.sender.show(**{k: v(time.monotonic()) if callable(v) else v for k, v in state.items()})
            time.sleep(1 / 60)

    def say(self, **state):
        self.state = self.state | state

    def die(self):
        """Without a goodbye."""
        self.alive = False
        self.join()


def raw(port, *packets):
    """Datagrams as they are, one per frame of Penumbra or slower: for what a sender never does by itself."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        for p in packets:
            s.sendto(udp.encode(p), ("127.0.0.1", port))
            time.sleep(0.1)


# ---------------------------------------------------------------- the pictures
def px(xy) -> np.ndarray:
    """Where a wall position is in the picture."""
    left, top, width, height = BOX
    return np.array([left + xy[0] / 3.0 * width, top + (1 - xy[1] / 1.5) * height])


def like(img, colour):
    return (np.abs(img - colour) < 0.1).all(axis=2)


def cursor(img):
    """Centre of the ring, or None. Only between the words above and below."""
    ys, xs = np.nonzero(like(img[140:940], CURSOR))
    if len(xs) < 500 or np.ptp(xs) > 90 or np.ptp(ys) > 90:
        return None
    return np.array([(xs.min() + xs.max() + 1) / 2, 140 + (ys.min() + ys.max() + 1) / 2])


def on_path(img, xy) -> bool:
    x, y = px(xy).astype(int)
    return bool(like(img[y - 1:y + 2, x - 1:x + 2], PATH).all())


def path_pixels(img) -> int:
    return int(like(img, PATH).sum())


def framed(img) -> bool:
    left, top, width, height = map(int, BOX)
    sides = [[img[top + 200, left], img[top + 200, left + width], img[top, left + 300], img[top + height, left + 300]]]
    return bool(like(np.array(sides), FRAME).all())


def words(run, img) -> set:
    """Which of the words are in the picture, each at its place."""
    out = set()
    for name, (x, y) in WORDS.items():
        word = cv2.imread(str(run.pictures / f"word_{name}.png"), cv2.IMREAD_UNCHANGED)[..., 3] / 255.0
        part = img[y:y + word.shape[0], x:x + word.shape[1]].min(axis=2)
        assert (word > 0.9).sum() > 500, f"the picture of the word {name} is empty"
        if np.abs(part - word)[word > 0].mean() < 0.05:
            out.add(name)
    return out


# ---------------------------------------------------------------- the story of one replay
A, B, C, D, E = (0.5, 0.375), (1.0, 1.125), (1.5, 1.125), (2.0, 1.125), (2.5, 0.375)


def flight(t0, way, seconds=0.5, speed=0.05):
    """A position that moves along `way` once, and the time in the recording that goes with it. Very slow: software
    rendering has one to four pictures per second, and over 0.1 s of the recording the receiver draws no line."""
    def share(now):
        return min(max((now - t0) * speed / seconds, 0.0), 1.0) * (len(way) - 1)

    def at(now):
        i = min(int(share(now)), len(way) - 2)
        return tuple(np.add(way[i], np.subtract(way[i + 1], way[i]) * (share(now) - i)))
    return {"xy": at, "t_s": lambda now: min((now - t0) * speed, seconds)}


@pytest.fixture(scope="module")
def story(tmp_path_factory):
    run = Run(tmp_path_factory.mktemp("story"))
    talker = Talker(run.port, seen=False)
    used = project_uses()
    run.ask("app.about", "about")
    for kind in used:
        run.ask("node.kinds", kind, kind=kind)
    run.ask("project.info", "project")
    for name in WORDS:
        run.picture(f"word_{name}", f"/word_{name}")
    run.wait(1)
    run.picture("01_nobody_yet")
    run.ask("node.list", "problems before", problems=True)
    run.do(talker.start, 1.5)
    run.picture("02_no_ball_yet")
    run.do(lambda: talker.say(xy=A, seen=True), 1)
    run.picture("03_valid")
    run.ask("net.status", "net")
    run.ask("node.list", "problems", problems=True)
    run.do(lambda: talker.say(**flight(time.monotonic(), [A, B])), 12)
    run.picture("04_moved")
    run.do(lambda: talker.say(xy=None, t_s=0.5), 1.5)
    run.picture("05_gap")
    run.do(lambda: talker.say(run=2, **flight(time.monotonic(), [C, D])), 12)
    run.picture("06_after_the_gap")
    run.do(lambda: talker.say(xy=D, t_s=0.5, playing=False), 1.5)
    run.picture("07_paused")
    run.do(lambda: talker.say(xy=(4.0, 1.0), playing=True), 1.5)
    run.picture("08_outside")
    run.do(lambda: talker.say(xy=E, t_s=0.0, epoch=2, synthetic=True), 1.5)
    run.picture("09_reset")
    run.do(lambda: talker.say(dark=True), 1.5)
    run.picture("10_dark")
    run.do(lambda: talker.say(dark=False, synthetic=False, video=True, velocity=(-2.0, 1.0)), 1.5)
    run.ask("node.set", path="/diagram", params={"arrow_s": 0.25})
    run.wait(1.5)
    run.picture("11_arrow")
    run.do(lambda: talker.say(velocity=None), 1.5)
    run.picture("12_no_speed")
    run.do(talker.die, 3)
    run.picture("13_killed")
    run.ask("output.list", "outputs")
    run.ask("chan.read", "channels", path="/packets")
    run.ask("node.list", "problems at the end", problems=True)
    run.go()
    return run


def seen(run, name):
    """(words, where the ring is, whether the frame is there, pixels of the path) of a picture."""
    img = run.image(name)
    return words(run, img), cursor(img), framed(img), path_pixels(img)


def near(at, xy) -> bool:
    return at is not None and np.abs(at - px(xy)).max() < 1.5


def test_the_project_loads_whole_and_opens_no_display(story):
    p = story.replies["project"]
    assert not p["broken"] and not p["left_out"], p
    log = [line for line in story.log.read_text(errors="replace").splitlines() if "Software rasterizer" not in line]
    assert not [line for line in log if re.search("WARN|ERROR|panic", line)], log
    outputs = {o["path"]: (o["active"], o["display"], o["has_input"]) for o in story.replies["outputs"]["projectors"]}
    assert outputs == {"/preview": (True, "", True), "/projector": (False, "", True)}


def test_before_anybody_sends_it_says_so_and_only_that(story):
    assert seen(story, "01_nobody_yet") == ({"waiting"}, None, False, 0)


def test_the_packets_come_in_whole_and_no_node_has_a_problem(story):
    link, = story.replies["net"]["links"]
    assert link["open"] and link["local"] == f"127.0.0.1:{story.port}" and link["bytes_in"] > 5000, link
    assert not link["error"] and not link["refused"], link
    before, during, end = ({n["path"]: n.get("error") or n["warning"] for n in story.replies[k]["nodes"]}
                           for k in ("problems before", "problems", "problems at the end"))
    assert "nothing received yet" in before["/packets"]
    assert end == {"/preview": "this process opens no output windows (headless)"}
    # what is unknown is not sent, so it is missed until it is known for the first time; here that is only the speed
    assert end.items() <= during.items() and set(during) == {"/preview", "/receiver"}
    assert re.findall(r"`([\w.]+)`: /packets has no channel", during["/receiver"]) == ["speed.0", "speed.1"]


def test_before_the_first_measurement_it_does_not_say_that_one_was_lost(story):
    assert seen(story, "02_no_ball_yet") == ({"diagram", "not_yet"}, None, True, 0)


def test_a_measured_position_is_where_it_must_be(story):
    word, at, frame, path = seen(story, "03_valid")
    assert word == {"diagram"} and near(at, A) and frame and path == 0


def test_a_moved_position_leaves_its_path(story):
    word, at, frame, path = seen(story, "04_moved")
    img = story.image("04_moved")
    assert word == {"diagram"} and near(at, B) and frame and path > 1000
    assert all(on_path(img, np.add(A, np.subtract(B, A) * share)) for share in (0.1, 0.3, 0.5, 0.7))


def test_in_a_gap_there_is_no_ball_but_the_path_stays(story):
    word, at, frame, path = seen(story, "05_gap")
    assert word == {"diagram", "lost"} and at is None and frame and path > 1000


def test_no_line_crosses_the_gap(story):
    word, at, _, _ = seen(story, "06_after_the_gap")
    img = story.image("06_after_the_gap")
    assert word == {"diagram"} and near(at, D) and on_path(img, (0.75, 0.75)) and on_path(img, (1.75, 1.125))
    middle = px(B)[0] + 12, px(C)[0] - 12                                  # between the round ends of the two lines
    assert path_pixels(img[:, int(middle[0]):int(middle[1])]) == 0


def test_a_pause_keeps_the_ball_and_the_path(story):
    word, at, frame, path = seen(story, "07_paused")
    assert word == {"diagram", "paused"} and near(at, D) and frame
    assert path == path_pixels(story.image("06_after_the_gap"))


def test_a_ball_outside_the_diagram_is_not_drawn_at_its_edge(story):
    word, at, _, path = seen(story, "08_outside")
    assert word == {"diagram", "outside"} and at is None and path > 1000


def test_after_a_reset_nothing_old_is_left_and_calculated_data_is_called_so(story):
    word, at, _, path = seen(story, "09_reset")
    assert word == {"diagram", "synthetic"} and near(at, E) and path == 0


def test_dark_is_dark(story):
    assert story.image("10_dark").max() == 0


def test_the_arrow_needs_a_valid_speed(story):
    tip = px(np.add(E, np.multiply((-2.0, 1.0), 0.25))).astype(int)
    with_arrow, without = (story.image(n)[tip[1] - 1:tip[1] + 2, tip[0] - 1:tip[0] + 2] for n in ("11_arrow", "12_no_speed"))
    assert like(with_arrow, CURSOR).all() and without.max() == 0


def test_a_film_is_called_a_film(story):
    word, at, _, _ = seen(story, "12_no_speed")
    assert word == {"diagram", "video"} and near(at, E)
    top = WORDS["video"][1]                               # and above that word nothing is different from calculated data
    np.testing.assert_array_equal(story.image("12_no_speed")[:top], story.image("09_reset")[:top])


def test_a_killed_sender_leaves_no_ball_although_its_last_packet_still_says_valid(story):
    channels = {c["name"]: c["value"] for c in story.replies["channels"]["channels"]}
    assert channels["valid"] == 1 and channels["end"] == 0
    assert seen(story, "13_killed") == ({"waiting"}, None, False, 0)


# ---------------------------------------------------------------- which packets count, and for how long
LAST = udp.COUNT - 1
STEPS = [                        # packets (session, seq, u, more), one after another; the u that must be believed then
    ("the first packet only says where the count stands", [(5, 10, 0.1)], None),
    ("the second one counts", [(5, 11, 0.25)], 0.25),
    ("the same one again does not", [(5, 11, 0.9)], 0.25),
    ("late ones do not", [(5, 9, 0.9), (5, 10, 0.9)], 0.25),
    ("an older session does not while this one sends", [(4, 100, 0.9), (4, 101, 0.9)], 0.25),
    ("one packet of a later session does not", [(6, 1, 0.9)], 0.25),
    ("its second one takes over", [(6, 2, 0.5)], 0.5),
    ("and the session before is too old now", [(5, 12, 0.9), (5, 13, 0.9)], 0.5),
    ("another version of the format does not count", [(6, 3, 0.9, {"v": 2}), (6, 4, 0.9, {"v": 2})], 0.5),
    ("the count goes on at 0 after its end", [(7, LAST - 1, 0.6), (7, LAST, 0.6), (7, 0, 0.75)], 0.75),
    ("and what was before it is late", [(7, LAST, 0.9)], 0.75),
    ("after the goodbye there is nothing", [(7, 1, 0.9, {"end": 1, "valid": 0})], None),
    ("late packets do not bring it back", [(7, 0, 0.9), (6, 9, 0.9)], None),
    ("somebody else who really sends is shown", [(LAST, 7, 0.3), (LAST, 8, 0.375)], 0.375),
    ("session 0 comes after the last one", [(0, 1, 0.6), (0, 2, 0.625)], 0.625),
    ("a reset of the node believes no packet that was there before", "reset", None),
    ("nor the same one again", [(0, 2, 0.9)], None),
    ("but the next one", [(0, 3, 0.125)], 0.125)]
LINES = [                        # where the line to the position starts, and the seq of the packet that began the history
    ("two positions of one run are joined", [(0, 4, 0.25, {"t_s": 1.0625})], 0.125, 3),
    ("another run is not joined, although no packet told of the gap", [(0, 5, 0.375, {"t_s": 1.125, "run": 2})], 0.375, 3),
    ("another epoch is another history, although its packet with `reset` got lost",
     [(0, 6, 0.5, {"t_s": 1.1875, "run": 2, "epoch": 2})], 0.5, 6)]
SENDER = ("import sys, time\nfrom livewall.replay.udp import Sender\ns = Sender(int(sys.argv[1]))\n"
          "while True:\n    s.show(t_s=1.0, playing=False, xy=(1, 1), rect=(0, 0, 3, 1.5), run=1)\n    time.sleep(1 / 60)")
HOLD_S = float(re.search(r"hold float = ([\d.]+)", (HERE / "project" / "receiver.wgsl").read_text(encoding="utf-8"))[1])
FRAME_S = 1 / 60


@pytest.fixture(scope="module")
def quick(tmp_path_factory):
    """With a small picture and after Penumbra has compiled its own shaders, software rendering makes 60 pictures per
    second too. PENUMBRA_WARM_S is the time for those shaders."""
    run = Run(tmp_path_factory.mktemp("quick"))
    run.ask("node.set", path="/diagram", params={"width": 192, "height": 108})
    run.ask("node.set", path="/receiver", params={"hold": 60.0})                                   # not about time yet
    watch(run)
    run.wait(float(os.environ.get("PENUMBRA_WARM_S", 60)))
    for i, (_, packets, *_) in enumerate(STEPS + LINES):
        if packets == "reset":
            run.ask("node.reset", paths=["/remembered"])
            run.wait(0.5)
        else:
            def send(packets=packets):
                raw(run.port, *(udp.packet(session=s, seq=q, epoch=1, run=1, t_s=1.0, playing=True, rect=RECT,
                                           xy=(3.0 * u, 0.75)) | dict(*more) for s, q, u, *more in packets))
            run.do(send, 0.1 * len(packets) + 0.5)
        run.ask("chan.read", i, path="/look")

    run.ask("node.set", path="/receiver", params={"hold": HOLD_S})
    run.wait(1)
    victim = []

    def start():
        victim.append(subprocess.Popen([sys.executable, "-c", SENDER, str(run.port)], cwd=HERE.parents[1]))
    run.do(start, 5)
    run.do(lambda: (victim[-1].kill(), victim[-1].wait()), 1)                   # by the system, while it sends
    run.ask("chan.read", "killed", path="/watch", samples=True)
    run.ask("chan.read", "channels", path="/packets")
    run.do(start, 3)                                                            # and a new one after it
    run.ask("chan.read", "new", path="/look")
    run.do(lambda: (victim[-1].kill(), victim[-1].wait()), 1)
    talker = Talker(run.port, xy=A, playing=False)
    run.do(talker.start, 3)
    run.do(lambda: (talker.die(), talker.sender.close()), 1)
    run.ask("chan.read", "ended", path="/watch", samples=True)
    run.ask("cook.meter", "meter")
    last = Talker(run.port, xy=B)
    run.do(last.start, 1)
    run.ask("chan.read", "before the stop", path="/look")
    run.ask("cook.play", playing=False)                                         # the show clock stands still
    run.wait(5)
    run.ask("chan.read", "stopped", path="/look")
    run.ask("cook.play", playing=True)
    run.wait(1)
    run.ask("chan.read", "goes on", path="/look")
    run.go()
    last.die()
    return run


def watch(run):
    """Nodes that write down what the receiver believes, 60 times a second of the show clock."""
    run.ask("node.create", path="/look", kind="chan.from_tex", params={
        "layout": "texels", "names": "- - - - - - - - - - - - u v_down from_u - live valid - - - - - - - - - first"})
    run.ask("node.create", path="/both", kind="chan.merge")
    run.ask("node.create", path="/count", kind="chan.select", params={"channels": "seq end"})
    run.ask("node.create", path="/watch", kind="chan.trail", params={"length": 5.0, "rate": 60.0})
    for a, b in (("/receiver", "/look"), ("/packets", "/count"), ("/look", "/both"), ("/count", "/both"), ("/both", "/watch")):
        run.ask("node.connect", **{"from": a, "to": b})


def channels(reply) -> dict:
    return {c["name"]: c["value"] for c in reply["channels"]}


def test_only_new_packets_of_one_session_count(quick):
    for i, (what, _, u) in enumerate(STEPS):
        got = channels(quick.replies[i])
        assert (got["u"] if got["live"] else None) == u and got["valid"] == got["live"], (what, got)


def test_another_run_or_epoch_is_never_joined_also_if_the_packets_between_got_lost(quick):
    for i, (what, _, start, first) in enumerate(LINES, len(STEPS)):
        got = channels(quick.replies[i])
        assert (got["live"], got["from_u"], got["first"]) == (1, start, first), (what, got)


def seconds_to_empty(run, tag):
    """From the last packet that Penumbra got to the first picture without a ball; and how many pictures were live before
    without a break."""
    record = {c["name"]: np.array(c["samples"]) for c in run.replies[tag]["channels"]}
    last = np.flatnonzero(np.diff(record["seq"]))[-1] + 1
    empty = np.flatnonzero(record["live"] > 0)[-1] + 1
    live = np.flatnonzero(record["live"][:empty] == 0)
    return (empty - last) * FRAME_S, empty - (live[-1] + 1 if len(live) else 0)


def test_silence_empties_the_picture_in_time_and_a_pause_does_not(quick):
    """The killed one was a paused replay. Nobody said goodbye, and its last packet still says valid."""
    said = channels(quick.replies["channels"])
    assert (said["valid"], said["playing"], said["end"], said["reset"]) == (1, 0, 0, 0)
    after, live = seconds_to_empty(quick, "killed")
    print(f"empty {after * 1000:.0f} ms after the last packet; median picture {quick.replies['meter']['median_ms']:.1f} ms")
    assert live > 2 / FRAME_S, "a paused sender lost its picture"
    assert HOLD_S - FRAME_S <= after <= 0.25


def test_a_goodbye_empties_it_at_once(quick):
    after, live = seconds_to_empty(quick, "ended")
    assert live > 1 / FRAME_S and after <= 2 * FRAME_S


def test_with_a_stopped_show_clock_the_picture_is_empty_although_somebody_sends(quick):
    """The age of the last packet is measured with that clock. So a ball would stand there for ever if the sender stopped."""
    live = [channels(quick.replies[k])["live"] for k in ("before the stop", "stopped", "goes on")]
    assert live == [1, 0, 1]


def test_a_new_sender_is_shown_after_a_killed_one(quick):
    got = channels(quick.replies["new"])
    assert got["live"] == got["valid"] == 1 and got["u"] == pytest.approx(1 / 3, abs=1e-3)


def test_a_line_from_before_is_gone_also_if_the_picture_was_off_when_the_history_ended(tmp_path):
    """The receiver goes on then, because something else asks for it: here a second window, in the editor a look at it."""
    run = Run(tmp_path)
    watch(run)
    run.ask("node.create", path="/other", kind="out.projector", params={"window": True})
    run.ask("node.connect", **{"from": "/receiver", "to": "/other"})
    run.ask("cook.thumbnails", mode="never")
    one, two = Talker(run.port, xy=A), Talker(run.port, xy=D)

    def unseen(name, *acts):
        run.ask("node.set", path="/preview", params={"active": False})
        run.wait(1)
        for act in acts:
            run.do(act, 4)
        run.ask("chan.read", name, path="/look")
        run.ask("node.set", path="/preview", params={"active": True})
        run.wait(2)
        run.picture(name)
    run.do(one.start, 2)
    run.do(lambda: one.say(**flight(time.monotonic(), [A, B])), 12)
    run.picture("one throw")
    unseen("the next one", lambda: (one.die(), one.sender.close()), two.start)
    run.do(lambda: two.say(**flight(time.monotonic(), [D, E])), 12)
    run.picture("its line")
    unseen("again", lambda: two.say(xy=C, t_s=0.0, epoch=2))
    run.go()
    two.die()
    assert path_pixels(run.image("one throw")) > 1000 < path_pixels(run.image("its line"))
    for name, xy in ("the next one", D), ("again", C):
        img = run.image(name)
        assert channels(run.replies[name])["live"] == 1 and near(cursor(img), xy)
        assert path_pixels(img) == 0, f"{name}: a line of the history before"


def test_a_port_that_another_program_has_is_an_error_and_no_picture(tmp_path):
    run = Run(tmp_path)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as other:
        other.bind(("127.0.0.1", run.port))
        run.picture("word_waiting", "/word_waiting")
        run.wait(1)
        run.ask("net.status", "net")
        run.ask("node.list", "problems", problems=True)
        run.picture("port_in_use")
        run.go()
    link, = run.replies["net"]["links"]
    assert not link["open"] and link["error"]
    assert "/packets" in {n["path"] for n in run.replies["problems"]["nodes"]}
    assert cursor(run.image("port_in_use")) is None and not framed(run.image("port_in_use"))


# ---------------------------------------------------------------- this version of Penumbra
def project_uses() -> dict:
    """{kind of node: names of the params the project sets or binds}"""
    text = (HERE / "project" / "project.ron").read_text(encoding="utf-8")
    used = {}
    for kind, params in re.findall(r'\(kind: "([\w.]+)"(?:, params: \{(.*?)\}(?:, |\)))?', text):
        names = re.findall(r'"(\w+)": ', re.sub(r'"text": "(?:[^"\\]|\\.)*"', '"text": 0', params))
        used.setdefault(kind, set()).update(names)
    return used


def test_this_version_has_the_nodes_and_params_that_the_project_uses(story):
    print("Penumbra", *(story.replies["about"][k] for k in ("version", "commit")))
    used = project_uses()
    assert len(used) == 7 and "transport" in used["chan.data_in"]
    for kind, params in used.items():
        have = {p["name"] for p in story.replies[kind]["kinds"][0]["params"]}
        assert params <= have, f"{kind} has no {params - have}"
