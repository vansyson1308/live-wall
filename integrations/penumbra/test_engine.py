"""The project of this folder in the real Penumbra, without a window, with the real sender. Agent-owned.

    PENUMBRA=/path/to/penumbra python -m pytest -s integrations/penumbra        (PowerShell: $env:PENUMBRA = "C:\\...")

Without PENUMBRA every test here is skipped; the normal test run does not come to this folder. PENUMBRA_PICTURES keeps the
pictures, PENUMBRA_ARGS replaces the arguments (default --software: no graphics card is needed, and it is slow).

Penumbra ends with 0 also when a node failed. So every reply, `node.list` with problems, `net.status`, the log and the
pictures are checked. A picture is compared with where the position must be by the calibration of the diagram, and the words
in it with the pictures of the words.
"""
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
WORDS = {"diagram": (60, 27), "paused": (510, 27), "outside": (510, 27), "lost": (510, 27), "waiting": (260, 430),
         "synthetic": (960, 943)}                # their top left corners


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
        args = os.environ.get("PENUMBRA_ARGS", "--software").split()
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
                    elif tag:
                        self.replies[tag] = reply.get("result", reply)
                assert p.wait(60) == 0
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

    def __init__(self, port, **state):
        super().__init__(daemon=True)
        self.state = {"t_s": 0.0, "playing": True, "rect": RECT, "run": 1, "epoch": 1} | state
        self.sender, self.alive = udp.Sender(port), True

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


def flight(t0, way, seconds=0.5):
    """A position that moves along `way` once, and the time in the recording that goes with it."""
    def share(now):
        return min(max((now - t0) / seconds, 0.0), 1.0) * (len(way) - 1)

    def at(now):
        i = min(int(share(now)), len(way) - 2)
        return tuple(np.add(way[i], np.subtract(way[i + 1], way[i]) * (share(now) - i)))
    return {"xy": at, "t_s": lambda now: min(now - t0, seconds)}


@pytest.fixture(scope="module")
def story(tmp_path_factory):
    run = Run(tmp_path_factory.mktemp("story"))
    talker = Talker(run.port, xy=A)
    watch(run)
    run.ask("project.info", "project")
    for name in WORDS:
        run.picture(f"word_{name}", f"/word_{name}")
    run.wait(1)
    run.picture("01_nobody_yet")
    run.ask("node.list", "problems before", problems=True)
    run.do(talker.start, 1)
    run.picture("02_valid")
    run.ask("net.status", "net")
    run.ask("node.list", "problems", problems=True)
    run.do(lambda: talker.say(**flight(time.monotonic(), [A, B])), 1)
    run.picture("03_moved")
    run.do(lambda: talker.say(xy=None, t_s=0.5), 0.5)
    run.picture("04_gap")
    run.do(lambda: talker.say(run=2, **flight(time.monotonic(), [C, D])), 1)
    run.picture("05_after_the_gap")
    run.do(lambda: talker.say(xy=D, t_s=0.5, playing=False), 1.5)
    run.picture("06_paused")
    run.do(lambda: talker.say(xy=(4.0, 1.0), playing=True), 0.5)
    run.picture("07_outside")
    run.do(lambda: talker.say(xy=E, t_s=0.0, epoch=2, synthetic=True), 0.5)
    run.picture("08_reset")
    run.do(lambda: talker.say(dark=True), 0.5)
    run.picture("09_dark")
    run.do(lambda: talker.say(dark=False, velocity=(-2.0, 1.0)), 0.5)
    run.ask("node.set", path="/diagram", params={"arrow_s": 0.25})
    run.wait(0.3)
    run.picture("10_arrow")
    run.do(lambda: talker.say(velocity=None), 0.5)
    run.picture("11_no_speed")
    run.do(talker.die, 0.25)
    run.picture("12_killed")
    run.wait(0.5)
    run.ask("chan.read", "watch", path="/watch", samples=True)
    run.ask("chan.read", "channels", path="/packets")
    run.ask("node.list", "problems at the end", problems=True)
    run.go()
    return run


def watch(run):
    """Nodes that write down what the receiver believes, 60 times a second of the show clock."""
    run.ask("node.create", path="/look", kind="chan.from_tex", params={
        "layout": "texels", "names": "- - - - - - - - - - - - - - - - live valid"})
    run.ask("node.create", path="/both", kind="chan.merge")
    run.ask("node.create", path="/count", kind="chan.select", params={"channels": "seq end"})
    run.ask("node.create", path="/watch", kind="chan.trail", params={"length": 5.0, "rate": 60.0})
    for a, b in (("/receiver", "/look"), ("/packets", "/count"), ("/look", "/both"), ("/count", "/both"), ("/both", "/watch")):
        run.ask("node.connect", **{"from": a, "to": b})


def seen(run, name):
    """(words, where the ring is, whether the frame is there, pixels of the path) of a picture."""
    img = run.image(name)
    return words(run, img), cursor(img), framed(img), path_pixels(img)


def near(at, xy) -> bool:
    return at is not None and np.abs(at - px(xy)).max() < 1.5


def test_the_project_loads_whole_and_opens_no_display(story):
    p = story.replies["project"]
    assert not p["broken"] and not p["left_out"], p
    assert "WARN" not in (log := story.log.read_text(errors="replace")) and "ERROR" not in log, log


def test_before_anybody_sends_it_says_so_and_only_that(story):
    assert seen(story, "01_nobody_yet") == ({"waiting"}, None, False, 0)


def test_the_packets_come_in_whole_and_no_node_has_a_problem(story):
    link, = story.replies["net"]["links"]
    assert link["open"] and link["messages_in"] > 20, link
    assert story.replies["problems"]["nodes"] == [], story.replies["problems"]


def test_a_measured_position_is_where_it_must_be(story):
    word, at, frame, path = seen(story, "02_valid")
    assert word == {"diagram"} and near(at, A) and frame and path == 0


def test_a_moved_position_leaves_its_path(story):
    word, at, frame, path = seen(story, "03_moved")
    img = story.image("03_moved")
    assert word == {"diagram"} and near(at, B) and frame and path > 1000
    assert all(on_path(img, np.add(A, np.subtract(B, A) * share)) for share in (0.1, 0.3, 0.5, 0.7))


def test_in_a_gap_there_is_no_ball_but_the_path_stays(story):
    word, at, frame, path = seen(story, "04_gap")
    assert word == {"diagram", "lost"} and at is None and frame and path > 1000


def test_no_line_crosses_the_gap(story):
    word, at, _, _ = seen(story, "05_after_the_gap")
    img = story.image("05_after_the_gap")
    assert word == {"diagram"} and near(at, D) and on_path(img, (0.75, 0.75)) and on_path(img, (1.75, 1.125))
    middle = px(B)[0] + 12, px(C)[0] - 12                                  # between the round ends of the two lines
    assert path_pixels(img[:, int(middle[0]):int(middle[1])]) == 0


def test_a_pause_keeps_the_ball_and_the_path(story):
    word, at, frame, path = seen(story, "06_paused")
    assert word == {"diagram", "paused"} and near(at, D) and frame
    assert path == path_pixels(story.image("05_after_the_gap"))


def test_a_ball_outside_the_diagram_is_not_drawn_at_its_edge(story):
    word, at, _, path = seen(story, "07_outside")
    assert word == {"diagram", "outside"} and at is None and path > 1000


def test_after_a_reset_nothing_old_is_left_and_calculated_data_is_called_so(story):
    word, at, _, path = seen(story, "08_reset")
    assert word == {"diagram", "synthetic"} and near(at, E) and path == 0


def test_dark_is_dark(story):
    assert story.image("09_dark").max() == 0


def test_the_arrow_needs_a_valid_speed(story):
    tip = px(np.add(E, np.multiply((-2.0, 1.0), 0.25))).astype(int)
    with_arrow, without = (story.image(n)[tip[1] - 1:tip[1] + 2, tip[0] - 1:tip[0] + 2] for n in ("10_arrow", "11_no_speed"))
    assert like(with_arrow, CURSOR).all() and without.max() == 0


def test_a_killed_sender_leaves_no_ball_although_its_last_packet_still_says_valid(story):
    channels = {c["name"]: c["value"] for c in story.replies["channels"]["channels"]}
    assert channels["valid"] == 1 and channels["end"] == 0
    assert seen(story, "12_killed") == ({"waiting"}, None, False, 0)
