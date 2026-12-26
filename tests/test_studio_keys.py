"""The dark wall and the way out while the program has something else to do. A clock that is set by hand; the picture that is
handed over is looked at, not a flag. Real scenes make their questions here, and one that takes 500 ms on purpose."""
import pickle
import threading
import time
from collections import deque
from types import GeneratorType

import numpy as np
import pytest

from livewall.__main__ import main as livewall
from livewall.studio import app, cli, scenes
from livewall.studio.contract import CAMERA, SCRIPT, Hand, Observation, Option, Question
from livewall.studio.engine import DT, EXPLAIN, EXPLORE, PREDICT, Look, Session
from livewall.studio.inputs import camera
from livewall.studio.inputs.mouse import Mouse
from livewall.studio.reach import Reach
from livewall.studio.render_cpu import CPU
from livewall.studio.scenes import ORDER, make
from livewall.studio.scenes.base import Scene

ASKED = Question("Hỏi?", (Option("a", (.5, .5), "circle"), Option("b", (1, .5), "square")), 1, None, "Vì vậy.", {"n": 50}, "")


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


class Windows:
    """What it was given and when. Hands over a picture in 10 ms. The wall can be pulled out and put in again."""
    name, size, hertz, wall_box, why, gone = "test", (1240, 680), 60.0, (0, 0, 1280, 720), "", False

    def __init__(self, clock):
        self.clock, self.keys, self.shown, self.log = clock, [], [], []
        self.wall, self.lost_wall = True, False
        self.draw = CPU((160, 90), 1.0, False)

    def poll(self):
        out, self.keys = self.keys, []
        return out, None, []

    def present(self, frame, image, box, sheet=None):
        self.draw.draw(frame)
        self.clock.now += .010
        self.shown.append((self.clock.now, int(self.draw.read().max())))         # the brightest spot of the wall

    def open_wall(self):
        self.wall, self.lost_wall = True, False
        return True

    def pull(self):
        self.wall, self.lost_wall = False, True

    def set_tier(self, tier):
        pass

    def close(self):
        self.log.append("wall closed")


class Slow(Scene):
    """Its question takes 50 pieces of 10 ms, and it notes when each of them was made."""
    key, invite, pages, made, total = "slow", "Đưa tay", 1, None, 50

    def reset(self):
        self.lesson, self.steps = None, 0

    def step(self, c):
        self.steps += 1

    def asking(self):
        for _ in range(self.total):
            self.clock.now += .010
            self.made.append(self.clock.now)
            yield
        self.lesson = "there"
        return ASKED

    def explain(self, page):
        return "Vì vậy"

    def explain_step(self, c):
        pass

    def resume(self):
        self.lesson = None

    def draw(self, f, part=1.0):
        f.disc((.5, .5), .2, (1, 1, 1))

    def draw_question(self, f):
        pass

    def draw_page(self, f, page, t):
        pass


class Program:
    def __init__(self, scene=None, source=None, **how):
        self.clock = Clock()
        self.windows = Windows(self.clock)
        self.session = Session("field", 1, Look(.17))
        self.session.timer = self.clock
        if scene:
            scene.clock, scene.made = self.clock, []
            self.session.scene = scene
        self.studio = app.Studio(self.session, source or Mouse(), self.windows, setup=False, clock=self.clock, **how)
        self.turn(), self.turn()

    def turn(self, *keys, dt=.006):
        self.clock.now += dt
        self.windows.keys += keys
        self.studio.turn(self.clock.now, dt + .010)
        return self.windows.shown[-1][1]

    def wait(self, seconds, *keys, dt=.02):
        """Pictures, and in each of them these keys. The brightest spot of each."""
        end = self.clock.now + seconds
        out = []
        while self.clock.now < end:
            out.append(self.turn(*keys, dt=dt))
        return out

    def until(self, state, most=200):
        for n in range(most):
            if self.session.state == state and self.session.asking is None:
                return n
            self.turn()
        raise AssertionError(f"still {self.session.state} after {most} pictures")


# ------------------------------------------------ dark, while a question of 500 ms is made
def test_the_wall_is_dark_in_the_first_picture_after_b_while_a_question_is_made():
    p = Program(Slow())
    assert p.turn("e") > 50 and p.session.asking is not None and p.session.state == EXPLORE
    p.turn()
    pieces = len(p.session.scene.made)
    assert 2 < pieces < 12
    struck = p.clock.now + .006
    assert p.turn("b") == 0
    assert len(p.session.scene.made) == pieces, "nothing of the question was made between the key and the dark picture"
    assert p.windows.shown[-1][0] - struck == pytest.approx(.010)
    (since, most), = p.studio.pace.run.darks
    assert since == pytest.approx(.010) and .010 < most < .080
    n = p.studio.pace.run.numbers()
    assert (n["key to dark picture"]["max"], n["key to dark picture, at most"]["max"]) == (round(1000 * since, 1), round(1000 * most, 1))
    first = len(p.windows.shown)
    p.until(PREDICT)                                          # it is finished behind the dark wall, and does not light it
    p.turn("s"), p.turn()
    p.wait(.5)
    assert p.session.state == EXPLAIN and {v for _, v in p.windows.shown[first:]} == {0}
    assert p.turn("b") > 50 and p.session.state == EXPLAIN


@pytest.mark.parametrize("keys", ["eb", "be", "ebb", "bebeb", "rebs2b"])
def test_keys_of_one_picture_dark_comes_first_and_the_rest_after_it(keys):
    p = Program(Slow())
    assert p.turn(*keys) == 0 and not p.session.scene.made, "the question was begun before the wall was dark"
    if "2" not in keys:
        assert p.turn() == 0 and p.session.asking is not None and p.session.scene.made
    else:
        assert p.turn() == 0 and p.session.key == "waves" and p.session.asking is None
    for _ in range(80):
        assert p.turn() == 0


@pytest.mark.parametrize("keys", ["eq", "qe", "ebq", "2qe", "e\x1b"])
def test_the_way_out_comes_before_everything(keys):
    p = Program(Slow())
    shown = len(p.windows.shown)
    p.windows.keys += keys
    p.studio.turn(p.clock.now, .02)
    assert p.studio.done and not p.session.scene.made and p.session.key == "field" and len(p.windows.shown) == shown


def test_q_while_a_question_is_made_waits_for_one_picture_and_not_for_the_question():
    p = Program(Slow())
    p.turn("e"), p.turn()
    made = len(p.session.scene.made)
    p.windows.keys.append("q")
    p.studio.turn(p.clock.now, .02)
    assert p.studio.done and len(p.session.scene.made) == made and p.session.scene.lesson is None


def test_a_piece_is_as_long_as_it_is_but_the_next_one_waits():
    """The patience of 25 ms ends between two pieces: with pieces of 10 ms no picture gives more than 30 ms to the question,
    but the one with the key itself, that begins it and goes on once."""
    p = Program(Slow())
    counts = []
    p.turn("e")
    while p.session.asking is not None:
        before = len(p.session.scene.made)
        p.turn()
        counts.append(len(p.session.scene.made) - before)
    assert max(counts) == 3 and sum(counts) >= 44 and p.session.state == PREDICT and p.session.question is ASKED


# ------------------------------------------------ B again and again
def test_a_key_that_is_held_down_does_not_light_the_wall():
    """Windows: again after 250 to 1000 ms, then 30 times a second. OpenCV hands all of them on."""
    for wait in (.25, .5, 1.0):
        p = Program()
        assert p.turn("b") == 0
        t = p.clock.now
        while p.clock.now < t + wait - .02:
            assert p.turn() == 0
        for _ in range(100):
            assert p.turn("b", dt=.023) == 0
        assert "B lần nữa" in p.session.said
        assert set(p.wait(.3)) == {0} and p.turn("b") > 0, "let go and struck once more: light"
        assert p.turn("b") == 0, "and dark again at once, whenever that is"


@pytest.mark.parametrize("picture", [.05, .19, .25, .6, 1.5])
@pytest.mark.parametrize("first", [.25, .5, 1.0])
def test_a_key_that_is_held_down_does_not_light_the_wall_of_a_slow_computer(picture, first):
    """The repeats of a long picture come together at its end; the first ones may just have missed the look before."""
    p = Program()
    assert p.turn("b") == 0
    struck, last = p.clock.now, p.clock.now
    for _ in range(12):
        p.clock.now += picture - .016
        now = p.clock.now + .006
        repeats = sum(last < struck + first + k / 30 <= now for k in range(1000))
        last = now
        assert p.turn(*"b" * min(repeats, 8)) == 0
    assert set(p.wait(1.2)) == {0}
    assert p.turn("b") > 0


def test_many_b_in_one_picture_count_once():
    p = Program()
    assert p.turn(*"bbbb") == 0 and set(p.wait(2)) == {0}
    assert p.turn(*"bb") > 0


def test_what_waits_behind_a_dark_wall_is_not_without_end():
    p = Program(Slow())
    p.turn(*("h" * 300), "b")
    assert len(p.studio._later) == app.WAITING
    p.turn()
    assert not p.studio._later


# ------------------------------------------------ what happens meanwhile does not light it
class Cam:
    kind, name, what, mirror, shape, alive = CAMERA, "Camera", "hands", False, 16 / 9, False

    def __init__(self, reason=None, lost=False):
        self.out, self.reason, self.lost, self.reach, self.quiet = None, reason, lost, Reach(), 0.0

    def poll(self, now):
        return self.out

    def slow(self):
        return None

    def silent(self, now):
        return self.quiet

    def picture(self):
        return None

    def stop(self):
        pass

    close = stop


def test_the_dark_wall_outlasts_the_camera_the_cable_and_a_new_start_of_both():
    cams = []

    def reopen(what):
        if len(cams) == 0:
            cams.append(None)
            raise camera.Unavailable("Chưa có model")
        cams.append(Cam())
        return cams[-1]
    first = Cam()
    p = Program(Slow(), first, reopen=reopen)
    first.out = Observation(1, p.clock.now, p.clock.now, CAMERA, (Hand(1, (.4, .4)),))
    p.turn("e")
    assert p.turn("b") == 0
    first.quiet = 5.0                                         # the detector says nothing any more
    assert p.turn() == 0 and "không trả lời" in p.studio._view.trouble
    first.lost, first.reason = True, "Mất camera"
    assert p.turn() == 0
    assert p.turn("o") == p.turn() == 0 and "Chưa có model" in p.studio._view.trouble, "it cannot be opened"
    assert p.turn("o") == p.turn() == 0 and p.studio.source is cams[1]
    p.windows.pull()
    assert p.turn() == 0
    assert p.turn("w") == p.turn() == 0 and p.windows.wall
    p.until(PREDICT)
    assert p.turn("r") == p.turn("3") == p.turn("u") == p.turn() == 0 and p.session.key == "light"
    assert set(p.wait(1.2)) == {0} and p.turn("b") > 0


def test_a_question_that_was_begun_is_gone_after_a_reset_another_scene_or_the_end():
    for key, name in ("r", "slow"), ("2", "waves"):
        scene = Slow()
        p = Program(scene)
        p.turn("e"), p.turn()
        assert p.session.asking is not None
        p.turn(key)
        made = len(scene.made)
        for _ in range(100):
            p.turn()
        assert p.session.state == EXPLORE and p.session.question is None and p.session.scene.key == name
        assert len(scene.made) == made and scene.lesson is None, "nobody works on it any more, and nothing of it is there"


def test_while_it_is_made_the_scene_stands_still_and_only_some_keys_are_listened_to():
    p = Program(Slow())
    p.turn("e")
    steps, time_ = p.session.scene.steps, p.session.time
    p.turn("e"), p.turn("p"), p.turn("c")
    assert "Đang chuẩn bị câu hỏi" in p.session.said and not p.session.pinch
    made = len(p.session.scene.made)
    p.turn(" ")
    paused = len(p.session.scene.made)
    p.turn(), p.turn()
    assert len(p.session.scene.made) == paused <= made + 3, "a pause is a pause"
    assert (p.session.scene.steps, p.session.time) == (steps, time_)
    p.turn(" ")
    p.until(PREDICT)
    assert p.session.scene.steps == steps


@pytest.mark.parametrize("ends", ["the question", "r", "2"])
def test_a_look_that_is_chosen_while_a_question_is_made_waits_for_it_or_goes_with_it(ends):
    """`calm` and the quality change what the question is made from. L while it is made, and then: it is there, a reset, another
    scene."""
    p = Program(Slow())
    p.turn("e"), p.turn("l")
    assert p.session.look.calm and not p.session.scene.calm and p.session.asking is not None
    if ends == "the question":
        p.until(PREDICT)
    else:
        p.turn(ends)
    p.turn()
    assert p.session.scene.calm and p.session.look.calm


def test_the_quality_does_not_change_while_a_question_is_made():
    """Its pictures are slow because of the question, and the scene must not change under it."""
    p = Program(Slow())
    asked = []
    p.studio.governor.picture = lambda elapsed: asked.append(p.session.asking) and False
    p.turn(), p.turn("e")
    p.until(PREDICT)
    assert asked and set(asked) == {None}


def test_a_trace_stops_at_the_step_that_asks():
    """A picture is several steps. Those after the key would move the scene that the question is made from."""
    clock, at = Clock(), 10 * DT

    class Trace:
        kind = SCRIPT

        def poll(self, now):
            return None

        def cues(self, now):
            return ("next",) if abs(now - at) < DT / 2 else ()
    s = Session("field", 1, Look(.17))
    s.timer, s.patience = clock, .025
    s.scene = Slow()
    s.scene.clock, s.scene.made = clock, []
    for _ in range(5):
        s.advance(Trace(), 4 * DT, clock.now)
    assert s.asking is not None and s.scene.steps == 10 and s.time == pytest.approx(at)


def test_a_hand_that_goes_while_a_question_is_made_is_not_counted_in_its_pictures():
    p = Program(Slow(), Cam())
    p.studio.source.out = Observation(1, p.clock.now, p.clock.now, CAMERA, (Hand(1, (.4, .4)),))
    p.turn(), p.turn("e")
    assert p.session.asking is not None and p.studio.pace.run.seen[-1] == 1
    p.studio.source.out = Observation(2, p.clock.now, p.clock.now, CAMERA, ())
    p.turn()
    assert p.session.asking is not None and p.studio.pace.run.seen[-1] == 0


# ------------------------------------------------ the real questions
def played(key, seed, seconds):
    s = Session(key, seed, Look(.17))
    src = s.scene.rehearsal()
    src.waiting = []
    for _ in range(round(30 * seconds)):
        s.advance(src, 1 / 30, 0.0)
    return s, src


def plain(v):
    if isinstance(v, GeneratorType):
        return "a run"
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, deque)):
        return [plain(x) for x in v]
    if isinstance(v, np.random.Generator):
        return plain(v.bit_generator.state)
    if hasattr(v, "__dict__") and not callable(v):
        return type(v).__name__, plain(vars(v))
    if hasattr(v, "__slots__") and not isinstance(v, np.generic):
        return type(v).__name__, [plain(getattr(v, k)) for k in v.__slots__]
    return (str(v.dtype), v.shape, v.tobytes()) if isinstance(v, (np.ndarray, np.generic)) else v


def state(scene):
    """Everything the scene is made of, to the last bit."""
    return pickle.dumps(plain(scene))


@pytest.mark.parametrize("key", ORDER)
def test_a_question_in_pieces_is_the_question_at_once_and_touches_nothing_before_it_is_there(key):
    whole, src = played(key, 5, 3)
    whole.do("next")
    parts, again = played(key, 5, 3)
    before = state(parts.scene)
    parts.patience = 0.0                                      # one piece in every picture
    parts.do("next")
    n = 1
    while parts.asking is not None:
        assert state(parts.scene) == before, f"piece {n} has changed the scene"
        parts.advance(again, 1 / 30, 0.0)
        n += 1
    assert state(parts.question) == state(whole.question) and parts.state == whole.state == PREDICT
    assert state(parts.scene) == state(whole.scene)
    for s, trace in (whole, src), (parts, again):
        s.do("skip")
        for _ in range(20):
            s.advance(trace, 1 / 30, 0.0)
    assert state(parts.scene) == state(whole.scene) and parts.text == whole.text
    assert n > {"shoal": 200, "waves": 200, "garden": 6}.get(key, 0)


@pytest.mark.parametrize("key", ("shoal", "waves", "garden"))
def test_no_piece_is_much_of_the_whole(key):
    """The longest time that nobody looks at the keys for is a picture, the patience and one piece. How many ms a piece takes is
    measured by `studio_report.py keys`, not here: a busy computer makes all of them longer, and now and then one alone. So the
    same question is made three times, and of every piece the shortest time counts."""
    runs = []
    for _ in range(3):
        s, _ = played(key, 3, 2)
        took, t = [], time.perf_counter()
        for _ in s.scene.asking():
            took.append(time.perf_counter() - t)
            t = time.perf_counter()
        runs.append([*took, time.perf_counter() - t])
    share = np.min(runs, axis=0) / np.sum(np.min(runs, axis=0))
    assert share.max() < {"shoal": .035, "waves": .08, "garden": .3}[key], "0.15 for the 9 of `garden`, 0.02 for the hundreds of the others"


def test_a_reset_of_the_school_is_the_same_school_and_does_not_wait_for_it():
    a, b = make("shoal", seed=9), make("shoal", seed=9)
    assert a.school is not b.school and (a.school.x == b.school.x).all()
    a.step(Session("shoal", 9).last_controls)
    a.reset()
    assert state(a) == state(b) and make("shoal", seed=10).school.x[0, 0] != a.school.x[0, 0]


# ------------------------------------------------ cameras behind the window, and the end of the program
def test_a_camera_is_opened_behind_the_window_and_says_there_what_is_missing(monkeypatch):
    opened, go = [], threading.Event()

    class Detect:
        def __call__(self, picture, t):
            return []

        def close(self):
            pass

    def loads(what):
        go.wait(5)
        if what == "pose":
            raise camera.Unavailable("Model toàn thân: chưa có")
        return Detect()

    class Cap:
        def read(self):
            time.sleep(.01)
            return True, np.zeros((72, 128, 3), np.uint8)

        def release(self):
            opened.append("released")
    monkeypatch.setattr(camera, "_detector", loads)
    t = time.perf_counter()
    good, bad = (camera.Camera(0, what, capture=lambda i, size: opened.append("open") or Cap()).start(later=True) for what in ("hands", "pose"))
    assert time.perf_counter() - t < .5 and not opened and good.poll(0) is None
    go.set()
    end = time.perf_counter() + 5
    while time.perf_counter() < end and not (bad.lost and good.poll(0)):
        time.sleep(.01)
    assert bad.lost and bad.reason == "Model toàn thân: chưa có" and good.poll(0).valid
    assert opened == ["open"], "the camera is not touched when the model is missing"
    good.close(), bad.close()
    assert opened == ["open", "released"] and not good.alive and not bad.alive


def test_a_camera_that_is_let_go_while_its_model_is_loaded_is_never_opened(monkeypatch):
    go, opened = threading.Event(), []
    monkeypatch.setattr(camera, "_detector", lambda what: go.wait(5))
    c = camera.Camera(0, "hands", capture=lambda i, size: opened.append(1)).start(later=True)
    c.stop()
    go.set()
    c.close()
    assert not c.alive and not opened


def test_the_wall_is_closed_before_anything_is_cleaned_up(monkeypatch):
    clock, log = Clock(), []
    windows = Windows(clock)
    windows.log = log
    windows.poll = lambda: (["q"], None, [])
    monkeypatch.setattr(cli, "_open", lambda a, box: windows)
    monkeypatch.setattr(app.Studio, "close", lambda self: log.append("cameras"))
    with pytest.raises(SystemExit) as end:
        livewall(["studio", "--input", "mouse", "--scene", "field", "--seconds", "5"])
    assert end.value.code == 0
    assert log == ["wall closed", "cameras"]


def test_a_camera_that_is_wanted_again_is_opened_behind_the_window_and_every_scene_was_drawn_once_before(monkeypatch):
    """What takes long is done before the wall is covered, or not by the thread that looks at the keys."""
    log, windows = [], Windows(Clock())

    class Some(Cam):
        def __init__(self, index, what, mirror):
            super().__init__()

        def start(self, later):
            log.append("later" if later else "at once")
            return self
    pressed = iter(["o", "", "", "", "q"])
    windows.poll = lambda: ([k] if (k := next(pressed)) else [], None, [])
    monkeypatch.setattr(camera, "Camera", Some)
    monkeypatch.setattr(scenes, "warm", lambda seed: log.append("warm"))
    monkeypatch.setattr(cli, "_open", lambda a, box: log.append("window") or windows)
    monkeypatch.setattr(app.Studio, "close", lambda self: None)
    with pytest.raises(SystemExit) as end:
        livewall(["studio", "--input", "hands", "--webcam", "0", "--scene", "field", "--skip-setup"])
    assert end.value.code == 0 and log == ["at once", "warm", "window", "later"]
