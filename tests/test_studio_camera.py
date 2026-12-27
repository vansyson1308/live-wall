"""The camera source with a fake camera and a fake detector: which way is right, what is dropped, and what happens when it dies.
Whether MediaPipe finds a hand in a picture is checked by hand with a real model, not here: docs/STUDIO.md."""
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from livewall.studio import app, models
from livewall.studio.contract import ASPECT, CAMERA, JOINTS
from livewall.studio.engine import PREDICT, Look, Session
from livewall.studio.inputs import camera
from livewall.studio.inputs.camera import Camera, Unavailable, hand_numbers
from livewall.studio.paint import Text

PICTURE = np.zeros((72, 128, 3), np.uint8)


class Shot:
    """A camera: gives `pictures` pictures, one every `every` seconds, then nothing."""

    def __init__(self, pictures=10 ** 9, every=0.004):
        self.left, self.every, self.released = pictures, every, False

    def __call__(self, index, size):
        self.index = index
        return self

    def read(self):
        time.sleep(self.every)
        self.left -= 1
        return (True, PICTURE.copy()) if self.left >= 0 else (False, None)

    def release(self):
        self.released = True


def hand(u=0.25, v=0.5, **k):
    return {**dict(palm=(u, v), tip=(u, v - 0.1), gap=0.9, size=0.2, side="left", score=0.9), **k}


def wait(true, seconds=3.0):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if true():
            return True
        time.sleep(0.005)
    return False


@pytest.fixture
def cam():
    made = []

    def make(detect, shot=None, **k):
        made.append(Camera(3, capture=shot or Shot(), detector=detect, **k))
        return made[-1].start()
    yield make
    for c in made:
        c.close()
        assert not c.alive


# ------------------------------------------------ places
def test_a_hand_on_the_right_of_the_person_is_on_the_right_of_the_wall_and_the_mirror_is_applied_once(cam):
    """The camera looks at the person: their right hand is on the left of its picture."""
    c = cam(lambda p, t: [hand(0.3)])
    assert wait(lambda: c.poll(0) and c.poll(0).hands)
    h = c.poll(0).hands[0]
    assert h.xy[0] > ASPECT / 2 and h.tip[0] > ASPECT / 2 and h.tip[1] < h.xy[1]
    d = cam(lambda p, t: [hand(0.3)], mirror=False)
    assert wait(lambda: d.poll(0) and d.poll(0).hands)
    x = d.poll(0).hands[0].xy[0]
    assert x < ASPECT / 2 and x + h.xy[0] == pytest.approx(ASPECT)


def test_a_joint_that_is_not_seen_is_missing_and_never_at_the_origin(cam):
    found = {n: (0.5, 0.5, 0.99) for n in JOINTS}
    found["left_wrist"] = (0.0, 0.0, 0.1)
    found["left_ankle"] = (0.4, 1.3, 0.99)                     # guessed below the picture
    c = cam(lambda p, t: found, what="pose")
    assert wait(lambda: c.poll(0) and c.poll(0).body)
    body = c.poll(0).body
    assert set(body.missing) == {"left_wrist", "left_ankle"} and len(body.joints) == 11
    assert len(c.poll(0).hands) == 1                           # the wrist that is seen plays the hand
    empty = cam(lambda p, t: {}, what="pose")
    assert wait(lambda: empty.poll(0))
    assert empty.poll(0).body is None and empty.poll(0).valid


def test_a_joint_does_not_come_and_go_with_every_picture(cam):
    seen = iter([0.60, 0.70, 0.60, 0.55, 0.45, 0.60])
    c, out = Camera(what="pose"), []
    for s in seen:
        _, body = c._places({"nose": (0.5, 0.5, 0.9), "left_elbow": (0.4, 0.5, s)}, camera.Tracker(), 0.0)
        c._out = camera.Observation(1, 0, 0, CAMERA, body=body)
        out.append("left_elbow" in body.joints)
    assert out == [False, True, True, True, False, False]


def test_hand_numbers_do_not_depend_on_how_far_the_hand_is():
    points = np.random.default_rng(0).uniform(0.3, 0.6, (21, 2))
    a = hand_numbers(points.tolist(), 16 / 9, "left", 0.9)
    b = hand_numbers((0.3 + (points - 0.3) / 3).tolist(), 16 / 9, "left", 0.9)
    assert a["gap"] == pytest.approx(b["gap"]) and b["size"] == pytest.approx(a["size"] / 3)
    points[camera.THUMB] = points[camera.INDEX]
    assert hand_numbers(points.tolist(), 16 / 9, None, 1)["gap"] == 0


SEEN = [                                                      # wrist, thumb tip, knuckle and tip of the index finger, three knuckles
    (True, [(455, 1038), (729, 762), (516, 772), (705, 754), (476, 780), (439, 815), (411, 865)]),  # the metres of the model said 0.09
    (True, [(332, 891), (658, 645), (411, 583), (644, 604), (383, 562), (344, 577), (308, 625)]),  # the metres of the model said 0.48
    (True, [(549, 657), (354, 454), (498, 426), (373, 415), (531, 409), (564, 413), (593, 438)]),  # the metres of the model said 0.77
    (True, [(703, 667), (425, 367), (624, 339), (458, 325), (655, 329), (686, 350), (712, 391)]),  # the metres of the model said 0.70
    (False, [(77, 684), (519, 477), (340, 402), (797, 435), (349, 490), (355, 593), (355, 699)]),
    (False, [(308, 533), (626, 402), (536, 381), (824, 376), (541, 453), (528, 526), (510, 588)]),
    (False, [(466, 711), (793, 454), (555, 439), (531, 173), (491, 456), (431, 488), (381, 525)]),
    (False, [(477, -34), (538, 450), (709, 238), (846, 754), (587, 210), (457, 179), (346, 161)]),
    (False, [(483, 889), (297, 635), (517, 676), (284, 557), (526, 738), (509, 806), (476, 865)]),
]


@pytest.mark.parametrize("pinch, seven", SEEN)
def test_a_pinch_that_the_real_model_has_seen_is_a_pinch(pinch, seven):
    """Landmarks (1/1000 of the picture's height) that the model found in photographs of the LSE fingerspelling set (Zenodo
    21351703, CC BY 4.0): the letter O, thumb on index finger, and B, G, L, M and K."""
    points = [(0.5, 0.5)] * 21
    for i, (x, y) in zip((0, 4, 5, 8, 9, 13, 17), seven):
        points[i] = x / 1000, y / 1000
    gap, t = hand_numbers(points, 1.0, "left", 0.9)["gap"], camera.Tracker()
    t.update([camera.Raw((0.5, 0.5), gap=0.9)], -1 / 30)      # a pinch begins with an open hand
    for i in range(4):
        hands = t.update([camera.Raw((0.5, 0.5), gap=gap)], i / 30)
    assert hands[0].pinch == pinch and (gap < 0.25 or gap > 0.31)


def test_a_second_look_at_the_same_picture_has_a_later_time():
    """MediaPipe refuses a time that is not after the last one, and a refusal would stop the camera (closer.py looks twice)."""
    pytest.importorskip("cv2")
    from types import SimpleNamespace as Some
    times = []

    class Model(camera._Model):
        def make(self, vision, base, mode):
            return Some(detect_for_video=lambda picture, at: times.append(at), detect=lambda picture: times.append("still"))
    mp = Some(Image=lambda image_format, data: data, ImageFormat=Some(SRGB=0))
    vision = Some(RunningMode=Some(IMAGE=1, VIDEO=2))
    look, black = Model(mp, vision, None, 2), np.zeros((9, 9, 3), np.uint8)
    for now in (5.0, 5.0, 5.0, 5.001, 5.033, 5.033, 5.1):
        look.ask(black, now)
    assert times[0] == 0 and all(b > a for a, b in zip(times, times[1:])) and times[-1] == 100
    Model(mp, vision, None, 1).ask(black, 5.0)
    assert times[-1] == "still"


def test_only_a_dark_picture_is_made_lighter():
    pytest.importorskip("cv2")
    room = np.random.default_rng(0).integers(0, 200, (72, 128, 3), np.uint8)
    assert camera._brighter(room) is room
    dark = (room // 5).astype(np.uint8)
    before = dark.copy()
    lighter = camera._brighter(dark)
    assert np.percentile(lighter, 95) > 3 * np.percentile(dark, 95) and (dark == before).all() and lighter.dtype == np.uint8
    assert camera._brighter(np.zeros((72, 128, 3), np.uint8)).max() == 0                      # the lens is covered


# ------------------------------------------------ one picture at a time
def test_a_picture_is_as_old_as_its_arrival_and_not_as_its_turn(cam):
    """It lies there while the detector is busy with the one before it. The time that it waits is part of its age."""
    arrived = []

    class Written(Shot):
        def read(self):
            ok, picture = super().read()
            if ok:
                arrived.append(time.perf_counter())
                picture[0, 0] = divmod(len(arrived), 256) + (0,)
            return ok, picture
    shown = []

    def detect(picture, now):
        shown.append((now, time.perf_counter()))
        time.sleep(0.06)
        return [hand()]
    c = cam(detect, Written(every=0.05))
    assert wait(lambda: c.poll(0) and c.poll(0).seq >= 8, 6)
    for captured, began in shown[1:8]:
        at = max(t for t in arrived if t <= captured)
        assert captured - at < 0.05, "the clock was read when it came"
    assert max(began - captured for captured, began in shown[1:8]) > 0.005, "one of them had to wait"
    o = c.poll(0)
    assert o.result - o.captured >= 0.06


def test_a_slow_detector_gets_the_newest_picture_and_the_others_are_counted(cam):
    seen = []

    def slow(picture, t):
        seen.append(t)
        time.sleep(0.05)
        return []
    c = cam(slow)
    assert wait(lambda: c.count["answers"] >= 6)
    assert c.count["dropped"] > 2 * c.count["answers"]
    assert max(c.took) < 0.12                                  # nothing waits in a line
    assert seen == sorted(seen)
    o = c.poll(0)
    assert o.source == CAMERA and o.result - o.captured >= 0.05 and o.valid and o.hands == ()


def test_the_picture_never_leaves_the_camera_and_the_guide_is_small_and_mirrored(cam):
    c = cam(lambda p, t: [])
    assert wait(lambda: c.picture() is not None)
    assert c.picture().shape == (135, 240, 3)
    for f in vars(c.poll(0)).values():
        assert not isinstance(f, np.ndarray)
    c.close()
    assert c.picture() is None and c._newest is None
    for _ in range(20):                                       # also when it is stopped in the middle of its work
        c = cam(lambda p, t: [], Shot(every=0.0005))
        time.sleep(0.01)
        c.stop()
        assert wait(lambda: not c.alive) and c.picture() is None and c._newest is None
    text = Path(camera.__file__).read_text(encoding="utf-8")
    assert "imwrite" not in text and "VideoWriter" not in text and "socket" not in text


# ------------------------------------------------ when it goes wrong
def test_a_camera_that_is_pulled_out_says_so_and_is_released(cam):
    shot = Shot(20, 0.001)
    c = cam(lambda p, t: [hand()], shot)
    assert wait(lambda: c.lost)
    assert "Mất camera" in c.reason and not c.poll(0).valid
    c.close()
    assert shot.released


def test_a_camera_that_opens_and_gives_nothing_is_not_called_pulled_out(cam):
    """What Windows does when it forbids desktop programs the camera: it opens, and no picture comes."""
    shot = Shot(0, 0.001)
    c = cam(lambda p, t: [hand()], shot)
    assert wait(lambda: c.lost)
    assert c.reason.startswith("Camera 3 không cho hình nào") and "Mất camera" not in c.reason and not c.poll(0).valid
    c.close()
    assert shot.released


def test_the_mode_is_what_the_camera_says_and_a_driver_that_says_nothing_breaks_nothing(cam):
    class Says(Shot):
        def get(self, what):
            return {cv2.CAP_PROP_FRAME_WIDTH: 640.0, cv2.CAP_PROP_FRAME_HEIGHT: 480.0, cv2.CAP_PROP_FPS: 15.0,
                    cv2.CAP_PROP_FOURCC: float(cv2.VideoWriter_fourcc(*"MJPG"))}[what]

        def getBackendName(self):
            return "DSHOW"
    c = cam(lambda p, t: [], Says())
    assert wait(lambda: c.mode)
    assert c.mode == {"size": "640x480", "pictures a second, says the driver": 15.0, "through": "DSHOW", "format": "MJPG"}
    d = cam(lambda p, t: [hand()])
    assert wait(lambda: d.poll(0) and d.poll(0).hands) and d.mode is None


def test_a_camera_that_does_not_open_and_a_detector_that_breaks_are_told_apart(cam):
    c = cam(lambda p, t: [], lambda index, size: None)
    assert wait(lambda: c.lost) and "Không mở được camera 3" in c.reason

    def broken(p, t):
        raise RuntimeError("no graph")
    d = cam(broken)
    assert wait(lambda: d.lost) and "RuntimeError" in d.reason and not d.poll(0).valid


def test_an_answer_that_comes_after_the_camera_was_closed_belongs_to_nobody(cam):
    go, inside = threading.Event(), threading.Event()

    def stuck(p, t):
        inside.set()
        go.wait(3)
        return [hand()]
    c = cam(stuck)
    assert inside.wait(3)
    c._stop.set()
    go.set()
    c.close()
    assert c.poll(0) is None


def test_a_detector_that_hangs_lets_go_of_the_hand_and_the_keys_still_work(cam):
    """The window thread goes on: what was held is dropped within a quarter of a second, black and quit work."""
    hang = threading.Event()

    def detect(p, t):
        if hang.is_set():
            time.sleep(0.8)
        return [hand()]
    c = cam(detect)
    windows = Windows()
    s = app.Studio(Session("field", 1, Look(0.17)), c, windows, setup=False)
    end = time.perf_counter() + 3
    while not s.session.hub.hands and time.perf_counter() < end:
        s.turn(time.perf_counter(), 1 / 60)
    assert s.session.hub.hands
    hang.set()
    begin = time.perf_counter()
    while s.session.hub.hands and time.perf_counter() < begin + 2:
        s.turn(time.perf_counter(), 1 / 60)
    assert time.perf_counter() - begin < 0.25 + 0.15 and not s.session.scene.facts()["sources"]
    windows.keys = ["b"]
    s.turn(time.perf_counter(), 1 / 60)
    assert windows.frames[-1].dark
    windows.keys = ["q"]
    s.turn(time.perf_counter(), 1 / 60)
    assert s.done


class Windows:
    """Keeps what would be shown."""
    name, wall, wall_box, lost_wall, gone, size = "test", None, None, False, False, (1240, 680)

    def __init__(self):
        self.keys, self.mouse, self.buttons, self.frames, self.panels = [], None, [], [], 0

    def poll(self):
        out, self.keys, clicks, self.buttons = self.keys, [], self.buttons, []
        return out, self.mouse, clicks

    def present(self, frame, image, box, sheet=None):
        self.frames = [*self.frames[-3:], frame]
        self.panels += image is not None

    def set_tier(self, tier):
        self.tier = tier


def press(studio, command):
    rect = next(r for r in studio.buttons.rects if r[4] == command)
    studio.windows.mouse = rect[0] + 3, rect[1] + 3
    studio.windows.buttons = [("left", True), ("left", False)]
    studio.turn(studio.clock(), 1 / 60)


def test_a_lost_camera_is_answered_with_two_buttons_and_never_with_a_trace(cam):
    made = []

    def again(what):
        made.append(cam(lambda p, t: [hand()]))
        return made[-1]
    c = cam(lambda p, t: [hand()], Shot(5, 0.001))
    s = app.Studio(Session("field", 1, Look(0.17)), c, Windows(), setup=False, reopen=again)
    assert wait(lambda: c.lost)
    s.turn(s.clock(), 1 / 60)
    s.turn(s.clock(), 1 / 60)
    commands = {r[4] for r in s.buttons.rects}
    assert {"retry", "mouse"} <= commands and s.source is c and s._view.trouble
    press(s, "retry")
    assert turns(s, lambda: made and s.source is made[0]) and not c.alive
    s.turn(s.clock(), 1 / 60)
    assert "mouse" in {r[4] for r in s.buttons.rects} and "retry" not in {r[4] for r in s.buttons.rects}
    s.do("mouse")
    assert s.source.kind == "mouse" and turns(s, lambda: not made[0].alive)
    made[0].reach = camera.Reach(0.3, 0.5, 0.2)
    press(s, "retry")                                          # and the way back
    assert turns(s, lambda: len(made) == 2 and s.source is made[1]) and made[1].reach.x == 0.3


def turns(studio, true, seconds=3.0):
    """Go on with the pictures until it is so."""
    end = time.perf_counter() + seconds
    while not true() and time.perf_counter() < end:
        studio.turn(studio.clock(), 1 / 60)
        time.sleep(0.005)
    return true()


class Stuck(Shot):
    """A camera whose driver hangs in read() after some pictures."""

    def __init__(self, good=5):
        super().__init__(good, 0.001)
        self.go = threading.Event()

    def read(self):
        if self.left <= 1:
            self.go.wait(20)
            return False, None
        return super().read()


def test_a_camera_that_hangs_leaves_every_way_out_and_nothing_waits_for_it(cam, monkeypatch):
    monkeypatch.setattr(app, "QUIET", 0.3)
    monkeypatch.setattr(app, "HELD", 0.3)
    shot, made = Stuck(), []

    def again(what):
        made.append(cam(lambda p, t: [hand()]))
        return made[-1]
    c = cam(lambda p, t: [hand()], shot)
    s = app.Studio(Session("field", 1, Look(0.17)), c, Windows(), setup=False, reopen=again)
    assert turns(s, lambda: s._view and "không trả lời" in s._view.trouble)
    assert {"retry", "mouse"} <= {r[4] for r in s.buttons.rects} and not c.lost

    def quickly(command):
        begin = time.perf_counter()
        s.do(command)
        s.turn(s.clock(), 1 / 60)
        assert time.perf_counter() - begin < 0.5, command
    quickly("retry")
    assert not made and "nhả ra" not in s._view.trouble, "the new one is not opened while the old one is held"
    quickly("black")
    assert s.windows.frames[-1].dark
    assert turns(s, lambda: "nhả ra" in s._view.trouble)
    quickly("mouse")
    assert s.source.kind == "mouse" and s._wanted is None
    quickly("retry")
    assert "Đang mở lại" in s.session.said
    assert turns(s, lambda: "nhả ra" in s.session.said), "also with the mouse one is told why it does not come"
    s.do("act:v")
    s.turn(s.clock(), 1 / 60)
    assert "mạnh gấp đôi" in s.session.said, "once, and then other things are said"
    quickly("quit")
    assert s.done and not made
    shot.go.set()
    s.close()
    assert not c.alive


def test_what_is_said_about_an_opening_camera_goes_when_it_is_open(cam):
    s = app.Studio(Session("field", 1, Look(0.17)), cam(lambda p, t: [hand()]), Windows(), setup=False,
                   reopen=lambda what: cam(lambda p, t: [hand()]))
    s.do("retry")
    assert "Đang mở lại" in s.session.said
    assert turns(s, lambda: s.session.said == "Camera đang chạy")


def test_a_camera_that_was_let_go_late_is_told_to_be_there_too(cam, monkeypatch):
    monkeypatch.setattr(app, "HELD", 0.2)
    shot = Stuck()
    s = app.Studio(Session("field", 1, Look(0.17)), cam(lambda p, t: [hand()], shot), Windows(), setup=False,
                   reopen=lambda what: cam(lambda p, t: [hand()]))
    assert turns(s, lambda: s.source.kind == "camera" and shot.left <= 1)
    s.do("mouse")
    s.do("retry")
    assert turns(s, lambda: s.session.said == app.STUCK)
    shot.go.set()
    assert turns(s, lambda: s.session.said == "Camera đang chạy")


def test_the_setup_of_the_reach_takes_the_place_of_a_question_that_waits_for_it(cam):
    """It is needed just when a hand does not come to a choice. Then a hand that ends on one has not chosen it."""
    s = app.Studio(Session("field", 1, Look(0.17)), cam(lambda p, t: [hand(0.5)]), Windows(), setup=False)
    assert turns(s, lambda: s.session.scene.facts()["sources"])
    s.do("next")
    turns(s, lambda: False, 0.1)
    asked, time_ = s.session.question.text, s.session.time

    def words():
        return " ".join(o.text for o in s.windows.frames[-1].over if isinstance(o, Text))
    assert asked[:12] in words()
    s.do("reach")
    turns(s, lambda: False, 0.3)
    assert "Vươn tay" in words() and asked[:12] not in words() and "đứng yên" not in words()
    assert s.session.time == time_ and s.session.lying is not None
    s.do("skip")
    assert s.setup is None and s.session.state == PREDICT and s.session.lying is None and s.session.asked == time_
    turns(s, lambda: False, 0.1)
    assert asked[:12] in words()
    s.do("reach")
    s.session.lying = {}
    s.do("mouse")
    assert s.setup is None and s.session.lying is None, "a pointer that lies on a choice has not chosen either"


def test_a_wall_that_does_not_open_is_still_named_after_the_setup(cam):
    w = Windows()
    w.lost_wall, w.why = True, "Cửa sổ tường ra 960×540 thay vì 1280×720"
    s = app.Studio(Session("field", 1, Look(0.17)), cam(lambda p, t: [hand()]), w)
    s.do("skip")
    assert s.setup is None and s.session.said == w.why


def test_a_wall_that_does_not_open_at_the_start_says_why():
    w = Windows()
    w.lost_wall, w.why = True, "Cửa sổ tường ra 960×540 thay vì 1280×720"
    from livewall.studio.inputs.mouse import Mouse
    assert app.Studio(Session("field", 1, Look(0.17)), Mouse(), w).session.said == w.why


def test_a_computer_that_is_too_slow_for_hands_says_so(cam):
    def slow(p, t):
        time.sleep(0.18)
        return [hand()]
    c = cam(slow)
    s = app.Studio(Session("field", 1, Look(0.17)), c, Windows(), setup=False)
    assert turns(s, lambda: s._view and "quá chậm" in s._view.trouble, 6)
    assert c.slow() < 6 and s.session.hub.ledger.totals("camera")["used"] > 3, "and a hand still comes and goes"


def test_hands_go_on_pulling_with_a_slow_detector(cam):
    """0.1 s for every picture, as on an old laptop: the first two seconds are not the only ones. (With 0.12 s a hand is older
    than hub.AGE before the next answer comes.) Three times 3 s, and one has to be whole: on a busy computer an answer is late
    now and then, and that is no fault of the program. A hand that comes and goes by itself does so in all three."""
    def slow(p, t):
        time.sleep(0.1)
        return [hand()]
    s = app.Studio(Session("field", 1, Look(0.17)), cam(slow), Windows(), setup=False)
    assert turns(s, lambda: s.session.scene.facts()["sources"])
    shares = []
    while len(shares) < 3 and max(shares, default=0) <= 0.97:
        pulls, end = [], time.perf_counter() + 3
        while time.perf_counter() < end:
            s.turn(s.clock(), 1 / 60)
            pulls.append(bool(s.session.scene.facts()["sources"]))
            time.sleep(0.005)
        shares.append(np.mean(pulls) if all(pulls[-20:]) else 0)
    assert max(shares) > 0.97, shares


def test_another_scene_keeps_the_camera_and_only_another_kind_of_scene_changes_the_detector(cam):
    asked = []

    def again(what):
        asked.append(what)
        return cam(lambda p, t: {}, what=what)
    c = cam(lambda p, t: [hand()])
    s = app.Studio(Session("field", 1, Look(0.17)), c, Windows(), setup=False, reopen=again)
    s.do("scene:field")
    assert s.source is c and not asked
    s.session.scene.needs = "pose"
    s._provider()
    c.mirror = False
    assert turns(s, lambda: asked == ["pose"] and s.source is not c) and not c.alive
    assert not s.source.mirror, "what the operator set goes over"


def test_the_reach_setup_can_be_skipped_done_and_done_again(cam):
    c = cam(lambda p, t: [hand(0.5, 0.5)])
    s = app.Studio(Session("field", 1, Look(0.17)), c, Windows())
    assert s.setup
    assert wait(lambda: len(s.setup.places) > 3)
    s.turn(s.clock(), 1 / 60)
    assert not s.session.hub.hands                             # the hand plays nothing yet
    assert s.setup.shape == pytest.approx(16 / 9) and s.setup.seconds > 0
    s.do("reset")
    assert len(s.setup.places) <= 2
    s.do("skip")
    assert s.setup is None and "mặc định" in s.session.said
    d = app.Studio(Session("field", 1, Look(0.17)), c, Windows())
    before = c.reach
    for a in np.linspace(0, 6.28, 80):
        d.setup.take(0.4 + 0.1 * np.cos(a), 0.6 + 0.15 * np.sin(a))
    d.do("next")
    assert d.setup is None and c.reach != before
    d.do("reach")
    assert d.setup and d.setup.seconds == 0                    # for the next person


def test_the_reach_setup_waits_for_the_camera_and_does_not_make_up_a_reach(cam):
    go = threading.Event()

    def late(index, size):
        go.wait(5)
        return Shot()
    c = cam(lambda p, t: [], late)
    s = app.Studio(Session("field", 1, Look(0.17)), c, Windows())
    before = c.reach
    for _ in range(3):
        s.turn(s.clock(), 30.0)
    assert s.setup and s.setup.seconds == 0 and "Đang mở camera" in s._view.status
    go.set()
    assert turns(s, lambda: c.reason is None)
    for _ in range(2):
        s.turn(s.clock(), 30.0)
    assert s.setup is None and c.reach == before
    assert "mặc định" in s.session.said and "đã thu theo" not in s.session.said
    d = app.Studio(Session("field", 1, Look(0.17)), cam(lambda p, t: [], lambda index, size: None), Windows())
    assert turns(d, lambda: d.source.lost and d._view and d._view.trouble), "why there is no camera is said during the setup too"


def test_a_mirror_change_moves_the_reach_too(cam):
    c = cam(lambda p, t: [])
    s = app.Studio(Session("field", 1, Look(0.17)), c, Windows(), setup=False)
    c.reach = camera.Reach(0.3, 0.5, 0.2)
    s.do("mirror")
    assert not c.mirror and c.reach.x == pytest.approx(0.7)


# ------------------------------------------------ models
def test_a_model_that_is_missing_or_wrong_is_never_loaded_and_the_way_out_is_told(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVEWALL_CACHE", str(tmp_path))
    assert models.problem(models.HANDS) == "chưa tải"
    models.HANDS.file.parent.mkdir(parents=True)
    models.HANDS.file.write_bytes(b"x" * 100)
    assert "tải dở" in models.problem(models.HANDS)
    models.HANDS.file.write_bytes(bytes(models.HANDS.size))
    assert "không đúng" in models.problem(models.HANDS)
    with pytest.raises(Unavailable, match="prepare-models|setup_studio"):
        camera._detector("hands")


def test_prepare_keeps_only_a_file_with_the_right_checksum_and_can_be_run_again(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setenv("LIVEWALL_CACHE", str(tmp_path))
    data = b"a model"
    small = models.Model("hands", "x/y.task", len(data), hashlib.sha256(data).hexdigest(), "thử")
    monkeypatch.setattr(models, "ALL", {"hands": small})
    asked, lines = [], []

    def fetch(url, target):
        asked.append(url)
        Path(target).write_bytes(data if len(asked) > 1 else b"something else")
    assert not models.prepare(lines.append, fetch) and not small.file.exists()
    assert not list(small.file.parent.iterdir()) and "HỎNG" in lines[-1]
    assert models.prepare(lines.append, fetch) and small.file.read_bytes() == data
    assert models.prepare(lines.append, fetch) and len(asked) == 2
    assert asked[0].startswith("https://storage.googleapis.com/mediapipe-models/")


def test_a_requested_camera_is_never_replaced(monkeypatch, tmp_path, capsys):
    from livewall.__main__ import build_parser
    from livewall.studio import cli
    monkeypatch.setenv("LIVEWALL_CACHE", str(tmp_path))
    a = build_parser().parse_args(["studio", "--input", "hands"])
    assert cli.main(a) == 2
    out = capsys.readouterr()
    assert ("MediaPipe" in out.err or "Model" in out.err) and "đang chạy" not in out.out


def test_the_models_are_outside_the_project():
    assert not str(models.cache()).startswith(str(Path(models.__file__).resolve().parents[2]))
