"""The windows and the OpenGL renderer. What needs a graphics context is left out where there is none (on GitHub), and runs with
`xvfb-run` or on a real screen. No test here takes a screen, the wall is imitated: only where LIVEWALL_OWN_SCREEN=1 says that
nobody uses the computer, one does (GitHub's Windows)."""
import copy
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from livewall.__main__ import build_parser
from livewall.studio import cli, panel, selftest, window_cv
from livewall.studio.engine import EXPLAIN, EXPLORE, PREDICT, Look, Session
from livewall.studio.pace import TIERS
from livewall.studio.paint import Frame
from livewall.studio.render_cpu import CPU
from livewall.studio.scenes import ORDER

SIZE = 640, 360


# ------------------------------------------------ the self-test judges
def test_the_self_test_fails_when_something_is_wrong():
    seen = {"picture": 1, "pixels": 500, "distance": 0.1}
    done = {"states": [EXPLORE, PREDICT, EXPLAIN, EXPLORE], "pages": 4, "of": 4, "answered": True, "snapshot": ["a"], "finite": True}
    assert selftest.judge(seen, done) == [] == selftest.judge(seen | {"distance": None}, done)
    wrong = [(seen | {"picture": None}, done), (seen | {"picture": 3}, done), (seen | {"distance": 1.5}, done),
             (seen, done | {"states": [EXPLORE, PREDICT, EXPLAIN]}), (seen, done | {"pages": 2}), (seen, done | {"answered": False}),
             (seen, done | {"snapshot": []}), (seen, done | {"finite": False})]
    assert all(len(selftest.judge(*w)) == 1 for w in wrong)
    assert selftest._finite({"a": [1, 2.0, "x"]}) and not selftest._finite({"a": [1.0, {"b": float("nan")}]})


# ------------------------------------------------ OpenCV
def test_the_windows_of_opencv_come_without_its_menu(monkeypatch):
    """With the menu of Qt a right click stops the program as long as it is open, and the wall stays lit after B."""
    made = []
    monkeypatch.setattr(window_cv.app, "require_gui", lambda *a: None)
    monkeypatch.setattr(window_cv.cv2, "namedWindow", lambda name, flags: made.append((name, flags)))
    monkeypatch.setattr(window_cv.cv2, "setWindowProperty", lambda *a: None)
    window_cv._open("one")
    assert made[0] == ("one", window_cv.cv2.WINDOW_NORMAL | window_cv.cv2.WINDOW_GUI_NORMAL)


def test_every_key_that_opencv_still_has_is_taken(monkeypatch):
    """Not a promise for Linux: Qt keeps only the last of two keys that come within one picture."""
    w = object.__new__(window_cv.Windows)
    w.seen, w.wall, w.buttons, w.kept, w.mouse, w.gone = {}, None, [], [], None, False
    waiting = [ord("b"), 0x250000, 27]                        # the second one: an arrow, which has no letter
    monkeypatch.setattr(window_cv.cv2, "waitKeyEx", lambda ms: waiting.pop(0) if waiting else -1)
    monkeypatch.setattr(window_cv.hardware, "closed", lambda seen, names: False)
    assert w.poll()[0] == ["b", "\x1b"] and w.poll()[0] == []


def test_a_key_that_comes_while_the_wall_of_opencv_opens_is_kept(monkeypatch):
    w = window_cv
    monkeypatch.setattr(w, "_open", lambda name: None)
    for name in ("moveWindow", "imshow"):
        monkeypatch.setattr(w.cv2, name, lambda *a: None)
    monkeypatch.setattr(w.app, "set_fullscreen", lambda *a: None)
    monkeypatch.setattr(w.hardware, "displays", lambda: [(0, 0, 640, 360)])
    monkeypatch.setattr(w.hardware, "closed", lambda seen, names: False)
    waiting = [ord("b")]
    monkeypatch.setattr(w.cv2, "waitKeyEx", lambda ms: waiting.pop() if waiting else -1)
    one = w.Windows.__new__(w.Windows)
    one.wall_box, one.wall, one.kept, one.seen, one.mouse, one.buttons = (0, 0, 640, 360), False, [], set(), None, []
    assert one.open_wall() and one.poll()[0] == ["b"] and one.poll()[0] == []


def test_a_lower_quality_of_opencv_has_less_light_to_compute_and_the_same_words(monkeypatch):
    """Words, arrows and choices are drawn on the finished picture, at its full size, whatever the quality."""
    monkeypatch.setattr(window_cv, "_open", lambda name: None)
    for name in ("resizeWindow", "moveWindow"):
        monkeypatch.setattr(window_cv.cv2, name, lambda *a: None)
    monkeypatch.setattr(window_cv.cv2, "setMouseCallback", lambda *a: None)
    s = Session("light", 1, Look(0.17))
    for what in (None, "next"):
        for _ in range(60):
            s.advance(None, 1 / 60, 0.0)
        if what:
            s.do(what)
    for _ in range(120):
        s.advance(None, 1 / 60, 0.0)
    f, pictures, sizes = s.frame(), [], []
    assert s.state == PREDICT and f.over
    f.art = []
    for first in TIERS:
        w = window_cv.Windows("test", tier=first)
        for tier in (first, *TIERS, first):
            w.set_tier(tier)
        sizes.append((w.renderer.art_size, w.renderer.bloom))
        assert (window_cv.Windows("test", tier=first).renderer.art_size, first.bloom) == sizes[-1]
        w.renderer.draw(copy.deepcopy(f))
        pictures.append(w.renderer.read())
    assert sizes == [((640, 360), True), ((640, 360), True), ((480, 270), True), ((320, 180), False)]
    assert pictures[0].shape == (720, 1280, 3) and pictures[0].max() > 200 and all((p == pictures[0]).all() for p in pictures)


def shown_by_opencv(monkeypatch, size):
    """The windows without OpenGL, with a wall of this size, and what they give to OpenCV to show."""
    shown, (ww, wh) = {}, size
    monkeypatch.setattr(window_cv, "_open", lambda name: None)
    for name in ("moveWindow", "resizeWindow", "setMouseCallback"):
        monkeypatch.setattr(window_cv.cv2, name, lambda *a: None)
    monkeypatch.setattr(window_cv.app, "set_fullscreen", lambda *a: None)
    monkeypatch.setattr(window_cv.hardware, "displays", lambda: [(0, 0, 1366, 768), (1366, 0, ww, wh)])
    monkeypatch.setattr(window_cv.cv2, "waitKeyEx", lambda ms: -1)
    monkeypatch.setattr(window_cv.cv2, "imshow", lambda name, img: shown.setdefault(name, []).append(img.copy()))
    monkeypatch.setattr(window_cv.app, "_close_window", lambda name: None)
    w = window_cv.Windows("test", wall=(1366, 0, ww, wh))
    monkeypatch.setattr(w.renderer, "draw", lambda frame: None)
    rng = np.random.default_rng(3)

    def picture():
        made = rng.integers(0, 256, (720, 1280, 3), np.uint8)
        monkeypatch.setattr(w.renderer, "read", lambda: made)
        return made
    return w, shown, picture


@pytest.mark.parametrize("size", [(1366, 768), (1920, 1080), (1280, 720), (1280, 800), (1024, 768)])
def test_the_wall_of_opencv_shows_the_whole_picture_each_time_and_black_beside_it(size, monkeypatch):
    """One buffer serves all pictures: nothing of the picture before may stay, neither beside it nor when the wall opens again."""
    w, shown, picture = shown_by_opencv(monkeypatch, size)
    ww, wh = size
    s = min(ww / 16, wh / 9)
    pw, ph = round(16 * s), round(9 * s)
    left, top, panel, box = (ww - pw) // 2, (wh - ph) // 2, np.zeros((680, 1240, 3), np.uint8), (12, 60, 924, 520)
    for again in range(2):
        assert shown[window_cv.WALL][-1].shape == (wh, ww, 3) and not shown[window_cv.WALL][-1].any()
        for _ in range(3):
            p, want = picture(), np.zeros((wh, ww, 3), np.uint8)
            w.present(None, panel, box)
            want[top:top + ph, left:left + pw] = cv2.resize(p, (pw, ph), interpolation=cv2.INTER_LINEAR)
            assert (shown[window_cv.WALL][-1] == want).all()
        w.close_wall()
        assert w.open_wall()
    w.present(None, None, box, np.full((520, 924, 3), 77, np.uint8))         # the help: on the laptop alone
    assert (shown[window_cv.LAPTOP][-1][60:580, 12:936] == 77).all() and (shown[window_cv.WALL][-1] == want).all()


@pytest.mark.parametrize("box, way", [((12, 60, 924, 520), cv2.INTER_LINEAR), ((12, 60, 640, 360), cv2.INTER_LINEAR), ((12, 60, 520, 292), cv2.INTER_AREA)])
def test_the_small_picture_on_the_laptop_is_the_whole_one_of_the_same_moment(box, way, monkeypatch):
    """The quick way to shrink only down to half the size: below, it would leave out points, and words would lose strokes."""
    w, shown, picture = shown_by_opencv(monkeypatch, (1366, 768))
    x, y, bw, bh = box
    for _ in range(2):
        p = picture()
        w.present(None, np.full((680, 1240, 3), 5, np.uint8), box)
        laptop = shown[window_cv.LAPTOP][-1]
        assert (laptop[y:y + bh, x:x + bw] == cv2.resize(p, (bw, bh), interpolation=way)).all()
        assert (laptop[:y] == 5).all() and (laptop[:, x + bw:] == 5).all()


@pytest.mark.parametrize("words, light, bloom", [("--renderer cpu", (320, 180), False), ("--renderer cpu --quality 4", (320, 180), False),
                                                 ("--renderer cpu --quality 3", (480, 270), True), ("--renderer cpu --quality 1", (640, 360), True),
                                                 ("", (320, 180), False)])
def test_the_program_itself_begins_with_as_little_light_as_its_quality_says(words, light, bloom, monkeypatch):
    """The command, not a window made for a test: without a graphics card it begins at the lowest quality, stays there, and so no
    change of quality ever tells the window. The last one: no OpenGL 3.3 here, and the program finds that out by itself."""
    def none(*a, **k):
        raise RuntimeError("no OpenGL here")
    monkeypatch.setitem(sys.modules, "livewall.studio.window_gl", SimpleNamespace(Windows=none))
    monkeypatch.setattr(window_cv, "_open", lambda name: None)
    for name in ("resizeWindow", "moveWindow", "setMouseCallback", "imshow"):
        monkeypatch.setattr(window_cv.cv2, name, lambda *a: None)
    monkeypatch.setattr(window_cv.cv2, "waitKeyEx", lambda ms: -1)
    monkeypatch.setattr(window_cv.hardware, "closed", lambda seen, names: False)
    drawn, draw = set(), CPU.draw
    monkeypatch.setattr(CPU, "draw", lambda self, frame: (draw(self, frame), drawn.add((self.art_size, self.bloom, self.size))))
    a = build_parser().parse_args(["studio", "--scene", "light", "--input", "script", "--seconds", "0.3", *words.split()])
    assert cli.main(a) == 0 and drawn == {(light, bloom, (1280, 720))}


@pytest.mark.parametrize("size", [(620, 350), (960, 540), (1600, 900)])
def test_the_whole_help_is_on_its_sheet(size, monkeypatch):
    rows = []
    monkeypatch.setattr(panel.text, "put", lambda img, words, at, cap, rgb: rows.append((words, at[1], cap)))
    panel.help_sheet(*size)
    assert all(a[1] + 1.3 * a[2] < b[1] for a, b in zip(rows, rows[1:])) and rows[-1][1] < 0.98 * size[1]
    assert "Bấm H để đóng" in rows[-1][0] and rows[-1][2] >= 5.5


# ------------------------------------------------ OpenGL
@pytest.fixture
def gl():
    moderngl = pytest.importorskip("moderngl")
    try:
        ctx = moderngl.create_standalone_context(require=330)
    except Exception as e:                                    # noqa: BLE001  every driver has its own kind
        pytest.skip(f"no OpenGL 3.3 here: {e}")
    from livewall.studio.render_gl import GL
    made = GL(ctx, SIZE, 1.0, 0, True)
    yield made
    made.release()
    ctx.release()


def test_both_renderers_show_the_same_thing(gl):
    """Words and arrows in the same places: a lesson does not depend on the graphics card."""
    s = Session(ORDER[0], 1, Look(0.17))
    for _ in range(40):
        s.advance(None, 1 / 60, 0.0)
    for what in ("next", "skip"):
        s.do(what)
    for _ in range(120):
        s.advance(None, 1 / 60, 0.0)
    f, cpu, pictures = s.frame(), CPU(SIZE), []
    f.art = []                                                # the light behind them is coarser on the processor
    for r in (gl, cpu):
        r.draw(copy.deepcopy(f))
        pictures.append(r.read().astype(float))
    a, b = (p.mean(2).reshape(36, 10, 64, 10).mean((1, 3)) for p in pictures)
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.99 and a.max() > 40
    gl.draw(Frame(dark=True))
    assert gl.read().max() == 0


# ------------------------------------------------ keys, and a wall that comes out in the wrong size
def names():
    g = {f"KEY_{c}": ord(c) for c in "AZ09"} | {"KEY_KP_0": 320, "KEY_KP_9": 329}
    g |= {f"KEY_{n}": 400 + i for i, n in enumerate(("ESCAPE", "SPACE", "MINUS", "EQUAL", "KP_SUBTRACT", "KP_ADD"))}
    return SimpleNamespace(**g, get_key_name=lambda code, scan: {ord("Q"): "a", ord("E"): "ê", ord("W"): None}.get(code, chr(code)))


def test_a_key_is_known_by_its_place_whatever_the_keyboard_program_makes_of_it():
    pytest.importorskip("moderngl")
    from livewall.studio.window_gl import key_name
    g = names()
    assert [key_name(g, ord(c), 0) for c in "QEWB"] == ["a", "e", "w", "b"]
    assert [key_name(g, c, 0) for c in (ord("7"), 323, 400, 401, 402, 403, 999)] == ["7", "3", "\x1b", " ", "-", "+", ""]


class Glfw:
    """Two screens; a window on the second one becomes `grows` times as large, as with the scale of Windows."""

    def __init__(self, grows):
        self.grows, self.hints, self.closed = grows, {}, []

    def __getattr__(self, name):
        if name.isupper():
            return name
        return lambda *a: None

    def get_monitors(self):
        return "laptop", "wall"

    def get_primary_monitor(self):
        return "laptop"

    def get_monitor_pos(self, m):
        return (0, 0) if m == "laptop" else (1366, 0)

    def get_video_mode(self, m):
        return SimpleNamespace(size=SimpleNamespace(width=1366 if m == "laptop" else 1280, height=768 if m == "laptop" else 720),
                               refresh_rate=60 if m == "laptop" else 30)

    def window_hint(self, hint, value):
        self.hints[hint] = value

    def create_window(self, *a):
        return "window"

    def set_window_pos(self, w, x, y):
        self.at = x, y

    def get_window_pos(self, w):
        return self.at

    def get_framebuffer_size(self, w):
        return round(1280 * self.grows), round(720 * self.grows)

    def destroy_window(self, w):
        self.closed.append(w)


@pytest.mark.parametrize("grows", [1.0, 1.5])
def test_the_wall_has_exactly_the_pixels_of_its_screen_or_is_not_opened(grows, monkeypatch):
    pytest.importorskip("moderngl")
    from livewall.studio import window_gl
    screen = SimpleNamespace(clear=lambda *a: None)
    monkeypatch.setattr(window_gl.moderngl, "create_context", lambda **k: SimpleNamespace(screen=screen))
    monkeypatch.setattr(window_gl, "_Show", lambda ctx: SimpleNamespace(release=lambda: None))
    times = iter(range(100))
    monkeypatch.setattr(window_gl, "time", SimpleNamespace(perf_counter=lambda: next(times)))
    w = object.__new__(window_gl.Windows)
    w.glfw = g = Glfw(grows)
    w.laptop, w.wall, w.wall_box, w.keys, w.lost_wall, w.why = "laptop window", None, (1366, 0, 1280, 720), [], False, ""
    assert w.open_wall() == (grows == 1.0)
    assert g.hints["SCALE_TO_MONITOR"] is False, "the laptop's window has it on, and a hint stays"
    assert bool(w.wall) == (grows == 1.0) == (g.closed == []) and w.lost_wall == (grows != 1.0)
    assert ("1920×1080" in w.why) == (grows != 1.0)
    assert w.hertz == (30 if grows == 1.0 else 60), "the wall sets the pace while it is there"


# ------------------------------------------------ what a report says about them
def test_the_note_of_the_windows_says_what_draws_and_on_which_screens(monkeypatch):
    w = object.__new__(window_cv.Windows)
    w.renderer, w.size, w.wall_box, w.wall = SimpleNamespace(size=(1280, 720)), (1240, 680), (1366, 0, 1280, 800), True
    monkeypatch.setattr(window_cv.cv2, "getWindowImageRect", lambda name: (1406, 40, 400, 250) if name == window_cv.WALL else None)
    monkeypatch.setattr(window_cv.hardware, "displays", lambda: [(0, 0, 1366, 768), (1366, 0, 1280, 800)])
    said = w.about()
    assert said["screens"] == ["1366x768", "1280x800"] and said["wall's screen"] == "1280x800" and said["picture"] == "1280x720"
    assert said["drawn by the processor"] is True and "hertz, scale" in said["not known"]
    assert said["wall's window"] == "400x250 at 1406,40", "OpenCV says full screen of such a window too"
    w.wall = False
    assert w.wall_window() is None and w.about()["wall's window"] is None, "whatever OpenCV still says"
    w.wall = True
    monkeypatch.setattr(window_cv.cv2, "getWindowImageRect", lambda name: (-1, -1, -1, -1))
    assert w.wall_window() is None, "that is what OpenCV says of a window that is gone"
    monkeypatch.setattr(window_cv.cv2, "getWindowImageRect", lambda name: (_ for _ in ()).throw(window_cv.cv2.error("no window")))
    assert w.wall_window() is None
    monkeypatch.setattr(window_cv.hardware, "displays", lambda: (_ for _ in ()).throw(ValueError("no screens")))
    assert w.about()["screens"] is None


@pytest.mark.parametrize("card, slow", [("NVIDIA GeForce RTX 3050/PCIe/SSE2", False), ("llvmpipe (LLVM 15.0.7, 256 bits)", True),
                                        ("GDI Generic", True), ("Microsoft Basic Render Driver", True)])
def test_the_note_of_the_opengl_windows_names_the_card_that_really_draws(card, slow):
    pytest.importorskip("moderngl")
    from livewall.studio import window_gl
    w = object.__new__(window_gl.Windows)
    w.glfw = g = Glfw(1.0)
    g.get_monitor_content_scale = lambda m: (1.5, 1.5) if m == "laptop" else (1.0, 1.0)
    w.ctx = SimpleNamespace(info={"GL_RENDERER": card, "GL_VENDOR": "somebody", "GL_VERSION": "3.3"})
    w.renderer, w.laptop, w.wall_box, w.wall = SimpleNamespace(size=(1280, 720)), "laptop window", (1366, 0, 1280, 720), None
    assert w.about()["wall's window"] is None
    w.wall, g.at = "window", (1366, 0)
    said = w.about()
    assert said["wall's window"] == "1280x720 at 1366,0"
    assert said["card"] == card and said["drawn by the processor"] is slow and said["screens"] == 2 and said["picture"] == "1280x720"
    assert said["main screen"] == {"pixels": "1366x768", "hertz": 60, "scale": 1.5} and said["wall's screen"] == {"pixels": "1280x720", "hertz": 30, "scale": 1.0}


@pytest.mark.skipif(os.environ.get("LIVEWALL_OWN_SCREEN") != "1", reason="it would take the screen: LIVEWALL_OWN_SCREEN=1 where nobody uses it")
def test_a_real_full_screen_window_fills_its_screen_and_a_small_one_is_noticed():
    """OpenCV's own answer about a real window, on the last screen of this computer."""
    from livewall import hardware
    box = hardware.displays()[-1]
    w = window_cv.Windows("test", tier=TIERS[-1], wall=box)
    try:
        def shown(times=30):
            for _ in range(times):
                w.present(Frame(dark=True), np.zeros((680, 1240, 3), np.uint8), (12, 60, 924, 520))
                w.poll()
            return w.wall_window()
        assert w.wall and shown() == tuple(box), w.about()
        window_cv.app.set_fullscreen(window_cv.WALL, False)
        cv2.resizeWindow(window_cv.WALL, 400, 225)
        x, y, wide, high = shown()
        assert wide < 0.9 * box[2] and high < 0.9 * box[3]
    finally:
        w.close()


@pytest.mark.parametrize("main", [(0, 0, 1366, 768), (0, 0, 1280, 720), (0, 0, 1920, 1080), (-1920, 200, 1920, 1080), (0, 0, 1024, 768)])
def test_the_laptop_window_lies_wholly_on_the_main_screen(monkeypatch, main):
    """What lies on the projector's side covers the left edge of the wall as soon as somebody clicks into it."""
    monkeypatch.setattr(window_cv.hardware, "displays", lambda: [main, (main[0] + main[2], 0, 1920, 1080)])
    (w, h), (x, y) = window_cv._room((1240, 680))
    assert main[0] <= x and x + w <= main[0] + main[2] and main[1] <= y and y + h <= main[1] + main[3] and w >= 1000 and h >= 600
    monkeypatch.setattr(window_cv.hardware, "displays", lambda: (_ for _ in ()).throw(ValueError("no screen")))
    assert window_cv._room((1240, 680)) == ((1240, 680), None)
