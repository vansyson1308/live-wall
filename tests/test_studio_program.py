"""The installed program: its first window, the check with a projector, the file that comes out. Windows that draw nothing and a clock
that is set by hand; the real thing, with a mouse, a keyboard and a cable, is tools/check_package.py on a hosted Windows."""
import html
import json
import os
import re
from types import SimpleNamespace

import numpy as np
import pytest

from livewall.studio import chart, check, desktop, panel, product, start, text, wall
from livewall.studio.app import Studio
from livewall.studio.contract import ASPECT
from livewall.studio.engine import EXPLORE, PREDICT, Session
from livewall.studio.inputs.mouse import Mouse
from livewall.studio.paint import Strokes, Text
from livewall.studio.scenes import ORDER

LAPTOP, WALL = (0, 0, 1366, 768), (1366, 0, 1920, 1080)


class Windows:
    name, hertz, gone, why, lost_wall = "gl", 60.0, False, "", False

    def __init__(self, size=(1240, 680), wall=None):
        self.size, self.wall, self.wall_box = size, bool(wall), wall
        self.keys, self.pointer, self.pressed, self.shown, self.closed = [], None, [], None, False

    def poll(self):
        out = self.keys, self.pointer, self.pressed
        self.keys, self.pressed = [], []
        return out

    def present(self, frame, image, box, sheet=None):
        self.shown = frame, image, box, sheet

    def set_tier(self, tier):
        pass

    def open_wall(self):
        self.wall, self.lost_wall = True, False
        return True

    def close(self):
        self.closed = True


def begin(screens, **k):
    w = Windows(**k)
    found = list(screens)
    s = start.Start(w, screens=lambda: list(found))
    s.turn(0.0, 0.01)
    return s, w, found


def click(s, w, command, now=None):
    now = s._looked + 1.5 if now is None else now             # a person, not a double click
    x, y, ww, h, _ = next(r for r in s.buttons.rects if r[4] == command)
    w.pointer, w.pressed = (x + ww / 2, y + h / 2), [("left", True)]
    s.turn(now, 0.01)
    if not s.done:
        s.turn(now + 0.01, 0.01)


# ------------------------------------------------ the first window
def test_it_begins_with_the_first_lesson_the_mouse_and_the_laptop_alone():
    s, w, _ = begin([LAPTOP, WALL])
    click(s, w, "begin")
    assert s.done and (s.answer.what, s.answer.scene, s.answer.input, s.answer.box) == ("play", "light", "mouse", None)


def test_the_wall_is_never_taken_before_the_page_that_asks_for_it_was_answered():
    s, w, _ = begin([LAPTOP, WALL])
    click(s, w, "screen:1")
    click(s, w, "begin")
    assert not s.done and s.page == "wall" and {r[4] for r in s.buttons.rects} == {"back", "yes"}, "nothing behind the page can be pressed"
    click(s, w, "back")
    assert not s.done and s.page == "home"
    click(s, w, "begin")
    click(s, w, "yes")
    assert s.answer.box == WALL and s.answer.what == "play"


def test_a_cable_that_is_pulled_while_it_asks_takes_the_question_away():
    s, w, found = begin([LAPTOP, WALL])
    click(s, w, "screen:1")
    click(s, w, "begin")
    found.pop()
    s.turn(9.0, 0.01)
    assert s.page == "home" and s.plan.box is None and "Mất màn hình" in s.said
    click(s, w, "begin", 10.1)
    assert s.answer.box is None


def test_without_a_projector_the_check_says_what_to_do():
    s, w, _ = begin([LAPTOP])
    assert any(r[4] == "extend" for r in s.buttons.rects)
    click(s, w, "check")
    assert not s.done and s.page == "home" and "Mở rộng" in s.said


@pytest.mark.parametrize("how, speed", [("quick", start.QUICK), ("whole", start.WHOLE), ("none", None)])
def test_the_check_takes_the_second_screen_and_asks_too(how, speed):
    s, w, _ = begin([LAPTOP, WALL])
    click(s, w, "check")
    click(s, w, f"speed:{how}")
    assert s.page == "wall" and not s.done
    click(s, w, "yes")
    assert (s.answer.what, s.answer.box, s.answer.speed) == ("check", WALL, speed)


def test_hands_say_who_may_stand_there_and_fetch_nothing_without_a_click(monkeypatch):
    from livewall.studio import models
    asked = []
    monkeypatch.setattr(models, "problem", lambda m: "chưa tải")
    monkeypatch.setattr(models, "prepare", lambda *a: asked.append(1) or False)
    s, w, _ = begin([LAPTOP, WALL])
    click(s, w, "input:hands")
    click(s, w, "begin")
    assert s.page == "models" and not asked and not s.done
    click(s, w, "fetch")
    assert asked and s.page == "home" and "Kiểm tra mạng" in s.said


def test_keys_go_back_and_then_out():
    s, w, _ = begin([LAPTOP, WALL])
    click(s, w, "check")
    w.keys = ["q"]
    s.turn(0.5, 0.01)
    assert s.page == "home" and not s.done
    w.keys = ["\x1b"]
    s.turn(0.6, 0.01)
    assert s.done and s.answer is None


@pytest.mark.parametrize("size", [(1240, 680), (1000, 600), (1600, 900)])
@pytest.mark.parametrize("n", [1, 2, 4])
def test_every_button_is_in_the_window_and_none_lies_on_another(size, n):
    s, w, _ = begin([LAPTOP, WALL, (3286, 0, 1280, 720), (4566, 0, 800, 600)][:n], size=size)
    s.saved = check.Saved(product.ROOT / "x.html", "Mọi mục đều đạt", [("ĐẠT", "a" * 90)] * 8)
    s.plan.box = WALL if n > 1 else None
    for page in ("home", "check", "models", "saved", *(["wall"] if n > 1 else [])):
        s.page = page
        s.turn(0.2, 0.01)
        boxes = [r[:4] for r in s.buttons.rects]
        assert boxes
        for i, (x, y, ww, h) in enumerate(boxes):
            assert 0 <= x and 0 <= y and x + ww <= size[0] and y + h <= size[1], (page, s.buttons.rects[i])
            for X, Y, W, H in boxes[:i]:
                assert x + ww <= X or X + W <= x or y + h <= Y or Y + H <= y, (page, s.buttons.rects[i])


def test_every_letter_is_in_the_font(monkeypatch):
    lack, line = set(), text.line
    monkeypatch.setattr(text, "line", lambda t, cap: lack.update(text.missing(t)) or line(t, cap))
    s, w, _ = begin([LAPTOP, WALL])
    s.plan.box, s.saved = WALL, check.Saved(product.ROOT / "x.html", "Có 1 mục hỏng", [(check.BAD, "x"), (check.SKIPPED, "y"), (check.OPEN, "z")])
    for page in ("home", "wall", "check", "models", "saved"):
        for key, *_ in start.INPUTS:
            s.page, s.plan.input = page, key
            s.turn(0.3, 0.01)
    c = check.Check()
    for i in range(len(c.steps)):
        c.at = i
        panel.draw(panel.layout(1240, 680), panel.View("light", task=c.task()))
    for op in chart.frame().over:
        if isinstance(op, Text):
            text.line(op.text, 20.0)
    assert not lack, lack


@pytest.mark.parametrize("size", [(1240, 680), (1000, 600), (1600, 900)])
@pytest.mark.parametrize("way", [("check", "speed:quick"), ("begin",)])
def test_a_double_click_never_answers_the_page_that_has_just_come(size, way):
    s, w, _ = begin([LAPTOP, WALL], size=size)
    click(s, w, "screen:1")
    for command in way:
        click(s, w, command)
        pages = s.page
        for later in (0.1, 0.3, 0.5):                         # the same place again, twice and more
            w.pressed = [("left", True), ("left", False)]
            s.turn(s._turned + later, 0.01)
            assert not s.done and s.page == pages
    assert s.page == "wall"


@pytest.mark.parametrize("size", [(1240, 680), (1000, 600), (1366, 700), (1600, 900)])
def test_yes_lies_where_no_button_was_that_leads_to_it(size):
    """A second click that comes late must not cover a screen either."""
    s, w, _ = begin([LAPTOP, WALL], size=size)
    click(s, w, "screen:1")
    before = [r for r in s.buttons.rects if r[4] in ("begin", "check")]
    click(s, w, "check")
    before += [r for r in s.buttons.rects if r[4].startswith("speed")]
    click(s, w, "speed:quick")
    x, y, ww, h, _ = next(r for r in s.buttons.rects if r[4] == "yes")
    for X, Y, W, H, command in before:
        assert x + ww <= X or X + W <= x or y + h <= Y or Y + H <= y, command


@pytest.mark.parametrize("command", ["speed:quick", "yes"])
def test_a_page_whose_screen_went_away_leads_home(command):
    s, w, found = begin([LAPTOP, WALL])
    click(s, w, "check")
    found.pop()
    s.turn(s._looked + 1.1, 0.01)
    assert s.page == "home" and s.plan.box is None
    s.page = "check" if command.startswith("speed") else "wall"
    s.do(command)
    assert s.page == "home" and not s.done


@pytest.mark.parametrize("screens", [[LAPTOP], [LAPTOP, WALL]])
@pytest.mark.parametrize("size", [(1240, 680), (1000, 600)])
def test_who_may_stand_before_the_webcam_is_always_drawn(monkeypatch, screens, size):
    s, w, _ = begin(screens, size=size)
    s.do("input:hands")
    drawn, line = [], panel._line
    monkeypatch.setattr(panel, "_line", lambda img, t, *k: drawn.append(t) or line(img, t, *k))
    s.turn(0.2, 0.01)
    assert "Chỉ người lớn đã đồng ý" in " ".join(drawn) and "Không hình nào được lưu" in " ".join(drawn)


# ------------------------------------------------ the chart
def test_the_chart_reaches_the_corners_and_its_smallest_words_are_the_smallest_of_a_lesson():
    marks = np.concatenate([op.xy for op in chart.frame().over if isinstance(op, Strokes)])
    assert marks[:, 0].min() < 0.01 and marks[:, 0].max() > ASPECT - 0.01 and marks[:, 1].min() < 0.01 and marks[:, 1].max() > 0.99
    smallest = min(op.cap for op in chart.frame().over if isinstance(op, Text))
    for key in ("light", "field", "waves"):
        s = Session(key)
        script = s.scene.rehearsal()
        script.begin = s.time
        while not script.over(s.time):
            s.advance(script, 1 / 10, 0.0)
            for op in s.frame().over:
                if isinstance(op, Text):
                    assert op.cap >= smallest - 1e-9, (key, op.text, op.cap)


# ------------------------------------------------ the steps
def studio(key="light"):
    w = Windows(wall=WALL)
    now = [10.0]
    c = check.Check(lambda: now[0])
    s = Studio(Session(key), Mouse(), w, clock=lambda: now[0], check=c)

    def turn(n=1, keys=()):
        w.keys = list(keys)
        for _ in range(n):
            now[0] += 1 / 60
            s.turn(now[0], 1 / 60)
    turn()
    return s, w, c, turn


def press(s, w, turn, command):
    turn(50)                                                  # a person, not a double click
    x, y, ww, h, _ = next(r for r in s.buttons.rects if r[4] == command)
    w.pointer, w.pressed = (x + ww / 2, y + h / 2), [("left", True), ("left", False)]
    turn(2)


def test_the_steps_from_the_chart_to_the_cable():
    s, w, c, turn = studio()
    assert w.shown[0] is chart.frame() and c.now.key == "corners"
    press(s, w, turn, "task:good")
    assert w.shown[0] is chart.frame()
    press(s, w, turn, "task:good")
    assert c.now.key == "follow" and w.shown[0] is not chart.frame()
    press(s, w, turn, "task:good")
    turn(30)
    assert c.now.key == "dark", "it waits for the key"
    turn(2, "b")
    assert c.now.key == "black" and w.shown[0].dark
    press(s, w, turn, "task:good")
    turn(90)                                                  # a key that is held down does not open a dark wall
    turn(2, "b")
    assert c.now.key == "lesson" and not w.shown[0].dark
    turn(1, "e")
    while s.session.state != PREDICT:
        turn()
    turn(1, "s")
    for _ in range(s.session.scene.pages):
        assert c.now.key == "lesson"
        turn(40, "e")
    assert s.session.state == EXPLORE and c.now.key == "lost"
    w.wall, w.lost_wall = False, True
    turn()
    assert c.now.key == "stays"
    press(s, w, turn, "task:good")
    assert c.now.key == "back" and not s.done
    turn(2, "w")
    assert c.over and s.done and {x.result for x in c.steps} == {check.GOOD}


def test_a_cable_that_stays_in_leaves_out_what_belongs_to_it():
    s, w, c, turn = studio()
    while c.now.key != "lost":
        c.answer(check.GOOD)
    turn(1)
    assert w.wall and c.task()[1] == c.now.words
    press(s, w, turn, "task:skip")
    assert c.over and [x.result for x in c.steps[-3:]] == [check.SKIPPED] * 3


def test_a_dark_wall_shows_no_chart_and_q_ends_the_check_with_what_was_done():
    s, w, c, turn = studio()
    turn(1, "b")
    assert w.shown[0].dark
    press(s, w, turn, "task:bad")
    turn(1, "q")
    assert s.done and not c.over and [x.result for x in c.steps[:2]] == [check.BAD, check.OPEN], "what is open stays open"


def test_a_double_click_judges_one_step():
    s, w, c, turn = studio()
    press(s, w, turn, "task:good")
    for _ in range(5):
        w.pressed = [("left", True), ("left", False)]
        turn(4)
    assert c.now.key == "colours" and c.now.result == check.OPEN


def test_nothing_is_good_that_nobody_tried():
    s, w, c, turn = studio()
    for _ in range(3):
        press(s, w, turn, "task:good")
    assert c.now.key == "dark"
    press(s, w, turn, "task:skip")
    assert c.now.key == "lesson" and [x.result for x in c.steps[3:6]] == [check.SKIPPED] * 3, "a wall that never was dark was not lit again"
    c.answer(check.GOOD)
    w.wall, w.lost_wall, w.why = False, False, "Cửa sổ tường ra 1536×864"                       # a window that was refused is no cable that was pulled
    turn(60)
    assert c.now.key == "lost" and "1536×864" in c.task()[1]


def test_a_wall_that_is_gone_is_said_and_cannot_be_judged_good():
    s, w, c, turn = studio()
    w.wall, w.lost_wall = False, True
    turn(50)
    assert "bấm phím W" in c.task()[1] and "task:good" not in [x[1] for x in c.task()[2]]
    w.wall, w.lost_wall = True, False
    turn(1)
    assert c.task()[1] == c.now.words


def test_keys_without_a_wall_prove_nothing_about_it():
    s, w, c, turn = studio()
    for _ in range(3):
        c.answer(check.GOOD)
    w.wall, w.lost_wall = False, True
    turn(2, "b"), turn(2, "b"), turn(2, "b")
    assert c.now.key == "dark"


def test_a_cable_that_is_back_early_is_no_dead_end():
    s, w, c, turn = studio()
    while c.now.key != "lost":
        c.answer(check.GOOD)
    turn(1)
    w.wall, w.lost_wall = False, True
    turn(1)
    assert c.now.key == "stays"
    turn(2, "w")
    press(s, w, turn, "task:good")
    assert c.over and {x.result for x in c.steps} == {check.GOOD}


def test_a_lesson_without_a_check_has_no_step_in_its_panel():
    s = Studio(Session("light"), Mouse(), Windows())
    assert s._look(0.0).task is None
    s.banner = "Đang đo"
    assert s._look(0.0).task[1] == "Đang đo" and not s._look(0.0).task[2]


# ------------------------------------------------ the file
ABOUT = {"revision": {"code": "0" * 64}, "when": "2027-01-02 00:00 UTC", "machine": {"processor": "<b>P</b>", "memory GB": 16.0, "system": "Windows 11", "build": "1", "power": "battery"},
         "windows": {"card": "Card & co", "wall's screen": {"pixels": "1920x1080", "hertz": 60}}}
NUMBERS = {"result": {"trials": {"light 1": {"judged": {"a": "PASS: 60", "b": "PASS"}, "exact": {"fps": 60.0, "p95 ms": 17.0}},
                                 "field 1": {"judged": {"a": "FAIL: 20"}, "exact": {"fps": 20.0, "p95 ms": 80.0}},
                                 "waves 1": {"judged": {"a": "INCONCLUSIVE: a key"}, "exact": {"fps": None, "p95 ms": None}}}}}


def read(file):
    page = file.read_text(encoding="utf-8")
    return page, json.loads(html.unescape(re.search(r'<pre id="data">(.*?)</pre>', page, re.S)[1]))


def test_the_file_tells_a_person_and_a_program_the_same(tmp_path):
    c = check.Check()
    for s in c.steps:
        s.result = check.GOOD
    c.steps[1].result = check.BAD
    saved = check.save(c, NUMBERS, ABOUT, tmp_path)
    page, data = read(saved.file)
    assert saved.title == "Có 2 mục hỏng" and saved.title in page
    assert [s["result"] for s in data["steps"]].count(check.BAD) == 1 and data["speed"] == NUMBERS
    assert "20 hình/giây" in page and "không đủ số" in page and "dùng pin" in page
    assert "<b>P</b>" not in page and "Card &amp; co" in page, "what a computer says about itself is no HTML"
    again = check.save(c, NUMBERS, ABOUT, tmp_path)
    assert again.file != saved.file and len(list(tmp_path.iterdir())) == 2


def test_what_was_left_out_is_never_called_good(tmp_path):
    c = check.Check()
    for s in c.steps:
        s.result = check.GOOD
    all_good = {"result": {"trials": {"light 1": NUMBERS["result"]["trials"]["light 1"]}}}
    assert check.save(c, all_good, ABOUT, tmp_path).title == "Mọi mục đều đạt"
    assert "chưa kiểm" in check.save(c, None, ABOUT, tmp_path).title, "no speed was measured"
    assert "chưa kiểm" in check.save(c, {"not measured": "x"}, ABOUT, tmp_path).title
    c.steps[7].result = check.SKIPPED
    assert "1 mục chưa kiểm" in check.save(c, all_good, ABOUT, tmp_path).title


def test_a_measurement_that_cannot_begin_does_not_cost_the_steps(monkeypatch, tmp_path):
    def no(*a):
        raise SystemExit("Chưa đo gì")
    monkeypatch.setattr(check, "_tool", lambda: SimpleNamespace(found=no))
    monkeypatch.setattr(product, "results", lambda: tmp_path)
    got = check.speed(WALL, 1, 30.0)
    assert "Chưa đo gì" in got["not measured"] and not check.rows(got)


def test_q_in_the_measurement_is_no_fault_of_the_computer(tmp_path):
    c = check.Check()
    for x in c.steps:
        x.result = check.GOOD
    one = NUMBERS["result"]["trials"]
    cut = {"until then": {"light 1": one["light 1"], "field 1": one["field 1"] | {"stopped by hand": True}}, "planned": ["light 1", "field 1", "waves 1"]}
    assert [r for r, *_ in check.rows(cut)] == [check.GOOD, "CHƯA RÕ", check.OPEN]
    assert check.save(c, cut, ABOUT, tmp_path).title == "Không mục nào hỏng, 2 mục chưa kiểm"


def test_the_tool_for_the_speed_is_found_and_knows_the_core_lessons():
    tool = check._tool()
    assert set(tool.CORE) == {"light", "field", "waves"} and callable(tool.found)


# ------------------------------------------------ the program around it
def test_the_click_replaces_the_question_at_the_console_and_nothing_else(monkeypatch, tmp_path):
    for name in ("TMPDIR", "TMP"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setattr(wall, "screens", lambda: [LAPTOP, WALL])
    with wall.taken(None, WALL[:2], ask=lambda q: pytest.fail("asked"), agreed=True) as box:
        assert box == WALL
        with pytest.raises(wall.Refused, match="đang giữ máy chiếu"), wall.taken(None, WALL[:2], agreed=True):
            pass
    with pytest.raises(wall.Refused, match="màn hình chính"), wall.taken(None, LAPTOP[:2], agreed=True):
        pass


def test_after_a_lesson_the_first_window_is_back_and_a_refusal_is_said(monkeypatch):
    plans = [start.Plan("play", "field"), start.Plan("play", "light", box=WALL), None]
    seen, told = [], []
    monkeypatch.setattr(start, "Start", lambda w, last, saved: SimpleNamespace(run=lambda s: seen.append(last) or plans.pop(0)))
    monkeypatch.setattr(product, "log", lambda: None)
    monkeypatch.setattr(product, "tell", told.append)
    monkeypatch.setattr("livewall.studio.cli._open", lambda a, box: Windows(wall=box))
    monkeypatch.setattr(desktop, "_play", lambda a, plan, box: None)
    monkeypatch.setattr(wall, "screens", lambda: [LAPTOP])    # the cable went out after the yes
    assert desktop.main(SimpleNamespace(seconds=None, renderer=None)) == 0
    assert [p and p.scene for p in seen] == [None, "field", "light"], "it remembers what was chosen"
    assert len(told) == 1 and "Không có màn hình nào" in told[0]


def playing(monkeypatch, tmp_path, turn):
    """desktop._check with windows that draw nothing. turn(studio, n): what happens in turn n."""
    windows, n = [], [0]
    monkeypatch.setattr("livewall.studio.cli._open", lambda a, box: windows.append(Windows(wall=box)) or windows[-1])
    monkeypatch.setattr(wall, "screens", lambda: [LAPTOP, WALL])
    monkeypatch.setattr(product, "results", lambda: tmp_path)
    monkeypatch.setattr(Studio, "turn", lambda self, now, elapsed: (n.__setitem__(0, n[0] + 1), turn(self, n[0])))
    for name in ("TMPDIR", "TMP"):
        monkeypatch.setenv(name, str(tmp_path))
    return desktop._check(SimpleNamespace(seed=1, seconds=None, renderer=None), start.Plan("check", box=WALL, speed=start.QUICK)), windows


def test_a_fault_in_the_check_costs_no_step_that_was_done(monkeypatch, tmp_path):
    def turn(studio, n):
        if n == 10:
            raise RuntimeError("no window on <screen 2> in C:\\Users\\Nguyen Van A\\x.dll")
        studio.check.answer(check.GOOD)
    saved, windows = playing(monkeypatch, tmp_path, turn)
    page, data = read(saved.file)
    assert [x["result"] for x in data["steps"]] == [check.GOOD] * 9 + [check.BAD] and "no window on" in data["steps"][9]["why"]
    assert "&lt;screen 2&gt;" in page and "Nguyen" not in page and data["speed"] is None and windows[0].closed and saved.title == "Có 1 mục hỏng"


def test_the_whole_check_is_measured_and_saved_and_one_that_was_left_is_not_measured(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(check, "speed", lambda box, *k, **r: asked.append((box, k)) or NUMBERS)
    saved, _ = playing(monkeypatch, tmp_path, lambda s, n: s.check.answer(check.GOOD) or setattr(s, "done", s.check.over))
    assert asked == [(WALL, start.QUICK)] and read(saved.file)[1]["speed"]
    saved, _ = playing(monkeypatch, tmp_path, lambda s, n: setattr(s, "done", True))
    assert len(asked) == 1 and "chưa kiểm" in saved.title


def test_another_screen_at_the_same_corner_is_not_the_one_that_was_agreed_to(monkeypatch, tmp_path):
    for name in ("TMPDIR", "TMP"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setattr(wall, "screens", lambda: [LAPTOP, (1366, 0, 2560, 1440)])
    with pytest.raises(wall.Refused, match="1920×1080"), wall.taken(None, WALL, agreed=True):
        pass


def test_results_go_beside_the_logs_when_the_documents_are_closed(monkeypatch, tmp_path):
    closed = tmp_path / "Documents"
    closed.write_text("no folder", encoding="utf-8")
    monkeypatch.setattr(product, "_documents", lambda: closed / product.NAME)
    monkeypatch.setattr(product, "_local", lambda: tmp_path / "local")
    assert product.results() == tmp_path / "local" / "ket-qua"
    closed.unlink()
    assert product.results() == closed / product.NAME


def test_a_disk_that_is_full_costs_the_file_and_not_the_page(monkeypatch, tmp_path):
    monkeypatch.setattr(product, "_local", lambda: tmp_path / "local")
    write, full = product.Path.write_text, [True, False]

    def one(self, *a, **k):
        if full.pop(0) if full else True:
            raise OSError(28, "No space left on device")
        return write(self, *a, **k)
    monkeypatch.setattr(product.Path, "write_text", one)
    assert check.save(check.Check(), None, ABOUT, tmp_path / "x").file.parent == tmp_path / "local" / "ket-qua"
    lost = check.save(check.Check(), None, ABOUT, tmp_path / "x")
    assert "Không ghi được" in lost.title and lost.lines


def test_a_full_disk_does_not_silence_the_word_to_the_person():
    class Full:
        def write(self, _):
            raise OSError(28, "No space left on device")
    assert product._Both(Full(), None).write("x") == 1


def test_a_graphics_driver_that_kills_the_program_is_not_asked_again_for_a_week(monkeypatch, tmp_path):
    monkeypatch.setattr(product, "_local", lambda: tmp_path)
    opened = []
    monkeypatch.setattr("livewall.studio.cli._open", lambda a, box: opened.append(a.renderer) or Windows())
    a = SimpleNamespace(seconds=0.0, renderer=None)
    desktop._open(a, None).present(None, None, None)
    assert product.crashed(), "killed after one picture: nobody took the note away"
    said = []
    monkeypatch.setattr(start.Start, "run", lambda self, s: said.append(self.said))
    assert desktop._main(a) == 0 and opened[-1] == "cpu" and "CPU" in said[0]
    os.utime(product._trying(), (1, 1))
    assert not product.crashed()
    w = desktop._open(SimpleNamespace(renderer=None), None)
    assert product.crashed()
    for _ in range(desktop.FIRST):
        w.present(None, None, None)
    assert not product.crashed()
    desktop._open(SimpleNamespace(renderer=None), None).close()
    assert not product.crashed(), "closed in the usual way"


def test_a_fault_is_told_with_the_log_and_not_shown_as_a_traceback(monkeypatch, capsys):
    told = []
    monkeypatch.setattr(product, "log", lambda: product.Path("studio.log"))
    monkeypatch.setattr(product, "tell", told.append)
    monkeypatch.setattr(desktop, "_main", lambda a: 1 / 0)
    assert desktop.main(None) == 1
    assert "studio.log" in told[0] and "ZeroDivisionError" not in told[0] and "ZeroDivisionError" in capsys.readouterr().out


def test_the_log_keeps_a_few_files_and_no_folder_of_anybody(monkeypatch, tmp_path):
    monkeypatch.setattr(product, "_local", lambda: tmp_path)
    monkeypatch.setattr(product.sys, "stdout", None)          # pythonw.exe
    monkeypatch.setattr(product.sys, "stderr", None)
    for i in range(14):
        (tmp_path / "logs").mkdir(exist_ok=True)
        (tmp_path / "logs" / f"studio-2026010{i // 10}-{i:06}-1.log").write_text("old", encoding="utf-8")
    path = product.log()
    print("cannot open C:\\Users\\Nguyen Van A\\Documents\\x.html")
    assert len(list((tmp_path / "logs").iterdir())) == product.KEEP
    said = path.read_text(encoding="utf-8")
    assert "cannot open" in said and "Nguyen" not in said


def test_models_that_came_with_the_program_are_used_first(monkeypatch, tmp_path):
    from livewall.studio import models
    monkeypatch.setenv("LIVEWALL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(product, "bundled", lambda: tmp_path)
    assert models.HANDS.file.parent == tmp_path / "cache" / "studio"
    (tmp_path / "hand_landmarker.task").write_bytes(b"x")
    assert models.HANDS.file.parent == tmp_path and "tải dở" in models.problem(models.HANDS), "and they are checked like the others"


def test_the_guide_and_the_program_name_the_same_things():
    guide = (product.ROOT / "docs" / "studio" / "HUONG_DAN.md").read_text(encoding="utf-8")
    s, w, _ = begin([LAPTOP])
    for words in ("Kiểm tra với máy chiếu", "Mở rộng màn hình", "Đúng, chiếu đi", "Mở thư mục", "Không đạt", "Bỏ qua", panel.TITLES["light"]):
        assert words in guide, words
    assert f"LiveWall-Studio-{product.VERSION}-Setup.exe" in guide
    iss = (product.ROOT / "packaging" / "windows" / "studio.iss").read_text(encoding="utf-8")
    assert f'#define Version "{product.VERSION}"' in iss
    assert "AppMutex=LiveWallStudioIsOpen" in iss and '"LiveWallStudioIsOpen"' in (product.ROOT / "livewall" / "studio" / "product.py").read_text(encoding="utf-8")
    assert set(start.ORDERED) == set(ORDER)


def test_the_pages_of_the_installer_link_to_each_other():
    import importlib.util
    spec = importlib.util.spec_from_file_location("package_build", product.ROOT / "packaging" / "windows" / "build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    html_ = build.page("# A\n\n[x](light.md) [y](https://a.b) [z](../STUDIO.md)\n\n| a | b |\n|---|---|\n| 1 | **2** |\n\n- one\n- two")
    assert '<a href="light.html">x</a>' in html_ and '<a href="https://a.b">y</a>' in html_ and "STUDIO" not in html_ and "<td><b>2</b></td>" in html_ and html_.count("<li>") == 2
