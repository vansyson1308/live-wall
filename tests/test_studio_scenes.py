"""What holds for every scene that is there: words, lesson, less motion, small and full pictures."""
import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from livewall.studio import paint, panel, selftest, text
from livewall.studio.contract import ASPECT, Controls, Hand
from livewall.studio.engine import EXPLAIN, EXPLORE, PREDICT, Look, Session
from livewall.studio.inputs.script import Move, Script
from livewall.studio.lesson import CAP, SAFE, lines
from livewall.studio.render_cpu import CPU
from livewall.studio.scenes import ORDER, make
from livewall.studio.scenes.base import DT

ROOT = Path(__file__).resolve().parents[1]
HANDS = {"nobody": (), "one": ((0.62, 0.55),), "two": ((0.55, 0.50), (1.22, 0.55)), "at the edges": ((0.03, 0.04), (1.75, 0.95)),
         "in one place": ((0.89, 0.50), (0.89, 0.50))}


def stage(key, places=(), look=Look(0.17), seconds=1.5, seed=3):
    """A session in which these hands lie still."""
    s = Session(key, seed, look)
    hold(s, places)
    run(s, seconds)
    return s


def hold(s, places):
    s.hub.step = lambda now, dt: Controls(tuple(Hand(i + 1, p) for i, p in enumerate(places)))


def run(s, seconds):
    for _ in range(round(seconds / DT)):
        s._step(0.0)
        s.time += DT


def box(t: paint.Text):
    wide = text.width(t.text, t.cap)
    x = t.at[0] - wide * {"start": 0, "middle": 0.5, "end": 1}[t.align]
    return x, t.at[1] - t.cap, x + wide, t.at[1] + 0.28 * t.cap


def words(frame):
    return [o for o in (*frame.art, *frame.over) if isinstance(o, paint.Text) and o.alpha > 0.05 and o.text]


@pytest.mark.parametrize("hands", HANDS)
@pytest.mark.parametrize("key", ORDER)
def test_every_word_of_a_lesson_is_whole_and_alone(key, hands):
    """Wherever the hands were when the teacher pressed E."""
    s = stage(key, HANDS[hands])
    s.do("next")
    seen = 0
    while s.state != EXPLORE:
        for _ in range(4):
            run(s, 0.9)
            boxes = [(t.text, box(t)) for t in words(s.frame())]
            seen += len(boxes)
            for name, (x0, y0, x1, y1) in boxes:
                assert x0 > 0.015 and y0 > 0.015 and x1 < ASPECT - 0.015 and y1 < 0.985, (s.state, s.page, name, "leaves the wall")
            for (n, a), (m, b) in itertools.combinations(boxes, 2):
                over = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
                assert min(over) < 0.006, (s.state, s.page, n, m, "cover each other")
        if s.state == PREDICT:
            s.do("choose:0" if s.question.options else "skip")
        s.do("next")
    assert seen > 20


@pytest.mark.parametrize("key", ORDER)
def test_what_is_written_can_be_read_from_the_last_row(key):
    """Two lines of a sentence at most, and no letter smaller than 1/45 of the height of the wall."""
    s = stage(key, HANDS["two"])
    s.do("next")
    while s.state != EXPLORE:
        assert 1 <= len(lines(s.text)) <= 2, s.text
        run(s, 2.0)
        for t in words(s.frame()):
            assert t.cap >= 0.022, t.text
        s.do("skip" if s.state == PREDICT else "next")
    assert len(lines(s.scene.invite)) == 1 and text.width(s.scene.invite, CAP) < ASPECT - 2 * SAFE


@pytest.mark.parametrize("key", ORDER)
def test_a_key_of_the_scene_begins_only_its_own_pages_again(key):
    """Else what the key has changed is undone at once, or the words and the place of the class jump back."""
    s = stage(key, HANDS["two"])
    s.do("next")
    s.do("skip")
    for page in range(s.scene.pages):
        assert s.state == EXPLAIN and s.page == page
        run(s, 0.3)
        for a in s.scene.actions:
            text, since, begun = s.text, s.since, []
            explain, s.scene.explain = s.scene.explain, lambda n, e=s.scene.explain: begun.append(n) or e(n)
            s.do("act:" + a.key)
            s.scene.explain = explain
            assert begun == ([page] if page in a.pages else []), (page, a.key)
            assert page in a.pages or s.since == since and s.text == (s.scene.saying() or text), (page, a.key)
            assert s.said and s.said != text, "every key answers"
        s.do("next")


@pytest.mark.parametrize("key", ORDER)
def test_a_page_can_be_left_on_while_the_class_talks(key):
    """After a minute (the two with the most to count: a quarter) the picture is still whole and says the same."""
    s = stage(key, HANDS["two"])
    s.do("next")
    s.do("skip")
    for page in range(s.scene.pages):
        said, words_now = s.text, []
        for seconds in (8, 15 if key in ("waves", "shoal") else 60):
            for _ in range(round(seconds / DT)):
                s.scene.explain_step(Controls())
            assert selftest._finite(s.scene.facts()), page
            words_now.append(len(words(s.frame())))
        assert s.text == said and words_now[0] == words_now[1], page
        s.do("next")


@pytest.mark.parametrize("key", ORDER)
def test_one_thing_is_changed_and_the_class_can_go_through_it_again(key):
    """In a page of the explanation; or, when the light scene asks what is left after one lamp went out, in the question itself."""
    s = stage(key, HANDS["two"])
    for again in range(2):
        s.do("next")
        assert s.state == PREDICT and s.question.right is not None and s.question.options
        assert len({o.shape for o in s.question.options}) == len(s.question.options), "told by colour alone"
        one = key == "light" and "Tắt đèn" in s.question.text
        s.do("choose:0")
        s.do("next")
        said, pages = [], s.scene.pages
        while s.state == EXPLAIN:
            said.append(s.text)
            s.do("next")
        assert len(said) == pages >= (2 if one else 3) and len(set(said)) == len(said)
        assert one or any("một điều" in w for w in said), "no page says what the one change is"
        run(s, 0.5)


@pytest.mark.parametrize("key", ORDER)
def test_less_motion_moves_less_of_the_picture(key):
    def moved(calm, places):
        s = stage(key, places, Look(0.6, calm=calm), 1.0)
        r = CPU((320, 180))
        out, last = [], None
        for i in range(40):
            run(s, 0.1)
            r.draw(s.frame())
            now = np.asarray(r.read(), np.float32)
            if i >= 8:                                        # trails are there by then
                out.append(np.abs(now - last).mean())
            last = now
        return np.mean(out)
    for places in ((), HANDS["two"]):
        lively, quiet = moved(False, places), moved(True, places)
        assert quiet < 0.85 * lively, (places, quiet, lively)


@pytest.mark.parametrize("key", ORDER)
def test_a_still_pair_of_hands_goes_on_to_move_something(key):
    s = stage(key, HANDS["two"], seconds=4.0)
    r = CPU((320, 180))
    pictures = []
    for _ in range(3):
        run(s, 0.4)
        r.draw(s.frame())
        pictures.append(np.asarray(r.read(), np.float32))
    assert min(np.abs(a - b).mean() for a, b in itertools.combinations(pictures, 2)) > 0.05


@pytest.mark.parametrize("key", ORDER)
def test_nobody_is_stared_at_by_a_flash(key):
    """No picture is much brighter or darker than the one a tenth of a second before, as a whole."""
    s = stage(key, (), Look(0.6), 0.8)
    r = CPU((160, 90))
    light = []
    for i in range(60):
        hold(s, HANDS["two"] if i % 20 < 12 else ())          # hands come and go
        run(s, 0.1)
        r.draw(s.frame())
        light.append(np.asarray(r.read(), float).mean())
    assert max(abs(b - a) for a, b in zip(light, light[1:])) < 12, "of 255"
    assert max(light) < 110, "a wall in a dark room"
    assert all(math.isfinite(v) for v in light)


@pytest.mark.parametrize("key", ORDER)
def test_a_hand_that_comes_in_with_its_fingers_together_is_answered_too(key):
    """It has not clicked; but the camera may have lost it in the middle of a pinch, or a student does not know better yet."""
    pictures = {}
    for who in ("nobody", "closed"):
        s, r = Session(key, 3, Look(0.17)), CPU((480, 270))
        source = Script([Move(1.0, 3.0, ((0.50, 0.42), (0.62, 0.38)), ((0.5, 9.0),))] if who == "closed" else [])
        while s.time < 1.5:
            s.advance(source, 1 / 30, 0.0)
            r.draw(s.frame())
        pictures[who] = r.read().astype(int)
    y, x = np.nonzero(np.abs(pictures["closed"] - pictures["nobody"]).max(2) > 24)
    assert (np.hypot(x / 270 - 0.55, y / 270 - 0.40) < 0.20).sum() > 30


def test_the_self_test_looks_for_the_answer_where_the_first_hand_is():
    """A scene for the whole body answers along all of it."""
    assert [k for k in ORDER if selftest.script_place(k, 1) is None] == ["symmetry"]


@pytest.mark.parametrize("key", ORDER)
def test_every_scene_has_a_card_for_the_teacher(key):
    card = (ROOT / "docs" / "studio" / f"{key}.md").read_text(encoding="utf-8")
    scene = make(key, seed=1, amount=0.17, calm=False)
    assert card.startswith(f"# Thẻ giáo viên · Cảnh {ORDER.index(key) + 1}: {scene.title}\n")
    first = "## Bài 5 phút" if key == "light" else "## 3 phút"
    for part in ("**Môn:**", "**Tuổi gợi ý:**", "chưa đối", "**Một mục tiêu:**", first, "## 10 phút", "**Quan sát mong đợi",
                 "**Hiểu lầm hay gặp:**", "**Câu hỏi phân biệt hiểu với đoán:**", "## Điều khiển", "## Mô hình đơn giản hóa ở đâu"):
        assert part in card, part
    assert "Space" not in card and "**E**" in card, "the next step is E"
    guide = (ROOT / "docs" / "STUDIO.md").read_text(encoding="utf-8").splitlines()
    tag = panel.STAGE.get(key, panel.TRIAL)                   # which lesson it is, or that it is on trial
    row = next(r for r in guide if r.startswith(f"| {ORDER.index(key) + 1} | {scene.title} ({tag}) | [docs/studio/{key}.md](studio/{key}.md) |"))
    own = row.split("|")[5].replace(",", ":").replace(".", ":")
    for a in scene.actions:
        assert f"**{a.key.upper()}**" in card, a.label
        assert a.key.upper() in [w.strip() for w in own.split(":")], a.label
