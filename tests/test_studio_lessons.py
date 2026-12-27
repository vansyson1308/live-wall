"""What the questions of the seven scenes ask for over many openings, and that no class can be right by habit.

The meaning of the right choice, the place where it stands, and what the wall says about a scene that the program has built are
three things and are counted apart. `test_studio_light.py`, `_field`, `_waves` and `_garden` hold the answers against rules that
are written there by hand; here nothing is said about physics."""
import copy
import json
import math
import re

import numpy as np
import pytest

from livewall.studio import lesson, panel, text
from livewall.studio.contract import ASPECT, Controls, Hand
from livewall.studio.engine import EXPLAIN, EXPLORE, PREDICT, WHY, Look, Session
from livewall.studio.inputs.script import Move, Script
from livewall.studio.paint import Text
from livewall.studio.scenes import ORDER, make

SEEDS = range(1, 13)
CORE = "light", "field", "waves"
TAUGHT = *CORE, "garden"                                      # the scenes whose question must not have one answer for ever


def meaning(q) -> str:
    return q.options[q.right].text


def again(s, n: int):
    """n questions one after the other, without a hand between them."""
    for _ in range(n):
        yield s.ask()
        s.resume()


def test_seven_scenes_by_twelve_openings_ask_one_clear_question_each():
    for key in ORDER:
        for seed in SEEDS:
            q = make(key, seed=seed).ask()
            assert q.right in range(len(q.options)) and 2 <= len(q.options) <= 3
            assert len({o.text for o in q.options}) == len({o.shape for o in q.options}) == len(q.options), (key, seed)


@pytest.mark.parametrize("key", TAUGHT)
def test_the_right_place_is_not_the_same_at_every_opening(key):
    slots = [make(key, seed=seed).ask().right for seed in SEEDS]
    assert max(slots.count(n) for n in range(3)) <= 7, slots


@pytest.mark.parametrize("key", TAUGHT)
def test_the_second_and_the_third_question_are_not_the_first_one_again(key):
    """Another setup, another right meaning, and not always the same place: for whoever has seen one round."""
    for seed in SEEDS:
        asked = list(again(make(key, seed=seed), 3))
        assert asked[0].text != asked[1].text and meaning(asked[0]) != meaning(asked[1]), (key, seed)
        assert len({q.right for q in asked}) >= 2, (key, seed)


def interactions():
    """What a class may have done before the teacher asks. Written down, so that it can be played again."""
    rng = np.random.default_rng(6)
    for _ in range(5):
        walk = [tuple(map(tuple, rng.uniform((0.08, 0.15), (1.70, 0.90), (6, 2)))) for _ in range(2)]
        yield [Move(0.2, 6.0, walk[0], ((2.0, 3.0),) if rng.random() < 0.5 else ()), Move(1.0, 6.0, walk[1])][:rng.integers(1, 3)]


def played(key, moves, seed=1, look=Look(0.17), rounds=2, keys=""):
    s, seen = Session(key, seed, look), []
    for n in range(rounds):
        for key in keys:                                      # of the scene: another beat, another lamp
            s.do("act:" + key)
        s.hub.new_source()                                    # as the window does it, for its first packet has the number 1 again
        source, there = Script(moves, length=99.0, begin=s.time), 0
        for _ in range(round(6.5 * 60)):
            s.advance(source, 1 / 60, 0.0)
            there += bool(s.last_controls.hands)
        assert there > 200, "the class was at the wall in every round"
        s.do("next")
        assert s.state == PREDICT, (key, n)
        seen.append(copy.deepcopy(s.question))
        s.do("skip")
        while s.state != EXPLORE:
            s.do("next")
    return seen


def plain(q) -> str:
    return json.dumps([q.text, q.right, q.staged, q.note, [(o.text, o.shape, o.at) for o in q.options], q.snapshot], sort_keys=True,
                      default=lambda x: x.tolist() if hasattr(x, "tolist") else sorted(x) if isinstance(x, (set, frozenset)) else str(x))


@pytest.mark.parametrize("key", TAUGHT)
def test_two_outcomes_come_up_whatever_the_class_did_and_the_same_play_gives_the_same_question(key):
    slots = []
    for i, moves in enumerate(interactions()):
        one = played(key, moves)
        assert meaning(one[0]) != meaning(one[1]), i
        slots += [q.right for q in one]
        if i < 2:                                             # at every quality, and with less motion
            for look in (Look(0.17), Look(1.0), Look(0.5, calm=True)):
                assert list(map(plain, played(key, moves, look=look))) == list(map(plain, one)), (i, look)
    assert len(set(slots)) >= 2


@pytest.mark.parametrize("key, keys", [("waves", "v"), ("waves", "n"), ("light", "f"), ("light", "a"), ("field", "v"), ("garden", "g")])
def test_three_rounds_of_a_class_that_uses_the_keys_too_never_ask_the_same_twice_in_a_row(key, keys):
    for seed, moves in zip((1, 2, 5), interactions()):
        asked = played(key, moves, seed, rounds=3, keys=keys)
        for one, two in zip(asked, asked[1:]):
            assert meaning(one) != meaning(two) and one.text != two.text, (seed, one.text)


@pytest.mark.parametrize("key", ORDER)
def test_question_replay_and_explanation_are_about_one_frozen_setup(key):
    """Hands and keys on the pages of the explanation do not reach back into what was asked."""
    s = Session(key, 2, Look(0.17))
    s.do("next")
    asked = plain(s.question)
    s.do("skip")
    hands = Controls((Hand(1, (0.7, 0.6)), Hand(2, (1.2, 0.4), pinch=True)), began=frozenset({1, 2}))
    for _ in range(s.scene.pages):
        for a in s.scene.actions:
            s.do("act:" + a.key)
        for n in range(40):
            s.scene.explain_step(hands if n == 0 else Controls(hands.hands))
        assert plain(s.question) == asked, (key, s.page)
        s.do("next")


def test_a_line_ends_with_a_sentence_where_that_goes_and_never_between_a_number_and_its_word():
    broken, seen = 0, set()
    for key in ORDER:
        for seed in (1, 2, 3, 4):
            s = make(key, seed=seed)
            for q in again(s, 3 if key == "light" else 1):    # its third one speaks of the circle on the last page
                seen.update(x for x in ("vòng tròn", "mặt nước") if any(x in s.explain(page) for page in range(s.pages)))
                for words in (q.text, lesson.why(q.text), *(s.explain(page) for page in range(s.pages))):
                    rows = lesson.lines(words)
                    assert " ".join(rows) == words and len(rows) <= 3
                    assert all(text.width(r, lesson.CAP) <= ASPECT - 2 * lesson.SAFE - 0.10 for r in rows)
                    assert not any(re.search(r"\d$", a) or re.match(r"[\d(]", b) for a, b in zip(rows, rows[1:])), rows
                    assert all(words.count(x) == "\n".join(rows).count(x) for x in ("vòng tròn", "mặt nước")), rows
                    broken += len(rows) == 2 and rows[0][-1] in ".?"
    assert broken > 40 and len(seen) == 2


# ------------------------------------------------ why?
def test_the_class_is_asked_for_a_reason_before_anything_is_explained():
    for key in ORDER:
        s = Session(key, 1, Look(0.17))
        s.do("next")
        assert s.saying() == s.question.text
        s.do("choose:1")
        for _ in range(30):
            s.advance(None, 1 / 60, 0.0)
        assert s.state == PREDICT and s.saying() == next(iter(sentences(s))), key
        asks = s.question.text.split(". ")[-1]
        assert asks.endswith("?") and s.saying() == f"{asks} {lesson.REASON}", "what they argue about is still there"
        assert s.said == WHY and "E" in WHY, "and the teacher reads what to do next"
        told = " ".join(o.text for o in s.frame().over if isinstance(o, Text))
        assert s.question.because not in told and s.scene.explain(0) not in told
        s.do("next")
        assert s.state == EXPLAIN and s.saying() == s.text and lesson.REASON not in s.text


def sentences(s):
    """What stands at the top of the wall, as one string."""
    lines = [o for o in s.frame().over if isinstance(o, Text) and o.cap == lesson.CAP and o.at[1] < 0.17]
    yield " ".join(o.text for o in sorted(lines, key=lambda o: o.at[1]))


# ------------------------------------------------ an example that the program has built
def test_what_the_program_built_or_changed_is_written_under_the_question_and_its_answer():
    for key in ORDER:
        for seed in (1, 2, 3):
            s = Session(key, seed, Look(0.17))
            for _ in range(3):
                s.do("next")
                q = s.question
                for said in (lesson.rebuilt(q.staged), "Ví dụ dựng lại"):                    # the question, and a page of the answer
                    s.advance(None, 0.05, 0.0)
                    for _ in range(12):
                        s.advance(None, 0.05, 0.0)
                    labels = [o.text for o in s.frame().over if isinstance(o, Text) and o.text.startswith("Ví dụ dựng lại")]
                    assert labels == ([said] if q.staged else []), (key, seed)
                    s.do("skip")
                assert not q.note or q.staged, "what the operator reads, the class can read too"
                while s.state != EXPLORE:
                    s.do("next")


def test_nobody_has_touched_anything_so_every_core_lesson_says_that_it_is_an_example():
    for key in TAUGHT:
        for seed in SEEDS:
            assert make(key, seed=seed).ask().staged, (key, seed)


def test_the_shoal_of_a_question_is_always_one_that_the_program_has_put_together():
    for seed in SEEDS:
        s = make("shoal", seed=seed)
        for n in range(60 * (seed % 3)):
            s.step(Controls((Hand(1, (0.6 + 0.005 * n, 0.5)),)))
        places = s.school.x.copy()
        q = s.ask()
        assert not np.allclose(np.array(q.snapshot["places"])[:20], places[:20], atol=1e-3)
        assert "gom đàn" in q.staged and "đặt một bàn tay" in q.staged, "the fish and the hand are put there"


def test_the_label_has_room_on_the_wall_whatever_was_changed():
    """At most two thirds of the width: at the right the wall can say that a written trace is playing. No letter is missing."""
    rng, words = np.random.default_rng(1), set()
    for key in ORDER:
        for seed in range(12):
            s = make(key, seed=seed)
            for n in range(4):
                for _ in range(rng.integers(0, 90)):
                    s.step(Controls((Hand(1, tuple(rng.uniform((0.1, 0.1), (1.7, 0.9)))),)))
                for a in s.actions:
                    if rng.random() < 0.6:
                        s.act(a.key)
                words.add(s.ask().staged)
                s.resume()
    for what in words - {""}:
        said = lesson.rebuilt(what)
        assert text.width(said, lesson.STAGED_CAP) < 2 / 3 * ASPECT and not text.missing(said), said
        assert text.width(said, 1.0) <= 46, "a line of the sheet of words for the other renderer"
    assert len(words) > 8


# ------------------------------------------------ what the operator sees
def test_the_operator_sees_which_scenes_are_the_lesson_and_which_are_on_trial():
    """Three scenes in the order in which they are taught, and four that nobody has signed off. The keys stay as they were."""
    assert [k for k, _ in sorted(panel.STAGE.items(), key=lambda x: x[1])] == ["light", "field", "waves"]
    assert ORDER == ("field", "waves", "light", "orbits", "shoal", "symmetry", "garden")
    assert not text.missing(panel.TRIAL + "".join(panel.STAGE.values()))
    for key in ORDER:                                         # beside the longest name there is still room for the name itself
        tag = panel.STAGE.get(key, panel.TRIAL)
        assert text.width(tag, 7.0) + text.width(panel.TITLES[key], 7.0) < 260, key
    assert math.isfinite(text.width(panel.TRIAL, 7.0))
