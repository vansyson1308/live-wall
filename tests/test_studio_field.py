"""Scene 1, "Vũ điệu lực hút": the force against an independent calculation, and what a hand does to the lights."""
import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from livewall.studio.contract import ASPECT, CAMERA, NOTHING, Controls, Hand, Observation
from livewall.studio.engine import EXPLAIN, EXPLORE, Look, Session
from livewall.studio.inputs.script import Move, Script
from livewall.studio.paint import Frame
from livewall.studio.scenes import field
from livewall.studio.scenes.field import CORE, EPS, LEFT, LONGEST, PULL, RIGHT, STAY, Field, path, pull

SMALL = Look(amount=0.17)


def by_hand(at, x, y, s):
    """The formula of the owner's text, written out."""
    dx, dy = x - at[0], y - at[1]
    k = s / (dx * dx + dy * dy + EPS * EPS) ** 1.5
    return k * dx, k * dy


def play(session, source, seconds, fps=60):
    for _ in range(round(seconds * fps)):
        session.advance(source, 1 / fps, 0.0)


def two_hands(length=5.0, a=(0.5, 0.5), b=(1.2, 0.4), pinch=()):
    return Script([Move(0.1, length, (a,), pinch), Move(0.1, length, (b,))], length=length)


# ------------------------------------------------ the force
def test_the_force_is_the_softened_attraction_of_every_source_and_nothing_else():
    rng = np.random.default_rng(4)
    at, sources = rng.uniform(0, 1.7, (50, 2)), [(0.4, 0.3, 0.1), (1.3, 0.8, 0.23)]
    got = pull(at, sources)
    for k, s in enumerate(sources):
        assert np.allclose(got[k], [by_hand(p, *s) for p in at], atol=1e-14)


def test_two_equal_sources_cancel_in_the_middle_and_nowhere_near_it():
    a, b = (0.4, 0.62), (1.31, 0.35)
    middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    pair = (*a, PULL), (*b, PULL)
    assert np.abs(pull(middle, pair).sum(0)).max() < 1e-12
    assert np.hypot(*pull(middle, pair)[0, 0]) > 0.1           # each of them does pull: it is the sum that is zero
    assert np.hypot(*pull((middle[0] + 0.05, middle[1]), pair).sum(0)[0]) > 0.01


def test_the_stronger_source_wins_and_mirrored_places_get_mirrored_forces():
    a, b = np.array([0.5, 0.5]), np.array([1.2, 0.5])
    left = pull((a + b) / 2, ((*a, 2 * PULL), (*b, PULL))).sum(0)[0]
    right = pull((a + b) / 2, ((*a, PULL), (*b, 2 * PULL))).sum(0)[0]
    assert left[0] < 0 < right[0]
    assert np.allclose(left, -right)


def test_a_grain_in_the_middle_of_a_source_feels_a_finite_force():
    assert np.isfinite(pull((0.7, 0.5), [(0.7, 0.5, 5.0)])).all()
    assert np.allclose(pull((0.7, 0.5), [(0.7, 0.5, 5.0)]), 0)
    r = np.linspace(0, 2, 4001)
    top = np.hypot(*pull(np.stack([0.7 + r, 0 * r + 0.5], 1), [(0.7, 0.5, 1.0)])[0].T).max()
    assert top == pytest.approx(2 / (3 * math.sqrt(3)) / EPS ** 2, rel=1e-3)                      # its largest value


def test_a_released_grain_follows_the_same_way_as_another_integrator_and_loses_no_energy():
    sources = [(0.5, 0.5, 2 * PULL), (1.3, 0.45, PULL)]
    start, v = np.array([0.9, 0.62]), np.array([0.1, -0.25])
    mine = path(start, v, sources, 2.0)

    def rate(_, y):
        f = [by_hand(y[:2], *s) for s in sources]
        return [*y[2:], sum(p[0] for p in f), sum(p[1] for p in f)]
    other = solve_ivp(rate, (0, 2.0), [*start, *v], rtol=1e-10, atol=1e-12, t_eval=np.linspace(0, 2, len(mine)))
    assert np.abs(mine - other.y[:2].T).max() < 2e-3

    def energy(x, u):
        return (u ** 2).sum(-1) / 2 - sum(s / np.sqrt((x[..., 0] - a) ** 2 + (x[..., 1] - b) ** 2 + EPS ** 2)
                                          for a, b, s in sources)
    u = np.gradient(mine, 1 / 480, axis=0)[2:-2]
    e = energy(mine[2:-2], u)
    assert np.ptp(e) < 0.02 * abs(e[0])                       # no drag in the calculation that is taught


# ------------------------------------------------ the lesson
def asked(script=None, seconds=2.0, act=()):
    s = Session("field", 3, SMALL)
    play(s, script or two_hands(), seconds)
    for a in act:
        s.do(a)
    s.do("next")
    return s


def test_question_answer_arrows_and_variation_come_from_the_hands_of_the_class():
    s = asked()
    q, w = s.question, s.question.snapshot
    assert w["a"] == pytest.approx((0.5, 0.5)) and w["b"] == pytest.approx((1.2, 0.4)) and w["added"] == 0
    assert w["probe"] == pytest.approx((0.85, 0.45))
    assert q.right == STAY and q.options[STAY].text == "Vẫn đứng yên"
    s.do("choose:0")
    s.do("next")
    arrows = s.scene.arrows()
    assert arrows["a"] == pytest.approx(by_hand(w["probe"], *w["a"], PULL))
    assert arrows["b"] == pytest.approx(by_hand(w["probe"], *w["b"], PULL))
    assert np.hypot(*arrows["sum"]) < 1e-12
    s.do("next")
    after = s.scene.lesson
    assert {k for k in ("a", "b", "probe") if after[k] == pytest.approx(w[k])} == {"a", "b", "probe"}
    assert after["s"] == (PULL, 2 * PULL)                      # exactly one thing is different
    assert "bên phải mạnh gấp đôi" in s.text and s.scene.arrows()["sum"][0] > 0
    assert s.scene.lesson["path"][-1][0] > w["probe"][0]


def test_the_teacher_chooses_which_source_gets_stronger():
    s = asked(act=("act:v",))
    s.do("skip")
    s.do("next")
    assert s.scene.lesson["s"] == (2 * PULL, PULL) and s.scene.double == LEFT and "bên trái" in s.text
    s.do("act:v")
    assert s.scene.lesson["s"] == (PULL, 2 * PULL) and s.scene.double == RIGHT
    assert "bên phải" in s.text and "bên trái" not in s.text, "the wall says what it shows"
    assert s.scene.lesson["t"] == 0 and s.since == s.time


def lengths(s, seconds=3.0):
    show = s.scene.marks(s.page, seconds)
    return {k: math.dist(*show[k]) if show[k] else 0.0 for k in ("a", "b", "sum")} | {"cut": set(show["cut"])}


@pytest.mark.parametrize("script", [None, Script([Move(0.0, 9.0, ((0.60, 0.5),)), Move(0.0, 9.0, ((1.05, 0.5),))]),
                                    Script([Move(0.0, 9.0, ((0.9, 0.2),)), Move(0.0, 9.0, ((0.9, 0.8),))])])
def test_arrows_keep_one_scale_so_only_what_changed_looks_changed(script):
    s = asked(script)
    s.do("skip")
    one = lengths(s)
    s.do("next")
    two = lengths(s)
    assert one["a"] == pytest.approx(one["b"]) and one["sum"] == 0 and not one["cut"] | two["cut"]
    assert two["a"] == pytest.approx(one["a"]), "the source that did not change"
    assert two["b"] == pytest.approx(2 * one["b"]) and two["sum"] == pytest.approx(one["b"], abs=1e-6)
    assert one["a"] >= 0.07, "still an arrow that can be seen from the last row"
    s.do("next")
    assert lengths(s)["a"] == pytest.approx(one["a"])


def test_on_the_last_page_an_arrow_that_has_no_room_is_cut_and_says_so():
    s = asked()
    s.do("skip")
    for _ in range(3):
        s.do("next")
    w = s.scene.lesson
    middle = lengths(s)
    to_a = np.array(w["a"]) - w["probe"]
    w["probe"] = tuple(np.array(w["probe"]) + 0.2 * to_a)
    near = lengths(s)
    assert near["a"] > middle["a"] and near["b"] < middle["b"] and not near["cut"], "nothing else is rescaled"
    w["probe"] = tuple(np.array(w["probe"]) + 0.62 * to_a)
    close = lengths(s)
    assert close["a"] == pytest.approx(LONGEST) and "a" in close["cut"] and "b" not in close["cut"]
    f = Frame()
    s.scene.draw_page(f, 3, 3.0)
    cut = len(f.over)
    w["probe"] = middle_of(w)
    f = Frame()
    s.scene.draw_page(f, 3, 3.0)
    assert cut > len(f.over), "with two strokes across it"


def test_the_sources_of_a_question_are_clear_of_the_words_and_that_is_said():
    """Hands at the edge or close together: the sources go where they, the arrows and the flight can be seen."""
    for places, moved in ((((0.5, 0.5), (1.2, 0.55)), False), (((0.4, 0.03), (1.3, 0.04)), True), (((0.9, 0.05), (0.9, 0.97)), True),
                          (((0.8, 0.5), (0.9, 0.5)), True), (((0.05, 0.98), (0.3, 0.9)), True)):
        s = Session("field", 1, Look(0.17))
        play(s, Script([Move(0.1, 99, (p, p)) for p in places]), 1.0)
        s.do("next")
        assert bool(s.said) == moved == ("dời" in s.question.staged), places
        w = s.scene.lesson
        for x, y in (w["a"], w["b"]):
            assert 0.09 < x < ASPECT - 0.09 and 0.21 < y < 0.80, places
        assert math.dist(w["a"], w["b"]) > 0.449
        for _ in range(3):
            s.do("skip" if s.state != "explain" else "next")
        way = s.scene.lesson["path"]
        assert way[:, 1].min() > 0.165 and way[:, 1].max() < 0.955 and np.ptp(way, 0).max() > 0.2, "not behind the sentence"


def test_the_label_names_every_source_that_the_question_has_put_moved_or_made_weaker():
    """Compared from outside: the hands that are there when the key comes, and the sources of the question."""
    rng, seen, told = np.random.default_rng(9), set(), set()
    for n in range(120):
        s = Session("field", int(rng.integers(1, 40)), Look(0.17))
        places = [tuple(p) for p in rng.uniform((0.1, 0.15), (1.7, 0.95), (rng.integers(0, 3), 2))]
        if n % 3 == 0:                                        # where nothing has to be changed
            places = [(0.45 + 0.1 * rng.random(), 0.5), (1.25, 0.45 + 0.1 * rng.random())]
        strong, gone = len(places) > 0 and rng.random() < 0.4, float(rng.choice((0.0, 0.0, 1.0, 5.0, 9.0)))
        play(s, Script([Move(0.1, 1.5, (p, p), ((0.3, 9.0),) if strong and i == 0 else ()) for i, p in enumerate(places)]), 1.49 + gone)
        there = [x.xy for x in s.scene.sources.values() if x.held]
        s.do("next")
        q, said = s.question, s.question.staged
        put = q.snapshot["a"], q.snapshot["b"]
        kept = sum(min(math.dist(p, x) for x in put) < 0.011 for p in there)
        assert len(there) == (0 if gone else len(places))
        assert ("đặt cả hai nguồn" in said) == (not there) and ("thêm một nguồn" in said) == (len(there) == 1), (n, said)
        words = {(2, 0): "dời hai nguồn", (2, 1): "dời một nguồn", (1, 0): "dời nguồn kia"}.get((len(there), kept))
        assert (words in said) if words else "dời" not in said, (n, said, kept)
        assert ("chỉnh hai nguồn mạnh bằng nhau" in said) == bool(strong and there), (n, said)
        assert bool(s.said) == bool(said)
        # and for the teacher: how many sources there were, and which of them are where they were
        back = sum(min(math.dist(p, x) for x in put) < 0.011 for p in places)
        if there:
            note = {(1, 1): "tự đặt nguồn thứ hai ở phía đối diện", (1, 0): "và dời nguồn kia vào", (2, 1): "Studio dời một nguồn vào",
                    (2, 0): "Studio dời hai nguồn vào", (2, 2): "cho hai nguồn mạnh bằng nhau" if strong else ""}[len(there), back]
        elif places and gone < 8:
            note = {(1, 1): "đặt lại nguồn cũ và thêm một nguồn", (1, 0): "đặt lại nguồn cũ, dời vào chỗ thấy rõ, và thêm một nguồn",
                    (2, 2): "đặt lại hai nguồn ở chỗ cũ", (2, 1): "đặt lại hai nguồn, dời một nguồn vào chỗ thấy rõ",
                    (2, 0): "đặt lại hai nguồn, dời vào chỗ thấy rõ"}[len(places), back]
        else:
            note = "Không có nguồn nào: Studio tự đặt cả hai nguồn"
        assert bool(note) == bool(s.said) and note in s.said, (n, s.said, note)
        seen.add((len(there), kept, bool(strong and there)))
        told.add((len(there), len(places), back, gone > 8))
    assert {(0, 0, False), (1, 0, False), (1, 1, False), (2, 0, False), (2, 1, False), (2, 2, False), (2, 2, True)} <= seen, "all kinds came up"
    assert {(0, 1, 0, False), (0, 1, 1, False), (0, 2, 0, False), (0, 2, 1, False), (0, 2, 2, False)} <= told, "and with no hand there any more"
    assert any(late for *_, late in told)


@pytest.mark.parametrize("hands, pinch", [(((0.5, 0.85), (1.2, 0.85)), ()), (((0.5, 0.55), (1.2, 0.92)), ()), (((0.6, 0.5),), ()),
                                          ((), ()), (((0.5, 0.5), (1.2, 0.5)), ((0.2, 9.0),))])
def test_the_lights_stand_still_only_when_they_have_moved_by_the_two_sources_of_the_question(hands, pinch):
    """Else the class sees the dark middles of the hands beside the sources that the arrows are about."""
    s = Session("field", 1, SMALL)
    play(s, Script([Move(0.1, 99, (p, p), pinch if i == 0 else ()) for i, p in enumerate(hands)]), 3.0)
    s.do("next")
    held = Script([Move(0.0, 99, (p, p)) for p in hands], begin=s.time)
    play(s, held, 2.0)
    x, w = s.scene.x.copy(), s.scene.lesson
    play(s, held, 1.0)
    assert np.array_equal(x, s.scene.x), "now it stands"
    there = sorted((tuple(q.xy), q.strength) for q in s.scene.sources.values())
    for (at, strength), place in zip(there, sorted((w["a"], w["b"]))):
        assert at == pytest.approx(place, abs=1e-6) and strength == pytest.approx(1, abs=0.02)
    x = x[:s.scene._n][s.scene.mass[:s.scene._n] > 0.085]      # without the stream from one to the other
    count = [int((np.hypot(*(x - p).T) < CORE * 0.8).sum()) for p in (w["a"], w["b"], *hands)]
    away = [c for c, p in zip(count[2:], hands) if min(math.dist(p, w["a"]), math.dist(p, w["b"])) > CORE]
    assert max(count[:2]) < 10 and all(c > max(count[:2]) for c in away), "one dark middle for each source, and no other"
    s.do("skip")
    before = s.scene.x.copy()
    play(s, held, 1.0)
    assert np.array_equal(before, s.scene.x)
    while s.state != EXPLORE:
        s.do("next")
    play(s, held, 2.5)
    assert set(s.scene.facts()["sources"]) == {h.id for h in s.last_controls.hands}, "the hands have them back"


def test_wherever_two_hands_are_both_sources_are_clear_of_the_words():
    """Also close together and one above the other, up at the sentence or down at the choices."""
    rng, s = np.random.default_rng(3), Field(1, 0.17)
    pairs = [((0.80, 0.25), (0.85, 0.40)), ((0.80, 0.65), (0.85, 0.80)), ((0.9, 0.5), (0.9, 0.5))]
    for i in range(1500):
        a = rng.uniform((0, 0), (ASPECT, 1))
        b = np.clip(a + rng.normal(0, 0.12, 2), (0, 0), (ASPECT, 1)) if i % 2 else rng.uniform((0, 0), (ASPECT, 1))
        pairs.append((tuple(a), tuple(b)))
    for pair in pairs:
        s.last = list(pair)
        q = s.ask()
        w = s.lesson
        both = np.array([w["a"], w["b"]])
        assert (both > field.ROOM[0] - 1e-9).all() and (both < field.ROOM[1] + 1e-9).all(), pair
        middle = both.mean(0)
        assert (middle > field.MIDDLE[0] - 1e-9).all() and (middle < field.MIDDLE[1] + 1e-9).all(), pair
        near = [math.dist(w["probe"], p) for p in both]
        assert math.dist(*both) > 0.4499 and q.right == (STAY if near[0] == pytest.approx(near[1]) else 2 * near.index(min(near))), pair


def test_after_a_black_wall_nothing_is_drawn_from_where_the_lights_were_before():
    s = Session("field", 1, SMALL)
    play(s, two_hands(9, (0.5, 0.85), (1.2, 0.85)), 3.0)
    s.frame()
    s.do("next")
    s.do("black")
    for _ in range(150):
        s.advance(None, 1 / 60, 0.0)
        s.frame()
    s.do("black")
    trails = next(o for o in s.frame().art if type(o).__name__ == "Trails")
    assert len(trails.a) == s.scene._n and np.array_equal(trails.a, trails.b)


def test_only_a_hand_moves_the_grain_of_the_last_page():
    """No pin, no pointer that went to the buttons of the laptop; and it stays where a hand left it."""
    s = Session("field", 1, SMALL)
    play(s, two_hands(9, (0.5, 0.5), (1.2, 0.5)), 1.5)
    s.do("pin")
    for what in ("next", "skip", "next", "next", "next"):
        s.do(what)
    middle = s.scene.lesson["probe"]
    nobody = Script([], begin=s.time)
    nobody._seq = 10_000                                      # comes after what the hands said
    play(s, nobody, 1.0)
    assert [h.pinned for h in s.last_controls.hands] == [True] and s.page == 3
    assert s.scene.lesson["probe"] == middle
    s.hub.new_source()
    play(s, Script([Move(0, 99, ((0.9, 0.3),) * 2)], begin=s.time), 1.0)
    held = s.scene.lesson["probe"]
    assert math.dist(held, (0.9, 0.3)) < 0.01
    s.away = True
    play(s, Script([Move(0, 99, ((1.3, 0.7),) * 2)], begin=s.time), 1.0)
    assert math.dist(s.scene.lesson["probe"], held) < 1e-4


@pytest.mark.parametrize("seconds", [0.25, 0.6, 1.2])
@pytest.mark.parametrize("fps", [10, 60])
def test_the_grain_stays_where_the_hand_rested_and_not_where_it_went_out(seconds, fps):
    """A pointer on its way to the buttons, an arm that is let down: what the class has found is still there."""
    s = Session("field", 1, SMALL)
    play(s, two_hands(9, (0.5, 0.5), (1.2, 0.5)), 1.5)
    for what in ("next", "skip", "next", "next", "next"):
        s.do(what)
    s.hub.new_source()
    found, out, begin = (0.85, 0.47), (1.75, 0.95), s.time
    ways = [Move(0, 0.4, ((0.1, 0.9), found)), Move(0.4, 1.4, (found,) * 2)]
    ways.append(Move(1.4, 1.4 + seconds, tuple(tuple(np.array(found) + (np.array(out) - found) * (k * k * (3 - 2 * k)))
                                               for k in np.linspace(0, 1, 30))))
    script, step, last = Script(ways, begin=begin), s.hub.step, []

    def one(now, dt):                                         # the same hand all the time, as mouse and camera have it
        c = step(now, dt)
        return Controls(tuple(replace(h, id=1) for h in c.hands))
    s.hub.step = one
    while s.time < begin + 1.4 + seconds + 1.0:
        s.advance(script, 1 / fps, 0.0)
        last.append(s.scene.lesson["probe"])
    assert max(p[0] for p in last) > 1.2, "it did follow"
    assert math.dist(last[-1], found) < 0.015


class Told:
    """A camera that has just this answer."""
    kind = CAMERA

    def __init__(self, seen):
        self.seen = seen

    def poll(self, now):
        return self.seen


def on_page_4(place, seconds, fps=30, lost=lambda t: False, name=lambda t: 1):
    """The place of the grain in every picture, for a camera hand at place(t) that is not seen while lost(t)."""
    s = Session("field", 1, SMALL)
    play(s, two_hands(9, (0.5, 0.5), (1.2, 0.5)), 1.5)
    for what in ("next", "skip", "next", "next", "next"):
        s.do(what)
    s.hub.new_source()
    begin, out = s.time, []
    for i in range(round(seconds * fps)):
        t = i / fps
        hands = () if lost(t) else (Hand(name(t), tuple(map(float, place(t)))),)
        s.advance(Told(Observation(i + 1000, begin + t, begin + t, CAMERA, hands)), 1 / fps, begin + t)
        out.append(np.array(s.scene.lesson["probe"]))
    return np.array(out)


def test_a_hand_that_a_camera_loses_on_its_way_down_still_rested_where_it_did():
    """It comes back under another name; the grain does not stay at the edge."""
    rested = np.array((0.9, 0.475))

    def down(t):
        return rested + (np.array((1.2, 1.0)) - rested) * np.clip((t - 1.0) / 0.8, 0, 1) ** 2
    grain = on_page_4(down, 4.0, lost=lambda t: 1.3 < t < 1.42 or t > 1.8, name=lambda t: 1 if t < 1.35 else 2)
    assert math.dist(grain[-1], rested) < 0.03


def test_the_grain_does_not_turn_back_when_a_camera_loses_a_hand_that_moves_on():
    def on(t):
        return 0.5 + 0.6 * np.clip((t - 1.0) / 0.5, 0, 1), 0.4
    for gap in (0.15, 0.25, 0.4):
        x = on_page_4(on, 3.0, lost=lambda t: 1.2 < t < 1.2 + gap, name=lambda t: 1 if t <= 1.2 else 2)[30:, 0]
        assert np.diff(x).min() > -0.01 and abs(x[-1] - 1.1) < 0.02, gap


def test_a_hand_that_sways_leaves_the_grain_where_it_swayed():
    """Not where it once stood still, long before."""
    before, found, out = np.array((0.6, 0.5)), np.array((1.1, 0.35)), np.array((1.2, 1.0))

    def place(t):
        if t < 1.6:
            return before + (found - before) * np.clip((t - 1.0) / 0.6, 0, 1)
        swing = np.array((0.04 * math.sin(2 * math.pi * t), 0.02 * math.cos(3 * t)))
        return found + swing if t < 4.0 else found + (out - found) * ((t - 4.0) / 0.6) ** 2
    assert math.dist(on_page_4(place, 6.0, lost=lambda t: t > 4.6)[-1], found) < 0.05


def test_a_question_says_that_a_pinched_hand_is_no_stronger_in_it():
    s = Session("field", 1, SMALL)
    play(s, Script([Move(0, 9, ((0.5, 0.5),) * 2, ((0.2, 9.0),)), Move(0, 9, ((1.2, 0.5),) * 2)]), 2.0)
    s.do("next")
    assert "chụm" in s.said


def test_two_equal_hands_with_room_are_the_question_itself():
    s = Session("field", 1, SMALL)
    play(s, two_hands(9), 2.0)
    s.do("next")
    x = s.scene.x.copy()
    play(s, two_hands(9), 1.0)
    assert np.array_equal(x, s.scene.x) and s.scene.move == 0 and s.said == ""


def test_the_key_of_the_stronger_source_leaves_the_other_pages_alone():
    s = asked()
    s.do("skip")
    for page in range(4):
        w = s.scene.lesson
        play(s, None, 0.3)
        if page == 3:
            w["probe"] = 0.7, 0.62
        before = w["probe"], w["t"], s.text, s.since
        s.do("act:v")
        if page == 1:
            assert w["t"] == 0 and "mạnh gấp đôi:" in s.said
        else:
            assert (w["probe"], w["t"], s.text, s.since) == before and "trang 2" in s.said, page
        s.do("next")


def test_the_words_at_the_middle_are_not_on_the_way_of_the_grain():
    from livewall.studio import text
    half = text.width("tổng = 0", 1.0) * 0.026 / 2
    for turn in np.linspace(0, math.pi, 25):
        s = Session("field", 1, Look(0.17))
        u = 0.27 * np.array([math.cos(turn), math.sin(turn)])
        s.scene.last = [tuple((0.9, 0.5) - u), tuple((0.9, 0.5) + u)]
        s.do("next")
        for page in range(3):
            s.do("skip" if s.state != "explain" else "next")
            show = s.scene.marks(page, 3.0)
            if page == 1:
                assert show["zero"] is None
                continue
            x, y = show["zero"]
            lines = [np.linspace(*show[k], 50) for k in ("a", "b")] + ([s.scene.lesson["path"]] if page == 2 else [])
            for p in np.concatenate(lines):
                assert not (abs(p[0] - x) < half and y - 0.026 < p[1] < y), (page, math.degrees(turn))


# ------------------------------------------------ nearer to one of the two
def aside(seed, script=None, look=SMALL):
    """The other question: the grain does not lie in the middle. Even seeds begin with it."""
    s = Session("field", seed, look)
    play(s, script or two_hands(9), 2.0)
    s.do("next")
    assert s.question.snapshot["aside"]
    return s


@pytest.mark.parametrize("seed", (2, 4, 6, 8))
def test_a_grain_that_is_nearer_to_one_of_two_equal_sources_goes_to_that_one(seed):
    """Told by a ruler: which of the two is nearer. By hand from there on: the nearer of two equal ones pulls harder."""
    s = aside(seed)
    q, w = s.question, s.question.snapshot
    near = min((0, 1), key=lambda i: math.dist(w["probe"], (w["a"], w["b"])[i]))
    side = ("bên trái", "bên phải")[near]
    assert q.right == (LEFT, RIGHT)[near] and q.options[q.right].text == f"Về nguồn {side}"
    assert f"Lệch về phía {side}" in q.text and "đứng yên sẽ bắt đầu đi" in q.text
    far = max(math.dist(w["probe"], w[k]) for k in "ab")
    assert math.dist(w["probe"], (w["a"], w["b"])[near]) < 0.6 * far, "nobody has to measure to see it"
    s.do(f"choose:{q.right}")
    s.do("next")
    arrows = s.scene.arrows()
    assert arrows["a"] == pytest.approx(by_hand(w["probe"], *w["a"], PULL)) and arrows["b"] == pytest.approx(by_hand(w["probe"], *w["b"], PULL))
    sizes = np.hypot(*arrows["a"]), np.hypot(*arrows["b"])
    assert sizes[near] > 2 * sizes[1 - near] and side in s.text and "gần hơn" in s.text
    way = s.scene.lesson["path"]
    assert way[0] == pytest.approx(w["probe"]) and math.dist(way[-1], (w["a"], w["b"])[near]) < 1.2 * CORE, "and there it goes"


def test_the_two_questions_differ_in_nothing_but_the_place_of_the_grain():
    a, b = asked(two_hands(9), 2.0), aside(2)
    first, second = a.question.snapshot, b.question.snapshot
    assert first["a"] == pytest.approx(second["a"]) and first["b"] == pytest.approx(second["b"]) and first["s"] == second["s"]
    assert first["probe"] == pytest.approx(middle_of(first)) and second["probe"] != pytest.approx(middle_of(second), abs=0.05)
    assert [o.text for o in a.question.options] == [o.text for o in b.question.options]


def test_the_middle_is_marked_where_the_grain_does_not_lie_there():
    from livewall.studio.paint import Text
    for s, told in ((asked(), False), (aside(2), True)):
        texts = [o for o in s.frame().over if isinstance(o, Text) and o.text == "giữa"]
        assert len(texts) == told
        if told:
            assert math.dist(texts[0].at, middle_of(s.question.snapshot)) < 0.09


def test_from_aside_to_the_middle_only_the_grain_has_moved_and_the_arrows_keep_their_scale():
    s = aside(2)
    s.do("skip")
    before, one = dict(s.scene.lesson), lengths(s)
    s.do("next")
    after, two = s.scene.lesson, lengths(s)
    assert all(before[k] == after[k] for k in ("a", "b", "s", "scale")) and after["probe"] == pytest.approx(middle_of(after))
    assert two["a"] == pytest.approx(two["b"]) and two["sum"] == 0 and one["sum"] > 0.05 and not one["cut"] | two["cut"]
    assert min(two["a"], one["a"], one["b"]) > 0.02 and np.hypot(*s.scene.arrows()["sum"]) < 1e-12


def test_no_force_is_not_told_as_no_speed():
    """The grain that flies through the middle is on the third page of both questions, with the same words."""
    for s in (asked(), aside(2)):
        s.do("skip")
        s.do("next")
        s.do("next")
        assert "đang bay" in s.text and "không dừng" in s.text and np.hypot(*s.scene.arrows()["sum"]) < 1e-12


def test_the_question_changes_every_time_it_is_asked():
    s, seen = Session("field", 1, SMALL), []
    for _ in range(8):
        s.do("next")
        seen.append(s.question.right)
        s.do("skip")
        while s.state != EXPLORE:
            s.do("next")
    assert seen == [STAY, LEFT, STAY, RIGHT, STAY, LEFT, STAY, RIGHT] or seen == [STAY, RIGHT, STAY, LEFT, STAY, RIGHT, STAY, LEFT]


def test_what_the_program_moved_or_added_is_written_on_the_wall():
    near = two_hands(9, (0.9, 0.5), (0.92, 0.5))
    for script, words in ((two_hands(9), ""), (Script(length=9), "đặt cả hai nguồn"), (Script([Move(0.1, 9, ((0.5, 0.5),))]), "thêm một nguồn"),
                          (near, "dời hai nguồn")):
        s = asked(script)
        assert s.question.staged == words, words
        assert not words or words in Field.changes()


def middle_of(w):
    return tuple((np.array(w["a"]) + w["b"]) / 2)


@pytest.mark.parametrize("script", [None, Script([Move(0.0, 9.0, ((0.60, 0.5),)), Move(0.0, 9.0, ((1.05, 0.5),))]),
                                    Script([Move(0.0, 9.0, ((0.9, 0.2),)), Move(0.0, 9.0, ((0.9, 0.8),))])])
def test_the_flying_grain_goes_through_the_place_without_force_and_on(script):
    """It does not stop there, and the picture never ends with a grain that stands still."""
    s = asked(script)
    s.do("skip")
    s.do("next")
    s.do("next")
    w = s.scene.lesson
    assert np.hypot(*s.scene.arrows()["sum"]) < 1e-12 and w["probe"] == pytest.approx(middle_of(w))
    way, middle = w["path"], np.array(middle_of(w))
    far, speed = np.hypot(*(way - middle).T), np.hypot(*np.diff(way, axis=0).T) * 480
    assert far.min() < 1e-9 and far[0] == pytest.approx(far[-1], abs=2e-3) and far[0] >= 0.099
    assert speed.argmax() == pytest.approx(len(way) / 2, abs=2) and speed.max() > 0.3 and speed.min() > 0.12
    flown = path(way[0], (way[1] - way[0]) * 480, s.scene._pair(), (len(way) - 1) / 480)
    assert np.abs(flown - way).max() < 2e-3, "the law of the arrows, all the way"
    seen = []
    for _ in range(int(8 * 120)):
        s.scene.explain_step(NOTHING)
        seen.append(s.scene.marks(2, w["t"])["grain"])
    there = [g for g in seen if g]
    assert len(there) < len(seen) and seen.count(None) > 100, "it is gone before it comes again"
    again = sum(a is None and b is not None for a, b in zip(seen, seen[1:]))
    assert again >= 2 and all(a != b for a, b in zip(there, there[1:]))


def test_a_source_that_nobody_made_is_named_to_the_operator():
    assert asked().said == ""
    assert "nguồn thứ hai" in asked(Script([Move(0.0, 9.0, ((0.6, 0.5),))])).said
    assert "cả hai nguồn" in asked(Script([Move(0.0, 0.1, ((0.6, 0.5),))]), 9.0).said


def test_a_hand_that_was_lost_for_a_moment_pulls_again():
    """One gap in the answers of a camera must not leave a hand that is seen and does nothing."""
    s = Session("field", 1, SMALL)
    t, seq = 0.0, 0
    for i in range(240):
        t = i / 60
        if i % 2 == 0 and not 1.0 < t < 1.3:
            seq += 1
            s.hub.take(Observation(seq, t, t, CAMERA, (Hand(7, (0.6, 0.5)),)))
        s.advance(None, 1 / 60, t)
        if t == 1.5:
            begun = [x.age for x in s.scene.sources.values() if x.held]
    live = [x for x in s.scene.sources.values() if x.held]
    assert len(live) == 1 and len(begun) == 1 and begun[0] < 0.3, "it began anew"
    assert s.scene.facts()["sources"] and s.scene.quiet == 0


def test_two_new_hands_turn_the_lights_both_ways_also_after_a_loss():
    s = Session("field", 1, SMALL)
    for seq, t in enumerate((0.0, 0.5), 1):
        s.hub.take(Observation(seq, t, t, CAMERA, (Hand(1, (0.5, 0.5)), Hand(2, (1.2, 0.5)))))
        s.advance(None, 1 / 60, t)
        assert sorted(x.turn for x in s.scene.sources.values() if x.held) == [-1, 1]
        s.advance(None, 0.05, t + 0.3)


def test_the_probe_of_the_last_page_goes_with_the_hand():
    s = asked()
    s.do("skip")
    for _ in range(3):
        s.do("next")
    s.hub.new_source()
    hand = Script([Move(0, 9, ((0.6, 0.6),))], begin=s.time)
    play(s, hand, 1.0)
    assert s.scene.lesson["probe"] == pytest.approx((0.6, 0.6), abs=0.01)
    assert s.scene.arrows()["a"] == pytest.approx(by_hand(s.scene.lesson["probe"], *s.scene.lesson["a"], PULL))


@pytest.mark.parametrize("script", [
    Script(length=9), Script([Move(0.1, 9, ((0.3, 0.8),))]), two_hands(9, (0.9, 0.5), (0.9, 0.5)),
    two_hands(9, (0.02, 0.02), (0.05, 0.02)), two_hands(9, (0.8, 0.15), (0.85, 0.9))],
    ids=["nobody", "one hand", "one place", "a corner", "one above the other"])
def test_a_question_can_be_asked_whatever_the_hands_did(script):
    s = asked(script)
    w = s.question.snapshot
    assert math.dist(w["a"], w["b"]) > 0.4 and s.question.right == STAY  # an odd seed: in the middle
    for p in (w["a"], w["b"], w["probe"]):
        assert 0 <= p[0] <= ASPECT and 0 <= p[1] <= 1
    assert w["added"] == 2 - min(len(script.moves), 2) or len(script.moves) == 2
    if w["upright"]:
        assert "bên trên" in s.question.options[0].text and w["a"][1] < w["b"][1]


# ------------------------------------------------ the lights
def test_the_lights_move_where_the_hand_is_and_only_because_of_it():
    seen = {}
    for who in ("hand", "nobody"):
        s = Session("field", 5, SMALL)
        play(s, Script([Move(0.5, 9, ((0.6, 0.4),))] if who == "hand" else []), 0.5 + 2 / 60)
        seen[who] = s.scene.x[:s.scene._n].copy(), s.scene.v[:s.scene._n].copy()
    change = np.hypot(*(seen["hand"][1] - seen["nobody"][1]).T)
    far = np.hypot(*(seen["nobody"][0] - (0.6, 0.4)).T)
    near, away = change[far < 0.12], change[far > 0.6]
    assert near.max() > 20 * max(away.max(), 1e-9)            # two pictures after it came, and near it first
    to = np.float32((0.6, 0.4)) - seen["nobody"][0]
    pulled = (seen["hand"][1] - seen["nobody"][1])[(far > 0.07) & (far < 0.12)]
    assert ((pulled * to[(far > 0.07) & (far < 0.12)]).sum(1) > 0).mean() > 0.6                   # towards it


def test_two_hands_are_two_centres_and_not_their_mean():
    s = Session("field", 5, SMALL)
    play(s, two_hands(9, (0.45, 0.5), (1.35, 0.5)), 3.0)
    x = s.scene.x[:s.scene._n]
    count = [int((np.hypot(*(x - p).T) < 0.17).sum()) for p in ((0.45, 0.5), (1.35, 0.5), (0.9, 0.12))]
    assert min(count[:2]) > 1.3 * count[2]
    assert len(s.scene.sources) == 2


def test_a_still_hand_keeps_the_lights_moving_and_they_do_not_fall_into_a_heap():
    s = Session("field", 5, SMALL)
    play(s, Script([Move(0.1, 20, ((0.9, 0.5),))]), 8.0)
    x, v = s.scene.x[:s.scene._n], s.scene.v[:s.scene._n]
    r = np.hypot(*(x - (0.9, 0.5)).T)
    ring = (r > CORE) & (r < 0.3)
    assert np.hypot(*v[ring].T).mean() > 0.15
    assert (r < 0.6 * CORE).mean() < 0.02


def test_pinch_makes_a_source_stronger_smoothly():
    s = Session("field", 5, SMALL)
    script = two_hands(9, pinch=((1.0, 4.0),))
    was, jumps = None, []
    for _ in range(240):
        s.advance(script, 1 / 60, 0.0)
        now = s.scene.sources[1].strength if 1 in s.scene.sources else 1.0
        jumps.append(abs(now - (was if was is not None else now)))
        was = now
    assert was > 2.0 and max(jumps) < 0.15 and s.scene.sources[2].strength == pytest.approx(1.0)


def test_when_the_hands_are_gone_nothing_pulls_and_the_sky_comes_back():
    s = Session("field", 5, SMALL)
    play(s, two_hands(2.0), 2.1)
    assert not [q for q in s.scene.sources.values() if q.held]
    play(s, None, 9.0)
    assert s.scene.sources == {} and s.scene.facts()["bent"] < 0.002
    assert s.scene.facts()["speed"] < 0.03
    assert s.state == EXPLORE


def test_a_stalled_picture_changes_nothing_but_the_time_that_is_lost():
    s = Session("field", 5, SMALL)
    script = two_hands(60)
    play(s, script, 1.0)
    before = s.time
    assert s.advance(script, 5.0, 0.0) <= 13
    assert s.time - before < 0.11 and s.clock.dropped > 4.8
    x = s.scene.x[:s.scene._n]
    assert np.isfinite(x).all() and np.abs(x).max() < 4


@pytest.mark.parametrize("fps", [30, 144])
def test_the_same_trace_gives_the_same_lights_at_every_frame_rate(fps):
    a, b = Session("field", 5, SMALL), Session("field", 5, SMALL)
    for s, rate in ((a, 60), (b, fps)):
        script = s.scene.rehearsal()
        while s.clock.steps < 600:
            s.advance(script, 1 / rate, 0.0)
        assert s.clock.steps == 600
    assert np.array_equal(a.scene.x, b.scene.x) and np.array_equal(a.scene.bent, b.scene.bent)


def test_fewer_lights_and_less_motion_change_no_number_of_the_lesson():
    answers = []
    for look in (Look(1.0), Look(0.17), Look(0.17, calm=True)):
        s = Session("field", 3, look)
        play(s, two_hands(9), 0.5)
        s.do("next")
        s.do("skip")
        s.do("next")
        answers.append((s.question.right, s.text, s.scene.arrows(), s.scene.lesson["path"][-1].tolist()))
    assert answers[0] == answers[1] == answers[2]
    assert s.state == EXPLAIN


def test_a_scene_on_a_fast_computer_has_more_than_ten_thousand_lights():
    assert field.STARS >= 10000 and Field(1)._n == field.STARS and Field(1, 0.17)._n >= 1900
