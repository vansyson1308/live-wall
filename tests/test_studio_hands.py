"""A hand that is lost or late does nothing, and one in doubt lets go of nothing. The real tracker, hub, scenes and program, a clock that is set by hand,
answers that are written here. Every rule is also tried the other way: what a hand really does still happens."""
import math
import random

import numpy as np
import pytest

from livewall.studio import app
from livewall.studio.contract import CAMERA, NOTHING, Body, Controls, Hand, Observation, Question
from livewall.studio.engine import EXPLORE, PREDICT, Look, Session
from livewall.studio.hub import Hub
from livewall.studio.inputs.mouse import Mouse
from livewall.studio.inputs.script import Move, Script
from livewall.studio.lesson import DWELL, plates
from livewall.studio.reach import Reach
from livewall.studio.scenes import ORDER, make
from livewall.studio.tracking import Raw, Tracker

DT = 1 / 120
MADE = ("orbits", "garden")                                   # where an open hand after a pinch makes something


def through(scene, pictures, late=0.0):
    """pictures: (seconds, raw hands). Through tracker, hub and scene, 120 steps a second. Returns how many things were made
    and the events, in their order."""
    t, h = Tracker(), Hub()
    answers = [Observation(i + 1, at, at + late, CAMERA, t.update(raw, at)) for i, (at, raw) in enumerate(pictures)]
    before, told, k = scene.count, [], 0
    while answers or k * DT < pictures[-1][0] + late + 0.4:
        while answers and answers[0].result <= k * DT + 1e-9:
            h.take(answers.pop(0))
        c = h.step(k * DT, DT)
        scene.step(c)
        told += [e for e in ("lost", "began", "broken", "pressed", "released") for _ in getattr(c, e)]
        k += 1
    return scene.count - before, told


def film(gaps, dt=1 / 30, move=(0.0, 0.0), at=(0.45, 0.4)):
    """One hand. gaps: thumb to index finger in every picture, None: no hand."""
    p = [(at[0] + move[0] * i * dt, at[1] + move[1] * i * dt) for i in range(len(gaps))]
    return [(i * dt, [Raw(xy, xy, g)] if g is not None else []) for i, (xy, g) in enumerate(zip(p, gaps))]


# ------------------------------------------------ a pinch is what was seen from its beginning to its end
@pytest.mark.parametrize("move", [0.0, 0.5, 1.5])
@pytest.mark.parametrize("key", MADE)
def test_a_hand_that_comes_back_open_has_let_go_of_nothing(key, move):
    """The probe of the round's brief: a gap between the pinch and the open hand."""
    times, gaps = (0, .033, .10, .13, .17, .20, .24, .30), (.7, .1, .1, None, None, .7, .7, .7)
    pictures = [(at, [Raw(p, p, g)] if g else []) for at, g in zip(times, gaps) for p in [(.45 + move * at, .4)]]
    made, told = through(make(key, seed=1), pictures)
    assert made == 0 and "pressed" in told and "released" not in told and "broken" in told


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("key", MADE)
def test_open_pinch_open_makes_one_thing_and_only_one(key, fps):
    n = fps // 3
    for move in ((0, 0), (.4, -.2), (1.0, .1)):
        made, told = through(make(key, seed=1), film([.8] * n + [.1] * n + [.8] * n, 1 / fps, move))
        assert (made, [e for e in told if e != "began" and e != "lost"]) == (1, ["pressed", "released"]), move


@pytest.mark.parametrize("key", MADE)
def test_wherever_the_gap_is_nothing_is_made_before_the_next_whole_pinch(key):
    """10 pictures open, 10 pinched, 10 open. 1 to 4 are missing, from any on that comes after the pinch was told."""
    for long in (1, 2, 3, 4):
        for first in range(13, 21):
            gaps = [.8] * 10 + [.1] * 10 + [.8] * 10
            gaps[first:first + long] = [None] * long
            again = [.8] * 4 + [.1] * 8 + [.8] * 8
            made, told = through(make(key, seed=1), film(gaps))
            assert made == 0 and "released" not in told, (long, first)
            made, told = through(make(key, seed=1), film(gaps + again))
            assert made == 1 and told.count("released") == 1, (long, first)


def test_an_open_hand_that_is_missing_before_it_pinches_can_still_pinch():
    """Nothing was begun that could be broken off. What is made has been seen: the open hand, the pinch and the letting go."""
    for key in MADE:
        for long in (1, 2, 3):
            made, told = through(make(key, seed=1), film([.8] * 8 + [None] * long + [.1] * 10 + [.8] * 10))
            assert made == 1 and told == ["began", "broken", "pressed", "released", "lost"], "lost: only at the end, when the film is over"
        assert through(make(key, seed=1), film([.8] * 8 + [None] * 6 + [.1] * 10 + [.8] * 10))[0] == 0, "gone: another hand comes, and pinched"


def test_a_hand_that_comes_in_with_its_fingers_together_has_not_pinched():
    for key in MADE:
        made, told = through(make(key, seed=1), film([.1] * 15 + [.8] * 15))
        assert made == 0 and "pressed" not in told
        assert through(make(key, seed=1), film([.1] * 15 + [.8] * 5 + [.1] * 8 + [.8] * 8))[0] == 1


def test_fingers_that_are_not_seen_are_no_open_fingers():
    p = (.45, .4)
    for key in MADE:
        pictures = film([.8] * 5 + [.1] * 10 + [.8] * 10)
        pictures[14] = pictures[14][0], [Raw(p, p, None)]
        assert through(make(key, seed=1), pictures)[0] == 0


def test_a_program_that_skips_the_picture_without_the_hand_still_knows_of_it():
    """The window is slow and takes every third answer. The one without the hand is not among them."""
    t, h, scene, told = Tracker(), Hub(), make("orbits", seed=1), []
    for i, (at, raw) in enumerate(film([.8] * 6 + [.1] * 7 + [None] + [.8] * 10)):
        o = Observation(i + 1, at, at, CAMERA, t.update(raw, at))
        if i % 3 == 0:
            h.take(o)
        c = h.step(at, 1 / 30)
        scene.step(c)
        told += [e for e in ("broken", "pressed", "released") for _ in getattr(c, e)]
    assert told == ["pressed", "broken"] and scene.count == 0


def test_a_lamp_that_is_dragged_stays_with_the_hand_when_its_pinch_is_broken():
    """In `light` an open hand after a drag puts the lamp down. Not one that was away."""
    def play(gap):
        s, t, h = make("light", seed=1), Tracker(), Hub()
        gaps = [.8] * 10 + [.1] * 12 + ([None] if gap else [.1]) + [.8] * 10
        # the first pinch puts the lamp down that came to the hand, the second one takes it up and drags it
        gaps = [.8] * 8 + [.1] * 6 + gaps
        for i, (at, raw) in enumerate(film(gaps, move=(.3, 0))):
            h.take(Observation(i + 1, at, at, CAMERA, t.update(raw, at)))
            for _ in range(4):
                s.step(h.step(at, DT))
        return sum(g.lamp is not None for g in s.stage.grips.values()),
    assert play(False)[0] == 0 and play(True)[0] == 1


# ------------------------------------------------ two hands near each other
def crossing(speed, apart, fps=30, noise=0.0, dice=None, seconds=1.2, hide=0.0):
    """A pinched hand and an open one pass each other in the middle of the wall. hide: nearer than this only one of them is found."""
    out = []
    for i in range(round(seconds * fps)):
        at = i / fps
        x = speed * (at - 0.8)
        a, b = (0.89 + x, 0.45), (0.89 - x, 0.45 + apart)
        if noise:
            a, b = ((v + dice.gauss(0, noise) for v in p) for p in (a, b))
            a, b = tuple(a), tuple(b)
        raw = [Raw(a, a, .8 if at < 0.2 else .1), Raw(b, b, .8)]
        if dice:
            dice.shuffle(raw)
        out.append((at, raw[:1] if math.dist(a, b) < hide else raw))
    return out


@pytest.mark.parametrize("key", MADE)
def test_a_pinched_hand_that_passes_an_open_one_lets_go_of_nothing(key):
    dice = random.Random(4)
    for n in range(60):
        speed, apart, hide = dice.uniform(.2, 1.5), dice.uniform(-.08, .08), dice.choice((0, .05, .10))
        made, told = through(make(key, seed=1), crossing(speed, apart, dice.choice((15, 30)), .004, dice, hide=hide))
        assert made == 0, (speed, apart, hide, told)


def test_two_hands_that_keep_apart_are_never_in_doubt_and_both_can_pinch():
    dice = random.Random(5)
    t, sure = Tracker(), []
    for i in range(300):
        a, b = ((x + .3 * math.sin(i / 9 + k) + dice.gauss(0, .004), .5 + dice.gauss(0, .004)) for k, x in ((0, .5), (3, 1.3)))
        sure += [h.sure and not h.breaks for h in t.update([Raw(a, a, .8), Raw(b, b, .8)], i / 30)]
    assert all(sure) and len(sure) == 600
    pinch = [.8] * 8 + [.1] * 8 + [.8] * 8
    for key in MADE:
        pictures = [(at, [Raw(p, p, g), Raw((p[0] + .3, p[1]), (p[0] + .3, p[1]), g)]) for (at, _), g, p in zip(film(pinch), pinch, [(.6, .4)] * 24)]
        assert through(make(key, seed=1), pictures)[0] == 2


@pytest.mark.parametrize("apart, unsure", [(.050, True), (.072, False)])
def test_two_hands_are_in_doubt_when_they_fit_nearly_as_well_the_other_way_round(apart, unsure):
    """Both rest. Exchanged, both would have to have moved by `apart`: that is 2 x apart worse, and DOUBT is 0.12."""
    def after(first, then):
        t = Tracker()
        for i in range(8):
            t.update([Raw(p, p, .8) for p in first], i / 30)
        return {round(h.xy[0], 1): (h.sure, h.breaks > 0) for h in t.update([Raw(p, p, .8) for p in then], 8 / 30)}
    a, b, far = (.50, .5), (.50 + apart, .5), (1.4, .5)
    in_doubt = {(not unsure, unsure)}
    assert set(after((a, b), (a, b)).values()) == in_doubt
    assert after((a, far), (a, far)) == {.5: (True, False), 1.4: (True, False)}


@pytest.mark.parametrize("apart, unsure", [(.08, True), (.16, False)])
def test_one_hand_where_two_were_and_two_where_one_was_may_be_either(apart, unsure):
    """apart worse for the other one, and DOUBT is 0.12."""
    a, b = (.50, .5), (.50 + apart, .5)
    for first, then in (((a, b), (a,)), ((a,), (a, b))):
        t = Tracker()
        for i in range(8):
            t.update([Raw(p, p, .8) for p in first], i / 30)
        h = next(h for h in t.update([Raw(p, p, .8) for p in then], 8 / 30) if h.id == 1)
        assert (h.seen, h.sure, h.breaks) == (True, not unsure, int(unsure)), (first, then)


@pytest.mark.parametrize("fps, apart, unsure", [(30, .22, False), (10, .22, True), (10, .34, False), (15, .17, False), (15, .13, True)])
def test_the_slower_the_pictures_the_wider_the_doubt(fps, apart, unsure):
    """0.12, and from 0.05 s between two pictures on in proportion: 0.16 at 15 pictures a second, 0.24 at 10."""
    a, b, t = (.50, .5), (.50 + apart, .5), Tracker()
    for i in range(8):
        hands = t.update([Raw(p, p, .8) for p in ((a, b) if i < 7 else (a,))], i / fps)
    assert next(h for h in hands if h.id == 1).sure is not unsure


@pytest.mark.parametrize("fps, far, sure", [(30, .07, True), (30, .10, False), (15, .12, True), (15, .15, False), (10, .17, True), (10, .21, False)])
def test_a_pinched_hand_that_is_suddenly_elsewhere_may_be_another_one(fps, far, sure):
    """0.03, and 1.6 a second between the pictures: 0.083, 0.137 and 0.19. An open hand may jump: it has nothing to let go of."""
    for gap in (.1, .8):
        t = Tracker()
        for i in range(12):
            t.update([Raw((.5, .5), gap=.8 if i < 4 else gap)], i / fps)
        assert t.hands()[0].pinch is (gap == .1)
        h, = t.update([Raw((.5 + far, .5), gap=.8)], 12 / fps)
        assert h.id == 1 and (h.sure, h.breaks) == ((True, 0) if sure or gap == .8 else (False, 1))


@pytest.mark.parametrize("key", MADE)
def test_an_open_hand_that_is_found_in_the_place_of_a_pinched_one_lets_go_of_nothing(key):
    """The pinched hand goes out of the picture, and in the same picture another one is found 0.12 away."""
    for other in ((.45, .28), (.57, .4)):
        pictures = film([.8] * 8 + [.1] * 12) + [((20 + i) / 30, [Raw(other, other, .8)]) for i in range(15)]
        made, told = through(make(key, seed=1), pictures)
        assert made == 0 and "pressed" in told and "released" not in told, other


@pytest.mark.parametrize("fps", [30, 15, 10])
def test_a_pinched_hand_may_be_moved_quickly(fps):
    """0.4 units in 0.4 s, from rest to rest, and open right after it."""
    for key in MADE:
        def at(t):
            u = min(max((t - .9) / .4, 0), 1)
            return .5 + .4 * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5), .45
        pictures = [(i / fps, [Raw(at(i / fps), at(i / fps), .1 if .5 <= i / fps < 1.4 else .8)]) for i in range(2 * fps)]
        assert through(make(key, seed=1), pictures)[0] == 1, key


def test_an_open_hand_that_was_missing_is_told_as_broken_once():
    """So a pen is lifted there, also if the window skipped the picture. A pinch may follow (the test further up)."""
    t, said = Tracker(), []
    for at, raw in film([.8, .8, None, None, .8, .8, .8, None, .8]):
        said += [h.breaks for h in t.update(raw, at)]
    assert said == [0, 0, 1, 1, 1, 1, 1, 2, 2]


def test_fingers_that_are_only_a_little_apart_are_not_open():
    """Between PINCH_ON and PINCH_OFF nothing is known: a fist looks like that. A pinch begins with a hand that was open."""
    for key in MADE:
        assert through(make(key, seed=1), film([.35] * 10 + [.1] * 10 + [.8] * 10))[0] == 0
        assert through(make(key, seed=1), film([.50] * 10 + [.1] * 10 + [.8] * 10))[0] == 1


def test_one_hand_that_is_found_twice_is_not_in_doubt():
    t = Tracker()
    for i in range(10):
        h, = t.update([Raw((.5, .5), gap=.8), Raw((.51, .5), gap=.8, score=.6)], i / 30)
    assert h.sure and h.breaks == 0


# ------------------------------------------------ no ink on the wrong side
def test_the_pen_is_lifted_when_the_wrists_may_have_changed_places():
    """The two wrists of a body, one behind the other: no stroke goes from one side to the other, and none is drawn in doubt."""
    dice = random.Random(6)
    for n in range(40):
        s, t, h = make("symmetry", seed=1), Tracker(), Hub()
        speed, hide = dice.uniform(.3, 1.2), dice.choice((0, .06, .12))
        way = []
        for i, (at, raw) in enumerate(crossing(speed, dice.uniform(-.05, .05), 30, .003, dice, hide=hide)):
            raw = [Raw(r.xy, side=dice.choice(("left", "right"))) for r in raw]                       # the model exchanges them there
            hands = t.update(raw, at)
            h.take(Observation(i + 1, at, at, CAMERA, hands, Body({"left_wrist": raw[0].xy})))
            way.append((at, .89 + speed * (at - .8), .89 - speed * (at - .8)))
            for _ in range(4):
                s.step(h.step(at, DT))
        for stroke in s.strokes:
            x = np.array([p[0] for p in stroke.xy])
            if len(x) > 3 and abs(x[-1] - x[0]) > .1:
                assert (np.diff(x) * np.sign(x[-1] - x[0]) > -.02).all(), "a stroke that turns back has changed the hand"


# ------------------------------------------------ a hand that is held over a gap moves nothing
def state(s):
    return {"field": lambda: s.x, "waves": lambda: s.pond.now, "shoal": lambda: s.school.x, "light": lambda: s.stage.at,
            "orbits": lambda: np.r_[s.count, len(s.planets), s.dust_d.ravel()], "garden": lambda: np.array(s.sun), "symmetry": lambda: np.array(
                [sum(len(k.xy) for k in s.strokes)])}[s.key]().copy()


@pytest.mark.parametrize("key", ORDER)
def test_a_hand_that_is_not_in_the_picture_moves_nothing(key):
    """0.12 s with a hand that was held where it was last seen are 0.12 s without one: the same water, the same fish."""
    def play(c):
        s = make(key, seed=3, amount=.17)
        for k in range(150):
            s.step(Controls((Hand(1, (.7, .45), pinch=k > 60),), None, frozenset({1} if k == 0 else ()), pressed=frozenset({1} if k == 60 else ())))
        for k in range(14):
            s.step(c)
        return state(s)
    held = play(Controls((Hand(1, (.7, .45), seen=False),)))
    seen = play(Controls((Hand(1, (.7, .45), pinch=True),)))
    other = play(NOTHING)
    if key == "field":                                        # a few stars begin anew by themselves, a little earlier without a hand
        assert np.mean(np.abs(held - other).max(1) > 1e-6) < .002
    else:
        assert np.array_equal(held, other)
    if key in ("field", "waves", "shoal", "orbits"):
        assert not np.array_equal(held, seen), "and one that is seen moves it"


@pytest.mark.parametrize("key", ["field", "waves"])
def test_on_the_last_page_a_hand_that_is_not_in_the_picture_carries_nothing(key):
    s = Session(key, seed=1, look=Look(.17))
    s.do("next"), s.do("skip")
    while s.page < s.scene.pages - 1:
        s.do("next")
    at = tuple(s.scene.lesson["probe"])
    for seen in (False, True):
        for _ in range(30):
            s.scene.explain_step(Controls((Hand(1, (at[0] + .2, at[1]), seen=seen),)))
        moved = math.dist(s.scene.lesson["probe"], at)
        assert (moved > .1) is seen and (moved == 0 or seen)


def play(s, steps, *hands, **events):
    """The same hands in every step; what happened to them only in the first one."""
    for k in range(steps):
        s.step(Controls(hands, None, **({n: frozenset(ids) for n, ids in events.items()} if k == 0 else {})))


def test_a_hand_that_is_not_in_the_picture_does_not_rest():
    """To rest puts a lamp down, takes it up, and calms the fish. The time in which nobody saw the hand is none of it."""
    for gap, down in ((0, 1), (60, 0)):
        s = make("light", seed=1)
        play(s, 1, Hand(1, (.2, .5)), began=[1])
        play(s, 1, Hand(1, (.7, .5)))
        play(s, 120, Hand(1, (.7, .5)))                       # 1 of 1.5 s
        play(s, gap, Hand(1, (.7, .5), seen=False))
        play(s, 65 - gap, Hand(1, (.7, .5)))
        assert sum(s.stage.down) == down, gap
    s = make("shoal", seed=1)
    play(s, 60, Hand(1, (.7, .5)), began=[1])
    rest = s.touches[1]["rest"]
    play(s, 14, Hand(1, (.7, .5), seen=False))
    assert rest == pytest.approx(.5) and s.touches[1]["rest"] == rest


def test_a_pinch_that_is_broken_off_ends_there_also_when_its_hand_is_seen_and_pinched():
    """A slow window may see the hand before the gap and after it, both times pinched."""
    s = make("orbits", seed=1)
    play(s, 1, Hand(1, (1.2, .5)), began=[1])
    play(s, 20, Hand(1, (1.2, .5), pinch=True), pressed=[1])
    assert 1 in s.aims
    play(s, 1, Hand(1, (1.2, .5), pinch=True), broken=[1])
    assert not s.aims and s.count == 0
    s = make("waves", seed=1)
    s.act("n")
    at = s.wall_x, .5
    play(s, 1, Hand(1, at), began=[1])
    play(s, 20, Hand(1, at, pinch=True), pressed=[1])
    assert s.fingers[1].drags
    play(s, 1, Hand(1, at, pinch=True), broken=[1])
    assert not s.fingers[1].drags
    s = make("symmetry", seed=1)
    play(s, 30, Hand(1, (.4, .5)), began=[1])
    assert len(s.strokes) == 1
    play(s, 2, Hand(1, (.5, .5)), broken=[1])
    assert len(s.strokes) == 2, "another stroke"


def test_no_ink_from_a_hand_that_may_be_the_other_one():
    s = make("symmetry", seed=1)
    play(s, 30, Hand(1, (.4, .5)), began=[1])
    ink = sum(len(k.xy) for k in s.strokes)
    for i in range(30):
        play(s, 1, Hand(1, (.4 + .01 * i, .5), sure=False))
    assert sum(len(k.xy) for k in s.strokes) == ink and not s.pens


# ------------------------------------------------ nothing goes over from before
def test_a_hand_that_is_only_held_after_a_change_is_none():
    """It was seen before the change. The pictures after it are empty, and the tracker holds it for a moment."""
    t, h = Tracker(), Hub()
    for i in range(8):                                        # 0.12 s: in 5, 6 and 7
        h.take(Observation(i + 1, i / 30, i / 30 + .01, CAMERA, t.update([Raw((.5, .5), gap=.8)] if i < 5 else [], i / 30)))
        if i == 5:
            assert h.step(i / 30 + .02, DT).hands, "without a change it counts"
        if i == 4:
            h.step(i / 30 + .02, DT)
        if i == 5:
            h.forget()
        if i > 5:
            assert t.hands() and not h.step(i / 30 + .02, DT).hands
    h.take(Observation(10, .30, .31, CAMERA, t.update([Raw((.5, .5), gap=.8)], .30)))
    assert h.step(.32, DT).began, "and it begins anew when it is seen again"


def test_after_a_change_only_pictures_count_that_came_later():
    def one(seq, captured, result):
        return Observation(seq, captured, result, CAMERA, (Hand(1, (.5, .5)),))
    h = Hub()
    h.take(one(1, 1.0, 1.0))
    assert h.step(1.0, DT).hands
    h.forget()
    assert not h.step(1.0 + DT, DT).hands, "the same answer once more, about a picture of just this moment"
    h.take(one(2, 1.05, 1.08))
    h.forget()                                                # before any step has used it
    h.take(one(3, 1.06, 1.10))
    assert not h.step(1.11, DT).hands, "its picture is older than an answer that was already there"
    h.take(one(4, 1.09, 1.12))
    assert h.step(1.13, DT).hands


class Cam:
    kind, name, what, mirror, shape, alive, reason, lost = CAMERA, "Camera", "hands", False, 16 / 9, False, None, False

    def __init__(self):
        self.out, self.reach = None, Reach()

    def poll(self, now):
        return self.out

    def slow(self):
        return None

    def silent(self, now):
        return 0.0

    def picture(self):
        return None

    def stop(self):
        pass

    close = stop


class Windows:
    name, wall, wall_box, lost_wall, gone, size, hertz, why = "test", None, None, False, False, (1240, 680), 60.0, ""

    def __init__(self):
        self.keys, self.mouse, self.buttons = [], None, []

    def poll(self):
        out, self.keys, self.buttons, b = self.keys, [], [], self.buttons
        return out, self.mouse, b

    def present(self, frame, image, box, sheet=None):
        pass

    def set_tier(self, tier):
        pass


class Program:
    """Everything but a screen and a camera. 16 ms for every picture."""

    def __init__(self, key="field", source=None, setup=False):
        self.now, self.seq = 100.0, 0
        self.windows = Windows()
        self.s = app.Studio(Session(key, 1, Look(.17)), source or Cam(), self.windows, setup=setup, clock=lambda: self.now, reopen=lambda what: Cam())
        self.told, step = [], self.s.session.hub.step
        self.s.session.hub.step = lambda now, dt: self.told.append(step(now, dt)) or self.told[-1]

    def tell(self, *hands, ago=0.0, took=0.0):
        self.seq += 1
        self.s.source.out = Observation(self.seq, self.now - ago, self.now - ago + took, CAMERA, hands or (Hand(1, (.45, .4)),))

    def turn(self, *keys, dt=.016) -> Controls:
        """The hands of the last step of this picture, and the events of all of them."""
        self.now += dt
        self.windows.keys += keys
        self.told.clear()
        self.s.turn(self.now, dt)
        all_of = {k: frozenset().union(*(getattr(c, k) for c in self.told)) for k in ("began", "lost", "pressed", "released", "broken")}
        return Controls(self.told[-1].hands if self.told else (), **all_of)


CHANGES = {"another scene": "7", "the same scene": "1", "reset": "r", "a pause": "  ", "a dark wall": "b!b", "the mirror": "m", "the camera anew": "o"}


@pytest.mark.parametrize("what", CHANGES)
@pytest.mark.parametrize("pinch", [False, True])
def test_no_hand_from_before_a_change_goes_on_after_it(what, pinch):
    p = Program()
    p.tell(Hand(1, (.45, .4), pinch=pinch))
    assert p.turn().hands
    keys, _, then = CHANGES[what].partition("!")
    c = p.turn(*keys)
    if then:
        p.now += 1.2                                          # B again: not a key that was held down
        p.tell(Hand(1, (.45, .4), pinch=pinch))
        assert not p.turn().hands, "dark"
        p.tell(Hand(1, (.45, .4), pinch=pinch), ago=.010, took=.010)
        c = p.turn(*then)
    made = getattr(p.s.session.scene, "count", 0)
    assert not c.hands, "nothing was seen since"
    assert not p.turn().hands
    if p.s.source.out is None:                                # another camera: it begins with 1
        p.seq = 0
    else:
        p.tell(Hand(1, (.45, .4), pinch=pinch), ago=.060, took=.050)
        assert not p.turn().hands, "the picture is from before the change, only its answer is new"
    p.now += .1
    p.tell(Hand(1, (.45, .4), pinch=pinch), took=.001)
    c = p.turn()
    assert len(c.hands) == 1 and c.began and not c.pressed and not c.released, "a new picture, a new hand, and it has not clicked"
    p.tell(Hand(1, (.45, .4)), took=.001)
    p.turn(), p.turn()
    assert getattr(p.s.session.scene, "count", 0) == made, "nothing is planted or launched by what began before"


@pytest.mark.parametrize("key", ["orbits", "garden"])
@pytest.mark.parametrize("closed, ends", [(.02, " "), (.05, " "), (.30, " "), (.05, "r"), (.05, "the same scene")])
def test_after_a_pause_only_what_was_seen_after_the_key_counts(key, closed, ends):
    """No step is made in a pause, so the last step is no measure for it. 30 pictures a second, each answered 90 ms later: three are
    on their way when a key ends the pause, an open hand in the first of them. The fingers closed shortly before."""
    ends = {"orbits": "4", "garden": "7"}[key] if len(ends) > 1 else ends
    p, pictures = Program(key), []
    begin, end = p.now, p.now + 1.5
    for i in range(90):
        at = begin + i / 30
        pictures.append(Observation(i + 1, at, at + .09, CAMERA, (Hand(1, (1.2, .5), pinch=end - closed <= at < end + .6, at=at),)))
    pressed, made, first = [], None, None
    while p.now < end + 1.2:
        p.s.source.out = next((o for o in reversed(pictures) if o.result <= p.now + .016), None)
        now = " " if not pressed and p.now > begin + .8 else ends if len(pressed) == 1 and p.now >= end else ""
        c = p.turn(*now)
        pressed += [p.now] * bool(now)
        if len(pressed) == 2:
            made = p.s.session.scene.count if made is None else made
            first = first or next((h.at for h in c.hands), None)
            assert not c.pressed and not p.s.session.paused
    assert len(pressed) == 2 and first >= pressed[1] and p.s.session.scene.count == made


@pytest.mark.parametrize("key", ["r", "  "])
def test_the_hands_of_a_written_trace_go_on_after_a_key(key):
    """Its hands have the time of the steps, not of the clock on the wall: that one is no measure for them."""
    p = Program("light", Script([Move(0, 60, ((.45, .4), (.9, .5)))]))
    for _ in range(20):
        assert p.turn().hands
    p.turn(*key)
    assert [bool(p.turn().hands) for _ in range(20)][3:] == [True] * 17


def test_no_hand_of_the_scene_goes_on_in_the_setup():
    p = Program()
    p.tell()
    assert p.turn().hands
    assert not p.turn("k").hands and p.s.setup
    p.tell()
    assert not p.turn().hands


def test_no_hand_of_the_setup_goes_on_in_the_scene():
    p = Program(setup=True)
    p.tell()
    assert p.s.setup and not p.turn().hands
    p.turn("e")
    assert p.s.setup is None and not p.s.session.last_controls.hands and not p.turn().hands
    p.now += .1
    p.tell()
    assert p.turn().began


def test_the_mouse_after_a_camera_and_a_camera_after_the_mouse_begin_with_their_own_first_answer():
    p = Program("garden")
    p.tell(Hand(1, (.45, .4), pinch=True))
    p.turn()
    assert not p.turn("u").hands and p.s.source.kind == "mouse"
    p.windows.mouse = (300, 300)
    c = p.turn()
    assert len(c.began) == 1 and not c.pressed
    assert not p.turn("o").hands and p.s.source.kind == CAMERA
    p.seq = 0
    p.tell(took=.001)
    assert p.turn().began


def test_in_the_dark_a_hand_makes_nothing_and_a_pinned_one_stays():
    p = Program("orbits")
    p.tell()
    p.turn()
    p.turn("p")
    p.turn("b")
    before = p.s.session.scene.count
    for i in range(40):
        p.tell(Hand(1, (1.2, .5), pinch=8 < i < 25), took=.001)
        c = p.turn()
        assert [h.pinned for h in c.hands] == [True]
    assert p.s.session.scene.count == before
    for _ in range(75):                                       # B again, after more than a second: not a key that was held down
        p.turn()
    p.turn("b")
    for i in range(40):
        p.tell(Hand(1, (1.2, .5), pinch=8 < i < 25), took=.001)
        p.turn()
    assert p.s.session.scene.count == before + 1, "in the light it does"


@pytest.mark.parametrize("change", ["7", "r", "  "])
def test_a_mouse_button_that_is_held_through_a_change_lets_go_of_nothing(change):
    p = Program("garden", Mouse())
    p.windows.mouse = (300, 300)
    p.turn(), p.turn()
    p.windows.buttons = [("left", True)]
    assert p.turn().pressed
    p.turn(*change)
    made = p.s.session.scene.count
    for i in range(10):
        p.windows.mouse = (300 + 9 * i, 300 - 9 * i)
        assert not p.turn().pressed
    p.windows.buttons = [("left", False)]
    p.turn(), p.turn()
    assert p.s.session.scene.count == made
    p.windows.buttons = [("left", True)]
    p.turn()
    for i in range(12):
        p.windows.mouse = (400, 200 + 9 * i)
        p.turn()
    p.windows.buttons = [("left", False)]
    p.turn(), p.turn()
    assert p.s.session.scene.count == made + 1


# ------------------------------------------------ a choice
def test_time_without_the_hand_is_no_time_that_it_rested():
    """10 pictures a second. The hand comes to a choice from elsewhere and is missing in every second picture."""
    p = Program("light")
    p.s.session.patience = None
    p.turn("e")
    assert p.s.session.state == PREDICT
    x, y, w, h = plates(p.s.session.question)[1]
    there = x + w / 2, y + h / 2

    def rest(seconds, every):
        begin, seen = p.now, 0.0
        for i in range(round(seconds / .1)):
            on = i % every == 0
            p.tell(Hand(1, there, seen=on, at=p.now if on else p.now - .1), took=.001)
            seen += .1 * on
            p.turn(dt=.05), p.turn(dt=.05)
            if p.s.session.answer:
                return seen, p.now - begin
        return None
    p.tell(Hand(1, (.2, .3)), took=.001)
    p.turn()
    whole = rest(3, 1)
    p.s.session.answer, p.s.session.rest = None, 0.0
    p.tell(Hand(1, (.2, .3)), took=.001)
    p.turn()
    half = rest(6, 2)
    assert whole[1] == pytest.approx(DWELL, abs=.11) and half[1] > 1.8 * DWELL and half[0] == pytest.approx(DWELL, abs=.16)


def test_a_place_is_not_chosen_by_a_hand_that_is_missing():
    """A question that asks for a place on the wall. None of the seven scenes does now."""
    def rested(missing):
        s = Session("light", 1, Look(.17))
        s.state, s.question, s.hub.purpose = PREDICT, Question("Ở đâu?", place=(.5, .5)), PREDICT
        for k in range(round(1.4 * DWELL / DT) + 2):
            s._choose(Controls((Hand(1, (.5, .5), seen=not missing or k < 60),)))
        return s.answer is not None
    assert rested(False) and not rested(True)


def test_a_session_without_hands_is_what_it_was():
    """The mouse keeps its clicks: open, down, up plants one tree, at any speed."""
    for hold in (1, 3, 20):
        p = Program("garden", Mouse())
        p.windows.mouse = (300, 420)
        p.turn(), p.turn()
        made = p.s.session.scene.count
        p.windows.buttons = [("left", True)]
        p.turn()
        for i in range(hold):
            p.windows.mouse = (300, 420 - 8 * i)
            p.turn()
        p.windows.buttons = [("left", False)]
        p.turn(), p.turn()
        assert p.s.session.scene.count == made + 1 and p.s.session.state == EXPLORE
