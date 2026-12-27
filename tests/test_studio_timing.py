"""How old a hand is when it moves something, and what the numbers about it are made of. A clock that is set by hand, the real
hub, tracker, session and program, no camera. Every expected number here was worked out on paper, not with the code."""
import random

import numpy as np
import pytest

from livewall.studio import app
from livewall.studio.contract import CAMERA, MOUSE, Body, Hand, Observation
from livewall.studio.engine import EXPLORE, PREDICT, Look, Session
from livewall.studio.hub import AGE, STALE, Hub
from livewall.studio.inputs.mouse import Mouse
from livewall.studio.ledger import FATES, Ledger
from livewall.studio.pace import CHANGE, STEADY, STILL, WARMUP, Pace, Run
from livewall.studio.reach import Reach
from livewall.studio.tracking import Raw, Tracker


def sample(seq, captured, result, *hands, **k):
    return Observation(seq, captured, result, CAMERA, hands or (Hand(1, (.33, .44)),), **k)


def nobody(seq, captured, result):
    return Observation(seq, captured, result, CAMERA)


def adds_up(ledger, kind=CAMERA):
    n = ledger.totals(kind)
    assert n["answers"] == sum(n[f] for f in FATES) + n["waiting"], n
    assert n["used"] == n["presented"] + n["hidden"] + (ledger.pending is not None), n
    assert n["answers"] == n["numbered"], "one was lost here or counted twice"
    return n


# ------------------------------------------------ the two probes of the round's brief
def test_a_hand_is_not_used_790_ms_after_its_picture_came_although_its_answer_is_new():
    h = Hub()
    h.take(sample(1, 0, .59))
    assert not h.step(.79, 1 / 120).hands


def test_answers_that_are_never_used_have_no_delay():
    h, p = Hub(), Pace()
    for i in range(1, 6):
        h.take(sample(i, i, i + .65))
        assert not h.step(i + .65, 1 / 120).hands
        p.picture(i + .662, .012, h.ledger.submitted(True))
    assert p.numbers()["delay p95"] is None and not p.delays
    n = adds_up(h.ledger)
    assert (n["answers"], n["used"], n["expired"] + n["waiting"]) == (5, 0, 5)


# ------------------------------------------------ how old a hand may be
@pytest.mark.parametrize("took, later, used", [(.05, .19, True), (.05, .20, True), (.05, .21, False), (.05, .22, False), (.24, 0, True), (.24, .009, True),
                                               (.24, .012, False), (.0, .21, True), (.0, .22, False), (.26, 0, False)])
def test_a_quarter_of_a_second_after_the_picture_and_less_after_the_answer(took, later, used):
    """AGE is 250 ms from the picture, STALE 210 ms from its answer. Whichever comes first."""
    assert (AGE, STALE) == (.25, .21)
    h = Hub()
    h.take(sample(1, 10.0, 10.0 + took))
    assert bool(h.step(10.0 + took + later, 1 / 120).hands) is used


def test_a_body_is_as_old_as_a_hand_may_be_and_is_not_counted_as_there_after_that():
    h = Hub()
    h.take(Observation(1, 10.0, 10.05, CAMERA, body=Body({"nose": (.5, .5)})))
    assert h.step(10.1, 1 / 120).body and h.observed(10.1) == 1
    assert h.observed(10.3) == 0, "no step has run since, but it is too old now"
    assert not h.step(10.3, 1 / 120).body and h.observed(10.3) == 0
    h.take(sample(2, 11.0, 11.05))
    assert h.step(11.1, 1 / 120).hands and (h.observed(11.1), h.observed(11.3)) == (1, 0)


def test_who_is_only_held_or_gone_in_the_newest_answer_is_not_counted_as_there():
    h = Hub()
    h.take(sample(1, 10.0, 10.01, Hand(1, (.3, .4)), Hand(2, (1.3, .4))))
    h.step(10.02, 1 / 120)
    assert h.observed(10.02) == 2
    h.take(sample(2, 10.03, 10.04, Hand(1, (.3, .4), seen=False), Hand(2, (1.3, .4))))          # and no step, as while a question is made
    assert h.observed(10.05) == 1
    h.take(Observation(3, 10.06, 10.07, CAMERA, body=Body({"nose": (.5, .5)})))
    h.step(10.08, 1 / 120)
    h.take(nobody(4, 10.09, 10.10))
    assert h.observed(10.11) == 0


def test_times_in_the_wrong_order_are_not_used():
    h = Hub()
    assert not h.take(sample(1, 1.0, 0.9)), "the answer came before the picture"
    assert h.take(sample(2, 1.0, 1.05)) and h.step(1.06, 1 / 120).hands
    assert not h.take(sample(3, 0.99, 1.07)), "a picture from before the last one"
    assert not h.take(sample(2, 1.02, 1.08)), "a number that was there already"
    h.take(sample(4, 7.0, 7.05))
    assert not h.step(1.10, 1 / 120).hands, "from another clock"
    n = adds_up(h.ledger)
    assert (n["answers"], n["rejected"], n["used"], n["again"]) == (4, 2, 1, 1)


def test_a_hand_that_is_held_over_a_gap_is_as_old_as_the_picture_that_last_had_it():
    t, h = Tracker(), Hub()
    for i, raw in enumerate(([Raw((.5, .5))], [], [], [])):
        now = i * .04
        h.take(Observation(i + 1, now, now + .02, CAMERA, t.update(raw, now)))
        h.step(now + .02, 1 / 120)
    held, = t.hands()
    assert not held.seen and held.at == 0.0
    assert h.step(.24, 1 / 120).hands and h.fresh(.26)
    assert not h.step(.26, 1 / 120).hands, "the newest picture is 140 ms old, the one with the hand 260"
    n = adds_up(h.ledger)
    assert (n["used"], n["bridged"]) == (1, 3), "holding is no new sight of the hand"


def test_an_answer_that_is_refused_is_counted_once_and_not_in_every_picture_that_still_finds_it():
    h, late, broken = Hub(), sample(2, 0.98, 1.02), sample(3, 1.02, 1.03, Hand(1, (float("nan"), .4)))
    assert h.take(sample(1, 1.0, 1.01), 1.02)
    assert not any(h.take(late, 1.02 + i / 100) for i in range(5)), "about an older picture"
    assert [h.take(broken, 1.10 + i / 100) for i in range(5)] == [True] + 4 * [False]
    h.step(1.15, 1 / 120)
    assert h.take(sample(6, 1.04, 1.16), 1.16) and not h.take(sample(5, 1.03, 1.05), 1.16)
    n = adds_up(h.ledger)
    assert (n["answers"], n["rejected"], n["superseded"], n["again"], n["waiting"]) == (6, 2, 3, 1, 1)


def test_a_camera_picture_is_answered_once_and_no_answer_comes_from_the_future():
    h = Hub()
    assert h.take(sample(1, 1.0, 1.01), 1.02) and not h.take(sample(2, 1.0, 1.02), 1.02)
    assert not h.take(sample(3, 9.0, 9.05), 1.03), "nobody has seen that yet"
    assert not h.take(sample(4, 1.02, float("inf")), 1.03)
    assert h.take(sample(5, 1.02, 1.03), 1.04) and h.step(1.04, 1 / 120).hands, "and the next good one counts"
    assert (n := adds_up(h.ledger))["rejected"] == 3 and n["answers"] == 5
    m = Hub()                                                 # two pictures of ours in one moment of the clock: the pointer moved
    for seq, x in (1, .3), (2, .4):
        assert m.take(Observation(seq, 1.0, 1.0, MOUSE, (Hand(1, (x, .4)),)), 1.0)


def test_a_detector_that_takes_a_little_longer_now_and_then_is_told_too():
    """A hand is lost when an answer and the wait for the next one take more than 250 ms together. Not once: that happens."""
    from livewall.studio.inputs.camera import Camera
    for took, told in ([.10] * 40, False), ([.10] * 39 + [.20], False), ([.09, .09, .09, .09, .17] * 8, True), ([.14] * 40, True):
        c, t = Camera(0, detector=object(), capture=object()), 5.0
        for d in took:
            t += d
            c.answered.append(t)
            c.took.append(d)
        assert (c.slow() is not None) is told, took[-5:]


# ------------------------------------------------ the whole program, with a clock that is set by hand
class Windows:
    name, wall, wall_box, lost_wall, gone, size, hertz = "test", None, None, False, False, (1240, 680), 60.0

    def __init__(self):
        self.keys, self.mouse, self.buttons, self.frames, self.takes = [], None, [], [], lambda: None

    def poll(self):
        out, self.keys = self.keys, []
        return out, self.mouse, []

    def present(self, frame, image, box, sheet=None):
        self.takes()
        self.frames = [*self.frames[-3:], frame]

    def set_tier(self, tier):
        pass


class Cam:
    """A camera whose answers are put there by the test."""
    kind, name, what, mirror, shape, alive = CAMERA, "Camera", "hands", False, 16 / 9, False

    def __init__(self):
        self.out, self.reason, self.lost, self.reach = None, None, False, Reach()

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


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def wall():
    clock = Clock()
    s = app.Studio(Session("field", 1, Look(.17)), Cam(), Windows(), setup=False, clock=clock, reopen=lambda what: Cam())

    def turn(dt=.02, out=None, work=.0):
        """dt seconds after the last picture, `out` lies ready; the picture takes `work` seconds to draw."""
        clock.now += dt
        if out is not None:
            s.source.out = out
        s.windows.takes = lambda: setattr(clock, "now", clock.now + work)
        s.turn(clock.now, dt)
        adds_up(s.session.hub.ledger)
        return s
    return s, clock, turn


def delays(s):
    return [round(1000 * u[2]) for u in s.pace.run.uses]


def test_a_program_that_uses_no_hand_has_used_none_and_says_why_there_is_no_number(wall):
    s, clock, turn = wall
    for i in range(1, 31):
        turn(1.0, sample(i, clock.now + .35, clock.now + 1.0))
        assert not s.session.last_controls.hands
    n, r = s.session.hub.ledger.totals(CAMERA), s.pace.run.numbers()
    assert n["answers"] == 30 and n["used"] == n["presented"] == 0 and n["expired"] + n["waiting"] == 30
    assert r["camera picture to submission"] == {"samples": 0, "p50": None, "p95": None, "p99": None, "max": None,
                                                 "why": "p50, p95, p99: 0 samples, needs 5, 20, 100"}
    assert "camera đến hình" not in s._view.pace


def test_only_the_answers_that_a_picture_shows_count_and_each_once(wall):
    """30 answers, 100 ms apart. Every third says that it could not look. A good one is 40 ms old in the step, the picture takes
    10 ms more, and two more pictures come before the next answer."""
    s, clock, turn = wall
    for i in range(1, 31):
        k = dict(valid=False, reason="x") if i % 3 == 0 else {}
        turn(.03, sample(i, clock.now - .01, clock.now + .02, **k), .01)
        turn(.02, work=.01)
        turn(.02, work=.01)
    n = s.session.hub.ledger.totals(CAMERA)
    assert (n["answers"], n["used"], n["presented"], n["rejected"], n["again"]) == (30, 20, 20, 10, 0)
    assert delays(s) == [50] * 20
    r = s.pace.run.numbers()
    assert (r["camera picture to step"]["p50"], r["camera picture to submission"]["p95"]) == (40.0, 50.0)
    assert r["camera picture to submission"]["p99"] is None and "p99: 20 samples" in r["camera picture to submission"]["why"]


def test_a_detector_that_is_quick_and_slow_in_turns_has_the_delays_of_the_quick_answers(wall):
    """40 ms, 400 ms, 40 ms, … for one picture, one after the other, 25 of each. What took 400 ms no step uses."""
    s, clock, turn = wall
    ready, answers = 100.0, []
    for i in range(1, 51):
        took = .04 if i % 2 else .40
        answers.append(sample(i, ready, ready + took))
        ready += took
    while clock.now < ready + .1:
        turn(.02, answers.pop(0) if answers and answers[0].result <= clock.now + .02 + 1e-9 else None)
    n = s.session.hub.ledger.totals(CAMERA)
    assert not answers and (n["answers"], n["used"], n["presented"], n["expired"], n["waiting"]) == (50, 25, 25, 24, 1)
    assert delays(s) == [40] * 25


def test_an_answer_that_is_too_old_in_the_last_step_of_its_picture_has_no_delay(wall):
    """A step used it, but the picture that is handed over does not show it: the steps of this picture took too long."""
    s, clock, turn = wall
    turn(.02, sample(1, clock.now, clock.now + .01))
    step = s.session.scene.step

    def slow(c):
        clock.now += .03
        step(c)
    turn(.10)
    s.session.scene.step = slow
    turn(.05, sample(2, clock.now - .10, clock.now + .05))     # 150 ms old in the first step, 300 in the last
    n = s.session.hub.ledger.totals(CAMERA)
    assert not s.session.last_controls.hands and delays(s) == [20]
    assert (n["used"], n["presented"], n["hidden"]) == (2, 1, 1)


def test_a_picture_that_shows_no_step_makes_no_delay(wall):
    """A hand in a picture is one that a step has used: not in a picture so soon after the last one that no step is due, not while
    everything stands still, not in the dark, not after the light is on again."""
    s, clock, turn = wall
    turn(.02, sample(1, 100.0, 100.01))
    assert delays(s) == [20]
    turn(.02, sample(2, 100.02, 100.03))
    s.session.clock.left = 0.0
    turn(.004, sample(3, 100.04, 100.041))                     # half a step
    assert len(delays(s)) == 2 and s.session.hub.ledger.totals(CAMERA)["waiting"] == 1
    turn(.006)
    assert delays(s) == [20, 20, 10], "and in the next picture it is there"
    s.do("pause")
    for i in range(4, 9):
        turn(.02, sample(i, clock.now, clock.now + .01))
    assert len(delays(s)) == 3 and s.session.hub.ledger.totals(CAMERA)["superseded"] == 4
    s.do("pause")
    s.do("black")
    for i in range(9, 14):
        turn(.02, sample(i, clock.now, clock.now + .01))
    n = s.session.hub.ledger.totals(CAMERA)
    assert not s.session.last_controls.hands and len(delays(s)) == 3 and n["aside"] + n["waiting"] == 5 and s.pace.run.seen[-1] == 0
    s.do("black")
    turn(.02)
    turn(.02)
    assert len(delays(s)) == 3, "the last answer in the dark is not told with the time that it was dark"
    turn(.02, sample(14, clock.now, clock.now + .01))
    assert delays(s) == [20, 20, 10, 20] and s.pace.run.seen[-1] == 1


def test_a_hand_that_only_lies_on_its_pin_is_not_used(wall):
    s, clock, turn = wall
    turn(.02, sample(1, 100.0, 100.01))
    s.do("pin")
    for i in range(2, 7):
        turn(.02, sample(i, clock.now, clock.now + .01))
    n = s.session.hub.ledger.totals(CAMERA)
    assert [h.pinned for h in s.session.last_controls.hands] == [True] and s.pace.run.seen[-1] == 0
    assert (n["used"], n["aside"], len(delays(s))) == (1, 4, 1)


def test_a_camera_that_is_opened_anew_counts_from_one_again(wall):
    s, clock, turn = wall
    for i in range(1, 6):
        turn(.02, sample(i, clock.now, clock.now + .01))
    old = s.source
    s.do("retry")
    turn(.02)
    assert s.source is not old and s.session.hub.ledger.generation > 0
    for i in range(1, 4):
        turn(.02, sample(i, clock.now, clock.now + .01))
    n = s.session.hub.ledger.totals(CAMERA)
    assert (n["answers"], n["used"], n["again"]) == (8, 8, 0) and delays(s) == [20] * 8
    s.do("mouse")
    s.session.away = False
    turn(.02)
    x, y, w, h = s.boxes.art
    for i in range(5):
        s.windows.mouse = x + w / 3 + i, y + h / 2
        turn(.02)
    assert s.session.last_controls.hands and s.session.hub.ledger.totals(MOUSE)["used"] >= 5 and s.pace.run.seen[-1] == 0
    assert len(delays(s)) == 8, "a mouse is no camera"


@pytest.mark.parametrize("key", ["retry", "mouse"])
def test_a_source_that_changes_while_a_hand_is_in_an_explanation(wall, key):
    """O or U: the hand is gone, and what it held goes back to where it rested. The program goes on."""
    s, clock, turn = wall
    n = 0
    for what in ("next", "choose:0", "next"):
        s.do(what)
        for _ in range(30):
            n += 1
            turn(.02, sample(n, clock.now, clock.now + .01))
    assert s.session.state == "explain" and s.session.last_controls.hands and s.session.rests
    s.do(key)
    for _ in range(100):
        turn(.02)
    assert s.session.state == "explain" and not s.session.last_controls.hands and not s.done


def test_after_a_long_wait_no_hand_is_pinned_where_it_was_before(wall):
    """The window stood still for 3 s, and P is the first key. A pointer is still where it was, a hand need not be."""
    s, clock, turn = wall
    turn(.02, sample(1, clock.now, clock.now + .01))
    clock.now += 3.0
    s.windows.keys = ["p"]
    turn(.02)
    assert not s.session.hub.pins and s.session.said.startswith("Chưa thấy tay")
    turn(.02, sample(2, clock.now, clock.now + .01))
    s.windows.keys = ["p"]
    turn(.02)
    assert len(s.session.hub.pins) == 1
    s.do("pin")
    s.do("mouse")
    x, y, w, h = s.boxes.art
    s.windows.mouse = x + w / 3, y + h / 2
    turn(.02)
    clock.now += 3.0
    s.windows.keys = ["p"]
    turn(.02)
    assert len(s.session.hub.pins) == 1


def test_a_hand_on_the_wall_can_be_pinned_when_the_model_is_slow(wall):
    """An answer 110 ms after its picture, 25 pictures a second: the answer that the last step used is too old when P comes, and
    the next one lies ready."""
    s, clock, turn = wall
    turn(.04, sample(1, clock.now - .075, clock.now + .035))
    for _ in range(3):
        turn(.04)
    assert s.session.last_controls.hands and clock.now + .04 - s.session.hub.seen.captured > .25
    s.windows.keys = ["p"]
    turn(.04, sample(2, clock.now - .09, clock.now + .03))
    assert len(s.session.hub.pins) == 1 and s.session.hub.ledger.totals(CAMERA)["answers"] == 2


@pytest.mark.parametrize("stood", [.03, .40, 5.0])
@pytest.mark.parametrize("newest, where", [
    ((), None), ((Hand(1, (1.3, .7)),), (1.3, .7)), ((Hand(7, (1.3, .7)),), None), ((Hand(1, (.33, .44), seen=False),), None),
    ((Hand(1, (.33, .44), seen=False), Hand(2, (1.3, .7))), (1.3, .7))])
def test_a_hand_is_pinned_where_the_newest_answer_has_it_or_not_at_all(wall, newest, where, stood):
    """The window stood still, an answer lies ready, and P is the first key. The step has only the place from before."""
    s, clock, turn = wall
    both = Hand(1, (.33, .44)), Hand(2, (1.2, .7))
    turn(.02, sample(1, clock.now, clock.now + .01, *both[:max(len(newest), 1)]))
    clock.now += stood
    s.windows.keys = ["p"]
    turn(.02, Observation(2, clock.now - .01, clock.now, CAMERA, newest))
    assert [h.xy for h in s.session.hub.pins.values()] == ([where] if where else []), s.session.said
    assert all(h.pinned and h.seen and h.sure for h in s.session.hub.pins.values())
    if where and len(newest) == 1:                            # the hand still lies on what it has pinned: it is no second source there
        turn(.02, sample(3, clock.now, clock.now + .005, Hand(1, (1.31, .7))))
        assert [h.pinned for h in s.session.last_controls.hands] == [True]
        turn(.02, sample(4, clock.now, clock.now + .005, Hand(1, (1.0, .4))))
        assert sorted(h.pinned for h in s.session.last_controls.hands) == [False, True], "it went away from there and counts again"


def test_p_is_no_key_of_the_setup_of_the_reach(wall):
    s, clock, turn = wall
    s.do("reach")
    s.source.out = sample(1, clock.now, clock.now + .01)
    s.do("pin")
    turn(.02)
    n = s.session.hub.ledger.totals(CAMERA)
    assert not s.session.hub.pins and (n["answers"], n["superseded"]) == (1, 1) and not s.session.last_controls.hands


def test_an_answer_that_waits_when_the_setup_of_the_reach_begins_is_used_by_no_step(wall):
    s, clock, turn = wall
    turn(.02, nobody(1, clock.now, clock.now + .01))
    s.session.clock.left = 0.0
    turn(.004, sample(2, clock.now, clock.now + .002))         # no step was due: it waits
    assert s.session.hub.ledger.totals(CAMERA)["waiting"] == 1
    s.do("reach")
    for i in range(3, 9):
        turn(.02, sample(i, clock.now, clock.now + .01))
        assert not s.session.last_controls.hands
    n = s.session.hub.ledger.totals(CAMERA)
    assert (n["superseded"], n["used"], delays(s)) == (7, 0, [])


def test_what_a_camera_answers_while_the_reach_is_set_up_is_counted_and_moves_nothing(wall):
    s, clock, turn = wall
    s.do("reach")
    for i in range(1, 21):
        turn(.02, sample(i, clock.now, clock.now + .01))
        turn(.01)
    assert s.setup and not s.session.last_controls.hands
    s.do("skip")
    turn(.01)
    n = s.session.hub.ledger.totals(CAMERA)
    assert (n["answers"], n["superseded"], n["used"]) == (20, 20, 0), "the next picture is the first one of the lesson"
    turn(.02, sample(21, clock.now, clock.now + .01))
    assert s.session.last_controls.hands and s.session.hub.ledger.totals(CAMERA)["used"] == 1


def test_hands_do_not_count_as_there_while_everything_stands_still(wall):
    s, clock, turn = wall
    turn(.02, sample(1, clock.now, clock.now + .01))
    s.do("pause")
    for i in range(2, 40):
        turn(.02, nobody(i, clock.now, clock.now + .01))
    assert s.pace.run.seen[0] == 1 and not any(s.pace.run.seen[1:])


def test_the_pointer_is_where_it_is_now_however_long_a_key_took(wall):
    """Between the beginning of a picture and its first step 0.3 s go by. A button that is held down stays down."""
    s, clock, turn = wall
    s.do("mouse")
    turn(.02)
    x, y, w, h = s.boxes.art
    s.windows.mouse = x + w / 3, y + h / 2
    turn(.02)
    poll = s.windows.poll
    s.windows.poll = lambda: (*poll()[:2], [("left", True)])
    turn(.02)
    s.windows.poll = poll
    before, = s.session.last_controls.hands
    assert before.pinch
    events = s._events

    def slow(*a):
        events(*a)
        clock.now += .3
    s._events = slow
    turn(.02)
    after, = s.session.last_controls.hands
    assert after.id == before.id and after.pinch


def test_the_delays_of_the_warm_up_are_not_in_the_report(wall):
    """Ten answers in the first second, 150 ms old when they are used; 30 afterwards, 20 ms old."""
    s, clock, turn = wall
    s.pace = Pace(warm=1.0)
    turn(.02)
    for i in range(1, 41):
        old = .15 if i <= 10 else .02
        at = clock.now + (.09 if i <= 10 else .1)
        turn(at - clock.now, sample(i, at - old, at - .01))
    n = s.pace.run.numbers()
    assert n["hands used in the warm-up"] == 10 and len(s.pace.run.uses) == 40
    assert n["camera picture to submission"]["samples"] == 30 and n["camera picture to submission"]["max"] == 20.0
    assert n["to submission by purpose"]["explore"]["samples"] == 30


def test_a_short_run_says_no_percentile_that_it_does_not_have():
    from livewall.studio.cli import _words
    p = Pace()
    for i in range(15):
        p.picture(i / 50, .01)
    assert p.numbers()["p50"] == 20.0 and p.numbers()["p95"] is None
    said = _words(p.run.numbers())
    assert "p50 20.0 ms" in said and "None" not in said and "p95" not in said and "dài nhất" in said


def test_a_question_that_takes_half_a_second_does_not_make_an_old_hand_new(wall):
    """The picture began when the answer was 20 ms old. When the steps run it is 520."""
    s, clock, turn = wall
    turn(.02, sample(1, 100.0, 100.01))
    ask = s.session.scene.ask

    def slow():
        clock.now += .5
        return ask()
    s.session.scene.ask = slow
    s.windows.keys = ["e"]
    turn(.02, sample(2, 100.02, 100.03))
    assert s.session.state == PREDICT and not s.session.last_controls.hands
    n = s.session.hub.ledger.totals(CAMERA)
    assert (n["used"], n["expired"] + n["waiting"]) == (1, 1) and delays(s) == [20]
    r = s.pace.run.numbers()
    assert r["all"]["max"] == r["changes"]["max"] == 520.0 and r["steady"]["max"] is None, "the wait is in the report, as part of the change"


def test_an_answer_grows_old_while_the_steps_of_one_picture_run():
    clock, ages, s, cam = Clock(), [], Session("field", 1, Look(.17)), Cam()
    step = s.scene.step

    def slow(c):
        ages.append((round(clock.now - 100.0, 3), len(c.hands)))
        clock.now += .03
        step(c)
    s.scene.step = slow
    cam.out = sample(1, 99.9, 99.95)
    s.advance(cam, .1, clock.now, clock)
    assert ages == [(round(.03 * i, 3), int(i <= 5)) for i in range(12)], "from 150 ms on it is 250 ms old"


def test_what_the_hand_was_for_is_told_apart(wall):
    s, clock, turn = wall
    turn(.02, sample(1, 100.0, 100.01))
    s.do("next")
    turn(.02, sample(2, clock.now, clock.now + .01))
    s.do("skip")
    turn(.02, sample(3, clock.now, clock.now + .01))
    assert [u[3] for u in s.pace.run.uses] == ["explore", "predict", "explain"]
    by = s.pace.run.numbers()["to submission by purpose"]
    assert {k: v["samples"] for k, v in by.items()} == {"explain": 1, "explore": 1, "predict": 1}


@pytest.mark.parametrize("took, gone", [(.05, .21), (.15, .10)])
@pytest.mark.parametrize("fps", [30, 60])
def test_the_hand_of_a_source_that_says_nothing_more_is_out_of_the_picture_in_time(wall, fps, took, gone):
    """Until 210 ms after the answer and 250 ms after its picture it is there, and in the first picture after that it is not."""
    s, clock, turn = wall
    clock.now = 99.98
    turn(.02, sample(1, 100.0 - took, 100.0), .005)
    assert s.session.last_controls.hands
    for _ in range(fps):
        turn(1 / fps - .005, work=.005)
        used = clock.now - .005                                # when its steps ran
        assert bool(s.session.last_controls.hands) is (used - 100.0 <= gone + 1e-9), used
    assert delays(s) == [round(1000 * took) + 5]


# ------------------------------------------------ the fates
def test_every_answer_has_one_fate():
    h = Hub()
    told = [(sample(1, .00, .01), .02), (nobody(2, .03, .04), .05), (sample(3, .06, .07, Hand(1, (.3, .4), seen=False, at=.0)), .08),
            (sample(4, .09, .10), None), (sample(7, .12, .13), .14), (sample(8, .15, .16, valid=False), .17), (sample(9, .20, .60), .61),
            (Observation(10, .70, .71, CAMERA, body=Body({"nose": (.5, .5)})), .72)]
    for o, asked in told:
        h.take(o)
        if asked is not None:
            h.step(asked, 1 / 120)
            h.ledger.submitted(True)
    n = adds_up(h.ledger)
    assert {k: v for k, v in n.items() if v} == {"answers": 10, "numbered": 10, "used": 3, "presented": 3, "nobody": 1, "bridged": 1,
                                                 "superseded": 3, "rejected": 1, "expired": 1}, "4 was never asked for, 5 and 6 were never seen here"


def test_the_counts_add_up_whatever_happens():
    dice, used = random.Random(3), 0
    for _ in range(60):
        h, seq, now = Hub(), 0, 0.0
        for _ in range(200):
            now += dice.choice([.005, .02, .3])
            what = dice.random()
            if what < .45:
                seq = max(seq + dice.choice([0, 1, 1, 1, 3]), 1)
                late = dice.choice([.02, .1, .3])
                h.take(Observation(seq, now - late, now - dice.choice([0, .01, .4]), CAMERA, dice.choice(
                    [(), (Hand(1, (.5, .5)),), (Hand(1, (.5, .5), seen=False, at=now - .1),), (Hand(1, (float("nan"), 0)),)]), valid=dice.random() > .1))
            elif what < .8:
                h.step(now, .01)
            elif what < .95:
                h.ledger.submitted(dice.random() > .2)
            elif what < .97:
                h.pin()
            else:
                h.new_source()
                seq = 0
            adds_up(h.ledger)
        used += h.ledger.totals(CAMERA)["used"]
    assert used > 100


def test_the_mouse_and_a_camera_have_their_own_counts():
    ledger = Ledger()
    ledger.came(Observation(1, 0, 0, MOUSE, (Hand(1, (.5, .5)),)))
    ledger.asked(0, True, 1)
    ledger.new_source()
    ledger.came(sample(1, 1, 1))
    assert ledger.totals(MOUSE)["used"] == 1 and ledger.totals(CAMERA)["waiting"] == 1 and ledger.totals("script")["answers"] == 0
    hub, m = Hub(), Mouse()
    m.move((.5, .5))
    hub.take(m.poll(1.0))
    assert hub.step(1.0, .01).hands


# ------------------------------------------------ the whole run
def test_a_stall_at_the_beginning_is_still_there_after_thousands_of_pictures():
    """1000 pictures: 20 waits of 200 ms, then 979 of 16. The operator's line has forgotten them, the report has not."""
    p, t = Pace(), 0.0
    p.picture(t, .01)
    for i in range(999):
        t += .2 if i < 20 else .016
        p.picture(t, .01)
    a = p.run.numbers()["all"]
    assert p.numbers()["p99"] == 16.0
    assert (a["samples"], a["seconds"], a["max"], a["p50"], a["p95"]) == (999, 19.664, 200.0, 16.0, 16.0)
    assert (a["p99"], a["over 40 ms %"], a["over 20 ms %"], a["fps"]) == (200.0, 2.0, 2.0, 50.8)


def test_the_parts_of_a_run_are_told_apart_and_nothing_is_missing_in_all_of_it():
    p, t, phases = Pace(warm=1.0), 0.0, []
    for i in range(40):                                        # 100 ms each: ten of warm-up, a change at 2 s, still from 3 s on
        t = i / 10
        if i == 20:
            p.change(t - .05, "scene waves")
        p.picture(t, .05, still=i >= 30)
        phases.append(p.run.phase[-1])
    assert phases == [WARMUP] * 10 + [STEADY] * 10 + [CHANGE] * 6 + [STEADY] * 4 + [STILL] * 10
    p.rest()
    p.picture(t + 3, .05)
    n = p.run.numbers()
    assert (n["all"]["max"], n["after the warm-up"]["max"], n["steady"]["samples"]) == (3000.0, 3000.0, 15), "a rest hides nothing here"
    assert p.numbers()["worst"] == 100.0 and n["what changed"] == [(1.9, "scene waves")] and n["seconds"] == 6.9
    assert n["warm-up"]["samples"] == 9 and "why" in n["warm-up"] and n["steady"]["p95"] is None
    p.looked()
    p.picture(t + 3.5, .05)
    n = p.run.numbers()
    assert (n["the report's own"]["max"], n["all"]["samples"], n["after the warm-up"]["samples"]) == (500.0, 41, 31)


def test_a_run_of_nothing_has_no_numbers_and_says_why():
    n = Run().numbers()
    assert n["pictures"] == 0 and n["all"]["fps"] is None and n["all"]["over 40 ms %"] is None and "0 samples" in n["all"]["why"]
    assert Run().coverage(0, 1, 1)["all hands %"] is None


def test_how_long_the_hands_were_there_in_the_time_they_were_held_up():
    """Ten seconds, 20 pictures a second. Two hands are up from 2 to 8. One of them is not seen from 4.0 to 4.95: 20 of 121."""
    from livewall.studio.ledger import Use
    r = Run()
    for i in range(201):
        t = i / 20
        seen = 0 if t < 2 or t > 8 else 1 if 4 <= t < 5 else 2
        r.picture(t, .01, False, False, 0, seen)
        if seen and i % 2 == 0:
            r.use(t, Use(1, i, CAMERA, t - .05, t - .02, t - .01, "explore", seen))
    c = r.coverage(2.0, 8.0, 2)
    assert (c["pictures"], c["seconds"], c["hands"], c["all hands %"], c["longest without ms"]) == (121, 6.0, 2, 83.5, 1000)
    assert c["answers a second and hand"] == round((61 * 2 - 10) / 2 / 6, 1)
    assert r.coverage(2.0, 2.5, 2)["why"] == "11 pictures in the interval, needs 20"


def test_the_program_writes_down_what_changed(wall):
    s, clock, turn = wall
    for i in range(3):
        turn(.02)
    s.do("scene:waves")
    turn(.02)
    s.do("pause")
    turn(.02)
    s.source.lost, s.source.reason = True, "Mất camera"
    turn(.02)
    s.do("mouse")
    turn(.02)
    said = [what for _, what in s.pace.run.notes]
    assert said == ["scene waves", "paused", "input camera lost", "input mouse"]
    assert list(s.pace.run.phase) == [STEADY] * 3 + [CHANGE] * 4 and s.session.state == EXPLORE
    assert np.isclose(s.pace.run.numbers()["seconds"], .12)
