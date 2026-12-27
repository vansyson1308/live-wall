"""The pond of the studio: its waves against the formula for a point source, and the lesson against the water."""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.special import hankel1

from livewall.studio import lesson, text
from livewall.studio.contract import ASPECT, CAMERA, NOTHING, Controls, Hand, Observation
from livewall.studio.engine import EXPLAIN, EXPLORE, PREDICT, Look, Session
from livewall.studio.hub import Hub
from livewall.studio.inputs.script import Move, Script
from livewall.studio.paint import Frame, Text
from livewall.studio.scenes import waves as w

A, B = (0.60, 0.52), (1.18, 0.52)


def formula(r: float, steps: int, source=w.PUSH) -> float:
    """Height at distance r from a source that swings for ever, on water without an end: h = Im[P g(k) (i / 4 c^2) H0(k r)],
    k^2 = (o^2 + 2 i DAMP o) / c^2. `steps`: age of the water."""
    o = 2 * math.pi / (w.PERIOD * w.DT)
    k = np.sqrt(o * o + 2j * w.DAMP * o) / w.SPEED
    c = 1j * source * np.exp(-(k * w.SPOT) ** 2 / 2) * 0.25j / w.SPEED ** 2 * hankel1(0, k * r)
    return float((c * np.exp(-1j * o * steps * w.DT)).real)


@pytest.fixture(scope="module")
def steady():
    """Two sources in step on water that has come to an even swing, and the heights of the last period."""
    pond = w.Pond()
    w._run(pond, 9 * w.PERIOD, A, B, begin=0)
    return pond


def swings(pond, places, a=A, b=B, beat=1.0, steps=w.PERIOD):
    """(steps, places, 2) heights while the sources go on."""
    pond, out = pond.copy(), []
    for _ in range(steps):
        w._run(pond, 1, a, b, beat)
        out.append([pond.at(p) for p in places])
    return np.array(out), pond


# ------------------------------------------------ the model
def test_a_source_makes_the_wave_of_the_formula(steady):
    places = [(A[0] + r * math.cos(t), A[1] + r * math.sin(t)) for r in (0.1, 0.2, 0.33) for t in (0.0, 0.5, math.pi / 4, 4.0)]
    seen, _ = swings(steady, places)
    for i, p in enumerate(places):
        want = [formula(math.dist(p, A), steady.steps + 1 + n) for n in range(w.PERIOD)]
        assert np.abs(seen[:, i, 0] - want).max() < 0.05 * np.abs(want).max(), p


def test_a_ring_runs_with_the_speed_of_the_model():
    """The grid is up to 3 % slow for waves as short as those of a drop."""
    pond, at, places = w.Pond(), (0.5, 0.5), [(0.5 + r, 0.5) for r in (0.3, 0.6)]
    pond.drop(0, at, 1.0)
    seen = np.array([(pond.step(), [pond.at(p)[0] for p in places])[1] for _ in range(330)])
    first, second = np.abs(seen).argmax(0)
    assert 0.3 / ((second - first) * w.DT) == pytest.approx(w.SPEED, rel=0.04)


def test_two_fields_are_the_water_of_both():
    """The sum of the two fields is what one field does that both sources push: nothing is lost by keeping them apart."""
    apart, together = w.Pond(), w.Pond()
    for n in range(200):
        one, two = (*A, 1.9 * w.swing(n), "spot"), (*B, 1.1 * w.swing(n + 9), "ring")
        apart.step(((0, *one), (1, *two)))
        together.step(((0, *one), (0, *two)))
    both = apart.now.sum(0)
    assert np.abs(both).max() > 0.5
    assert np.abs(both - together.now[0]).max() < 1e-4


def test_as_far_from_both_sources_the_waves_add_or_cancel(steady):
    places = [((A[0] + B[0]) / 2, y) for y in (0.35, 0.52, 0.7)]
    seen, _ = swings(steady, places)
    one, both = np.abs(seen[:, :, 0]).max(0), np.abs(seen.sum(2)).max(0)
    assert both == pytest.approx(2 * one, rel=1e-3)
    late = w.Pond()
    for n in range(9 * w.PERIOD):
        soft = min(n / w.TURN, 1)
        late.step(((0, *A, w.PUSH * soft * math.sin(2 * math.pi * n / w.PERIOD), "spot"),
                   (1, *B, w.PUSH * soft * math.sin(2 * math.pi * (n - w.PERIOD / 2) / w.PERIOD), "spot")))
    seen, _ = swings(late, places, beat=-1.0)
    assert np.abs(seen[:, :, 0]).max(0) == pytest.approx(one, rel=0.03)
    assert (np.abs(seen.sum(2)).max(0) < 0.01 * one).all()


def test_half_a_wave_farther_from_one_source_is_nearly_still(steady):
    _, still = w._probes(A, B)
    assert math.dist(still, B) - math.dist(still, A) == pytest.approx(w.WAVE / 2, abs=1e-9)
    seen, _ = swings(steady, [still])
    assert np.abs(seen.sum(2)).max() < 0.2 * np.abs(seen[:, 0]).max()


def test_a_fixed_wall_throws_a_crest_back_as_a_trough():
    """The wave that comes back is that of a source behind the wall, as far as the real one, that swings the other way."""
    x, at = 1.10, (0.70, 0.5)
    face = (round(x / w.CELL - 0.5) - 1 + 0.5) * w.CELL       # the first cells that stand still
    places = [(x - d, 0.5 + y) for d in (0.1, 0.17, 0.25) for y in (0.0, 0.12)]
    open_, walled = w.Pond(), w.Pond()
    walled.dry = [w._upright(x, None)] * 2
    for pond in (open_, walled):
        w._run(pond, 9 * w.PERIOD, at, at, begin=0)
    thrown = swings(walled, places, at, at)[0][:, :, 0] - swings(open_, places, at, at)[0][:, :, 0]
    for i, p in enumerate(places):
        far = math.dist(p, (2 * face - at[0], at[1]))
        want = [-formula(far, open_.steps + 1 + n) for n in range(w.PERIOD)]
        assert np.abs(thrown[:, i] - want).max() < 0.12 * np.abs(want).max(), p
    behind = walled.now[0, w.EDGE:-w.EDGE, w.EDGE + round(x / w.CELL) + 3:]
    assert np.abs(behind).max() == 0


def test_a_gap_lets_the_wave_through():
    pond = w.Pond()
    pond.dry = [w._upright(1.0, 0.5)] * 2
    w._run(pond, 6 * w.PERIOD, (0.6, 0.5), begin=0)
    through = np.abs(swings(pond, [(1.2, 0.5), (1.2, 0.65)], (0.6, 0.5), None)[0][:, :, 0]).max(0)
    assert (through > 0.1).all()                              # also beside the gap: it spreads


def test_a_pond_that_nobody_touches_comes_to_rest():
    """A long straight wave swings on its place, with the height that DAMP leaves of it; the circles of two sources go too."""
    pond = w.Pond()
    k, x = 2 * math.pi / 0.6, (np.arange(pond.now.shape[2]) - w.EDGE + 0.5) * w.CELL
    pond.now[0] = np.sin(k * x)
    pond.old[0] = pond.now[0]
    at, o = (0.75, 0.5), math.sqrt((w.SPEED * k) ** 2 - w.DAMP ** 2)                       # sin(k x) = 1 there
    for n in range(1, 121):                                   # one second: nothing has come in from the edges yet
        pond.step()
    want = math.exp(-w.DAMP) * (math.cos(o) + w.DAMP / o * math.sin(o))
    assert pond.at(at)[0] == pytest.approx(want, abs=0.02)
    pond = w.Pond()
    w._run(pond, 4 * w.PERIOD, A, B, begin=0)
    seen = []
    for _ in range(6):
        seen.append(float((pond.now[:, w.EDGE:-w.EDGE, w.EDGE:-w.EDGE] ** 2).sum()))
        for _ in range(3 * w.PERIOD):
            pond.step()
    assert all(b < a for a, b in zip(seen, seen[1:])) and seen[-1] < 1e-3 * seen[0]


def test_the_edge_of_the_grid_swallows_waves():
    """Against the same water with 0.68 canvas units more on every side, where nothing can have come back yet."""
    big, rows, cols = 110, w.ROWS + 2 * w.EDGE, w.COLS + 2 * w.EDGE
    pond = w.Pond()
    pond.drop(0, (1.55, 0.2), 1.0)
    u = np.zeros((rows + 2 * big, cols + 2 * big), np.float32)
    u[big:-big, big:-big] = pond.now[0]
    v, s, g = u.copy(), (w.SPEED * w.DT / w.CELL) ** 2, w.DAMP * w.DT
    worst, most = 0.0, 0.0
    for n in range(300):
        c = u[1:-1, 1:-1]
        near, corners = u[1:-1, :-2] + u[1:-1, 2:] + u[:-2, 1:-1] + u[2:, 1:-1], u[:-2] + u[2:]
        bend = (4 * near + corners[:, :-2] + corners[:, 2:] - 20 * c) / 6
        new = np.zeros_like(u)
        new[1:-1, 1:-1] = (2 * c + s * bend - (1 - g) * v[1:-1, 1:-1]) / (1 + g)
        u, v = new, u
        pond.step()
        if n > 100 and n % 20 == 0:
            inner = slice(big + w.EDGE, -big - w.EDGE)
            worst = max(worst, np.abs(u[inner, inner] - pond.now[0, w.EDGE:-w.EDGE, w.EDGE:-w.EDGE]).max())
            most = max(most, np.abs(u[inner, inner]).max())
    assert worst < 0.12 * most


def test_the_time_step_is_inside_the_limit_of_the_grid(monkeypatch):
    """Next to the limit a grain of noise stays small, beyond it it grows without end, and such a pond is refused."""
    assert w.stable(w.SPEED, w.DT, w.CELL)
    for ratio, grows in ((0.85, False), (0.89, True)):
        u = np.random.default_rng(0).normal(0, 1e-3, (40, 40))
        v = u.copy()
        for _ in range(400):
            p = np.pad(u, 1)
            bend = (4 * (p[1:-1, :-2] + p[1:-1, 2:] + p[:-2, 1:-1] + p[2:, 1:-1]) + p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2]
                    + p[2:, 2:] - 20 * u) / 6
            u, v = 2 * u - v + ratio ** 2 * bend, u
        assert (np.abs(u).max() > 1) == grows == (not w.stable(ratio, 1.0, 1.0))
    monkeypatch.setattr(w, "SPEED", 0.7)
    with pytest.raises(ValueError):
        w.Pond()


# ------------------------------------------------ hands
def explore(script, seconds, fps=60, look=Look(), seed=1):
    s = Session("waves", seed, look)
    while s.time < seconds - 1e-9:
        s.advance(script, 1 / fps, 0.0)
    return s


def two_hands(end=9.0, more=()):
    return Script([Move(0.5, end, (A,)), Move(0.5, end, (B,))], list(more), 30.0)


def test_nobody_and_a_hand_from_the_same_seed():
    alone = [explore(Script([], [], 30.0), 1.2).scene.pond.now for _ in range(2)]
    assert np.array_equal(*alone) and np.abs(alone[0]).max() > 0.05                        # the drop that falls now and then
    touched = explore(Script([Move(1.0, 3.0, ((1.3, 0.3),))], [], 30.0), 1.2).scene.pond.now
    change = np.abs(touched - alone[0]).sum(0)[w.EDGE:-w.EDGE, w.EDGE:-w.EDGE]
    y, x = np.unravel_index(change.argmax(), change.shape)
    assert change.max() > 0.3 and math.dist(((x + 0.5) * w.CELL, (y + 0.5) * w.CELL), (1.3, 0.3)) < 0.2 * w.SPEED + 0.04


def test_same_water_at_30_and_144_pictures_a_second():
    move = lambda: Script([Move(0.3, 1.7, ((0.4, 0.7), (0.9, 0.4), (0.9, 0.4)), ((0.9, 1.5),))], [], 30.0)
    slow, fast = (explore(move(), 2.0, fps).scene for fps in (30, 144))
    assert slow.pond.steps == 240 and abs(fast.pond.steps - 240) <= 1
    while fast.pond.steps < 240:
        fast.step(NOTHING)
    assert np.abs(slow.pond.now - fast.pond.now).max() < 1e-5


def test_a_lost_hand_stops_and_a_new_one_starts_anew():
    s = w.Waves(1)
    hand = lambda id, xy: Hand(id, xy, pinch=True)
    s.step(Controls((hand(1, (0.4, 0.5)),), began=frozenset({1})))
    for _ in range(60):
        s.step(Controls((hand(1, (0.4, 0.5)),)))
    assert s.fingers[1].power > 0.95
    s.step(Controls(lost=frozenset({1})))
    before = s.pond.copy()
    s.step(NOTHING)
    before.step()
    assert np.array_equal(before.now, s.pond.now)             # nothing pushes any more
    s.step(Controls((hand(1, (1.3, 0.5)),), began=frozenset({1})))                         # the same id on the other side
    assert s.fingers[1].speed == 0 and s.fingers[1].power < 0.1
    middle = s.pond.now[:, w.EDGE:-w.EDGE, round(0.75 / w.CELL) + w.EDGE:round(1.1 / w.CELL) + w.EDGE]
    assert np.abs(middle).max() < 0.02                        # no wake across the gap


def test_two_hands_that_come_back_under_new_names_in_one_step_get_a_field_each():
    """Both in one field: the lesson would show the sum as the wave of one source, and find a wrong answer."""
    s = w.Waves(1)
    both = lambda a, b: (Hand(a, A, pinch=True), Hand(b, B, pinch=True))
    s.step(Controls(both(1, 2), began=frozenset({1, 2})))
    s.step(Controls(both(3, 4), began=frozenset({3, 4}), lost=frozenset({1, 2})))
    assert {f.field for f in s.fingers.values() if f.held} == {0, 1}


@pytest.mark.parametrize("before", ["v", "n"])
def test_water_that_has_only_just_become_even_is_not_taken_for_the_lesson(before):
    """A wall that was there a second ago, or source 2 that was late: its waves are still on the way."""
    keys = [(3.0, "act:v"), (5.0, "act:v")] if before == "v" else [(1.0, "act:n"), (5.0, "act:n"), (5.0, "act:n")]
    for wait, real in ((1.2, False), (w.REACH * w.DT + 1.5, True)):
        s = explore(two_hands(20.0, keys), 5.0 + wait)
        assert not s.scene.wall and s.scene.beat == 1 or before == "v" and wait < w.TURN * w.DT
        s.do("next")
        assert s.question.snapshot["real"] is real and s.question.right == w.HIGH
        assert bool(s.said) is not real                       # the operator reads that the water was made anew


def test_a_hand_that_trembles_becomes_a_steady_source():
    """30 answers of a camera a second, each 3 mm beside the truth on a picture of 1 m, through the hub like all others."""
    s, hub, rng = w.Waves(1), Hub(), np.random.default_rng(0)
    for n in range(480):
        if n % 4 == 0:
            x, y = np.array(A) + rng.normal(0, 0.003, 2)
            hub.take(Observation(n + 1, n / 120, n / 120, CAMERA, (Hand(1, (x, y)),)))
        s.step(hub.step(n / 120, 1 / 120))
    assert s.fingers[1].power > 0.97 and s.fingers[1].steady > 2.0


def test_two_hands_at_the_same_place_and_a_long_stall():
    s = Session("waves", 1)
    script = Script([Move(0.1, 9.0, (A,), ((0.2, 9.0),)), Move(0.1, 9.0, (A,), ((0.2, 9.0),))], [], 30.0)
    for elapsed in (0.2, 5.0, 0.1, 5.0, *[1 / 60] * 30):
        s.advance(script, elapsed, 0.0)
    assert np.isfinite(s.scene.pond.now).all() and np.abs(s.scene.pond.now).max() < 10
    s.do("next")
    a, b = s.question.snapshot["a"], s.question.snapshot["b"]
    assert math.dist(a, b) >= 0.45 and np.isfinite(s.question.snapshot["heights"]).all()


def test_a_wall_goes_where_the_pinched_hand_goes():
    s = w.Waves(1)
    s.act("n")
    x = s.wall_x
    s.step(Controls((Hand(1, (x + 0.02, 0.4)),), began=frozenset({1})))
    s.step(Controls((Hand(1, (x + 0.02, 0.4), pinch=True),), pressed=frozenset({1})))
    for _ in range(120):
        s.step(Controls((Hand(1, (0.8, 0.4), pinch=True),)))
    assert s.wall_x == pytest.approx(0.8, abs=0.01) and s.fingers[1].power < 0.01
    s.step(Controls(lost=frozenset({1})))
    s.step(Controls((Hand(1, (1.3, 0.4), pinch=True),), began=frozenset({1})))             # it comes back pinched: no hold
    for _ in range(60):
        s.step(Controls((Hand(1, (1.3, 0.4), pinch=True),)))
    assert s.wall_x == pytest.approx(0.8, abs=0.01)
    s.act("d")
    assert s.wall_to > 0.85


# ------------------------------------------------ the lesson
def heights_at(pond, at):
    """Bilinear, from the cells: not with the function of the scene."""
    x, y = at[0] / w.CELL - 0.5, at[1] / w.CELL - 0.5
    i, j = int(x), int(y)
    q = pond.now[:, w.EDGE:, w.EDGE:]
    return ((q[:, j, i] * (i + 1 - x) + q[:, j, i + 1] * (x - i)) * (j + 1 - y)
            + (q[:, j + 1, i] * (i + 1 - x) + q[:, j + 1, i + 1] * (x - i)) * (y - j))


def test_the_question_is_about_the_water_that_was_there():
    s = explore(two_hands(more=[(5.0, "next")]), 4.9)
    live = s.scene.pond
    s = explore(two_hands(more=[(4.9, "next")]), 5.0)
    shot = s.question.snapshot
    assert s.state == PREDICT and shot["real"] and shot["a"] == pytest.approx(A) and shot["b"] == pytest.approx(B)
    assert 0 < shot["steps"] - live.steps <= w.PERIOD + 2     # the same water, at the next crest
    frozen = s.scene.lesson["pond"]
    for at, (one, two, both) in zip(shot["probes"], shot["heights"]):
        assert (one, two) == pytest.approx(tuple(heights_at(frozen, at)), abs=1e-5) and both == pytest.approx(one + two)
    (one, two, both), (one_b, two_b, both_b) = shot["heights"]
    assert one > 0.3 and both == pytest.approx(2 * one, rel=0.02)
    assert one_b > 0.3 and two_b < -0.25 and abs(both_b) < 0.2 * one_b
    assert s.question.right == w.HIGH and s.question.staged == ""
    assert "(+1) + (+1) = +2" in s.scene.explain(0) and "cao hơn hẳn" in s.scene.explain(0)


# What two waves of the same height make, from adding two numbers with their signs: written by hand, not by the scene.
TABLE = {("đỉnh (+)", "đỉnh (+)"): (+1, "Cao hơn hẳn"), ("đỉnh (+)", "đáy (–)"): (0, "Gần như phẳng"), ("đáy (–)", "đáy (–)"): (-1, "Trũng sâu hơn")}


def told(q) -> tuple:
    """Crest or trough of the two waves, as the sentence on the wall says it."""
    assert "Đúng lúc này" in q.text and "ở điểm A" in q.text, "a moment and a place"
    first = q.text.split("gợn 1 là ")[1].split(",")[0]
    second = q.text.split(", gợn 2 ")[1].split(".")[0].removeprefix("cũng là ").removeprefix("là ").removesuffix(", cao thấp bằng nhau")
    return first, second


def test_three_questions_in_turn_crest_and_crest_crest_and_trough_trough_and_trough():
    for seed in range(1, 7):
        s, seen, rights = w.Waves(seed), set(), []
        for _ in range(3):
            q = s.ask()
            sign, words = TABLE[told(q)]
            assert q.options[q.right].text == words
            one, two, both = heights_at(s.lesson["pond"], q.snapshot["probes"][0]).tolist() + [q.snapshot["heights"][0][2]]
            assert np.sign(one) == (1 if told(q)[0] == "đỉnh (+)" else -1) and np.sign(two) == (1 if told(q)[1] == "đỉnh (+)" else -1)
            assert abs(two) == pytest.approx(abs(one), rel=0.03), "of the same height: the sentence says so"
            assert both / abs(one) == pytest.approx(2 * sign, abs=0.06)
            seen.add(told(q))
            rights.append(q.right)
            s.resume()
        assert seen == set(TABLE) and sorted(rights) == [0, 1, 2]


def test_the_class_can_build_crest_meets_trough_itself():
    """Two steady hands and the key for half a beat: the water that is there is asked about, and it is flat at A."""
    s = explore(two_hands(20.0, [(1.0, "act:v")]), 4.0 + w.REACH * w.DT)
    s.do("next")
    q = s.question
    assert q.snapshot["real"] and q.staged == "" and q.right == w.FLAT and told(q) in (("đỉnh (+)", "đáy (–)"), ("đáy (–)", "đỉnh (+)"))
    assert "(+1) + (–1) = 0" in s.scene.explain(0)


@pytest.mark.parametrize("places", [((0.60, 0.54), (1.18, 0.50)), ((0.5, 0.4), (1.2, 0.6)), ((0.7, 0.3), (1.0, 0.75))])
def test_the_class_builds_it_as_the_card_says_six_seconds_and_not_twice_in_a_row(places):
    """Step 6 of docs/studio/waves.md, before and after other questions."""
    card = " ".join((Path(__file__).parents[1] / "docs/studio/waves.md").read_text(encoding="utf-8").split())
    assert "chừng **sáu giây**, rồi **E**" in card and "vẫn để V, xong câu đó thì giữ yên sáu giây rồi bấm E lần nữa" in card
    s = Session("waves", 1, Look(0.17))

    def asked(turn=False, places=places):
        s.hub.new_source()
        hands = Script([Move(0.1, 99.0, (p,)) for p in places], length=99.0, begin=s.time)
        for step in range(7 * 60):
            if turn and step == 60:
                s.do("act:v")
            s.advance(hands, 1 / 60, 0.0)
        s.do("next")
        q = s.question
        s.do("skip")
        while s.state != EXPLORE:
            s.do("next")
        return q.right == w.FLAT, q.staged
    assert asked() == (False, "") and asked(turn=True) == (True, "")
    flat, staged = asked()
    assert not flat and staged == "hai nguồn cùng nhịp", "never the same twice in a row, and the wall says what was changed"
    assert asked() == (True, "")
    s.do("reset")
    assert asked(turn=True) == (True, ""), "as the first question"
    s.do("reset")
    assert "Hai tay cần ở gần giữa hình, ngang nhau, cách nhau chừng nửa đến ba phần tư chiều cao tường" in card
    flat, staged = asked(turn=True, places=((0.30, 0.45), (1.45, 0.55)))
    assert not flat and staged == "dời hai nguồn, hai nguồn cùng nhịp" and 'Nếu tường ghi "dời hai nguồn"' in card, "so far out the program moves them"
    assert asked() == (True, ""), "back near the middle, with V left on"


def test_near_the_middle_as_the_card_says_no_source_is_ever_moved():
    rng = np.random.default_rng(5)
    for _ in range(2000):
        apart, x, y = rng.uniform(0.5, 0.75), rng.uniform(-0.05, 0.05) + ASPECT / 2, rng.uniform(0.42, 0.55, 2)
        assert not w._places([(x - apart / 2, y[0]), (x + apart / 2, y[1])])[2], (apart, x, y)


def test_what_was_changed_for_the_question_is_written_on_the_wall():
    s = w.Waves(1)
    assert "đặt cả hai nguồn" in s.ask().staged
    s = explore(two_hands(), 3.0)
    s.do("act:n"), s.do("next")
    assert "bỏ tường" in s.question.staged and "đặt" not in s.question.staged
    for seed, key, words in ((2, None, "nguồn 2 chậm nửa nhịp"), (1, "act:v", "hai nguồn cùng nhịp")):
        s = explore(two_hands(more=[(0.5, key)] if key else ()), 2.0, seed=seed)                # not asked in the beat of the class
        s.do("next")
        assert s.question.staged == words


def test_the_label_names_every_source_that_the_question_has_put_or_moved():
    """Compared from outside: the hands that are there when the key comes, and the sources of the question."""
    rng, seen = np.random.default_rng(9), set()
    for n in range(24):
        s = Session("waves", int(rng.integers(1, 40)), Look(0.17))
        places = [tuple(p) for p in rng.uniform((0.1, 0.15), (1.7, 0.95), (rng.integers(0, 3), 2))]
        if n % 3 == 0:
            places = [(0.6, 0.5 + 0.05 * rng.random()), (1.18, 0.5 + 0.05 * rng.random())][:1 + (n % 2 == 0)]
        gone = float(rng.choice((0.0, 0.0, 1.0, 5.0)))
        if n % 8 == 1:                                        # so near each other that one of them has to go farther up
            places, gone = [(0.95, 0.46), (0.96, 0.25)], 0.0
        source = Script([Move(0.1, 1.5, (p, p)) for p in places], length=99.0)
        while s.time < 1.49 + gone:
            s.advance(source, 1 / 30, 0.0)
        there = [tuple(f.xy) for f in s.scene.fingers.values() if f.held]
        s.do("next")
        said, put = s.question.staged, (s.question.snapshot["a"], s.question.snapshot["b"])
        kept = sum(min(math.dist(p, x) for x in put) < 0.011 for p in there)
        words = {(0, 0): "đặt cả hai nguồn", (1, 1): "thêm một nguồn", (1, 0): "đặt lại hai nguồn", (2, 0): "dời hai nguồn",
                 (2, 1): "dời một nguồn"}.get((len(there), kept))
        assert (words in said) if words else not re.search("đặt|dời|thêm", said), (n, said, kept)
        assert said, "after a second and a half there is no water of two steady hands"
        seen.add((len(there), kept))
    assert {(0, 0), (1, 1), (2, 0), (2, 1), (2, 2)} <= seen, "all kinds came up"


def test_a_class_that_builds_crest_meets_trough_itself_is_not_asked_the_same_twice():
    """V before the first question, the beat of the second one of seed 1: the class has just seen that one."""
    for seed in (1, 2, 3):
        s, asked = Session("waves", seed, Look(0.17)), []
        s.do("act:v")
        source = two_hands(99.0)
        for _ in range(3):
            for _ in range(round((4.0 + w.REACH * w.DT) * 30)):
                s.advance(source, 1 / 30, 0.0)
            s.do("next")
            asked.append(s.question.right)
            s.do("skip")
            while s.state != EXPLORE:
                s.do("next")
        assert asked[0] == w.FLAT and all(a != b for a, b in zip(asked, asked[1:])), (seed, asked)


def test_the_numbers_over_the_columns_add_up_as_they_are_written():
    rng = np.random.default_rng(3)
    for n in range(12):
        s = w.Waves(int(rng.integers(1, 40)))
        if n % 4:
            s.last = {0: (tuple(rng.uniform((0.35, 0.35), (0.8, 0.7))), 0.0), 1: (tuple(rng.uniform((1.0, 0.35), (1.45, 0.7))), 0.0)}
        s.ask()
        for page in range(3):
            words = s.explain(page)
            while s.lesson["left"]:
                s.explain_step(NOTHING)
            f = Frame()
            s.draw_page(f, page, 5.0)
            told_ = [o for o in f.over if isinstance(o, Text) and re.fullmatch(r"0|[+–]\d(,\d)?", o.text)]
            for side in (0, 1):
                one, two, both = (float(o.text.replace("–", "-").replace(",", ".")) for o in
                                  sorted((o for o in told_ if (o.at[0] > ASPECT / 2) == side), key=lambda o: o.at[0]))
                assert one + two == pytest.approx(both), (n, page, side)
                heights = s._heights(s.lesson["probes"][1 - side])
                assert both == pytest.approx(heights[2] / abs(s.lesson["before"][0][0]), abs=0.11), "and it is the water that is there"
            if page == 0:                                     # the sentence says what stands over the column of A
                one, two, both = [o.text for o in sorted((o for o in told_ if o.at[0] > ASPECT / 2), key=lambda o: o.at[0])]
                assert f"({one}) + ({two}) = {both}" in words


@pytest.mark.parametrize("one, two, out", [(1, 1, w.HIGH), (1, 0.3, w.HIGH), (-1, -1, w.LOW), (1, -1, w.FLAT), (1, -0.7, w.FLAT),
                                           (1, -0.6, None), (-1, 0.5, None), (1, 0.1, None)])
def test_what_is_neither_clearly_more_nor_nearly_flat_is_not_asked_about(one, two, out):
    assert w._comes_out(one, two) == out


def test_two_waves_that_are_not_equally_high_are_not_told_as_equal():
    """A hand that sways has made a weaker wave: then the question is about water that is made anew, and says so."""
    s = explore(two_hands(20.0), 4.0 + w.REACH * w.DT)
    water = s.scene.pond
    for part, real in ((1.0, True), (0.95, True), (0.75, False)):
        s.scene.pond = weaker = water.copy()
        for field in (weaker.now, weaker.old):
            field[1] *= part
        q = s.scene.ask()
        one, two, _ = s.scene.lesson["before"][0]
        assert q.snapshot["real"] is real and abs(two / one) == pytest.approx(1, abs=0.12), part
        s.scene.lesson, s.scene.trial, s.scene.before = None, 0, None


def test_the_class_sees_each_wave_with_its_sign_and_not_the_sum():
    for seed in (1, 2, 3):
        s = w.Waves(seed)
        q, f = s.ask(), Frame()
        s.draw_question(f)
        shown = [o.text for o in f.over if isinstance(o, Text)]
        assert "?" in shown and [t for t in shown if t in ("+1", "–1")] == [{"đỉnh (+)": "+1", "đáy (–)": "–1"}[t] for t in told(q)]
        assert not {"+2", "–2", "0"} & set(shown), "the sum is not given away"


@pytest.mark.parametrize("last", [{}, {0: (0.3, 0.9)}, {0: (0.9, 0.1), 1: (0.9, 0.95)}, {0: (0.05, 0.5), 1: (1.7, 0.1)},
                                  {0: (0.9, 0.5), 1: (0.9, 0.5)}])
def test_a_fitting_pair_is_built_from_what_was_there(last):
    s = w.Waves(1)
    s.last = {k: (xy, 0.0) for k, xy in last.items()}
    q = s.ask()
    shot = q.snapshot
    (one, two, both), (one_b, _, both_b) = shot["heights"]
    assert not shot["real"] and q.right == w.HIGH and q.staged
    assert both > 1.6 * max(one, two) > 0.2 and abs(both_b) < 0.35 * abs(one_b)
    for x, y in (shot["a"], shot["b"], *shot["probes"]):
        assert 0.36 < x < ASPECT - 0.36 and 0.24 < y < 0.82, last
    if len(last) == 2 and math.dist(*last.values()) > 0.1:    # the direction of the pair is kept
        (ax, ay), (bx, by) = last.values()
        dx, dy = np.array(shot["b"]) - shot["a"]
        assert math.atan2(by - ay, bx - ax) == pytest.approx(math.atan2(dy, dx))


def page(s, n, seconds=4.0):
    words = s.explain(n)
    for _ in range(round(seconds / w.DT)):
        s.explain_step(NOTHING)
    return words, [s._heights(p) for p in s.lesson["probes"]]


@pytest.mark.parametrize("seed", (1, 2, 3))
def test_the_other_beat_changes_only_that_and_turns_the_answer_round(seed):
    """Asked with crest and crest (1), crest and trough (2), trough and trough (3)."""
    s = w.Waves(seed)
    s.last = {0: (A, 0.0), 1: (B, 0.0)}
    q = s.ask()
    before, flat = q.snapshot["heights"], q.right == w.FLAT
    words, (at_a, at_b) = page(s, 1)
    assert s.lesson["pond"].steps - q.snapshot["steps"] == w.REACH and w.REACH % w.PERIOD == 0
    assert at_a[0] == pytest.approx(before[0][0], rel=0.03) and at_a[1] == pytest.approx(-before[0][1], rel=0.03)
    strong, still = (at_a, at_b) if flat else (at_b, at_a)
    assert abs(strong[2]) > 1.7 * abs(strong[0]) and abs(still[2]) < 0.2 * abs(strong[2])
    assert ("cùng nhịp" in words) == flat and ("chậm nửa nhịp" in words) != flat
    assert (s.lesson["a"], s.lesson["b"], s.lesson["probes"]) == (q.snapshot["a"], q.snapshot["b"], q.snapshot["probes"])
    _, walled = page(s, 2)                                    # a wall on the still line does what a late source does
    late = before if flat else (at_a, at_b)
    assert walled[0][2] == pytest.approx(0, abs=0.04) and walled[1] == pytest.approx(late[1], abs=0.05)
    s.explain(0)
    assert [s._heights(p) for p in s.lesson["probes"]] == before                           # and the question is still there


def test_the_beat_can_be_turned_round_on_the_page_where_the_class_searches():
    s = explore(two_hands(), 3.0)
    s.do("next")
    s.do("skip")
    s.do("act:v")
    assert not s.scene.lesson["turned"] and "Khám phá" in s.said, "not on the first page"
    for _ in range(3):
        s.do("next")
    for turned in (True, False):
        s.do("act:v")
        s.advance(Script([]), 0.1, 0.0)
        assert s.scene.lesson["turned"] is turned and s.scene.lesson["page"] == 3
        assert ("chậm nửa nhịp" in s.text, "lại cùng nhịp" in s.text) == (turned, not turned), "the wall says what is so"
    s.do("next")
    s.do("act:v")
    assert s.state == EXPLORE and s.text == ""


def test_the_search_finds_a_still_place_and_goes_on_without_a_jump():
    s = w.Waves(1)
    s.last = {0: (A, 0.0), 1: (B, 0.0)}
    s.ask()
    still = s.lesson["probes"][1]
    for n, (at, found) in enumerate(((still, True), (s.lesson["probes"][0], False))):
        s.explain(3)
        for _ in range(200):
            s.explain_step(Controls((Hand(1, at),)))
        f = Frame()
        s.draw_page(f, 3, 2.0)
        assert any(isinstance(o, Text) and o.text == "phẳng lặng" for o in f.over) == found
    water = s.lesson["pond"].seen()
    s.resume()
    assert np.array_equal(s.pond.seen(), water) and s.lesson is None
    s.step(NOTHING)
    assert np.abs(s.pond.seen() - water).max() < 0.5


@pytest.mark.parametrize("side", [lambda x: x, lambda x: ASPECT - x], ids=["left", "right"])
def test_the_words_of_a_still_place_at_the_side_stay_in_the_picture(side):
    s = w.Waves(1)
    s.last = {0: ((side(0.82), 0.28), 0.0), 1: ((side(0.97), 0.75), 0.0)}      # one above the other: still places at the side
    s.ask()
    s.explain(3)
    for _ in range(4 * w.PERIOD):
        s.explain_step(NOTHING)
    found = 0
    for x in (0.08, 0.14, 0.20):
        for y in np.arange(0.30, 0.80, 0.05):
            for _ in range(60):                               # the probe follows the hand
                s.explain_step(Controls((Hand(1, (side(x), float(y))),)))
            f = Frame()
            s.draw_page(f, 3, 2.0)
            words = [o for o in f.over if isinstance(o, Text)]
            found += any(o.text == "phẳng lặng" for o in words)
            for o in words:
                half = text.width(o.text, o.cap) / 2
                assert half <= o.at[0] <= ASPECT - half, (o.text, x, y)
    assert found


def test_columns_show_the_heights_and_calm_or_few_change_nothing():
    """The columns in the picture are measured: up is a crest, and they compare like the numbers."""
    drawn = []
    for look in (Look(), Look(amount=0.17, calm=True)):
        s = explore(two_hands(more=[(5.0, "next"), (5.1, "choose:0"), (5.2, "next")]), 7.0, look=look)
        assert s.state == EXPLAIN
        f, shot = s.frame(), s.question.snapshot
        areas = [o for o in f.over if type(o).__name__ == "Mesh" and len(o.xy) == 4 and np.ptp(o.xy[:, 0]) < 0.07]
        tall = [float(o.xy[0, 1] - o.xy[2, 1]) for o in areas]
        numbers = [h for at in shot["heights"] for h in at if abs(h) > 0.03]
        assert len(tall) == len(numbers)
        assert np.array(tall) / tall[0] == pytest.approx(np.array(numbers) / numbers[0], rel=0.01)
        drawn.append(shot["heights"])
    assert drawn[0] == drawn[1]


def test_the_trace_goes_through_the_whole_lesson():
    s, seen = Session("waves", 1), []
    script = s.scene.rehearsal()
    assert 15 <= script.length <= 20
    while not script.over(s.time):
        s.advance(script, 1 / 30, 0.0)
        if (s.state, s.page) not in seen:
            seen.append((s.state, s.page))
            if s.state == PREDICT:
                assert s.question.snapshot["real"]            # the water of the two hands, not a picture made for the question
    assert seen == [(EXPLORE, 0), (PREDICT, 0), (EXPLAIN, 0), (EXPLAIN, 1)]


# ------------------------------------------------ words
def test_every_word_can_be_written_and_the_choices_have_room():
    s = w.Waves(1)
    s.last = {0: (A, 0.0), 1: (B, 0.0)}
    q = s.ask()
    words = [s.title, s.invite, q.text, q.because, *(o.text for o in q.options), *(a.label for a in s.actions)]
    f = Frame()
    s.draw(f)
    s.draw_question(f)
    for n in range(s.pages):
        words.append(s.explain(n))
        words += [s.act("v"), s.act("n")]
        for _ in range(w.PERIOD):
            s.explain_step(Controls((Hand(1, s.lesson["probes"][1]),)))
        s.draw(f)
        s.draw_page(f, n, 2.0)
    s.resume()
    words += [s.act(k) for k in "nnndvv"]
    shown = [o for o in f.over if isinstance(o, Text)]
    assert not {c for t in (*words, *(o.text for o in shown)) if t for c in text.missing(t)}
    assert min(o.cap for o in shown) >= 0.026
    boxes = lesson.plates(q)
    assert all(b[0] - a[0] - a[2] > 0.02 for a, b in zip(boxes, boxes[1:])) and boxes[0][0] > 0.04
    assert math.isfinite(s.facts()["highest"])
