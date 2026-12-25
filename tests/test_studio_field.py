"""Scene 1, "Vũ điệu lực hút": the force against an independent calculation, and what a hand does to the lights."""
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from livewall.studio.contract import ASPECT
from livewall.studio.engine import EXPLAIN, EXPLORE, Look, Session
from livewall.studio.inputs.script import Move, Script
from livewall.studio.scenes import field
from livewall.studio.scenes.field import CORE, EPS, LEFT, PULL, RIGHT, STAY, Field, path, pull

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


def test_no_force_is_not_no_speed():
    s = asked()
    s.do("skip")
    s.do("next")
    s.do("next")
    assert np.hypot(*s.scene.arrows()["sum"]) < 1e-12          # at that moment
    way = s.scene.lesson["path"]
    assert np.hypot(*(way[60] - way[0])) == pytest.approx(0.34 * 60 / 480, rel=0.05)              # and it flies on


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
    assert math.dist(w["a"], w["b"]) > 0.4 and s.question.right == STAY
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
