"""The scene "Đàn cá dưới trăng": only neighbours decide, nobody leads, and the lesson says what that model does."""
import copy
import functools
import math

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from livewall.studio import text
from livewall.studio.contract import ASPECT, NOTHING, Controls, Hand
from livewall.studio.engine import EXPLAIN, EXPLORE, PREDICT, Look, Session
from livewall.studio.inputs.script import Move, Script
from livewall.studio.paint import Frame, Mesh, Strokes, Text
from livewall.studio.scenes import shoal
from livewall.studio.scenes.base import DT
from livewall.studio.scenes.shoal import (APART, BEHIND, CLOSE, CUE, FAST, FISH, LAST, LONG, LOOK, MILD, NEAR, REACH, SAME,
                                          SIGHT, SLOW, TOGETHER, TURN, Shoal, common, pairs, spacing, swim, turned, way, wishes)


def quiet():
    """Random numbers that are all 0: fish that do not stray."""
    class Zero:
        def normal(self, mean, wide, size):
            return np.zeros(size)
    return Zero()


begin = functools.lru_cache(None)(Shoal)               # a school needs 360 steps to form: once for each seed is enough


def pond(seed=1) -> Shoal:
    return copy.deepcopy(begin(seed))


def school(seed=1):
    return begin(seed).school.copy()


def after(s, seconds, on=(1, 1, 1), cues=(), seed=0):
    s, rng = s.copy(), np.random.default_rng(seed)
    for _ in range(round(seconds / DT)):
        swim(s, rng, on, cues)
    return s


def at_hand(x, y, id=1, pinch=False, v=(0.0, 0.0), **events):
    return Controls((Hand(id, (x, y), v, None, pinch),), **{k: frozenset((id,)) for k, on in events.items() if on})


def slow_wishes(x, a):
    """The three rules once more, fish by fish as the docstring says them, without a net of squares."""
    out = np.zeros((3, len(x), 2))
    for i in range(len(x)):
        ahead, sum_, much, middle, friends = way(a)[i], np.zeros(2), 0.0, np.zeros(2), 0
        for j in range(len(x)):
            d = x[j] - x[i]
            r = math.hypot(*d)
            if j == i or r >= NEAR or d @ ahead / r <= BEHIND:
                continue
            if r < CLOSE:
                out[0, i] -= APART * (1 - r / CLOSE) * d / r
            w = d @ ahead / r - BEHIND
            sum_ += w * (way(a)[j] - ahead)
            much, middle, friends = much + w, middle + d, friends + 1
        if friends:
            out[1, i], out[2, i] = SAME * sum_ / much, TOGETHER * middle / friends
    return out


def groups(x):
    """How big a share of the fish the biggest group is, in which everyone is near someone."""
    i, j, *_ = pairs(x, NEAR)
    _, of = connected_components(coo_matrix((np.ones(len(i)), (i, j)), (len(x), len(x))), directed=False)
    return np.bincount(of).max() / len(x)


# ------------------------------------------------ the model
@pytest.mark.parametrize("n, wide", [(2, 0.05), (50, 0.05), (160, 0.3), (300, 1.0)])
def test_the_net_finds_the_same_neighbours_as_looking_at_all(n, wide):
    x = np.random.default_rng(n).normal(0, wide, (n, 2)) - 0.3                 # also outside the picture
    x[-1] = x[0]
    i, j, d, r = pairs(x, NEAR)
    far = np.hypot(*(x[:, None] - x[None]).transpose(2, 0, 1))
    expected = {(a, b) for a in range(n) for b in range(a + 1, n) if far[a, b] < NEAR}
    assert len(i) == len(expected) and {tuple(sorted(p)) for p in zip(i.tolist(), j.tolist())} == expected
    assert np.allclose(d, x[j] - x[i]) and np.allclose(r, far[i, j])


def test_the_three_wishes_are_the_rules_as_they_are_told():
    s = school(3)
    assert np.allclose(wishes(s.x, way(s.a)), slow_wishes(s.x, s.a), atol=1e-9)


def test_a_fish_out_of_sight_changes_nothing_and_one_in_sight_does():
    s = school(2)
    one = int(np.argmin(np.hypot(*(s.x - s.x.mean(0)).T)))
    far = np.hypot(*(s.x - s.x[one]).T)
    other = s.copy()
    other.x[one] += (0.003, 0.0)                                               # it moves a little and turns round
    other.a[one] += math.pi
    s.tick = other.tick = 0
    for _ in range(LOOK):                                                      # one look
        swim(s, quiet())
        swim(other, quiet())
    change = np.hypot(*(s.x - other.x).T) + abs(s.a - other.a)
    out = far > NEAR + 0.003
    assert out.sum() > 50 and change[out].max() == 0 and (change[~out] > 1e-6).sum() > 5
    for _ in range(20 * LOOK):                                                 # but those tell their neighbours
        swim(s, quiet())
        swim(other, quiet())
    assert (np.hypot(*(s.x - other.x).T)[far > 2 * NEAR] > 1e-6).sum() > 5


def test_what_is_behind_is_not_seen():
    x = np.array([[0.5, 0.5], [0.45, 0.5], [0.55, 0.5]])
    asked = wishes(x, np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]))[1, 0]
    assert asked @ (1, 1) == pytest.approx(0) and asked[1] == pytest.approx(SAME)       # only the one in front counts
    assert (wishes(x[:2], np.array([[1.0, 0.0], [0.0, 1.0]]))[:, 0] == 0).all()


def test_nobody_is_special_and_no_place_is():
    """No leader and no goal: any order of the fish and any place in open water gives the same swimming."""
    s = school(4)
    s.x += (ASPECT / 2, 0.5) - s.x.mean(0)
    s.x = (s.x - s.x.mean(0)) * 0.6 + s.x.mean(0)                              # so that no edge is near
    order = np.random.default_rng(0).permutation(FISH)
    mixed, moved = s.copy(), s.copy()
    for name in ("x", "a", "v", "stray", "alarm", "wish", "body", "beat"):
        setattr(mixed, name, getattr(s, name)[order])
    moved.x += (0.1, -0.05)
    for _ in range(90):
        for one in (s, mixed, moved):
            swim(one, quiet())
    assert np.abs(s.x[order] - mixed.x).max() < 1e-6 and np.abs(s.x + (0.1, -0.05) - moved.x).max() < 1e-6


def test_speed_and_turning_are_bounded_whatever_happens():
    s, rng = school(1), np.random.default_rng(0)
    s.a = rng.uniform(0, 7, FISH)
    for k in range(600):
        before, here = s.a.copy(), s.x.copy()
        cues = ((*rng.uniform(0, 1, 2), 0.3, 1.0), (1.2, 0.5, 0.5, -1.0)) if k % 100 < 60 else ()
        swim(s, rng, cues=cues)
        assert np.abs(s.a - before).max() <= 2 * TURN * DT + 1e-12
        assert s.v.min() >= SLOW - 1e-9 and s.v.max() <= FAST + 1e-9
        assert np.hypot(*(s.x - here).T).max() <= FAST * DT + 1e-12
        assert s.x.min() > -0.1 and (s.x < (ASPECT + 0.1, 1.1)).all()          # and nobody leaves the pond


def test_all_fish_at_one_place_come_apart():
    s = school(1)
    s.x[:], s.a[:] = (0.9, 0.5), 0.3
    s = after(s, 4)
    assert np.isfinite(s.x).all() and np.isfinite(s.a).all() and spacing(s.x) > 0.25
    two = school(1)
    for name in ("x", "a", "v", "stray", "alarm", "wish", "body", "beat"):
        setattr(two, name, getattr(two, name)[[0, 0]])                         # the same fish twice, and nothing left to chance
    two.x[:], two.a[:], two.stray[:], two.tick = (0.6, 0.5), 0.0, 0.0, 0
    for _ in range(60):
        swim(two, quiet())
    assert spacing(two.x) > 0.3


@pytest.mark.parametrize("seed", [1, 2])
def test_each_rule_does_its_own_work(seed):
    s, rng = school(seed), np.random.default_rng(seed)
    s.a = rng.normal(0, 0.9, FISH)                                             # a loose crowd, more or less to the right
    s.x = (0.6, 0.5) + rng.normal(0, 0.10, (FISH, 2))
    assert common(s.a) < 0.75
    whole, no_apart, no_same, no_together = (after(s, 4, on) for on in ((1, 1, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0)))
    assert common(whole.a) > 0.9 > 0.3 > common(no_same.a)
    assert spacing(no_apart.x) < 0.3 * spacing(whole.x)                        # nobody keeps away: they pile up
    assert spacing(no_together.x) > 1.15 * spacing(whole.x)                    # nobody comes back: they thin out


def test_the_common_heading_is_a_number_from_nothing_to_all():
    assert common(np.full(9, 2.0)) == pytest.approx(1) and common(np.arange(8) * math.pi / 4) == pytest.approx(0)
    assert spacing(np.array([[0, 0], [LONG, 0], [2 * LONG, 0]])) == pytest.approx(1)


# ------------------------------------------------ the hand
def passing(scene, seconds=2.0):
    """A hand goes through the middle of the school, against the way it swims."""
    m, ahead = scene.school.x.mean(0), way(np.array([shoal._mean(scene.school.a)]))[0]
    n = round(seconds / DT)
    for i in range(n):
        at = m + ahead * (0.55 - 0.8 * i / n)
        scene.step(at_hand(*at, v=tuple(-ahead * 0.8 / seconds), began=i == 0))
        yield at


@pytest.mark.parametrize("seed", [1, 5])
def test_a_passing_hand_divides_the_school_and_they_come_together_again(seed):
    scene, alone = pond(seed), pond(seed)
    at_it, without, beside = [], [], []
    for at in passing(scene):
        alone.step(NOTHING)
        d = scene.school.x - at
        a, far = shoal._mean(scene.school.a), np.hypot(*d.T)
        across = (d @ (-math.sin(a), math.cos(a)))[far < 0.25]
        at_it.append((far < 0.05).sum())
        without.append((np.hypot(*(alone.school.x - at).T) < 0.05).sum())
        beside.append(min((across > 0.03).sum(), (across < -0.03).sum()))
    assert sum(at_it) < 0.4 * sum(without) and max(beside) > 15                # a free place at the hand, fish on both sides
    for _ in range(round(4 / DT)):
        scene.step(NOTHING)
    assert groups(scene.school.x) > 0.9 and common(scene.school.a) > 0.75


def test_only_those_near_the_hand_answer_at_once():
    a, b = pond(3), pond(3)
    hand = a.school.x[80] + 0.02
    for i in range(4):                                                         # two pictures
        a.step(at_hand(*hand, began=i == 0))
        b.step(NOTHING)
    moved = np.abs(a.school.a - b.school.a) > 1e-9
    assert moved.sum() > 5 and np.hypot(*(b.school.x[moved] - hand).T).max() < REACH + NEAR + 0.02
    f, g = Frame(), Frame()
    a.draw(f)
    b.draw(g)
    assert len(f.art) > len(g.art) and a.rings and tuple(a.rings[0][:2]) == tuple(hand)


def test_a_hand_that_rests_open_makes_food_and_the_fish_come_and_eat_it():
    scene = pond(1)
    at = tuple(scene.school.x.mean(0) + 0.15)
    for i in range(round(1.3 / DT)):
        scene.step(at_hand(*at, began=i == 0))
    assert len(scene.food) == 1 and scene.food[0]["at"] == at
    closest = []
    while scene.food:
        scene.step(NOTHING)
        closest.append(np.sort(np.hypot(*(scene.school.x - at).T))[:20].mean())
        assert len(closest) < 25 / DT                                          # it is eaten up, it does not stay
    assert min(closest) < 0.06


def test_a_fist_a_short_visit_and_a_lost_hand_make_no_food():
    scene = pond(1)
    for i in range(round(3 / DT)):
        scene.step(at_hand(1.0, 0.5, pinch=True, began=i == 0))
    scene.step(Controls(lost=frozenset((1,))))
    for id in (2, 3, 4):                                                       # each time a new hand, and never a whole second
        for i in range(round(0.8 / DT)):
            scene.step(at_hand(1.0, 0.5, id=id, began=i == 0))
        scene.step(Controls(lost=frozenset((id,))))
    assert not scene.food and not scene.touches


def test_one_action_turns_flight_into_following():
    far = []
    for follow in (False, True):
        scene = pond(2)
        said = scene.act("a") if follow else ""
        for i in range(round(4 / DT)):
            scene.step(at_hand(0.95 + 0.1 * math.sin(i * DT), 0.55, began=i == 0, v=(0.1, 0.0)))
        far.append(np.median(np.hypot(*(scene.school.x - (0.95, 0.55)).T)))
    assert far[1] < 0.75 * far[0] and "theo tay" in said and "né tay" in scene.act("a")


def test_food_can_be_strewn_without_a_hand_and_never_more_than_three():
    scene = pond(1)
    for _ in range(9):
        scene.act("f")
    assert len(scene.food) == 3
    for i in range(200):
        scene.step(at_hand(1.0 + 0.3 * (i % 2), 0.5, pinch=True, began=True, pressed=True))
    assert len(scene.rings) <= 24


# ------------------------------------------------ the lesson
@functools.lru_cache(None)
def torn_and_asked(seed):
    scene = pond(seed)
    for _ in passing(scene, 1.5):
        pass
    scene.asked = scene.ask()
    return scene


def lesson(seed=1) -> Shoal:
    """A scene that was asked (`.asked`) right after a hand went through the school."""
    return copy.deepcopy(torn_and_asked(seed))


@pytest.mark.parametrize("seed", [1, 2])
def test_the_answer_is_what_the_model_does_from_the_snapshot(seed):
    """Swum once more from the places in the question and counted here: the answer, the sentence and page 0 say the same."""
    scene = lesson(seed)
    q = scene.asked
    w, known = scene.lesson, q.snapshot
    s = w["school"].copy()
    assert np.array_equal(s.x, known["places"]) and np.array_equal(s.a, known["headings"])
    rng, start, saw = np.random.default_rng(w["seed"]), shoal._mean(np.array(known["headings"])), np.zeros(FISH, bool)
    changed = np.zeros(FISH, bool)
    for k in range(round(LAST / DT)):
        seen_ = np.hypot(*(s.x - known["cue"]).T) < SIGHT
        saw |= seen_ & (k * DT < CUE - 1e-9)
        swim(s, rng, cues=((*known["cue"], SIGHT, MILD),) if k * DT < CUE - 1e-9 else ())
        changed |= np.cos(s.a - start) < math.sqrt(0.5)
        if k == 0:
            assert np.allclose(s.wish, slow_wishes(np.array(known["places"]), np.array(known["headings"])).sum(0), atol=1e-9)
    assert known["saw"] == saw.sum() and known["turned"] == changed.sum()                 # the edge has turned nobody here
    assert known["common"] == pytest.approx(common(s.a))
    all_ = changed.mean() > 0.8 and known["common"] >= 0.6
    assert q.options[q.right].text == ("Có, cả đàn cùng đổi" if all_ else q.options[q.right].text) and all_ == (q.right == 0)
    said = scene.explain(0)
    assert f"{saw.sum()} con thấy" in said and f"{known['turned']} con đổi hướng" in said
    for _ in range(round(LAST / DT)):                                          # and page 0 shows just that
        scene.explain_step(NOTHING)
    assert np.array_equal(w["now"].x, s.x)
    assert np.array_equal(w["count"].saw, saw) and np.array_equal(w["count"].new, changed)


def test_words_name_the_seconds_that_were_counted_because_the_picture_goes_on():
    """Here the turn has not gone through all after LAST seconds, and does so while the class still looks."""
    scene = shoal.Shoal(3, amount=0.17)
    for _ in range(180):
        scene.step(NOTHING)
    q, w = scene.ask(), scene.lesson
    said, start = scene.explain(0), w["start"]
    assert q.right == 1 and w["turned"] < 0.8 * FISH
    changed = np.zeros(FISH, bool)
    for _ in range(round(6 / DT)):
        scene.explain_step(NOTHING)
        changed |= np.cos(w["now"].a - start) < math.sqrt(0.5)
    assert changed.sum() > 0.9 * FISH
    for words in (q.text, said, q.because):
        assert f"{LAST:.0f} giây" in words, words
    assert "Chưa hết đàn" in said and "không" not in said.lower()


@pytest.mark.parametrize("turned_, together, right", [(160, 0.70, 0), (160, 0.95, 0), (100, 0.95, 1), (160, 0.40, 2), (20, 0.40, 2)])
def test_the_answer_does_not_contradict_the_numbers_beside_it(monkeypatch, turned_, together, right):
    scene = lesson(1)
    real = scene._outcome

    def outcome(w):
        return (yield from real(w)) | {"turned": turned_, "common": together}
    monkeypatch.setattr(scene, "_outcome", outcome)
    q = scene.ask()
    said = scene.explain(0)
    assert q.right == right and f"{turned_} con đổi hướng" in said
    assert said.endswith(("Không con nào dẫn đầu.", "Chưa hết đàn.", "Đàn chia ra, không còn cùng hướng.")[right])
    assert not text.missing(q.text + said + q.because + "".join(o.text for o in q.options))


def test_the_turn_comes_from_the_hand_and_not_from_the_wandering_of_the_school():
    """A school turns by itself after a while. The lesson takes a moment in which few do so without the hand."""
    turned_, alone = np.array([(k["turned"], k["alone"]) for k in (lesson(seed).asked.snapshot for seed in (1, 2, 3, 4))]).T
    assert np.median(turned_) > 0.8 * FISH and np.median(alone) < 0.25 * FISH and (alone < 0.6 * turned_).all()
    scene = lesson(1)
    w, start = scene.lesson, shoal._mean(scene.lesson["school"].a)
    s, rng, changed = w["school"].copy(), np.random.default_rng(w["seed"]), np.zeros(FISH, bool)
    for _ in range(round(LAST / DT)):
        swim(s, rng)
        changed |= np.cos(s.a - start) < math.sqrt(0.5)
    assert changed.sum() == scene.asked.snapshot["alone"]


def test_a_fish_that_the_edge_turned_is_not_counted_and_not_lit():
    s, count = shoal._place(lesson(1).school), shoal.Count(0.0)
    s.a[:] = 0.0
    edge = np.arange(FISH) < 5
    count.add(s, edge=edge)
    s.a[:9] = 2.0
    count.add(s)
    assert np.flatnonzero(count.new).tolist() == [5, 6, 7, 8]


def test_the_number_at_the_frozen_hand_is_what_a_class_can_count():
    scene = lesson(2)
    f, w = Frame(), scene.lesson
    scene.draw_question(f)
    inside = (np.hypot(*(w["school"].x - w["cue"]).T) < SIGHT).sum()
    assert [t.text for t in f.over if isinstance(t, Text)] == [f"{inside} con đang thấy tay"] and 0 < inside < w["saw"].sum()


def test_most_that_turn_have_not_seen_the_hand():
    for seed in (1, 2):
        known = lesson(seed).asked.snapshot
        assert known["turned"] > 0.8 * FISH > 0.4 * FISH > known["saw"] > 0


def test_without_the_rule_that_passes_it_on_the_answer_is_another_one(monkeypatch):
    """The answer is no table: in a world where nobody takes over a heading, the same question ends otherwise."""
    scene = lesson(1)
    monkeypatch.setattr(shoal, "SAME", 0.0)
    q = scene.ask()
    said = scene.explain(0)
    assert q.right != 0 and "Không con nào dẫn đầu" not in said and not text.missing(said + q.because)


@pytest.mark.parametrize("off", [0, 1, 2])
def test_page_one_leaves_out_one_rule_and_nothing_else(off):
    scene = lesson(2)
    scene.off = off
    w = scene.lesson
    before = w["school"].copy()
    scene.explain(0)
    scene.explain_step(NOTHING)
    whole = w["now"]
    assert "Chỉ đổi một điều" in scene.explain(1) and w["now"] is w["school"]
    scene.explain_step(NOTHING)
    three = wishes(before.x, way(before.a))
    assert np.allclose(whole.wish - w["now"].wish, three[off])                 # exactly this one is missing
    assert np.allclose(whole.stray, w["now"].stray)                            # and chance is the same
    assert np.array_equal(before.x, w["school"].x)
    for _ in range(round(LAST / DT)):
        scene.explain_step(NOTHING)
    f = Frame()
    scene.draw_page(f, 1, 3.0)
    words = [t.text for t in f.over if isinstance(t, Text)]
    assert f"Tắt luật: {shoal.NAMES[off].lower()}" in words
    other, rng = before.copy(), np.random.default_rng(w["seed"])                          # the same moment with all three rules
    for k in range(round(LAST / DT) + 1):
        swim(other, rng, cues=((*w["cue"], SIGHT, MILD),) if k * DT < CUE - 1e-9 else ())
        if other.tick % (3 * LOOK) == 0:
            both = common(other.a), spacing(other.x)
    assert w["whole"] == both
    of, value = (common, both[0]) if off == 1 else (spacing, both[1])
    now = of(w["now"].a if off == 1 else w["now"].x)
    assert now < 0.6 * value if off == 1 else now > 1.2 * value if off == 2 else now < 0.4 * value


def test_the_teacher_goes_through_the_rules_and_back_to_the_beginning():
    scene = lesson(1)
    scene.explain(1)
    offs = []
    for _ in range(3):
        for _ in range(60):
            scene.explain_step(NOTHING)
        said = scene.act("v")
        scene.explain(1)                                      # the engine does this after a key of the page
        offs.append(scene.off)
        assert shoal.NAMES[scene.off].lower() in said and scene.lesson["now"] is scene.lesson["school"]
    assert offs == [2, 0, 1]


def test_what_is_lit_is_what_the_fish_sees():
    scene = lesson(2)
    w = scene.lesson
    s, one = w["school"], w["one"]
    far, d = np.hypot(*(s.x - s.x[one]).T), s.x - s.x[one]
    friends = {k for k in range(FISH) if k != one and far[k] < NEAR and d[k] @ way(s.a)[one] > BEHIND * far[k]}
    rgb = scene._colours(s)
    bright = set(np.flatnonzero(rgb.max(1) > 0.5).tolist())
    assert bright == friends | {one} and len(friends) > 4 and not w["saw"][one]
    f = Frame()
    scene.draw_question(f)
    ends = {tuple(np.round(op.xy[1], 4)) for op in f.over if isinstance(op, Strokes) and len(op.xy) == 2}
    assert ends == {tuple(np.round(np.float32(s.x[k]), 4)) for k in friends}


def test_the_last_page_shows_the_wishes_of_the_fish_that_the_hand_picks():
    scene = lesson(2)
    scene.explain(2)
    s = scene.school
    for pick in (3, 90):
        scene.explain_step(at_hand(*(s.x[pick] + 1e-4)))
        assert scene.lesson["one"] == pick
        f = Frame()
        scene.draw_page(f, 2, 1.0)
        heads = [op.xy[0] - s.x[pick] for op in f.over if isinstance(op, Mesh) and len(op.xy) == 3][:3]
        long = [v for v in wishes(s.x, way(s.a))[:, pick] if np.hypot(*v) * 0.020 > 0.011]
        assert len(heads) >= len(long) > 0
        for v in long:
            assert max(v @ h / np.hypot(*v) / np.hypot(*h) for h in heads) > 0.999
    scene.explain_step(NOTHING)
    assert scene.lesson["one"] == 90


def test_after_the_lesson_the_school_is_where_it_was():
    scene = pond(1)
    before = scene.school.copy()
    scene.ask()
    for page in range(scene.pages):
        scene.explain(page)
        for _ in range(50):
            scene.explain_step(at_hand(0.9, 0.5))
    scene.resume()
    assert np.array_equal(before.x, scene.school.x) and np.array_equal(before.body, scene.school.body)


def test_even_a_torn_school_in_a_corner_gets_a_question():
    scene = pond(1)
    rng = np.random.default_rng(0)
    scene.school.x = rng.uniform((0, 0), (ASPECT, 1), (FISH, 2))
    scene.school.a = rng.uniform(0, 7, FISH)
    q = scene.ask()
    x, y = q.snapshot["cue"]
    assert 0.05 <= x <= ASPECT - 0.05 and 0.05 <= y <= 0.95 and np.isfinite(q.snapshot["places"]).all()
    assert len({o.shape for o in q.options}) == 3


# ------------------------------------------------ the same for everybody
def played(fps, seconds=4.0, **look):
    s = Session("shoal", 5, Look(**{"amount": 0.17, **look}))
    trace = Shoal.rehearsal()
    trace.waiting = []
    while s.time < seconds - 1e-9:
        s.advance(trace, 1 / fps, 0.0)
    return s


def test_the_same_at_thirty_and_a_hundred_and_forty_four_pictures():
    slow, fast = played(30), played(144)
    assert slow.time == pytest.approx(fast.time) and np.array_equal(slow.scene.school.x, fast.scene.school.x)


def test_a_slow_computer_and_calm_have_as_many_fish_and_the_same_question():
    full, few = played(60, amount=1.0), played(60, calm=True)
    assert np.array_equal(full.scene.school.x, few.scene.school.x) and full.scene.ask() == few.scene.ask()
    few.scene.set_amount(1.0)
    assert few.scene.facts()["fish"] == FISH


def test_a_stalled_picture_does_not_break_anything():
    s = Session("shoal", look=Look(amount=0.17))
    for elapsed in (5.0, 0.0, 5.0, 1 / 60):
        s.advance(Shoal.rehearsal(), elapsed, 0.0)
        assert np.isfinite(s.scene.school.x).all() and np.isfinite(s.scene.school.body).all()


def test_every_word_has_its_letters_is_big_enough_and_inside_the_picture():
    s = Session("shoal", look=Look(amount=0.17))
    said = [s.scene.invite, s.scene.title, *shoal.NAMES, *(a.label for a in s.scene.actions)]
    trace = Script([Move(0.1, 4, ((1.3, 0.7), (0.8, 0.3))), Move(15, 24, ((0.4, 0.3), (1.4, 0.7)))],
                   [(1, "act:a"), (2, "act:a"), (3, "act:f"), (4.5, "next"), (5, "choose:1"), (5.5, "next"), (7.5, "act:v"),
                    (9.5, "next"), (11, "act:v"), (13, "act:v"), (14, "act:v"), (15, "next"), (24, "next")], 26)
    states = set()
    while s.time < 25:
        s.advance(trace, 1 / 10, 0.0)
        states.add((s.state, s.page))
        said += [s.said, s.question.because if s.question else ""]
        for t in (t for t in s.frame().over if isinstance(t, Text)):
            said.append(t.text)
            wide = text.width(t.text, 1.0) * t.cap
            left = t.at[0] - {"start": 0, "middle": 0.5, "end": 1}[t.align] * wide
            assert t.cap >= 0.026 and left >= 0.039 and left + wide <= ASPECT - 0.039, t
            assert 0.04 <= t.at[1] - t.cap and t.at[1] <= 0.96, t
    assert {(PREDICT, 0), *((EXPLAIN, i) for i in range(3))} <= states and s.state == EXPLORE
    assert not "".join(sorted({text.missing(t) for t in said}))


def test_the_trace_of_the_tour_goes_through_the_lesson():
    s, trace, seen_ = Session("shoal", look=Look(amount=0.17)), Shoal.rehearsal(), []
    assert 15 <= trace.length <= 20 and trace.enter == pytest.approx(1.2)
    while not trace.over(s.time):
        s.advance(trace, 1 / 60, 0.0)
        if not seen_ or seen_[-1] != (s.state, s.page):
            seen_.append((s.state, s.page))
    assert seen_ == [(EXPLORE, 0), (PREDICT, 0), (EXPLAIN, 0), (EXPLAIN, 1)]
    facts = s.scene.facts()
    assert facts["now"][0] < 0.5 * facts["lesson"]                          # without the rule: less than half in common
    numbers = [v for x in facts.values() for v in (x if isinstance(x, list) else [x])]
    assert all(map(math.isfinite, numbers))


@pytest.mark.parametrize("place", [(0.5, 0.985), (0.5, 0.015), (0.015, 0.5), (ASPECT - 0.015, 0.5)])
def test_the_numbers_of_the_wishes_stay_in_the_picture(place):
    scene = shoal.Shoal(1)
    for _ in range(120):
        scene.step(Controls((Hand(1, (0.9, 0.5)),)))
    scene.ask()
    scene.explain(2)
    school, one = scene.school, scene.lesson["one"]
    outward = np.array(place) - (ASPECT / 2, 0.5)
    school.x += np.array(place) - school.x[one]               # the whole school at the side, swimming out of the picture
    school.a[:] = math.atan2(outward[1], outward[0])
    f = Frame()
    scene._draw_rules(f)
    numbers = [o for o in f.over if isinstance(o, Text) and o.text in "123"]
    assert numbers
    for o in numbers:
        assert 0.02 <= o.at[0] <= ASPECT - 0.02 and o.cap < o.at[1] < 0.99, (o.text, o.at)
