"""Khu rừng từ nét vẽ: the two rules against small steps, wood that never moves, and the lesson against its snapshot."""
import math

import numpy as np
import pytest

from livewall.studio import text
from livewall.studio.contract import ASPECT, Controls, Hand
from livewall.studio.engine import EXPLAIN, EXPLORE, PREDICT, Look, Session
from livewall.studio.inputs.script import Move, Script
from livewall.studio.paint import Dots, Frame, Mesh, Strokes, Text
from livewall.studio.render_cpu import CPU
from livewall.studio.scenes import garden, make
from livewall.studio.scenes.garden import BEFORE, BEND, HIGH, NEAR, REACH, SOIL, SPEED, STEP, Plant, drink, toward

UP = np.array([(0.9, SOIL), (0.9, SOIL - HIGH)])


# ------------------------------------------------ the model
def test_a_tip_turns_as_the_sine_law_says():
    """Against many small steps of the law itself, from all sides and also with the light from behind."""
    for head in np.linspace(-3, 3, 13):
        for light in np.linspace(-3.1, 3.1, 11):
            a, n = head, 4000
            for _ in range(n):
                a += math.sin(light - a) * 1.7 / n
            got = float(toward(head, light, 1.7))
            assert abs(math.remainder(got - a, 2 * math.pi)) < 3e-3
            assert abs(got - head) <= math.pi + 1e-9                                      # the short way round, no jump
            assert float(toward(toward(head, light, 0.6), light, 1.1)) == pytest.approx(got, abs=1e-9)
    assert float(toward(0.4, 0.4, 5.0)) == pytest.approx(0.4) and float(toward(0.4, 2.0, 0.0)) == pytest.approx(0.4)


def test_growth_follows_the_water_and_twice_the_water_is_twice_the_length():
    length, left = 0.0, 0.8
    for _ in range(20000):                                    # speed SPEED x water; one unit of water is REACH of wood
        d = SPEED * left * 3.0 / 20000
        length, left = length + d, left - d / REACH
    assert drink(0.8, 3.0) == pytest.approx((length, left), rel=1e-3)
    for t in (0.1, 1.0, 4.0, 60.0):
        assert drink(1.0, t)[0] == pytest.approx(2 * drink(0.5, t)[0]) and drink(1.0, t)[0] <= REACH
    assert drink(0.0, 5.0) == (0.0, 0.0)


def test_the_stem_is_the_way_of_the_model_and_nothing_else():
    """The stem of a tree with all its branches, against a point that is moved by the law alone."""
    sun, x, y, a, length = (0.3, 0.35), 0.9, SOIL - HIGH, 0.0, 0.0
    p = Plant(5, UP)
    n = 40000
    for _ in range(n):
        d = 0.30 / n
        dx, dy = sun[0] - x, sun[1] - y
        far = dx * dx + dy * dy
        a += math.sin(math.atan2(dx, -dy) - a) * far / (far + NEAR ** 2) * d / BEND
        x, y, length = x + d * math.sin(a), y - d * math.cos(a), length + d
    while p.length[0] < HIGH + 0.30 - 1e-9:
        p.extend(0.001, sun, 1.0)
    assert math.dist(p.tip[0], (x, y)) < 2e-3 and p.head[0] == pytest.approx(a, abs=0.02)
    assert (p.n > 0).sum() > 5                                # there are branches, and they did not pull at it


def test_wood_never_moves_again():
    p, rng = Plant(3, UP), np.random.default_rng(1)
    kept = {}
    for k in range(900):
        sun = rng.uniform((0, 0), (ASPECT, 0.7)) if k % 60 == 0 else sun
        p.water = min(p.water + 0.004, 1.0)
        p.grow(1 / 60, sun, 1.0)
        for i in np.flatnonzero(p.n):
            for j in range(p.n[i]):
                assert kept.setdefault((i, j), tuple(p.xy[i, j])) == tuple(p.xy[i, j])
    assert len(kept) > 300
    seen = {tuple(q) for part in p.strands() for q in part[0]}                            # and it is drawn where it is
    assert all(q in seen for q in kept.values())


def test_a_young_tree_of_the_lesson_stands_upright_whatever_was_drawn():
    for seed in range(20):
        p = garden.Plant(seed, np.stack([0.5 + 0.10 * np.sin(np.linspace(0, 1 + seed / 4, 60)), np.linspace(0.9, 0.5, 60)], 1), 1.0)
        young = garden._young(p)
        up = young[-1] - young[-2]
        assert abs(math.degrees(math.atan2(up[0], -up[1]))) < 1.5 and abs(young[-1][0]) < 1e-9


def test_opposite_light_gives_the_mirrored_stem():
    for seed in range(8):
        a, b = Plant(seed, UP), Plant(seed, UP)
        for _ in range(500):
            a.grow(1 / 120, (0.9 - 0.4, 0.4), 1.0)
            b.grow(1 / 120, (0.9 + 0.4, 0.4), 1.0)
        assert np.allclose(a.stem[:, 0] + b.stem[:, 0], 1.8, atol=1e-9) and np.allclose(a.stem[:, 1], b.stem[:, 1], atol=1e-9)
        assert a.stem[-1, 0] < 0.80 < 1.0 < b.stem[-1, 0] and a.length[0] == b.length[0]
    dark = Plant(1, UP)
    for _ in range(500):
        dark.grow(1 / 120, (0.5, 0.4), 0.0)
    assert np.ptp(dark.stem[:, 0]) < 1e-9 and dark.length[0] == pytest.approx(a.length[0])                # no light: straight


def test_the_same_seed_is_the_same_tree():
    trees = []
    for _ in range(2):
        p = Plant(11, garden._trunk([(0.5, 0.8), (0.55, 0.6), (0.5, 0.4)]))
        for k in range(400):
            p.grow(1 / 120, (0.5 + 0.001 * k, 0.3), 1.0)
        trees.append(p)
    assert np.array_equal(trees[0].xy, trees[1].xy) and np.array_equal(trees[0].n, trees[1].n)
    assert not np.array_equal(trees[0].at, Plant(12, UP).at)


def test_growth_is_bounded_whatever_the_hand_does():
    s, rng = make("garden"), np.random.default_rng(8)
    at = [np.array([0.5, 0.5]), np.array([1.2, 0.5])]
    for k in range(120 * 25):
        at = [np.clip(p + rng.normal(0, 0.02, 2), (0, 0), (ASPECT, 1)) for p in at]
        down = k % 90 < 60
        hands = Hand(1, tuple(at[0])), Hand(2, tuple(at[1]), pinch=down)
        s.step(Controls(hands, None, frozenset({1, 2}) if k == 0 else frozenset(), frozenset(),
                        frozenset({2}) if k % 90 == 0 else frozenset(), frozenset({2}) if k % 90 == 60 else frozenset()))
        if k % 200 == 0:
            s.act("n")
            s.act("g")
    f = s.facts()
    assert f["plants"] <= garden.PLANTS + 6 and f["strands"] <= f["plants"] * 66 and len(s.showers) <= 12
    for p in s.plants:
        k = p.n > 0
        assert (p.n <= p.limit).all() and p.n[0] <= garden.KNOTS and 0 <= p.water <= 1
        assert (p.tip[k, 1] < SOIL).all() and (p.tip[k] > -0.03).all() and (p.tip[k, 0] < ASPECT + 0.03).all()
    for _ in range(200):
        s.step(Controls())
    assert len(s.plants) == garden.PLANTS


# ------------------------------------------------ the lesson
def dots_at(f: Frame):
    """Middles of all closed shapes over the picture."""
    return [o.xy[1:].mean(0) if len(o.xy) < 30 else o.xy.mean(0) for o in f.over if isinstance(o, Mesh)]


def grown(seed: int, drawn=None, sun=(0.3, 0.3)):
    s = make("garden", seed=seed)
    if drawn:
        s._sow(garden._trunk(drawn))
    for k in range(200):
        s.step(Controls((Hand(1, sun),), None, frozenset({1}) if k == 0 else frozenset()))
    return s


# Where new wood goes when the light comes from there: what every gardener says, and no line of the scene.
LEANS = {"dời sang bên trái": "Lệch sang trái", "lên ngay phía trên": "Lên gần thẳng", "dời sang bên phải": "Lệch sang phải"}


def told(q) -> tuple[str, str]:
    """From the sentence on the wall: where the sun of tree 1 was, and what was done with it."""
    return q.text.split("với nắng ")[1].split(".")[0], q.text.split("Giờ nắng của cây 1 ")[1].split(".")[0]


@pytest.mark.parametrize("drawn", [None, [(0.4, 0.8), (0.7, 0.5), (0.3, 0.3)], [(1.5, 0.2), (1.2, 0.5), (1.6, 0.8)],
                                   [(1.0, 0.3)] * 3, [(0.2, 0.5), (0.9, 0.5), (1.6, 0.5)]])
def test_question_answer_pages_and_variation_come_from_one_snapshot(drawn):
    for seed in range(4):
        s = grown(seed, drawn)
        q = s.ask()
        w = q.snapshot
        was, now = told(q)
        assert was not in now and q.options[q.right].text == LEANS[now] and w["seed"] == s.plants[-1].seed
        at = [o.at for o in q.options]
        assert all(math.dist(a, b) > 0.12 for i, a in enumerate(at) for b in at[i + 1:]), "three places, told apart from the last row"
        assert at[0][0] + 0.1 < at[1][0] < at[2][0] - 0.1, "left, middle and right as the words say"
        a, b = s.lesson["pair"]
        assert np.allclose(a.stem - b.stem, (-2 * garden.APART, 0)) and np.allclose(a.at, b.at) and a.water == b.water == 1.0
        side = -1 if was == "bên trái" else 1
        assert side * (w["young"][-1, 0]) > 0.005, "the old wood leans to where its light was"
        assert side * (w["suns"][1][0] - w["places"][1]) > 0.1, "and the sun of tree 2 is still there"

        s.explain(0)
        for _ in range(round(120 * 4.7)):
            s.explain_step(Controls())
        a, b = s.lesson["pair"]
        assert a.length[0] == pytest.approx(b.length[0], abs=1e-12)            # the same time, the same water
        far = [math.dist(a.tip[0], p) for p in at]
        assert far[q.right] < 0.012 and min(f for i, f in enumerate(far) if i != q.right) > 0.12     # it grows to the place of this choice
        assert side * (b.tip[0][0] - w["places"][1]) > 0.1, "tree 2 went on to the old side"
        n = len(w["young"])
        for p, x in zip((a, b), w["places"]):
            assert np.allclose(p.stem[:n - 1] - (x, 0), w["young"][:-1], atol=2e-3), "no old wood has moved"
        first = a.stem.copy()

        s.explain(1)
        left, right = s.lesson["pair"]
        assert left.water == 0.5 * right.water and right.water == 1.0     # one thing: the water of the first one
        for k in range(round(120 * 4.7)):
            s.explain_step(Controls())
            if k % 100 == 99:
                assert left.length[0] - left.born == pytest.approx((right.length[0] - right.born) / 2)
        assert np.array_equal(right.stem, b.stem)
        n = len(left.stem) - 1
        assert np.allclose(left.stem[:n], first[:n], atol=2e-3)                            # the same way, only shorter
        assert s.lesson["seed"] == w["seed"] and s.lesson["suns"] == w["suns"]


def test_the_right_place_changes_with_every_question_and_with_what_the_class_did():
    seen = set()
    for seed in range(1, 13):
        s, before = make("garden", seed=seed), None
        for _ in range(4):
            q = s.ask()
            assert q.right != before and q.options[q.right].text == LEANS[told(q)[1]]
            before = q.right
            seen.add((seed, q.right))
            s.resume()
    assert {right for _, right in seen} == {0, 1, 2}
    for sun, was in (((0.2, 0.3), "bên trái"), ((1.6, 0.3), "bên phải")):                  # where the class has left the sun
        assert told(grown(1, sun=sun).ask())[0] == was


def test_what_is_drawn_is_where_the_model_is():
    s = grown(1)
    q = s.ask()
    f = Frame()
    s.draw(f)
    s.draw_question(f)
    marks = [o.xy.mean(0) if len(o.xy) > 6 else o.xy[:-1].mean(0) for o in f.over if isinstance(o, Strokes)]
    assert all(min(math.dist(m, o.at) for m in marks) < 0.004 for o in q.options)
    s.explain(0)
    for _ in range(400):
        s.explain_step(Controls())
    f = Frame()
    s.draw(f)
    s.draw_page(f, 0, 4.0)
    lines = [o.xy for o in f.over if isinstance(o, Strokes)]
    for p in s.lesson["pair"]:
        assert any(len(x) > 10 and np.allclose(x[-1], p.tip[0], atol=1e-5) for x in lines)                # the bright new part
        new = next(x for x in lines if len(x) > 10 and np.allclose(x[-1], p.tip[0], atol=1e-5))
        assert np.allclose(new[0], s.lesson["young"][-1] + (p.xy[0, 0, 0], 0), atol=STEP)                 # from where it began


def test_on_the_last_page_the_hand_moves_the_sun_and_the_old_wood_stays():
    s = grown(2)
    s.ask()
    s.explain(0)
    s.explain(2)
    heads = []
    for x in (0.1, ASPECT - 0.1):
        old = [p.stem[:-1].copy() for p in s.lesson["pair"]]
        for _ in range(240):
            s.explain_step(Controls((Hand(1, (x, 0.3)),)))
        for p, was in zip(s.lesson["pair"], old):
            assert np.array_equal(p.stem[:len(was)], was)
        heads.append([p.head[0] for p in s.lesson["pair"]])
    assert max(heads[0]) < 0 < min(heads[1])
    for _ in range(120 * 30):                                 # and it goes on for ever, with young trees again
        s.explain_step(Controls((Hand(1, (0.9, 0.3)),)))
        assert max(p.length[0] for p in s.lesson["pair"]) < HIGH + BEFORE + 0.54


def test_back_from_the_lesson_the_garden_is_as_it_was():
    s = Session("garden")
    src = s.scene.rehearsal()
    while s.time < 9.3:
        s.advance(src, 1 / 30, 0.0)
    was = [p.stem.copy() for p in s.scene.plants]
    for word in ("next", "choose:0", "next", "next", "next", "next"):
        s.do(word)
        for _ in range(20):
            s.advance(None, 1 / 20, 0.0)
        assert s.state != EXPLORE or word == "next"
    assert s.state == EXPLORE and len(s.scene.plants) == len(was)
    for p, stem in zip(s.scene.plants, was):
        assert np.array_equal(p.stem[:len(stem) - 1], stem[:-1])


# ------------------------------------------------ hands
def draws(s, id: int, way, end: str):
    """One hand pinches, draws and ends in some way. Returns how many trees that gave."""
    before = s.count
    s.step(Controls((Hand(id, way[0], pinch=True),), None, frozenset({id}), frozenset(), frozenset({id})))
    for p in way:
        s.step(Controls((Hand(id, p, pinch=True),)))
    if end == "let go":
        s.step(Controls((Hand(id, way[-1]),), None, frozenset(), frozenset(), frozenset(), frozenset({id})))
    elif end == "lost":
        s.step(Controls((), None, frozenset(), frozenset({id})))
    elif end == "let go, not seen":                           # what a hand looks like that is held over a gap of the camera
        s.step(Controls((Hand(id, way[-1], seen=False),), None, frozenset(), frozenset(), frozenset(), frozenset({id})))
    elif end == "began again":
        s.step(Controls((Hand(id, (1.5, 0.3), pinch=True),), None, frozenset({id})))
    return s.count - before


WAY = [(0.5 + 0.05 * math.sin(k / 9), 0.78 - 0.005 * k) for k in range(80)]


def test_a_line_that_is_let_go_is_a_tree_where_it_was_drawn():
    s = make("garden")
    assert draws(s, 1, WAY, "let go") == 1
    p = s.plants[-1]
    assert p.xy[0, 0] == pytest.approx((0.5, SOIL)) and math.dist(p.tip[0], WAY[-1]) < 0.01
    line = np.array(WAY)
    assert max(np.hypot(*(line - q).T).min() for q in p.stem if q[1] < 0.76) < 0.02
    down = make("garden")
    draws(down, 1, WAY[::-1], "let go")                       # drawn from the top: the tree still stands on the ground
    assert down.plants[-1].xy[0, 0, 1] == pytest.approx(SOIL) and math.dist(down.plants[-1].tip[0], WAY[-1]) < 0.02


@pytest.mark.parametrize("end", ["lost", "let go, not seen", "began again"])
def test_a_line_that_is_lost_is_no_tree_and_never_goes_on(end):
    s = make("garden")
    assert draws(s, 1, WAY, end) == 0
    assert not s.lines and len(s.dropped) == 1
    f = Frame()
    s.draw(f)
    far = [(1.4 + 0.001 * k, 0.6 - 0.004 * k) for k in range(60)]
    assert draws(s, 2, far, "let go") == 1                    # the next line is one of its own
    assert np.abs(s.plants[-1].stem[:, 0] - 1.43).max() < 0.06
    for _ in range(130):
        s.step(Controls())
    assert not s.dropped


@pytest.mark.parametrize("way", [[(0.7, 0.3)], [(0.7, 0.3)] * 5, [(0.7, SOIL + 0.1), (0.7, SOIL + 0.15)],
                                 [(0.0, 0.0), (ASPECT, 1.0)],
                                 [(0.7 + 0.2 * math.cos(k), 0.4 + 0.2 * math.sin(k)) for k in range(400)]])
def test_strange_lines_are_still_trees(way):
    s = make("garden")
    assert draws(s, 1, way, "let go") == 1
    for k in range(300):                                      # the sun right on the tip, and right under it
        tip = s.plants[-1].tip[0]
        s.step(Controls((Hand(1, tuple(tip) if k % 2 else (tip[0], tip[1] + 0.2)),)))
    p = s.plants[-1]
    assert p.born <= 0.81 and np.isfinite(p.xy).all() and (p.stem[1:, 1] < SOIL).all()


def test_a_hand_that_comes_back_brings_a_new_sun():
    s = make("garden")
    s.step(Controls((Hand(1, (0.4, 0.3)),), None, frozenset({1})))
    assert s.sun == pytest.approx([0.4, 0.3]) and s.light > 0
    for _ in range(60):
        s.step(Controls((Hand(1, (0.4, 0.3)),)))
    s.step(Controls((), None, frozenset(), frozenset({1})))
    assert s.sun == pytest.approx([0.4, 0.3])                 # it stays where it was, and goes out slowly
    s.step(Controls((Hand(2, (1.4, 0.3)),), None, frozenset({2})))
    assert s.sun == pytest.approx([1.4, 0.3]) and len(s.embers) == 1                       # not a flight across the forest
    for _ in range(100):                                      # held over a gap: nothing moves
        s.step(Controls((Hand(2, (0.2, 0.2), seen=False),)))
    assert s.sun == pytest.approx([1.4, 0.3])


def test_water_comes_from_a_second_hand_and_from_the_button():
    for how in ("hand", "button", "none"):
        s = make("garden")
        for k in range(600):
            s.step(Controls((Hand(1, (1.2, 0.3)),), None, frozenset({1}) if k == 0 else frozenset()))
        dry, tall = s.plants[0].water, s.plants[0].length[0]
        if how == "button":
            s.act("n")
        rain = (Hand(2, (ASPECT / 2, 0.3)),) if how == "hand" else ()
        for k in range(200):
            s.step(Controls((Hand(1, (1.2, 0.3)), *rain), None, frozenset({2}) if rain and k == 0 else frozenset()))
        more = s.plants[0].length[0] - tall
        assert more > 0.08 if how != "none" else more < 0.03, (how, dry, more)


def test_a_pinned_sun_stays_and_the_mouse_can_draw():
    s = make("garden")
    s.step(Controls((Hand(1, (0.5, 0.3)),), None, frozenset({1})))
    pin = Hand(9, (0.5, 0.3), pinned=True)
    for k in range(60):
        s.step(Controls((pin, Hand(1, (0.5 + 0.01 * k, 0.6))), None, frozenset({9}) if k == 0 else frozenset()))
    assert s.sun == pytest.approx([0.5, 0.3]) and not s.embers


# ------------------------------------------------ the whole scene
def run(fps, until=9.0, **how):
    s = Session("garden", 3, Look(**how))
    src = s.scene.rehearsal()
    for _ in range(round(until * fps)):
        s.advance(src, 1 / fps, 0.0)
    return s


def test_the_same_trace_gives_the_same_forest_at_every_rate():
    a, b = run(30).scene, run(144).scene
    assert len(a.plants) == len(b.plants) == 2 and a.sun == pytest.approx(b.sun)
    for p, q in zip(a.plants, b.plants):
        assert np.array_equal(p.n, q.n) and np.allclose(p.xy[0, :p.n[0]], q.xy[0, :q.n[0]], atol=1e-9)


def test_calm_and_few_lights_change_no_number():
    found = []
    for how in ({}, {"calm": True}, {"amount": 0.17}):
        s = run(60, **how)
        q = s.scene.ask()
        s.scene.explain(1)
        for _ in range(300):
            s.scene.explain_step(Controls())
        found.append((q.right, [o.at for o in q.options], s.scene.facts()))
    assert found[0] == found[1] == found[2]


def test_the_first_pictures_show_the_sun_at_the_hand():
    pictures = []
    for hand in (True, False):
        r, s = CPU((640, 360)), Session("garden", look=Look(amount=0.17))
        src = Script([Move(1.0, 3.0, ((0.45, 0.40), (0.45, 0.40)))] if hand else [])
        while s.time < 1.0 + 1.5 / 60:
            s.advance(src, 1 / 60, 0.0)
        r.draw(s.frame())
        pictures.append(r.read().astype(int))
    much = np.abs(pictures[0] - pictures[1]).max(2).astype(float)
    y, x = np.nonzero(much > 40)
    assert len(x) > 300
    assert math.dist(((x.mean() + 0.5) / 360, (y.mean() + 0.5) / 360), (0.45, 0.40)) < 0.08


@pytest.mark.parametrize("how", [{}, {"calm": True, "amount": 0.17}])
def test_a_stalled_picture_every_state_and_every_word(how):
    s = Session("garden", look=Look(**how))
    src = s.scene.rehearsal()
    r, seen, words = CPU((320, 180)), set(), set()

    def look():
        f = s.frame()
        r.draw(f)
        assert finite(f) and r.read().max() > 60
        seen.add((s.state, s.page))
        words.update(o.text for o in f.over if isinstance(o, Text))

    s.advance(None, 1 / 20, 0.0)
    look()                                                    # nobody there
    s.advance(src, 5.0, 0.0)
    while not src.over(s.time):
        for _ in range(4):
            s.advance(src, 1 / 15, 0.0)
        look()
    s.do("next")
    for k in range(40):
        s.advance(None, 1 / 15, 0.0)
        if k % 8 == 0:
            look()
    s.do("next")
    s.advance(None, 1 / 15, 0.0)
    look()
    assert {(PREDICT, 0), (EXPLAIN, 0), (EXPLAIN, 1), (EXPLAIN, 2)} <= seen and s.state == EXPLORE
    words |= {a.label for a in s.scene.actions} | {s.scene.title, s.scene.invite}
    assert "nếu nắng ở yên" in words and not text.missing("".join(words))


def finite(f: Frame) -> bool:
    return all(np.isfinite(v).all() for o in f.art + f.over if isinstance(o, (Dots, Strokes, Mesh))
               for v in vars(o).values() if isinstance(v, np.ndarray))
