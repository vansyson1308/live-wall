"""The scene "Vườn quỹ đạo": the model against another integrator and against Kepler, the hand, and the lesson."""
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from livewall.studio import text
from livewall.studio.contract import ASPECT, NOTHING, Controls, Hand
from livewall.studio.engine import EXPLAIN, EXPLORE, PREDICT, Look, Session
from livewall.studio.inputs.script import Move, Script
from livewall.studio.paint import Frame, Mesh, Strokes, Text
from livewall.studio.scenes.base import DT
from livewall.studio.scenes.orbits import (AU, CIRCLE, ELLIPSE, ESCAPE, FACTORS, FALL, FAR, FAST, GAIN, GM, HIT, PLANETS, STAR,
                                           YEAR, Orbits, Planet, circular, conic, elements, fate, fly)

LEFT = (-0.20, 0.0)


def exact(s, seconds, gm=GM):
    """Another integrator, another author: DOP853 on Newton's law. Returns the state at the time(s)."""
    def law(_, y):
        r = math.hypot(y[0], y[1])
        return [y[2], y[3], -gm * y[0] / r ** 3, -gm * y[1] / r ** 3]
    t = np.atleast_1d(seconds)
    return solve_ivp(law, (0, t[-1]), s, "DOP853", t, rtol=1e-11, atol=1e-13).y.T


def flown(s, steps, **how):
    out = [s]
    for _ in range(steps):
        out.append(fly(*out[-1], **how))
    return np.array(out)


def at_hand(x, y, id=1, pinch=False, v=(0.0, 0.0), **events):
    return Controls((Hand(id, (STAR[0] + x, STAR[1] + y), v, None, pinch),),
                    **{k: frozenset((id,)) for k, on in events.items() if on})


def pull(scene, at, by, steps=30):
    """Pinch at a place, pull, hold."""
    scene.step(at_hand(*at, began=True))
    scene.step(at_hand(*at, pinch=True, pressed=True))
    for i in range(steps):
        k = (i + 1) / steps
        scene.step(at_hand(at[0] + k * by[0], at[1] + k * by[1], pinch=True))


def pages(scene):
    """The scene goes through its whole lesson: (page, text) one after the other."""
    for page in range(scene.pages):
        yield page, scene.explain(page)


# ------------------------------------------------ the model
@pytest.mark.parametrize("k", [0.75, 1.0, 1.25, 1.5])
def test_a_flight_is_that_of_newtons_law(k):
    s = (*LEFT, 0.0, k * circular(0.20))
    ours = flown(s, 900)[::90, :2]
    theirs = exact(s, np.arange(1, 11) * 90 * DT)[:, :2]
    assert np.abs(ours[1:] - theirs).max() < 0.004                             # 0.4 % of the picture's height after 7.5 s


@pytest.mark.parametrize("r", [0.09, 0.2, 0.45])
def test_the_speed_of_the_circle_keeps_the_distance_and_gives_keplers_time(r):
    p = Planet((r, 0.0), (0.0, circular(r)), (1, 1, 1))
    far = []
    while abs(p.turned) < 3 * 2 * math.pi:
        p.step()
        far.append(math.hypot(*p.s[:2]))
    assert max(abs(np.array(far) / r - 1)) < 2e-3
    assert p.t / 3 == pytest.approx(2 * math.pi * math.sqrt(r ** 3 / GM), rel=4e-3)


def test_energy_and_turn_do_not_drift_over_thirty_periods():
    s = (0.17, 0.0, 0.0, circular(0.17) * math.sqrt(1.6))                      # a long ellipse
    o = elements(*s)
    path = flown(s, round(30 * o["period"] / DT))
    energy = (path[:, 2:] ** 2).sum(1) / 2 - GM / np.hypot(*path[:, :2].T)
    turn = path[:, 0] * path[:, 3] - path[:, 1] * path[:, 2]
    assert np.ptp(turn) < 1e-12
    n = round(o["period"] / DT)
    first, last = energy[:3 * n].mean(), energy[-3 * n:].mean()
    assert abs(last - first) < 1e-5 * abs(o["energy"])                         # it swings within a turn, it does not go away
    assert np.abs(energy - o["energy"]).max() < 2e-3 * abs(o["energy"])


def test_a_finer_step_is_four_times_better():
    s, seconds = (0.12, 0.0, 0.0, 1.2 * circular(0.12)), 2.0
    true = exact(s, seconds)[0, :2]
    off = [np.hypot(*(flown(s, round(seconds / DT), parts=n)[-1, :2] - true)) for n in (1, 2, 4)]
    assert off[0] / off[1] == pytest.approx(4, rel=0.1) and off[1] / off[2] == pytest.approx(4, rel=0.1)


def test_root_two_is_the_border_between_coming_back_and_leaving():
    for k, comes_back in ((0.99 * math.sqrt(2), True), (1.01 * math.sqrt(2), False)):
        s = (0.13, 0.0, 0.0, k * circular(0.13))
        path = exact(s, np.linspace(0.1, 4000, 4000))
        out = path[:, 0] * path[:, 2] + path[:, 1] * path[:, 3]                # moving away from the star, or not
        assert (out < 0).any() == comes_back
        assert (fate(*s) == ESCAPE) == (not comes_back)


def test_what_fate_says_happens_to_planets_let_go_anywhere():
    rng, seen = np.random.default_rng(3), set()
    for _ in range(60):
        a, r, turn = rng.uniform(0, 2 * math.pi), rng.uniform(0.1, 0.4), rng.uniform(0, 2 * math.pi)
        v = rng.uniform(0, 1.7) * circular(r)
        s = (r * math.cos(a), r * math.sin(a), v * math.cos(turn), v * math.sin(turn))
        o, p = elements(*s), Planet(s[:2], s[2:], (1, 1, 1))
        if abs(o["near"] - HIT) < 0.002 or abs(o["energy"]) < 0.01:            # too close to call for any integrator
            continue
        for _ in range(round(min(1.05 * o["period"], 40) / DT)):
            p.step()
        said = fate(*s)
        seen.add(said)
        if p.end == "hit":
            assert said == FALL
        elif p.end == "far":
            assert said == ESCAPE or o["far"] > FAR
        else:
            assert said in (ELLIPSE, CIRCLE) or said == ESCAPE
    assert {FALL, ESCAPE, ELLIPSE} <= seen


@pytest.mark.parametrize("k", [0.8, 1.0, 1.2, 1.5])
@pytest.mark.parametrize("sense", [-1, 1])
def test_the_line_drawn_beforehand_is_the_way_that_is_flown(k, sense):
    place = (0.12, -0.14)
    s = (*place, *Orbits(amount=0.17).across(place, k, sense))
    way = flown(s, 700)[:, :2]
    way = way[np.hypot(*way.T) < 0.9]
    line = conic(place, k, sense, 3000)
    away = np.hypot(*(way[::20, None] - line[None]).transpose(2, 0, 1)).min(1)
    assert away.max() < 0.004


# ------------------------------------------------ the hand
def test_pinch_pull_and_let_go_launches_from_there_with_that_speed():
    scene = Orbits(amount=0.17)
    pull(scene, LEFT, (0.03, -0.18))
    assert not [p for p in scene.planets if not p.stays]
    scene.step(at_hand(LEFT[0] + 0.03, -0.18, released=True))
    p, = [p for p in scene.planets if not p.stays]
    assert p.way[0][:2] == pytest.approx(LEFT)
    assert scene.last["v"] == pytest.approx((GAIN * 0.03, GAIN * -0.18))


def test_a_lost_hand_never_launches():
    scene = Orbits(amount=0.17)
    pull(scene, LEFT, (0.0, 0.2))
    scene.step(Controls(lost=frozenset((1,))))
    assert scene.facts()["aims"] == 0
    for _ in range(30):                                                        # it comes back, still pinched, elsewhere
        scene.step(at_hand(0.3, 0.1, id=2, pinch=True, began=True))
    scene.step(at_hand(0.3, 0.1, id=2, released=True))
    assert scene.count == 0 and scene.last is None


def test_a_hand_that_vanishes_in_the_middle_of_a_pull_through_the_whole_input():
    x, y = STAR[0] - 0.2, STAR[1]
    s = Session("orbits", look=Look(amount=0.17))
    trace = Script([Move(0.5, 2.0, ((x, y), (x, y + 0.2)), ((0.9, 9.0),)), Move(2.3, 3.2, ((x, y - 0.1),), ((2.3, 2.8),))])
    s.advance(trace, 1.0, 0.0)
    while s.time < 1.8:
        s.advance(trace, 1 / 60, 0.0)
    assert s.scene.facts()["aims"] == 1
    while s.time < 4:
        s.advance(trace, 1 / 60, 0.0)
    assert s.scene.count == 0 and s.scene.facts()["aims"] == 0


def test_a_question_in_the_middle_of_a_pull_drops_it():
    scene = Orbits(amount=0.17)
    pull(scene, LEFT, (0.0, 0.2))
    scene.ask()
    scene.explain(0)
    scene.resume()
    scene.step(at_hand(*LEFT, pinch=True, began=True))
    scene.step(at_hand(*LEFT, released=True))
    assert scene.count == 0


def test_no_pull_falls_into_the_star_and_a_wild_one_is_bounded():
    scene = Orbits(amount=0.17)
    pull(scene, LEFT, (0.0, 0.0))
    scene.step(at_hand(*LEFT, released=True))
    p = scene.planets[-1]
    for _ in range(round(4 / DT)):
        scene.step(NOTHING)
    assert p.end == "hit" and p not in scene.planets and math.hypot(*p.s[:2]) < HIT
    pull(scene, LEFT, (3.0, 4.0))
    scene.step(at_hand(LEFT[0] + 3, 4.0, released=True))
    assert math.hypot(*scene.last["v"]) == pytest.approx(FAST)


def test_a_planet_put_into_the_star_starts_outside_of_it():
    scene = Orbits(amount=0.17)
    for at in ((0.0, 0.0), (0.01, -0.02)):
        pull(scene, at, (0.0, 0.1))
        scene.step(at_hand(at[0], at[1] + 0.1, released=True))
        assert math.hypot(*scene.last["at"]) > HIT
        assert all(map(math.isfinite, scene.planets[-1].s))


def test_never_more_planets_than_there_is_room_for():
    scene = Orbits(amount=0.17)
    for _ in range(40):
        scene.act("g")
        for _ in range(3):
            scene.step(NOTHING)
    for _ in range(200):
        scene.step(NOTHING)
    assert len(scene.planets) <= 3 + 6


# ------------------------------------------------ actions
def test_the_same_place_again_changes_only_the_speed():
    scene = Orbits(amount=0.17)
    pull(scene, (0.05, 0.17), (0.2, -0.01))
    scene.step(at_hand(0.25, 0.16, released=True))
    first, got = dict(scene.last), []
    for _ in FACTORS:
        scene.act("v")
        assert scene.last["at"] == first["at"] and scene.last["sense"] == first["sense"]
        x, y, vx, vy = *scene.last["at"], *scene.last["v"]
        assert abs(x * vx + y * vy) < 1e-12                                    # straight across
        got.append(math.hypot(vx, vy) / math.sqrt(GM / math.hypot(x, y)))
    assert got == pytest.approx(FACTORS)


def test_presets_need_no_pinch_and_do_what_they_say():
    for key, kind in (("g", CIRCLE), ("f", ELLIPSE), ("x", ESCAPE)):
        scene = Orbits(amount=0.17)
        for _ in range(5):
            scene.step(at_hand(0.1, 0.2))
        said = scene.act(key)
        assert scene.last["at"] == pytest.approx((0.1, 0.2)) and not text.missing(said)
        path = exact((*scene.last["at"], *scene.last["v"]), np.linspace(0.1, 60, 600))
        far = np.hypot(path[:, 0], path[:, 1])
        assert {CIRCLE: np.ptp(far) < 1e-4, ELLIPSE: 0.05 < np.ptp(far) < 1,
                ESCAPE: far[-1] > 3 and np.all(np.diff(far) > 0)}[kind]


def test_the_documented_numbers_obey_keplers_third_law():
    """If one of them was copied wrongly, its ratio falls out of line."""
    ratio = [far ** 3 / days ** 2 for _, far, days, *_ in PLANETS]
    assert np.ptp(ratio) / np.mean(ratio) < 1e-3


def test_the_solar_system_view_runs_at_the_documented_relative_periods():
    scene = Orbits(amount=0.17)
    scene.act("n")
    for _ in range(round(2.2 * YEAR / DT)):
        scene.step(NOTHING)
    here = {p.name: p for p in scene.planets if p.name}
    assert len(here) == len(PLANETS)
    turns = {n: abs(p.turned) for n, p in here.items()}
    for name, far, days, *_ in PLANETS:
        assert math.hypot(*here[name].s[:2]) / AU == pytest.approx(far / 149.598, rel=2e-3)
        assert turns["Trái Đất"] / turns[name] == pytest.approx(days / 365.256, rel=6e-3)
    f = Frame()
    scene.draw(f)
    words = " ".join(t.text for t in f.over if isinstance(t, Text))
    for said in ("Trái Đất", "Sao Hỏa", "Khoảng cách: đúng tỉ lệ", "Kích thước: phóng to", "1 năm",
                 "Không phải vị trí hôm nay"):
        assert said in words
    scene.act("n")
    for _ in range(200):
        scene.step(NOTHING)
    assert not any(p.name for p in scene.planets) and len(scene.planets) == 3


def test_the_numbers_of_two_hands_cover_neither_the_tables_nor_each_other():
    scene, dice = Orbits(amount=0.17), np.random.default_rng(5)
    scene.act("n")
    for _ in range(200):
        scene.step(NOTHING)
    pairs = [((0.24, 0.14), (0.35, 0.05)), ((1.20, 0.35), (1.23, 0.36)), ((1.6, 0.1), (1.6, 0.12)), ((0.5, 0.97), (0.52, 0.97))]
    pairs += [tuple(zip(dice.uniform(0, ASPECT, 2), dice.uniform(0, 1, 2))) for _ in range(60)]
    seen = 0
    for pair in pairs:
        for _ in range(60):
            scene.step(Controls(tuple(Hand(i, at) for i, at in enumerate(pair))))
        f = Frame()
        scene.draw(f)
        said = [t for t in f.over if isinstance(t, Text) and t.text.startswith("1 vòng")]
        seen += len(said)
        boxes = [(t.at[0] - 0.168, t.at[1] - 0.034, 0.336, 0.047) for t in said]
        assert all(text.width(t.text, 28.0) / 1000 < 0.326 for t in said), [t.text for t in said]
        for i, a in enumerate(boxes):
            assert a[0] >= 0 and a[0] + a[2] <= ASPECT and a[1] >= 0.02 and a[1] + a[3] <= 0.98, pair
            for b in boxes[:i] + [(0.035, 0.045, 0.50, 0.260), (ASPECT - 0.395, 0.055, 0.360, 0.270)]:
                assert a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1], (pair, a, b)
    assert seen > 1.8 * len(pairs)


# ------------------------------------------------ the lesson
def after_a_launch(at=LEFT, by=(0.0, 0.2), **how):
    scene = Orbits(amount=0.17, **how)
    pull(scene, at, by)
    scene.step(at_hand(at[0] + by[0], at[1] + by[1], released=True))
    for _ in range(100):
        scene.step(NOTHING)
    return scene


def test_the_question_is_about_the_place_of_the_class():
    for at in ((-0.2, 0.03), (0.0, 0.19), (0.12, -0.12), (0.22, 0.05)):
        scene = after_a_launch(at, (0.0, 0.2))
        w = scene.ask().snapshot
        assert w["from"] == "launch"
        cross = w["place"][0] * at[1] - w["place"][1] * at[0]
        assert abs(cross) < 1e-9 and np.dot(w["place"], at) > 0                # on the same ray, at most moved in
        assert w["moved"] == (math.hypot(*w["place"]) != pytest.approx(math.hypot(*at)))
        assert w["sense"] == scene.last["sense"]


def test_a_question_without_a_launch_uses_what_is_there():
    scene = Orbits(amount=0.17)
    assert scene.ask().snapshot["from"] == "garden"
    scene.resume()
    scene.step(at_hand(0.0, 0.0, began=True))                                  # a hand on the star itself
    q = scene.ask()
    assert q.snapshot["from"] == "hand" and math.hypot(*q.snapshot["place"]) > HIT
    scene.resume()
    scene.act("n")
    assert scene.ask().snapshot["from"] == "Trái Đất"


@pytest.mark.parametrize("presses", [0, 1, 2])
@pytest.mark.parametrize("at", [LEFT, (0.0, 0.14), (0.3, 0.1)])
def test_the_right_answer_is_what_newtons_law_does_from_the_snapshot(presses, at):
    """Not a table: the snapshot is flown by the other integrator, and what comes out has to be the option called right."""
    scene = after_a_launch(at)
    for _ in range(presses):
        scene.act("v")
    q = scene.ask()
    w = q.snapshot
    r = math.hypot(*w["place"])
    v = w["k"] * math.sqrt(GM / r)
    s = (*w["place"], -w["place"][1] / r * v * w["sense"], w["place"][0] / r * v * w["sense"])
    far = [r]
    for piece in exact(s, np.linspace(0.01, 60, 3000)):
        far.append(math.hypot(*piece[:2]))
        if far[-1] < HIT:
            break
    came = "Rơi vào ngôi sao" if far[-1] < HIT else "Bay đi mãi" if far[-1] > 5 else (
        "Vẫn vòng tròn" if np.ptp(far) < 0.01 * r else "Thành bầu dục")
    assert q.options[q.right].text == came
    assert len({o.shape for o in q.options}) == 3
    said = scene.explain(0)
    if came == "Thành bầu dục" and w["k"] > 1:                                 # the number of page 0 is measured, too
        assert f"{max(far) / r:.1f}".replace(".", ",") in said


def test_page_one_changes_the_speed_and_nothing_else():
    scene = after_a_launch()
    scene.ask()
    scene.explain(0)
    before = [p.s for p in scene.lesson["planets"]]
    said = scene.explain(1)
    after = [p.s for p in scene.lesson["planets"]]
    assert "Chỉ đổi một điều: tốc độ" in said
    assert after[0] == before[0] and after[1][:2] == before[1][:2]
    a, b = np.array(before[1][2:]), np.array(after[1][2:])
    assert abs(a[0] * b[1] - a[1] * b[0]) < 1e-12 and np.hypot(*b) > np.hypot(*a)
    for _ in range(4):                                                         # the teacher takes other speeds
        old = scene.lesson["other"]
        scene.act("v")
        scene.explain(1)                                      # the engine does this after a key of the page
        assert scene.lesson["other"] != old and abs(scene.lesson["other"] - scene.lesson["k"]) > 0.1
        assert scene.lesson["planets"][1].s[:2] == before[1][:2]
        f = Frame()
        scene.draw_page(f, 1, 3.0)
        word = {ESCAPE: "thoát", FALL: "rơi vào", ELLIPSE: "bầu dục"}[fate(*scene.lesson["planets"][1].s)]
        number = f"×{scene.lesson['other']:.1f}: ".replace(".", ",")
        assert any(t.text.startswith(number + word) for t in f.over if isinstance(t, Text))


def test_arrows_are_as_long_as_the_speeds():
    scene = after_a_launch()
    q = scene.ask()
    f = Frame()
    scene.draw_question(f)
    heads = [np.asarray(m.xy[0], float) for m in f.over if isinstance(m, Mesh) and len(m.xy) == 3]
    tails = [np.asarray(m.xy[0], float) for m in f.over if isinstance(m, Strokes) and len(m.xy) == 2]
    long = [min(math.dist(h, t) for t in tails) for h in heads]
    assert len(long) == 2 and long[1] / long[0] == pytest.approx(q.snapshot["k"], rel=1e-3)


def test_marks_are_equal_times_and_equal_areas():
    """Kepler's second law, measured on the picture: the areas between the star and two marks are the same."""
    scene = after_a_launch()
    scene.ask()
    said = scene.explain(2)
    p = scene.lesson["planets"][0]
    s, beat = p.s, p.beat
    while len(p.marks) < 14:
        scene.explain_step(NOTHING)
    way = exact(s, np.arange(1, 14 * beat + 1) * DT)[:, :2]
    assert np.abs(way[beat - 1::beat][:13] - np.array(p.marks[1:14])).max() < 0.004
    fine = np.concatenate([[s[:2]], way])
    area = np.abs(fine[:-1, 0] * fine[1:, 1] - fine[:-1, 1] * fine[1:, 0]).reshape(14, beat).sum(1) / 2
    assert np.ptp(area) / area.mean() < 0.01
    hop = np.hypot(*np.diff(fine, axis=0).T).reshape(14, beat).sum(1)
    assert f"{hop.max() / hop.min():.1f}".replace(".", ",") in said and hop.max() > 1.5 * hop.min()
    near = np.hypot(*way.T).reshape(14, beat).mean(1)
    assert np.argmax(hop) in (np.argmin(near), 13 - np.argmin(near))           # further between marks: nearer to the star


def test_the_areas_of_the_first_turn_stay_while_the_class_talks():
    scene = after_a_launch()
    scene.ask()
    scene.explain(2)
    p, seen = scene.lesson["planets"][0], []
    for seconds in (14 * p.beat * DT + 6, 120):               # the first turn is over; much later
        while scene.lesson["t"] < seconds:
            scene.explain_step(NOTHING)
        f = Frame()
        scene._draw_hops(f)
        seen.append(([m.xy for m in f.art if isinstance(m, Mesh)], sorted(o.text for o in f.over if isinstance(o, Text))))
    assert seen[0][1] == seen[1][1] == ["chậm", "nhanh"]
    assert len(seen[0][0]) == len(seen[1][0]) == 14 and all(np.array_equal(x, y) for x, y in zip(seen[0][0], seen[1][0]))


def test_the_hand_sets_the_speed_on_the_last_page():
    scene = after_a_launch()
    w = scene.ask().snapshot
    scene.explain(3)
    x, y = w["place"]
    for k in (0.4, 1.1, 1.6):
        r = math.hypot(x, y)
        far = k * w["speed"] / GAIN
        hand = at_hand(x - y / r * w["sense"] * far, y + x / r * w["sense"] * far)
        for _ in range(180):
            scene.explain_step(hand)
        assert scene.lesson["try"] == pytest.approx(k, abs=0.01)
        assert math.hypot(*scene.lesson["planets"][0].way[0][:2]) == pytest.approx(r)
    scene.explain_step(NOTHING)                                                # the hand is gone: the arrow stays
    assert scene.lesson["try"] == pytest.approx(1.6, abs=0.01)


def test_after_the_lesson_everything_is_where_it_was():
    scene = after_a_launch()
    before = [p.s for p in scene.planets]
    scene.ask()
    for _ in pages(scene):
        for _ in range(60):
            scene.explain_step(at_hand(0.1, 0.1))
    scene.resume()
    assert [p.s for p in scene.planets] == before and scene.lesson is None


# ------------------------------------------------ the same for everybody
def planets_after(fps, seconds=9.0, **look):
    s = Session("orbits", 5, Look(**{"amount": 0.17, **look}))
    trace = Orbits.rehearsal()
    trace.waiting = []
    while s.time < seconds - 1e-9:
        s.advance(trace, 1 / fps, 0.0)
    return s


def test_the_same_at_thirty_and_a_hundred_and_forty_four_pictures():
    slow, fast = planets_after(30), planets_after(144)
    assert slow.time == pytest.approx(fast.time)
    assert slow.scene.count == 1 and [p.s for p in slow.scene.planets] == [p.s for p in fast.scene.planets]


def test_fewer_lights_and_calm_are_the_same_physics_and_the_same_question():
    full, few = planets_after(60, amount=1.0), planets_after(60, calm=True)
    assert [p.s for p in full.scene.planets] == [p.s for p in few.scene.planets]
    assert full.scene.ask() == few.scene.ask()


def test_a_hand_changes_the_picture_at_once_and_near_itself_but_not_the_garden():
    with_hand, without = Orbits(3), Orbits(3)
    start = with_hand.dust_d.copy()
    for i in range(4):                                                         # two pictures
        with_hand.step(at_hand(-0.25, 0.1, began=i == 0))
        without.step(NOTHING)
    a, b = Frame(), Frame()
    with_hand.draw(a)
    without.draw(b)
    assert len(a.art) > len(b.art)
    moved = np.hypot(*(with_hand.dust_d - without.dust_d).T)
    at = with_hand._dust(len(start))
    assert moved.max() > 0 and np.hypot(*(at[moved > 0.3 * moved.max()] - (-0.25, 0.1)).T).max() < 0.15
    assert [p.s for p in with_hand.planets] == [p.s for p in without.planets]


def test_a_stalled_picture_does_not_break_anything():
    s = Session("orbits", look=Look(amount=0.17))
    for elapsed in (5.0, 0.0, 5.0, 1 / 60):
        s.advance(Orbits.rehearsal(), elapsed, 0.0)
        assert all(map(math.isfinite, [v for p in s.scene.planets for v in p.s]))


def test_every_word_has_its_letters_is_big_enough_and_inside_the_picture():
    s = Session("orbits", look=Look(amount=0.17))
    said = [s.scene.invite, s.scene.title, *(a.label for a in s.scene.actions)]
    x, y = STAR[0] - 0.2, STAR[1]

    def look():
        f = s.frame()
        for t in (t for t in f.over if isinstance(t, Text)):
            said.append(t.text)
            wide = text.width(t.text, 1.0) * t.cap
            left = t.at[0] - {"start": 0, "middle": 0.5, "end": 1}[t.align] * wide
            assert t.cap >= 0.026 and left >= 0.039 and left + wide <= ASPECT - 0.039, t
            assert 0.04 <= t.at[1] - t.cap and t.at[1] <= 0.96, t

    trace = Script([Move(0.1, 60, ((x, y), (x, y + 0.3)))], [(1, "act:n"), (8, "act:n"), (9, "act:v"), (14, "next"),
                                                              (15, "choose:1"), (16, "next"), (20, "next"), (21, "act:v"),
                                                              (24, "act:v"), (27, "next"), (40, "next"), (52, "next")], 60)
    states = set()
    while s.time < 54:
        s.advance(trace, 1 / 10, 0.0)
        s.advance(trace, 1 / 10, 0.0)
        states.add((s.state, s.page))
        said.append(s.said)
        look()
    assert {(PREDICT, 0), *((EXPLAIN, i) for i in range(4))} <= states and s.state == EXPLORE
    for k in range(3):                                                         # every answer that can come out
        scene = after_a_launch((0.0, 0.14))
        for _ in range(k):
            said.append(scene.act("v"))
        q = scene.ask()
        said += [q.text, q.because, *(o.text for o in q.options), *(t for _, t in pages(scene))]
    assert not "".join(sorted({text.missing(t) for t in said})) and not any("—" in t for t in said)


def test_the_trace_of_the_tour_goes_through_the_lesson():
    s, trace, seen = Session("orbits", look=Look(amount=0.17)), Orbits.rehearsal(), []
    assert 15 <= trace.length <= 20 and trace.enter == pytest.approx(1.2)
    while not trace.over(s.time):
        s.advance(trace, 1 / 60, 0.0)
        if not seen or seen[-1] != (s.state, s.page):
            seen.append((s.state, s.page))
    assert seen == [(EXPLORE, 0), (PREDICT, 0), (EXPLAIN, 0), (EXPLAIN, 1)]
    slow, fast = s.scene.facts()["lesson distance"]
    assert fast > 3 * slow                                                     # the difference is there to see
    numbers = [v for x in s.scene.facts().values() for v in (x if isinstance(x, list) else [x])]
    assert all(map(math.isfinite, numbers))


def test_the_same_seed_and_the_same_hand_ask_the_same_question():
    assert after_a_launch(seed=4).ask() == after_a_launch(seed=4).ask()


@pytest.mark.parametrize("k, said", [(1.30, "còn quay về"), (1.38, "lâu mới về"), (1.45, "không quay về")])
def test_a_planet_that_goes_out_of_the_picture_is_not_promised_back_soon(k, said):
    """Just under the escape speed it does come back, but nobody in the class will see it."""
    scene = Orbits(amount=0.17)
    scene.ask()
    for page in range(scene.pages):
        scene.explain(page)
    f = Frame()
    scene._outcome(f, k, 2)
    words = next(t for t in f.over if isinstance(t, Text))
    assert said in words.text and not text.missing(words.text)
    assert words.at[0] + text.width(words.text, 1.0) * words.cap < ASPECT / 2 + 0.40


def test_one_speed_is_written_in_one_way_on_a_page():
    scene = Orbits(amount=0.17)
    scene.ask()
    scene.explain(0)
    scene.explain(1)
    for _ in range(round(2 / DT)):
        scene.explain_step(NOTHING)
    f = Frame()
    scene.draw_page(f, 1, 2.0)
    speeds = [t.text.split(":")[0] for t in f.over if isinstance(t, Text) and t.text.startswith("×")]
    assert len(speeds) == 2 and len(set(speeds)) == 1, speeds
