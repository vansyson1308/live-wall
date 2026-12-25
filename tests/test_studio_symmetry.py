"""Gương đối xứng: the geometry against complex numbers, the lesson against its snapshot, and what must not be drawn."""
import cmath
import math

import numpy as np
import pytest

from livewall.studio import text
from livewall.studio.contract import ASPECT, JOINTS, Body, Controls, Hand
from livewall.studio.engine import EXPLAIN, PREDICT, Look, Session
from livewall.studio.inputs.script import Move, Script
from livewall.studio.paint import Dots, Frame, Mesh, Strokes, Text
from livewall.studio.render_cpu import CPU
from livewall.studio.scenes import make, symmetry
from livewall.studio.scenes.symmetry import _dancer, along, fold, foot, half_turn, reflect, silhouette, turn

rng = np.random.default_rng(5)


def mirrored(p, axis):
    """Reference: conjugate in a system whose real axis is the mirror. Shares nothing with the scene's code."""
    z, c = complex(*p), complex(*axis[:2])
    e = cmath.exp(2j * cmath.phase(complex(math.sin(axis[2]), -math.cos(axis[2]))))
    w = c + e * (z - c).conjugate()
    return w.real, w.imag


def some(n=200):
    axes = np.stack([rng.uniform(0.3, 1.5, n), rng.uniform(0.2, 0.8, n), rng.uniform(-4, 4, n)], 1)
    return zip(rng.uniform((0, 0), (ASPECT, 1), (n, 2)), axes)


# ------------------------------------------------ the mathematics
def test_the_reflection_is_the_one_of_the_complex_plane():
    for p, axis in some():
        q = reflect(p, axis)
        assert np.allclose(q, mirrored(p, axis), atol=1e-12)
        assert np.allclose(reflect(q, axis), p, atol=1e-12)                               # twice: back again
        middle = (p + q) / 2
        assert np.allclose(middle, foot(p, axis), atol=1e-12)
        d = middle - axis[:2]
        assert abs(d[0] * -math.cos(axis[2]) - d[1] * math.sin(axis[2])) < 1e-12          # the middle lies on the axis
        assert abs((q - p) @ along(axis[2])) < 1e-12                                      # and the way there is at right angles
        on = axis[:2] + rng.uniform(-1, 1) * along(axis[2])
        assert np.allclose(reflect(on, axis), on, atol=1e-12)


def test_lengths_stay_and_only_a_mirror_changes_the_sense():
    area = lambda t: (t[1] - t[0])[0] * (t[2] - t[0])[1] - (t[1] - t[0])[1] * (t[2] - t[0])[0]
    for _, axis in some(60):
        t = rng.uniform((0, 0), (ASPECT, 1), (3, 2))
        for move, sign in ((reflect, -1), (half_turn, 1), (lambda p, a: turn(p, a, 0.37), 1)):
            q = move(t, axis)
            assert np.allclose([math.dist(q[i], q[i - 1]) for i in range(3)], [math.dist(t[i], t[i - 1]) for i in range(3)])
            assert area(q) == pytest.approx(sign * area(t))
        across = (*axis[:2], axis[2] + math.pi / 2)
        assert np.allclose(half_turn(t, axis), reflect(reflect(t, axis), across))         # two mirrors at right angles
        assert np.allclose(turn(t, axis, 1.0), half_turn(t, axis)) and np.allclose(turn(t, axis, 0.0), t)


def test_folding_brings_a_reflection_onto_the_original_and_a_half_turn_not():
    p, axis = np.array([[0.3, 0.4], [0.5, 0.8]]), (0.9, 0.5, 0.3)
    assert np.allclose(fold(reflect(p, axis), axis, 1.0), p)
    assert np.hypot(*(fold(half_turn(p, axis), axis, 1.0) - p).T).min() > 0.1
    assert np.allclose(fold(p, axis, 0.5), foot(p, axis))                                 # half way it is seen from its edge


# ------------------------------------------------ the lesson
def held(scene, *hands, seconds=1.0, body=None):
    hands = tuple(Hand(i + 1, h) for i, h in enumerate(hands))
    ids = frozenset(h.id for h in hands)
    scene.step(Controls(hands, body, ids))
    for _ in range(round(120 * seconds)):
        scene.step(Controls(hands, body))


def rings(f: Frame):
    """Middle and radius of every closed line that is drawn over the picture."""
    out = []
    for o in f.over:
        if isinstance(o, Strokes) and len(o.xy) > 40 and math.dist(o.xy[0], o.xy[-1]) < 1e-4:
            c = o.xy[:-1].mean(0)
            out.append((*c, float(np.hypot(*(o.xy - c).T).mean())))
    return out


@pytest.mark.parametrize("turns", range(6))
def test_question_answer_reveal_and_variation_come_from_one_snapshot(turns):
    for k in range(25):
        s = make("symmetry", seed=k)
        for _ in range(turns):
            s.act("a")
        for _ in range(k % 3):
            s.act("n")
        places = [tuple(p) for p in rng.uniform((0.02, 0.03), (ASPECT - 0.02, 0.97), (k % 3, 2))]
        held(s, *places, seconds=0.3)
        q = s.ask()
        snap = q.snapshot
        if not snap["moved"] and places:
            assert min(math.dist(snap["point"], p) for p in places) < 1e-9                # the class's own point
        truth = mirrored(snap["point"], snap["axis"])
        assert math.dist(q.options[q.right].at, truth) < 1e-9
        at = [o.at for o in q.options]
        assert all(math.dist(a, b) > 0.12 for i, a in enumerate(at) for b in at[i + 1:])
        assert all(0.05 < x < ASPECT - 0.05 and 0.2 < y < 0.83 for x, y in at)
        assert abs(snap["axis"][2] - snap["before"][2]) > 0.15 and snap["axis"][:2] == snap["before"][:2]
        s.explain(0)
        first = s.measure()
        assert first["point"] == pytest.approx(snap["point"]) and first["image"] == pytest.approx(truth)
        assert first["here"] == pytest.approx(first["there"]) and abs(first["slant"]) < 1e-9
        s.explain(1)
        for _ in range(400):
            s.explain_step(Controls())
        w, m = s.lesson, s.measure()
        assert w["point"] == snap["point"] and w["axis"][:2] == snap["axis"][:2]          # one thing changed: the angle
        assert abs(w["axis"][2] - snap["axis"][2]) > 0.1 and math.dist(m["image"], first["image"]) > 0.03, "the wall says it moves"
        assert m["image"] == pytest.approx(mirrored(snap["point"], w["axis"])) and m["here"] == pytest.approx(m["there"])
        f = Frame()
        s.draw(f)
        s.draw_page(f, 1, 3.3)
        assert any(math.dist(r[:2], m["image"]) < 2e-3 for r in rings(f)), "the ring is not where the image is"
        s.explain(2)
        assert s.measure()["turned"] == pytest.approx(tuple(2 * np.array(w["axis"][:2]) - snap["point"]))
        s.resume()


def test_the_question_takes_the_point_of_the_class_wherever_it_can():
    own = 0
    for x in np.linspace(0.25, 1.5, 8):
        for y in np.linspace(0.25, 0.75, 5):
            s = make("symmetry")
            for i in range(90):                               # a stroke of a hand that ends at x, y
                h = Hand(1, (x + 0.12 * math.sin(i / 14), y + 0.10 * math.sin(i / 9)))
                s.step(Controls((h,), None, frozenset({1} if i == 0 else ())))
            snap = s.ask().snapshot
            own += not snap["moved"]
            if not snap["moved"]:
                known = [p for k in s.strokes for p in k.xy] + [pen["xy"] for pen in s.pens.values()]
                assert min(math.dist(snap["point"], p) for p in known) < 1e-6
    assert own >= 34                                          # of 40; the others lie on the axis or have no room for an image


def test_the_question_draws_its_marks_at_the_options():
    s = make("symmetry")
    held(s, (0.4, 0.45))
    q = s.ask()
    f = Frame()
    s.draw(f)
    s.draw_question(f)
    letters = {o.text: o.at for o in f.over if isinstance(o, Text)}
    for i, o in enumerate(q.options):
        assert math.dist(letters["ABC"[i]], o.at) < 0.05 and o.text.endswith("ABC"[i])
    assert letters["bàn tay"][0] == pytest.approx(0.4, abs=0.02)


def test_on_the_last_page_a_hand_finds_that_points_of_the_axis_stay():
    s = make("symmetry")
    held(s, (0.4, 0.45))
    s.ask()
    s.explain(0)
    s.explain(3)
    on = np.array(s.lesson["axis"][:2]) + 0.15 * along(s.lesson["axis"][2])
    for _ in range(240):
        s.explain_step(Controls((Hand(1, tuple(on)),)))
    m = s.measure()
    assert math.dist(m["point"], on) < 1e-6 and math.dist(m["image"], on) < 1e-6
    s.resume()
    assert s.lesson is None


def test_a_fold_never_stays_for_a_page_that_says_something_else():
    """Folded, the image lies on the original: "the image moves" and "not flipped as in a mirror" would be false on the wall."""
    s = make("symmetry")
    held(s, (0.4, 0.45))
    s.act("f")
    s.ask()
    assert not s.folded and "Gấp được" in s.act("f") and not s.folded, "a fold would tell the answer"
    for page in range(s.pages):
        s.explain(page)
        assert not s.folded and s.shut == 0
        s.act("f")
        for _ in range(300):
            s.explain_step(Controls())
        assert (s.folded, s.shut) == ((True, 1.0) if page == 0 else (False, 0.0)), page
    s.resume()
    assert not s.folded


def test_the_axis_is_upright_again_after_all_presses_and_never_jumps():
    s = make("symmetry")
    before, most = s.axis[2], 0.0
    for _ in range(6):
        assert "°" in s.act("a")
        for _ in range(240):
            s.step(Controls())
            most, before = max(most, abs(s.axis[2] - before)), s.axis[2]
    assert math.sin(s.axis[2]) == pytest.approx(0, abs=1e-3) and s.axis[2] == pytest.approx(math.pi, abs=1e-3)
    assert most < 0.05


# ------------------------------------------------ bodies
def test_nothing_is_drawn_to_a_joint_that_was_not_seen():
    whole = _dancer(3.0)
    for lack in JOINTS:
        some_ = {k: v for k, v in whole.items() if k != lack}
        limbs, ends = silhouette(some_, 0.23)
        known = np.array(list(some_.values()))
        reach = [min(np.hypot(*(known - p).T)) for l in limbs for p in (l[:2], l[2:4])]
        assert max(reach) < 0.20                              # neck and waist lie between joints that are there
        if lack in whole and lack != "nose":
            limb = [l for l in limbs for p in (l[:2], l[2:4]) if math.dist(p, whole[lack]) < 1e-9]
            assert not limb
    # an elbow is missing: shoulder and wrist are both open, and between them it is dark
    some_ = {k: v for k, v in whole.items() if k != "left_elbow"}
    limbs, ends = silhouette(some_, 0.23)
    assert any(math.dist(e, whole["left_shoulder"]) < 1e-9 for e in ends)
    assert any(math.dist(e, whole["left_wrist"]) < 1e-9 for e in ends)
    light = symmetry._figure_shade(limbs, ends, 0.23, 0.0, 1.0).cpu(1280, 720)
    for part in (0.35, 0.6, 0.85):
        x, y = np.array(whole["left_shoulder"]) * (1 - part) + np.array(whole["left_wrist"]) * part
        assert light[int(y * 360), int(x * 360)].max() < 0.2
    assert len(silhouette({}, 0.23)[0]) == 0 and silhouette({}, 0.23)[1] == []


def test_the_image_of_the_figure_is_the_figure_reflected():
    """The shader's matrix against the point formula, in the picture of the processor."""
    s = make("symmetry", calm=True)
    held(s, body=Body(_dancer(4.0)))
    s.axis = s.goal = [0.95, 0.5, 0.35]
    f = Frame()
    s.draw(f)
    image = next(o for o in f.art if getattr(o, "key", "") == "symmetry image").cpu(1280, 720).max(2)
    limbs, _ = silhouette(s.joints, s.size)
    y, x = np.nonzero(image > 0.05)
    back = np.array([mirrored(((a + 0.5) / 360, (b + 0.5) / 360), s.axis) for a, b in zip(x[::7], y[::7])])
    a, b = limbs[:, None, :2], limbs[:, None, 2:4]
    h = np.clip(((back - a) * (b - a)).sum(2) / ((b - a) ** 2).sum(2), 0, 1)
    out = np.hypot(*(back - a - (b - a) * h[:, :, None]).transpose(2, 0, 1))
    out -= limbs[:, None, 4] * (1 - h) + limbs[:, None, 5] * h
    assert len(back) > 300 and out.min(0).max() < 0.06


def test_who_comes_after_somebody_else_begins_at_their_own_place():
    s, one, two = make("symmetry"), {"nose": (0.4, 0.3), "left_wrist": (0.3, 0.5)}, {"nose": (1.3, 0.3), "left_wrist": (1.2, 0.5)}
    for _ in range(60):
        s.step(Controls(body=Body(one)))
    for _ in range(12):
        s.step(Controls())
    assert s.there > 0                                        # the first one still goes out
    s.step(Controls(body=Body(two)))
    assert s.joints == two


def test_two_joints_at_one_place_and_nobody_at_all():
    s = make("symmetry")
    for joints in ({k: (0.5, 0.5) for k in JOINTS}, {"nose": (0.5, 0.5)}, {"left_wrist": (0.1, 0.9)}, {}):
        held(s, (0.5, 0.5), body=Body(joints, tuple(j for j in JOINTS if j not in joints)))
        f = Frame()
        s.draw(f)
        CPU((320, 180)).draw(f)
        assert finite(f)


# ------------------------------------------------ hands
def pieces(f: Frame):
    """Lengths of all pieces of the painted lines."""
    out = []
    for o in f.art:
        if isinstance(o, Strokes):
            d = np.hypot(*np.diff(o.xy, axis=0).T)
            d[np.asarray(o.first[1:], int) - 1] = 0
            seen = np.minimum(o.rgba[1:, 3], o.rgba[:-1, 3]) > 0.02
            out.append(d[seen].max(initial=0) if o.r.max() < 0.006 or len(o.first) > 40 else 0)
    return out


@pytest.mark.parametrize("how", ["lost", "same id began again", "not seen in one picture"])
def test_a_line_is_never_joined_over_a_gap(how):
    s = make("symmetry")
    s.cleared = [0.4, 0.4, 9.0]                               # no wing in this test
    for i in range(60):
        s.step(Controls((Hand(1, (0.2 + 0.002 * i, 0.3)),), None, frozenset({1} if i == 0 else ())))
    if how == "lost":
        s.step(Controls((), None, frozenset(), frozenset({1})))
        again, began = 2, frozenset({2})
    elif how == "same id began again":
        again, began = 1, frozenset({1})
    else:
        s.step(Controls((Hand(1, (0.32, 0.3), seen=False),)))
        again, began = 1, frozenset()
    for i in range(60):
        s.step(Controls((Hand(again, (0.7 - 0.002 * i, 0.7)),), None, began if i == 0 else frozenset()))
    assert len(s.strokes) == 2 and not s.strokes[0].open
    assert max(math.dist(a, b) for k in s.strokes for a, b in zip(k.xy, k.xy[1:])) < 0.02
    f = Frame()
    s.draw(f)
    assert max(pieces(f)) < 0.05


def test_the_trace_is_bounded_and_fades():
    s, r = make("symmetry"), np.random.default_rng(3)
    at = np.array([0.5, 0.5])
    for i in range(120 * 40):
        at = np.clip(at + r.normal(0, 0.03, 2), 0, (ASPECT, 1))
        id = 1 + i // 90                                      # a detector that loses the hand all the time
        s.step(Controls((Hand(id, tuple(at)),), None, frozenset({id} if i % 90 == 0 else ())))
    assert s.facts()["strokes"] <= 24 and s.facts()["points"] <= 24 * symmetry.LIFE * 60 and len(s.splashes) <= 6
    f = Frame()
    s.draw(f)
    assert sum(len(o.xy) for o in f.art if isinstance(o, Strokes)) < 25 * 13 * symmetry.MANY
    for _ in range(round(120 * (symmetry.LIFE + 4))):
        s.step(Controls())
    assert not s.strokes and s.cleared is None                # and the wing is back


# ------------------------------------------------ the whole scene
def run(fps, until=9.0, hand=True, **how):
    s = Session("symmetry", 3, Look(**how))
    src = s.scene.rehearsal()
    src.waiting = [c for c in src.waiting if c[1].startswith("act")]
    if not hand:
        src.moves, src.body = (), None
    for _ in range(round(until * fps)):
        s.advance(src, 1 / fps, 0.0)
    return s


def test_the_same_trace_gives_the_same_picture_at_every_rate():
    a, b = run(30), run(144)
    assert all(np.allclose(j.xy, k.xy, atol=1e-9) for j, k in zip(a.scene.strokes, b.scene.strokes, strict=True))
    assert all(math.dist(v, b.scene.joints[k]) < 1e-9 for k, v in a.scene.joints.items())
    assert a.scene.axis == b.scene.axis and a.scene.shut == b.scene.shut


def test_the_first_pictures_show_the_hand_and_its_image():
    pictures = []
    for hand in (True, False):
        r, s = CPU((640, 360)), Session("symmetry", look=Look(amount=0.17))
        src = Script([Move(1.0, 3.0, ((0.45, 0.70), (0.45, 0.70)))] if hand else [])
        while s.time < 1.0 + 2.5 / 60:
            s.advance(src, 1 / 60, 0.0)
        r.draw(s.frame())
        pictures.append(r.read().astype(int))
    much = np.abs(pictures[0] - pictures[1]).max(2)
    y, x = np.nonzero(much > 12)
    at = np.stack([(x + 0.5) / 360, (y + 0.5) / 360], 1)
    here, there = np.hypot(*(at - (0.45, 0.70)).T), np.hypot(*(at - (ASPECT - 0.45, 0.70)).T)
    assert (here < 0.05).sum() > 40 and (there < 0.05).sum() > 10
    back = (np.abs(at[:, 0] - ASPECT / 2) < 0.02) & (at[:, 1] > 0.75)       # the axis comes back where the invitation goes
    assert (back | (np.minimum(here, there) < 0.20)).mean() > 0.98          # the wing opens round them, and nothing else


def test_calm_and_few_lights_change_no_number():
    found = []
    for how in ({}, {"calm": True}, {"amount": 0.17}):
        s = run(60, 9.0, **how)
        q = s.scene.ask()
        s.scene.explain(1)
        for _ in range(400):
            s.scene.explain_step(Controls())
        found.append((q.right, q.snapshot["point"], q.snapshot["places"], s.scene.measure()["image"]))
    assert found[0] == found[1] == found[2]


@pytest.mark.parametrize("how", [{"calm": True}, {"amount": 0.17}, {"calm": True, "amount": 0.17}])
def test_every_state_is_drawn_also_with_nobody_there(how):
    s, r = Session("symmetry", look=Look(**how)), CPU((320, 180))
    for word in (None, "next", "choose:0", "next", "next", "next", "next"):
        if word:
            s.do(word)
        for _ in range(12):
            s.advance(None, 1 / 20, 0.0)
        f = s.frame()
        r.draw(f)
        assert finite(f) and r.read().max() > 60


def test_a_stalled_picture_and_the_whole_lesson():
    s = Session("symmetry")
    src = s.scene.rehearsal()
    r, seen, words = CPU((320, 180)), set(), set()
    s.advance(src, 5.0, 0.0)
    while not src.over(s.time):
        s.advance(src, 1 / 20, 0.0)
        f = s.frame()
        r.draw(f)
        assert finite(f)
        seen.add((s.state, s.page))
        words |= {o.text for o in f.over if isinstance(o, Text)}
    assert {(PREDICT, 0), (EXPLAIN, 0), (EXPLAIN, 1)} <= seen
    for _ in range(2):
        s.do("next")
        for _ in range(30):
            s.advance(None, 1 / 20, 0.0)
        f = s.frame()
        words |= {o.text for o in f.over if isinstance(o, Text)}
    s.do("next")
    assert s.state == "explore" and s.scene.lesson is None
    words |= {a.label for a in s.scene.actions} | {s.scene.title, s.scene.invite}
    words |= {"nằm trên trục", "khuỷu tay", "bàn tay", "đầu cánh", "điểm thử", "nét vẽ"}
    assert not text.missing("".join(words))


def finite(f: Frame) -> bool:
    for o in f.art + f.over:
        if isinstance(o, (Dots, Strokes, Mesh)):
            if not all(np.isfinite(v).all() for v in vars(o).values() if isinstance(v, np.ndarray)):
                return False
    return True


def test_the_rehearsal_is_a_person_whose_hands_are_its_wrists():
    src = symmetry.Symmetry.rehearsal()
    for t in np.arange(1.21, 9.5, 0.13):
        o = src.poll(float(t))
        assert math.dist(o.hands[0].xy, o.body.joints["left_wrist"]) < 0.003
        assert math.dist(o.hands[1].xy, o.body.joints["right_wrist"]) < 0.003


def test_the_laptop_names_the_joints_of_the_arms_that_are_hidden():
    from livewall.studio.app import _joints
    from livewall.studio.contract import JOINTS, Body
    some = {k: (0.5, 0.5) for k in JOINTS if k not in ("left_wrist", "left_knee", "right_knee")}
    assert _joints(Body(some, tuple(k for k in JOINTS if k not in some))) == "thấy 10/13 khớp, khuất cổ tay trái"
    assert _joints(Body({"nose": (0.5, 0.5)}, tuple(k for k in JOINTS if k != "nose"))) == "thấy 1/13 khớp, khuất cổ tay trái, cổ tay phải…"
    assert _joints(None) == "chưa thấy ai"
