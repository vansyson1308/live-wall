"""The light workshop of the studio: sums of light in what a display is really given, hands, and the lesson against both."""
from __future__ import annotations

import colorsys
import itertools
import math
import re

import numpy as np
import pytest

from livewall.studio import lesson, text
from livewall.studio.contract import ASPECT, CAMERA, MOUSE, NOTHING, Controls, Hand, Observation
from livewall.studio.engine import EXPLAIN, EXPLORE, PREDICT, Look, Session
from livewall.studio.hub import Hub
from livewall.studio.inputs.script import Move, Script
from livewall.studio.paint import Dots, Frame, Mesh, Text
from livewall.studio.render_cpu import CPU
from livewall.studio.scenes import light as li

W, H = 640, 360


def decode(display):
    """sRGB of IEC 61966-2-1, 0..255 to linear 0..1, written down here and not taken from the scene."""
    v = np.asarray(display, float) / 255
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def picture(level, at=None, bloom=None):
    """What a display would be given, RGB 0..255, of the light alone: no dust, no words."""
    s = li.Light(1)
    s.set_amount(0.0)
    s.stage.level[:] = s.stage.want[:] = level
    if at is not None:
        s.stage.at[:] = at
    f = Frame()
    s.draw(f)
    if bloom is not None:
        f.bloom = bloom
    r = CPU((W, H), scale=1.0)
    r.draw(f)
    return r.read()[:, :, ::-1]


def pixel(img, at):
    return img[int(at[1] * H), int(at[0] * H)].astype(float)


VENN = li.GROUP + li.AROUND


def burning(seed=1) -> li.Light:
    """All three lamps are on, as when the class has pressed F. The scene itself begins with red and green."""
    s = li.Light(seed)
    s.stage = li.Stage(li.HOME, (1, 1, 1))
    return s


def asked(n, seed=1) -> li.Light:
    """The scene in its question number n, 0 is the first. Nobody has touched anything."""
    s = li.Light(seed)
    for _ in range(n):
        s.ask()
        s.resume()
    s.ask()
    return s


# ------------------------------------------------ the model, seen on the display
def test_the_picture_of_all_lamps_is_the_sum_of_their_pictures(monkeypatch):
    """In linear light, decoded from the display values, everywhere: also in the soft edges and the marks. Adding display
    values, a film curve that is left in, or a bloom would all break it. Without the art in the air, that is not a sum."""
    monkeypatch.setattr(li, "_air", lambda x, y, lamps: np.zeros((*x.shape, 3), np.float32))
    for on in ((1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0.5, 0.2)):
        alone = [decode(picture(np.eye(3)[k] * on[k], VENN)) for k in range(3) if on[k]]
        dark = decode(picture((0, 0, 0), VENN))
        together = decode(picture(on, VENN))
        total = sum(alone) - (len(alone) - 1) * dark
        assert total.max() > 0.6 and np.abs(together - total).max() < 0.02, on


@pytest.mark.parametrize("on, want", [((1, 1, 0), "vàng"), ((1, 0, 1), "hồng tím"), ((0, 1, 1), "xanh lơ"),
                                      ((1, 1, 1), "trắng")])
def test_colours_of_equal_lamps(on, want):
    got = pixel(picture(on, VENN), li.GROUP)
    lit = got[np.array(on) == 1]
    assert np.ptp(lit) <= 1 and lit.min() > 190               # equal channels: yellow, magenta, cyan or a neutral grey
    assert (got[np.array(on) == 0] < 12).all()
    assert li.colour_name(li.lights(li.GROUP, li.Stage(VENN, on).lamps())) == want


def test_a_clean_patch_and_the_wall_have_the_same_colour():
    """The wall gives back a little less, of every channel alike; the patch is the sum itself: 0.82 of a full channel."""
    on = (1.0, 0.5, 0.2)
    here = li.lights(li.GROUP, li.Stage(VENN, on).lamps())
    assert here == pytest.approx(on, abs=1e-6)
    patch = decode(np.rint(255 * np.array(li.shown(here))))
    assert patch == pytest.approx(0.82 * np.array(on), abs=0.004)
    share = decode(pixel(picture(on, VENN), li.GROUP)) / patch
    assert 0.65 < share.min() and np.ptp(share) < 0.03 and share.max() <= 1.01
    f = Frame()                                               # and it is drawn where neither bloom nor film curve comes
    li._patch(f, li.RED, (0.5, 0.5), 0.05, (1, 0, 0))
    assert not f.art and tuple(f.over[0].rgba[0][:3]) == pytest.approx(li.shown((1, 0, 0)))


def test_the_scene_asks_for_no_bloom_and_would_be_wrong_with_it():
    f = Frame()
    li.Light(1).draw(f)
    assert f.bloom == 0
    beside = VENN[li.RED] - (0.215, 0.0)                      # in the soft edge of the red disc
    clean, glowing = (decode(pixel(picture((1, 1, 1), VENN, bloom=b), beside)) for b in (None, 0.6))
    assert glowing[0] > clean[0] + 0.02


def test_beams_and_dust_do_not_colour_a_disc():
    """Green's beam runs over the red disc here: the disc stays pure. The dust is not in any number."""
    at = [(1.30, 0.30), (1.42, 0.62), (0.3, 0.6)]
    got = pixel(picture((1, 1, 0), at), at[0])
    assert got[0] > 190 and got[1] < 14 and got[2] < 14
    s = li.Light(1)
    f = Frame()
    s.draw(f)
    dust = next(o for o in f.art if isinstance(o, Dots))
    one = li.lights(dust.xy, s.stage.lamps())
    pure = one[:, li.RED] > 0.9
    assert pure.any() and dust.rgb[pure][:, 1:].max() < 0.01 * dust.rgb[pure][:, 0].max()  # red light, red dust


def test_edge_marks_tell_the_lamps_apart_without_colour():
    """The marks as grey pictures, unrolled around the disc: rays stand on it, beads float around it, and only the waves never
    break."""
    a, r = np.linspace(0, 2 * math.pi, 3600, endpoint=False), np.linspace(li.SOFT, li.FAR, 60)
    grey = []
    for k in range(3):
        lamps = li.Stage([(0.9, 0.5)] * 3, np.eye(3)[k]).lamps()
        x = np.stack([0.9 + r[:, None] * np.cos(a), 0.5 + r[:, None] * np.sin(a)], -1)
        grey.append(li.lights(x, lamps)[..., k] > 0.25)
        assert li.lights((0.9 + li.FAR + 0.001, 0.5), lamps).max() == 0
    unbroken = [g.any(0).mean() for g in grey]
    assert unbroken[li.BLUE] == 1 and max(unbroken[:2]) < 0.8
    foot = [g[np.abs(r - li.SOFT - 0.005).argmin()].mean() for g in grey]
    assert foot[li.RED] > 0.3 and foot[li.GREEN] < 0.05


def test_names_of_mixtures():
    names = {(1, 0.2, 0): "cam", (0.2, 0, 1): "tím", (1, 1, 0.5): "vàng nhạt", (0.5, 1, 1): "xanh lơ nhạt",
             (0, 0, 0): "tối", (0.2, 0.2, 0.2): "trắng", (0.5, 0.5, 0): "vàng"}
    assert {k: li.colour_name(k) for k in names} == names


HUES = {"đỏ": (345, 375), "cam": (15, 48), "vàng": (48, 68), "xanh nõn": (68, 105), "xanh lá": (105, 140), "xanh ngọc": (140, 172),
        "xanh lơ": (172, 195), "xanh da trời": (195, 225), "xanh dương": (225, 250), "tím": (250, 288), "hồng tím": (288, 315),
        "hồng": (315, 345)}


def test_the_word_beside_the_sum_is_the_hue_of_the_patch():
    """The hue of the display colour against the range that a word stands for: three lamps put down near the ring, and all
    levels that the keys can make."""
    rng = np.random.default_rng(0)
    sums = [li.lights(li.GROUP, li.Stage(li.GROUP + rng.uniform(-0.2, 0.2, (3, 2)), (1, 1, 1)).lamps()) for _ in range(1500)]
    sums += [np.array(c) for c in itertools.product(li.LEVELS, repeat=3)]
    wrong = []
    for rgb in sums:
        name, (h, s, _) = li.colour_name(rgb), colorsys.rgb_to_hsv(*li.shown(rgb))
        name = name.removesuffix(" nhạt").removesuffix(" chuối").removesuffix(" đậm")
        assert name in HUES or name in ("tối", "trắng"), name
        if name in HUES and s > 0.15:
            low, high = HUES[name]
            if abs((h * 360 - (low + high) / 2 + 180) % 360 - 180) > (high - low) / 2 + 15:
                wrong.append((rgb.round(2).tolist(), name, round(h * 360)))
    assert len(wrong) < 0.002 * len(sums), wrong


# ------------------------------------------------ hands
def at(id, xy, pinch=False, pinned=False):
    return Hand(id, xy, pinch=pinch, pinned=pinned)


def hold(s, hands, seconds, first=None):
    if first:
        s.step(Controls(tuple(hands), **first))
    for _ in range(round(seconds * 120)):
        s.step(Controls(tuple(hands)))


def test_a_hand_takes_the_nearest_lamp_and_a_pinch_puts_it_down():
    s = burning()
    hold(s, [at(1, (0.5, 0.5))], 0.6, {"began": frozenset({1})})
    assert math.dist(s.stage.at[li.RED], (0.5, 0.5)) < 0.01 and s.stage.grips[1].lamp == li.RED
    assert np.allclose(s.stage.at[1:], li.HOME[1:])
    hold(s, [at(1, (0.5, 0.5), True)], 0.1, {"pressed": frozenset({1})})
    hold(s, [at(1, (0.55, 0.5))], 0.4, {"released": frozenset({1})})
    assert s.stage.down == [True, False, False] and s.stage.grips[1].lamp is None          # still near: no new lamp yet
    hold(s, [at(1, (0.9, 0.5))], 0.6)
    assert s.stage.grips[1].lamp == li.BLUE and math.dist(s.stage.at[li.BLUE], (0.9, 0.5)) < 0.01
    assert math.dist(s.stage.at[li.RED], (0.5, 0.5)) < 0.01   # the same hand moves the second one, the first stays


def test_everything_goes_without_a_pinch():
    s = burning()
    hold(s, [at(1, (0.36, 0.36))], 3.0, {"began": frozenset({1})})
    assert s.stage.down == [False] * 3                        # it only rested where it came in
    hold(s, [at(1, (0.6, 0.5))], 2.2)
    assert s.stage.down[li.RED]
    for place, k in (((0.95, 0.6), li.BLUE), ((1.3, 0.45), li.GREEN)):
        hold(s, [at(1, place)], 2.4)
        assert s.stage.down[k], li.NAMES[k]
    hold(s, [at(1, (0.9, 0.95))], 0.3)
    hold(s, [at(1, (0.6, 0.5))], 1.3)                         # rest on a lamp that was put down: it comes along again
    assert s.stage.grips[1].lamp == li.RED and not s.stage.down[li.RED]


def test_a_hand_that_trembles_can_rest():
    """Through the hub like a camera: 30 answers a second, each 3 mm beside the truth on a picture of 1 m."""
    s, hub, rng = burning(), Hub(), np.random.default_rng(0)
    for n in range(360):
        if n % 4 == 0:
            x, y = np.array((0.9, 0.95) if n < 60 else (0.6, 0.5)) + rng.normal(0, 0.003, 2)
            hub.take(Observation(n + 1, n / 120, n / 120, CAMERA, (Hand(1, (x, y)),)))
        s.step(hub.step(n / 120, 1 / 120))
    assert s.stage.down == [False, False, True] and math.dist(s.stage.at[li.BLUE], (0.6, 0.5)) < 0.02


def test_drag_and_drop_works_too():
    s = burning()
    s.stage.down = [True] * 3
    s.quiet = 0.0
    hold(s, [at(1, (0.40, 0.40))], 0.1, {"began": frozenset({1})})
    assert s.stage.grips[1].lamp is None
    hold(s, [at(1, (0.40, 0.40), True)], 0.1, {"pressed": frozenset({1})})
    hold(s, [at(1, (0.80, 0.50), True)], 0.6)
    s.step(Controls((at(1, (0.80, 0.50)),), released=frozenset({1})))
    assert s.stage.down[li.RED] and math.dist(s.stage.at[li.RED], (0.8, 0.5)) < 0.01


def test_a_lost_hand_puts_nothing_down_and_pulls_no_more():
    s = burning()
    hold(s, [at(1, (0.5, 0.5))], 0.05, {"began": frozenset({1})})
    s.step(Controls((at(1, (1.2, 0.5)),)))                    # it pulls hard, and is gone
    s.step(Controls(lost=frozenset({1})))
    here = s.stage.at[li.RED].copy()
    assert s.stage.down == [False] * 3 and not s.stage.grips
    for _ in range(120):
        s.step(NOTHING)
    assert math.dist(here, s.stage.at[li.RED]) < 0.10 and np.abs(s.stage.v).max() < 1e-6
    s.step(Controls((at(1, (1.4, 0.4)),), began=frozenset({1})))                           # the same id somewhere else
    assert s.stage.grips[1].lamp == li.GREEN                  # it begins anew with what is near


def test_a_pinned_hand_keeps_the_lamp_and_the_hand_goes_on():
    s = burning()
    pin = at(1_000_001, (0.6, 0.5), pinned=True)
    hold(s, [at(1, (0.6, 0.5))], 0.5, {"began": frozenset({1})})
    s.step(Controls((at(1, (0.6, 0.5)), pin), began=frozenset({pin.id})))
    hold(s, [at(1, (1.3, 0.5)), pin], 0.8)
    assert s.stage.grips[pin.id].lamp == li.RED and s.stage.grips[1].lamp == li.GREEN
    assert math.dist(s.stage.at[li.RED], (0.6, 0.5)) < 0.01 and math.dist(s.stage.at[li.GREEN], (1.3, 0.5)) < 0.01


def test_two_hands_at_one_place_a_dark_lamp_and_a_stall():
    s = Session("light", 1)
    script = Script([Move(0.1, 20.0, ((0.9, 0.5),)), Move(0.1, 20.0, ((0.9, 0.5),))], [(0.0, "act:f"), (0.5, "act:a"), (0.6, "act:a"),
                                                                                       (0.7, "act:a")], 30.0)
    for elapsed in (0.2, 5.0, 0.1, 5.0, *[1 / 60] * 90):
        s.advance(script, elapsed, 0.0)
    stage = s.scene.stage
    assert stage.want.tolist() == [0, 1, 1] and np.isfinite(stage.at).all()
    held = [g.lamp for g in stage.grips.values() if g.lamp is not None]
    assert len(held) == len(set(held)) and li.RED not in held
    assert stage.level[li.RED] == 0 and pixel(picture(stage.level, stage.at), (0.9, 0.5))[0] < 12


# ------------------------------------------------ time
def explore(script, seconds, fps=60, look=Look()):
    s = Session("light", 1, look)
    s.do("act:f")
    while s.time < seconds - 1e-9:
        s.advance(script, 1 / fps, 0.0)
    return s


def test_same_lamps_at_30_and_144_pictures_a_second():
    trace = lambda: Script([Move(0.3, 1.9, ((0.4, 0.4), (0.9, 0.5), (0.7, 0.6)), ((1.5, 1.6),))], [], 30.0)
    slow, fast = (explore(trace(), 2.0, fps) for fps in (30, 144))
    while fast.time < slow.time - 1e-9:
        fast.scene.step(fast.last_controls.still())
        fast.time += 1 / 120
    assert np.abs(slow.scene.stage.at - fast.scene.stage.at).max() < 1e-9
    assert np.abs(slow.scene.dust - fast.scene.dust).max() < 1e-6


def test_the_first_pictures_after_a_hand_came_in():
    alone = explore(Script([], [], 30.0), 1.0 + 2 / 60).scene
    touched = explore(Script([Move(1.0, 3.0, ((0.9, 0.9),))], [], 30.0), 1.0 + 2 / 60).scene
    assert np.array_equal(alone.stage.at, li.HOME)
    assert touched.stage.at[li.BLUE][1] > li.HOME[li.BLUE][1] + 0.004
    assert np.array_equal(touched.stage.at[:2], li.HOME[:2])


# ------------------------------------------------ the lesson
def test_the_question_is_about_the_lamps_of_the_class():
    s = li.Light(1)
    s.stage = li.Stage([(0.40, 0.50), (0.9, 0.9), (1.10, 0.52)], (1, 0, 1))
    q = s.ask()
    assert q.text == "Ánh sáng đỏ chồng lên ánh sáng xanh dương sẽ thành màu gì?"
    assert q.snapshot["real"] and q.staged == q.note == ""
    assert np.allclose(q.snapshot["places"], [(0.40, 0.50), (1.10, 0.52)])
    assert q.options[q.right].text.lower() == q.snapshot["name"] == "hồng tím" and q.snapshot["sum"] == pytest.approx([1, 0, 1])
    f = Frame()
    s.draw(f)
    assert np.allclose(f.art[0].values["lamps"][[0, 2], :2], q.snapshot["places"], atol=1e-6)  # the picture shows these places
    assert f.art[0].values["lamps"][1, 2] == 0


@pytest.mark.parametrize("a, b", [((0.05, 0.05), (1.75, 0.99)), ((0.9, 0.5), (0.9, 0.5)), ((1.7, 0.5), (1.65, 0.5)),
                                  ((0.9, 0.1), (0.9, 0.9))])
def test_a_fitting_pair_is_built_from_what_was_there(a, b):
    s = li.Light(1)
    s.stage.at[[0, 2]] = a, b
    q = s.ask()
    (x, y), (u, v) = q.snapshot["places"]
    assert not q.snapshot["real"] and q.staged and math.dist((x, y), (u, v)) > 2 * li.FAR
    for px, py in q.snapshot["places"]:
        assert li.FAR <= px <= ASPECT - li.FAR and 0.17 < py - li.FAR and py + li.FAR < 0.845
    if a[0] != b[0]:
        assert (a[0] < b[0]) == (x < u)


def test_the_class_plays_with_red_and_green_first_and_is_asked_about_another_pair():
    s = li.Light(1)
    assert s.stage.want.tolist() == [1, 1, 0] and "đỏ" in s.invite and "xanh lá" in s.invite
    assert s.ask().snapshot["pair"] == (li.RED, li.BLUE)


def test_the_class_is_asked_about_a_pair_it_has_not_seen():
    """Every second question; the ones between are about the lamps of the one before, with one of them switched off."""
    s = burning()
    s.stage.at[:] = (0.6, 0.5), (0.75, 0.5), (1.5, 0.7)
    for _ in range(80):
        s.step(NOTHING)
    names = []
    for _ in range(8):
        q = s.ask()
        names.append((q.snapshot["pair"], q.snapshot["off"], q.options[q.right].text))
        s.resume()
    assert names == [((0, 2), None, "Hồng tím"), ((0, 2), 0, "Xanh dương"), ((1, 2), None, "Xanh lơ"), ((1, 2), 2, "Xanh lá"),
                     ((0, 1), None, "Vàng"), ((0, 1), 0, "Xanh lá"), ((0, 2), None, "Hồng tím"), ((0, 2), 2, "Đỏ")]


# What the wall must show, from a table that a teacher can check and that no code has made.
SUMS = {("đỏ", "xanh dương"): "hồng tím", ("xanh lá", "xanh dương"): "xanh lơ", ("đỏ", "xanh lá"): "vàng"}


@pytest.mark.parametrize("seed", range(1, 13))
def test_the_right_answer_is_that_of_a_table_written_by_hand(seed):
    rng, s, slots = np.random.default_rng(seed), li.Light(seed), []
    for n in range(8):
        s.stage.at[:] = rng.uniform((0.1, 0.1), (1.7, 0.9), (3, 2))                        # whatever the class did
        s.stage.want[:] = s.stage.level[:] = rng.choice(li.LEVELS, 3)
        q = s.ask()
        right = q.options[q.right].text.lower()
        two = [t for t in SUMS if all(f" {name} " in f" {q.text.split(' sẽ ')[0].split(' thành ')[0]} " for name in t)]
        both, off = SUMS[two[0]], q.text.partition("Tắt đèn ")[2].partition(" thì ")[0]
        assert len(two) == 1
        if n % 2:
            assert both in q.text and off in two[0]
            assert right == next(name for name in two[0] if name != off)
            wrong = {f"vẫn {both}", "tối hẳn"}
        else:
            assert right == both
            wrong = {"nâu", "trắng", "vàng"} - {both}         # none of them is another name of the right colour
        assert {o.text.lower() for o in q.options} - {right} <= wrong and len({o.text for o in q.options}) == 3
        assert [o.shape for o in q.options] == ["triangle", "circle", "square"]
        slots.append(q.right)
        s.resume()
    assert len(set(slots)) == 3, "the right one stands in every place"


def test_the_two_lamps_of_a_question_are_equal_and_the_third_is_dark():
    for n in range(6):
        for levels in itertools.product((1.0, 0.5, 0.2, 0.0), repeat=3):
            s = asked(n - 1) if n else li.Light(1)
            if n:
                s.resume()
            s.stage.want[:] = s.stage.level[:] = levels
            q = s.ask()
            w = s.lesson["stage"]
            pair = list(q.snapshot["pair"])
            assert w.want[pair].tolist() == w.level[pair].tolist() == [1, 1] and w.want[3 - sum(pair)] == 0
            assert bool(q.staged) == (not q.snapshot["real"])
            third, two = 3 - sum(pair), [levels[k] for k in pair]                          # the label says what was switched
            assert (f"tắt đèn {li.NAMES[third]}" in q.staged) == (levels[third] > 0) and q.staged.count("tắt") <= 1, q.staged
            assert ("cả hai sáng hết mức" in q.staged) == any(0 < x < 1 for x in two), q.staged
            if set(two) <= {0, 1}:
                dark = [li.NAMES[k] for k in pair if levels[k] == 0]
                want = [None, f"bật đèn {dark[0] if dark else ''}", "bật hai đèn"][len(dark)]
                assert want in q.staged if want else "bật" not in q.staged, q.staged


def test_the_label_names_every_lamp_that_the_question_has_moved_or_switched_and_no_other():
    """Compared from outside: the lamps before the key and in the picture of the question. Lamps lie anywhere, burn anyhow, and
    now and then they lie in the ring of the second question, as a class leaves them there."""
    rng, seen = np.random.default_rng(8), []
    for n in range(400):
        s = asked(rng.integers(0, 4), int(rng.integers(1, 40)))
        s.resume()
        at = rng.uniform((0.1, 0.2), (1.7, 0.95), (3, 2))
        if n % 2:                                             # one of them, two or all in or near the ring
            some = rng.random(3) < 0.75
            at[some] = (li.GROUP + rng.uniform(-0.14, 0.14, (3, 2)))[some]
        elif n % 4 == 0:                                      # all of them around its middle, so that each disc is seen
            turn = rng.uniform(0, 2 * math.pi) + np.arange(3) * 2 * math.pi / 3
            at = li.GROUP + 0.1 * np.stack([np.cos(turn), np.sin(turn)], 1)
        s.stage.at[:], s.stage.want[:] = at, rng.choice(li.LEVELS, 3, p=(0.7, 0.1, 0.1, 0.1))
        s.stage.level[:] = s.stage.want
        before = s.stage.at.copy(), s.stage.want.copy()
        q = s.ask()
        after, pair = s.lesson["stage"], q.snapshot["pair"]
        went = [k for k in pair if math.dist(before[0][k], after.at[k]) > 1e-4]
        words = {0: None, 1: f"dời đèn {li.NAMES[went[0]] if went else ''}", 2: "dời hai đèn"}[len(went)]
        assert (words in q.staged) if words else "dời" not in q.staged, (n, q.staged, went)
        assert q.snapshot["real"] == (not went and before[1].tolist() == after.want.tolist()) == (q.staged == ""), n
        assert q.snapshot["places"] == [tuple(p) for p in after.at[list(pair)].tolist()]
        seen.append((q.snapshot["off"] is not None, len(went), bool(q.staged)))
    assert {(True, 0, False), (True, 0, True), (True, 2, True), (False, 2, True)} <= set(seen), "all kinds came up"


def test_two_lamps_that_the_class_laid_into_the_ring_stay_there_for_the_next_question():
    """0.08 and 0.10 from the middle of the ring: both cover it, and the answer is seen as well as with the program's places."""
    s = asked(0)
    s.explain(2)
    s.resume()
    places = s.stage.at.copy()
    places[[li.RED, li.BLUE]] = li.GROUP + ((-0.08, 0.0), (0.06, 0.085))
    s.stage.at[:] = places
    q = s.ask()
    assert q.staged == "" and np.array_equal(s.lesson["stage"].at[[li.RED, li.BLUE]], places[[li.RED, li.BLUE]])
    for page, name in ((0, q.snapshot["name"]), (1, "đỏ" if q.snapshot["name"] == "xanh dương" else "xanh dương")):
        words, here = look_at(s, page)
        assert name in words and li.colour_name(here) == name
        assert np.allclose(s.lesson["stage"].at[[li.RED, li.BLUE]], places[[li.RED, li.BLUE]], atol=1e-3), "nor do the pages move them"


@pytest.mark.parametrize("off", [(0.02, 0.02), (0.14, 0.0)])
def test_two_lamps_on_top_of_each_other_are_laid_apart_for_the_next_question_and_it_says_so(off):
    """Else there is one disc to be seen, in the colour of both."""
    s = asked(0)
    s.explain(2)
    s.resume()
    s.stage.at[[li.RED, li.BLUE]] = li.GROUP - np.array(off) / 2 + ((0.0, 0.0), off)
    q = s.ask()
    assert q.staged == "dời hai đèn" and math.dist(*s.lesson["stage"].at[[li.RED, li.BLUE]]) > 0.2


def test_no_name_lies_on_the_ring_or_on_another_name(monkeypatch):
    """Two lamps wherever a class may leave them, and three around the ring of the last page."""
    told, rng, s = [], np.random.default_rng(1), li.Light(1)
    monkeypatch.setattr(li, "_write", lambda f, words, at, cap, ground: told.append((text.width(words, cap) / 2, *at, cap)))
    for ring, three in ((0.055, False), (0.020, False), (0.070, True)):
        bad = 0
        for _ in range(500):
            turn, far = rng.uniform(0, 2 * math.pi, 3), rng.uniform(0, li.FULL - 0.02, 3)
            at = li.GROUP + np.stack([np.cos(turn), np.sin(turn)], 1) * far[:, None]
            if math.dist(at[li.RED], at[li.BLUE]) < 0.15:
                continue
            told.clear()
            s._draw_names(None, li.Stage(at, (1, int(three), 1)), ring=ring)
            boxes = [(x - half, x + half, y - 0.95 * cap, y + 0.25 * cap) for half, x, y, cap in told]
            for n, (a, b, c, d) in enumerate(boxes):
                near = min(max(li.GROUP[0], a), b), min(max(li.GROUP[1], c), d)
                bad += math.dist(near, li.GROUP) < ring + 0.004
                bad += any(a < b0 and a0 < b and c < d0 and c0 < d for a0, b0, c0, d0 in boxes[:n])
        assert bad <= (10 if three else 2), (ring, bad)


def test_the_names_know_every_ring_that_is_drawn(monkeypatch):
    told, rings, asks = [], [], set()
    draw, circle = li.Light._draw_names, Frame.ring
    monkeypatch.setattr(li.Light, "_draw_names", lambda self, f, s, *a, ring=0.0, **k: (told.append(ring), draw(self, f, s, *a, ring=ring, **k)))
    monkeypatch.setattr(Frame, "ring", lambda self, at, r, *a, **k: (rings.append(r) if math.dist(at, li.GROUP) < 1e-6 else None, circle(self, at, r, *a, **k)))
    for n in range(5):
        s = asked(n)
        s.draw_question(Frame())
        asks.add(bool(rings))
        assert told and told[-1] >= max(rings, default=0.0), n
        for page in range(s.pages):
            told.clear(), rings.clear()
            s.explain(page)
            s.draw_page(Frame(), page, 1.0)
            assert not told or told[-1] >= max(rings, default=0.0), (n, page)
        told.clear(), rings.clear()
    assert asks == {True, False}, "both kinds of question"


def test_the_invitation_names_two_lamps_that_burn():
    s = li.Light(1)
    assert s.invite == "Đưa đèn đỏ chồng lên đèn xanh lá"
    for burn in itertools.product((0, 1), repeat=3):
        s.stage.want[:] = burn
        named = {k for k in range(3) if re.search(f"đèn {li.NAMES[k]}( chồng|$)", s.invite)}
        assert named <= {k for k in range(3) if burn[k]} and len(named) == (2 if sum(burn) > 1 else 0), (burn, s.invite)
    s.stage.want[:] = 1
    s.met[li.RED, li.GREEN] = 1.0
    assert s.invite == "Đưa đèn đỏ chồng lên đèn xanh dương", "what the class has not laid over each other yet"


def test_no_pair_comes_twice_before_the_others_have_come():
    for first in li.PAIRS:                                    # met by the class itself, before anything was asked
        for second in li.PAIRS:
            s = li.Light(1)
            s.met[first] = s.met[second] = 1.0
            pairs = []
            for _ in range(12):
                q = s.ask()
                pairs += [q.snapshot["pair"]] * (q.snapshot["off"] is None)
                s.resume()
            assert all(len(set(pairs[i:i + 3])) == 3 for i in range(4)), (first, second, pairs)


def look_at(s, page, seconds=2.5):
    words = s.explain(page)
    for _ in range(round(seconds * 120)):
        s.explain_step(NOTHING)
    return words, li.lights(li.GROUP, s.lesson["stage"].lamps())


RGB = {"đỏ": (1, 0, 0), "xanh lá": (0, 1, 0), "xanh dương": (0, 0, 1), "vàng": (1, 1, 0), "hồng tím": (1, 0, 1), "xanh lơ": (0, 1, 1),
       "trắng": (1, 1, 1)}


@pytest.mark.parametrize("n, names", [(0, ("hồng tím", "tối", "tối")), (1, ("xanh dương", "đỏ")), (2, ("xanh lơ", "trắng")),
                                      (3, ("xanh lá", "xanh dương")), (4, ("vàng", "trắng"))])
def test_every_page_changes_one_thing_and_says_what_comes_out(n, names):
    """The words are checked against the display, not against the model."""
    s = asked(n)
    before = s.lesson["stage"].level.copy(), s.lesson["stage"].at.copy()
    for page, name in enumerate(names):
        words, here = look_at(s, page)
        assert here == pytest.approx(RGB.get(name, (0, 0, 0)), abs=1e-6), page
        if name != "tối":
            assert f"màu {name}" in words, words
        stage = s.lesson["stage"]
        level, places = before
        lamps, moved = np.flatnonzero(stage.level != level).tolist(), np.abs(stage.at - places).max() > 1e-3
        if page:                                              # a lamp on or off, one for another, or their places; never two of these
            assert (moved, len(lamps)) == ((True, 0) if n == 0 and page == 1 else (False, 0) if n == 0 else (False, 2 if n % 2 else 1))
        else:
            assert len(lamps) == n % 2, "to lay two lamps over each other changes no light"
        before = stage.level.copy(), stage.at.copy()
        got = pixel(picture(stage.level, stage.at), li.GROUP)
        assert ((got > 150) == np.array(RGB.get(name, (0, 0, 0)), bool)).all()


def test_the_first_lesson_shows_both_lamps_beside_their_sum():
    """On the page of the answer each of the two still has a part of its disc for itself, and the sum is brighter than both."""
    s = asked(0)
    look_at(s, 0)
    lamps = s.lesson["stage"].lamps()
    for k in (li.RED, li.BLUE):
        out = lamps[k, :2] + (lamps[k, :2] - li.GROUP) * 0.6
        alone = li.lights(out, lamps)
        assert alone[k] > 0.5 and alone.sum() == pytest.approx(alone[k], abs=1e-6)
    f = Frame()
    s.draw_page(f, 0, 2.0)
    assert {"đỏ", "xanh dương", "hồng tím"} <= {o.text for o in f.over if isinstance(o, Text)}


def test_the_class_makes_the_colour_again_with_its_own_hands():
    s = asked(0)
    look_at(s, 1)
    assert "lớp" in s.explain(2)
    for _ in range(120):
        s.explain_step(NOTHING)
    assert max(li.lights(li.GROUP, s.lesson["stage"].lamps())) < 0.05, "nothing is given away"
    for id, k in ((1, li.RED), (2, li.BLUE)):
        start = tuple(s.lesson["stage"].at[k])
        s.explain_step(Controls((at(id, start),), began=frozenset({id})))
        for _ in range(100):
            s.explain_step(Controls((at(id, tuple(li.GROUP)),)))
        s.explain_step(Controls((at(id, tuple(li.GROUP), True),), pressed=frozenset({id})))
        s.explain_step(Controls(lost=frozenset({id})))
    assert li.lights(li.GROUP, s.lesson["stage"].lamps()) == pytest.approx([1, 0, 1])


def test_the_lamps_can_be_dimmed_where_the_class_moves_them_and_nowhere_else():
    for n, own in ((0, 2), (1, None), (2, 3)):
        s = Session("light", 1, Look(0.17))
        s.scene = asked(n)
        s.scene.resume()
        s.scene.trial = n
        s.do("next")
        s.do("skip")
        for page in range(s.scene.pages):
            want = s.scene.lesson["stage"].want.copy()
            s.do("act:a")
            now = s.scene.lesson["stage"].want
            assert (now[0] != want[0]) if page == own else np.array_equal(now, want), (n, page)
            s.do("next")


def test_paint_gets_darker_where_light_gets_brighter():
    s = asked(2)                                              # green and blue
    for page in range(3):
        look_at(s, page, 1.5)
    f = Frame()
    s.draw(f)
    card, on = f.art[0].maps["card"], f.art[0].values["card_on"]
    assert on == 1
    luminance = lambda rgb: float(np.asarray(rgb, float)[..., :3] @ (0.2126, 0.7152, 0.0722))
    one, both, two = (card[128 - 12:128 + 12, x - 8:x + 8].mean((0, 1)) for x in (56, 128, 200))
    assert luminance(both) < 0.5 * min(luminance(one), luminance(two))
    lamps = s.lesson["stage"].lamps()
    left, right = lamps[1, :2], lamps[2, :2]
    solo, shared = li.lights(left - (0.10, 0), lamps), li.lights((left + right) / 2, lamps)
    assert luminance(shared) > luminance(solo)


def test_the_class_makes_white_and_the_scene_goes_on_from_there():
    s = asked(2)
    s.explain(LAST)
    for _ in range(240):
        s.explain_step(NOTHING)
    stage = s.lesson["stage"]
    assert li.lights(li.GROUP, stage.lamps()).max() < 0.05    # nothing is given away: the ring is dark
    n = 0
    for k in (li.RED, li.GREEN, li.BLUE):
        n += 1
        start = tuple(stage.at[k])
        s.explain_step(Controls((at(n, start),), began=frozenset({n})))
        for _ in range(90):
            s.explain_step(Controls((at(n, tuple(li.GROUP)),)))
        s.explain_step(Controls((at(n, tuple(li.GROUP), True),), pressed=frozenset({n})))
        s.explain_step(Controls(lost=frozenset({n})))
    here = li.lights(li.GROUP, stage.lamps())
    assert here == pytest.approx([1, 1, 1]) and li.colour_name(here) == "trắng"
    places = stage.at.copy()
    s.resume()
    s.step(NOTHING)
    assert np.abs(s.stage.at - places).max() < 1e-3 and s.lesson is None                   # no jump


LAST = 3                                                       # the page of the longest plan on which the class makes white


class Told:
    """A source that has just these hands."""
    def __init__(self, kind):
        self.kind, self.hands, self.seq = kind, (), 0

    def poll(self, now):
        self.seq += 1
        return Observation(self.seq, now, now, self.kind, self.hands)


@pytest.mark.parametrize("kind, out", [(CAMERA, (0.75, 1.0)), (MOUSE, (1.75, 0.55))])
def test_on_the_last_page_no_lamp_moves_for_a_hand_that_is_gone(kind, out):
    """Red is put down in the ring, the hand goes out of the picture and has another lamp on its way: that one goes back to
    where the hand took it, and nothing comes into the ring by itself."""
    s, src, now = Session("light", 1, Look(0.17)), Told(kind), 0.0
    s.scene.trial = 2
    for what in ("next", "skip", "next", "next", "next"):
        s.do(what)
    stage, start = s.scene.lesson["stage"], li.START

    def go(way, seconds):
        nonlocal now
        for i in range(round(seconds * 30)):
            now += 1 / 30
            src.hands = way((i + 1) / round(seconds * 30))
            s.advance(src, 1 / 30, now)

    def hand(p):
        return (Hand(5, tuple(map(float, p))),)
    go(lambda u: (), 2.0)
    go(lambda u: hand(start[0] + (li.GROUP - start[0]) * u), 1.0)
    go(lambda u: hand(li.GROUP), 2.0)
    assert stage.down == [True, False, False]
    go(lambda u: hand(li.GROUP + (np.array(out) - li.GROUP) * u * u), 0.6)
    assert max(math.dist(stage.at[k], start[k]) for k in (1, 2)) > 0.05, "it has taken one along"
    go(lambda u: (), 2.0)
    assert np.abs(stage.at - np.stack([li.GROUP, start[1], start[2]])).max() < 0.01
    assert li.lights(li.GROUP, stage.lamps()) == pytest.approx([1, 0, 0], abs=1e-3)


def test_on_the_last_page_a_held_lamp_stays_where_the_hand_rested_with_it():
    s, start = asked(2), li.START
    s.explain(LAST)
    for _ in range(240):
        s.explain_step(NOTHING)
    s.explain_step(Controls((at(1, tuple(start[0])),), began=frozenset({1})))
    for u in np.r_[np.linspace(0, 1, 60), np.ones(90)]:       # not long enough to put it down
        s.explain_step(Controls((at(1, tuple(start[0] + (li.GROUP - start[0]) * u)),)))
    for u in np.linspace(0, 1, 60):
        s.explain_step(Controls((at(1, tuple(li.GROUP + (np.array((0.62, 1.0)) - li.GROUP) * u * u)),)))
    s.explain_step(Controls(lost=frozenset({1})))
    for _ in range(180):
        s.explain_step(NOTHING)
    assert math.dist(s.lesson["stage"].at[li.RED], li.GROUP) < 0.02


def _lamps(walk) -> np.ndarray:
    """The last page, where red is carried by a hand: (seconds, id or 0 for nobody, where to). The lamps after 2 s more."""
    s, here = asked(2), li.START[0]
    s.explain(LAST)
    for _ in range(240):
        s.explain_step(NOTHING)
    last = 0
    for seconds, id, to in walk:
        begin, n = here, round(seconds * 120)
        for i in range(n):
            here = begin + (np.array(to(seconds * (i + 1) / n) if callable(to) else to) - begin) * (1 if callable(to) else (i + 1) / n)
            s.explain_step(Controls((at(id, tuple(here)),) if id else (), began=frozenset({id} - {last, 0}), lost=frozenset({last} - {id, 0})))
            last = id
    for _ in range(240):
        s.explain_step(NOTHING)
    return s.lesson["stage"].at


def test_a_hand_that_sways_leaves_its_lamp_there_and_not_where_it_took_it():
    def sway(t):
        return li.GROUP + 0.03 * np.array((math.sin(9 * t), math.cos(7 * t)))
    for seconds in (0.7, 1.0, 1.5, 3.0):
        end = _lamps([(0.6, 1, li.START[0]), (0.6, 1, li.GROUP), (seconds, 1, sway), (0.4, 1, (0.60, 1.0))])
        assert math.dist(end[li.RED], li.GROUP) < 0.05, seconds


def test_a_lamp_keeps_its_place_while_a_camera_loses_the_hand_and_finds_it_under_another_name():
    end = _lamps([(0.6, 1, li.START[0]), (0.6, 1, li.GROUP), (1.0, 1, li.GROUP), (0.15, 1, li.GROUP - (0.25, 0)), (0.1, 0, li.GROUP - (0.30, 0)),
                  (0.3, 2, (0.02, 0.60))])
    assert math.dist(end[li.RED], li.GROUP) < 0.02


def test_lamps_that_nobody_holds_wait_at_their_places_on_the_last_page():
    s = asked(2)
    for page in range(LAST):
        s.explain(page)
        for _ in range(200):
            s.explain_step(NOTHING)
    s.explain(LAST)
    for _ in range(300):                                      # a hand is there from the beginning; the lamp next to it goes along
        s.explain_step(Controls((at(1, (1.6, 0.9)),)))
    stage = s.lesson["stage"]
    k = int(np.argmin(np.hypot(*(stage.at - (1.6, 0.9)).T)))
    assert math.dist(stage.at[k], (1.6, 0.9)) < 0.01 and np.abs(np.delete(stage.at - li.START, k, 0)).max() < 0.02
    assert max(li.lights(li.GROUP, stage.lamps())) < 0.1


def test_a_lamp_taken_on_its_way_to_its_place_goes_there_and_not_back_into_the_ring():
    s = asked(2)
    for page in range(LAST):
        s.explain(page)
        for _ in range(200):
            s.explain_step(NOTHING)
    s.explain(LAST)
    for i in range(60):                                       # a hand that is on its way out when the page begins
        s.explain_step(Controls((at(1, (0.62 + 0.012 * i, 0.52)),)))
    s.explain_step(Controls(lost=frozenset({1})))
    for _ in range(300):
        s.explain_step(NOTHING)
    assert np.abs(s.lesson["stage"].at - li.START).max() < 0.02


def test_the_note_says_what_was_done_to_the_lamps():
    """To the teacher in a sentence, and to the class in a few words at the edge of the wall. (All cases: the test further up.)"""
    q = li.Light(1).ask()                                     # nobody has touched anything: red is there, blue is not
    assert q.staged == "dời hai đèn, bật đèn xanh dương, tắt đèn xanh lá" and q.note == f"Để hỏi, máy đã đổi: {q.staged}"
    spots = li._apart(*li.HOME[[0, 2]])
    s = li.Light(1)
    s.stage = li.Stage([spots[0], (0.9, 0.9), spots[1]], (1, 0, 1))
    assert s.ask().note == ""
    s = li.Light(1)
    s.stage = li.Stage([spots[0], (0.9, 0.9), spots[1]], (0.5, 0, 1))
    assert s.ask().note == "Để hỏi, máy đã đổi: cả hai sáng hết mức"
    s = li.Light(1)
    s.stage = li.Stage([(0.9, 0.5)] * 3, (1, 0, 1))
    assert s.ask().staged == "dời hai đèn"


def test_the_column_shows_the_light_in_the_ring():
    """The big patch under the line is the display colour of the sum, and the percentages are its parts."""
    s = li.Light(1)
    s.ask()
    s.explain(0)
    for _ in range(60):                                       # on the way: the discs overlap a little
        s.explain_step(NOTHING)
    here = li.lights(li.GROUP, s.lesson["stage"].lamps())
    assert 0.02 < here[0] < 0.98
    f = Frame()
    s.draw_page(f, 0, 0.4)
    sums = [o for o in f.over if isinstance(o, Mesh) and np.ptp(o.xy[:, 0]) == pytest.approx(0.12, abs=1e-3)]
    want = 0.82 * here
    assert decode(255 * sums[0].rgba[0][:3]) == pytest.approx(want, abs=1e-6)
    percents = [o.text for o in f.over if isinstance(o, Text) and o.text.endswith("%")]
    assert percents[0] == f"{100 * here[0]:.0f}%"


def test_calm_and_few_change_no_number():
    snaps = []
    for look in (Look(), Look(amount=0.17, calm=True)):
        s = Session("light", 1, look)
        script = s.scene.rehearsal()
        while s.state != PREDICT:
            s.advance(script, 1 / 60, 0.0)
        snaps.append(s.question.snapshot)
        f = s.frame()
        assert len(f.art[1].xy) <= round(220 * look.amount)
    assert snaps[0] == snaps[1]


def test_the_trace_goes_through_the_whole_lesson():
    s, seen = Session("light", 1), []
    script = s.scene.rehearsal()
    assert 15 <= script.length <= 20
    while not script.over(s.time):
        s.advance(script, 1 / 30, 0.0)
        if (s.state, s.page) not in seen:
            if s.state == PREDICT:
                assert s.scene.met[li.RED, li.GREEN] > 0.4 and s.question.snapshot["pair"] == (li.RED, li.BLUE)
            seen.append((s.state, s.page))
            if s.state == EXPLAIN and s.page == 1:
                assert li.lights(li.GROUP, s.scene.lesson["stage"].lamps()) == pytest.approx([1, 0, 1])
    assert seen == [(EXPLORE, 0), (PREDICT, 0), (EXPLAIN, 0), (EXPLAIN, 1)]
    assert li.lights(li.GROUP, s.scene.lesson["stage"].lamps()) == pytest.approx([0, 0, 0], abs=1e-6)


# ------------------------------------------------ words
def test_every_word_can_be_written_and_has_room():
    words, shown = [], []
    for n in range(6):
        s = asked(n)
        s.resume()
        s.trial = n
        words += [s.title, s.invite, *(a.label for a in s.actions), *(s.act(k) for k in "adfaaaddddffffn")]
        f = Frame()
        s.draw(f)
        q = s.ask()
        words += [q.text, q.because, q.note, q.staged, *(o.text for o in q.options)]
        s.draw_question(f)
        for page in range(s.pages):
            words += [look_at(s, page, 1.0)[0], s.act("a")]
            s.draw_page(f, page, 2.0)
        shown += [o for o in f.over if isinstance(o, Text)]
        boxes = lesson.plates(q)
        assert all(b[0] - a[0] - a[2] > 0.02 for a, b in zip(boxes, boxes[1:])) and boxes[0][0] > 0.04
        assert len({o.text for o in q.options}) == 3
    words += [li.colour_name(np.array(c) / 5) for c in np.ndindex(6, 6, 6)]
    assert not {c for t in (*words, *(o.text for o in shown)) if t for c in text.missing(t)}
    assert min(o.cap for o in shown) >= 0.026
    for o in shown:
        wide = text.width(o.text, o.cap)
        x = o.at[0] - {"start": 0, "middle": wide / 2, "end": wide}[o.align]
        assert 0.04 < x and x + wide < ASPECT - 0.04 and o.at[1] < 0.96, o.text
    longest = max((li.colour_name(np.array(c) / 5) for c in np.ndindex(6, 6, 6)), key=lambda t: text.width(t, 1.0))
    assert 1.27 + 0.088 + text.width(longest, 0.030) < 1.71, longest                       # inside the plate of the column
    assert all(map(math.isfinite, np.ravel(s.facts()["lamps"])))
