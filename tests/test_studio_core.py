"""The studio around the scenes: input, time, the three states, keys, the panel, and that it leaves everything else alone."""
import ast
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from livewall.studio import engine, keys, lesson, panel, tours
from livewall.studio.clock import Steps
from livewall.studio.contract import ASPECT, CAMERA, MOUSE, SCRIPT, Body, Controls, Hand, Observation, Option, Question
from livewall.studio.engine import EXPLAIN, EXPLORE, PREDICT, Look, Session
from livewall.studio.hub import STALE, Hub
from livewall.studio.inputs.mouse import Mouse
from livewall.studio.inputs.script import Move, Script
from livewall.studio.pace import TIERS, Governor, Pace
from livewall.studio.reach import Reach, Setup
from livewall.studio.scenes import ORDER
from livewall.studio.scenes.base import DT
from livewall.studio.tracking import BRIDGE, Raw, Tracker

ROOT = Path(__file__).resolve().parents[1]
STUDIO = sorted((ROOT / "livewall" / "studio").rglob("*.py"))
LOW = Look(amount=0.17)


def told(seq, hands=(), at=0.0, valid=True, source=SCRIPT):
    return Observation(seq, at, at, source, tuple(hands), valid=valid)


# ------------------------------------------------ alone
def imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            yield node, [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            yield node, [a.name for a in node.names]


def test_the_studio_never_imports_the_referee_and_nothing_else_imports_the_studio():
    assert len(STUDIO) > 20
    for p in STUDIO:
        for _, names in imports(p):
            assert not any(n.startswith(("livewall.synth", "livewall.metrics", "livewall.bench", "livewall.feasibility"))
                           for n in names), p
    for p in (ROOT / "livewall").rglob("*.py"):
        if p in STUDIO or p.name in ("__main__.py", "feasibility.py"):
            continue
        assert not any("livewall.studio" in n for _, names in imports(p) for n in names), p


def test_what_only_the_studio_needs_is_imported_only_when_it_is_used():
    heavy = "mediapipe", "moderngl", "glfw"
    for p in STUDIO:
        top = {n for node, names in imports(p) if node.col_offset == 0 for n in names}
        if p.name not in ("render_gl.py", "window_gl.py"):
            assert not any(n.startswith(heavy) for n in top), p
    code = ("import sys, livewall.__main__ as m; m.build_parser(); "
            "print(sorted(n for n in sys.modules if n.split('.')[0] in ('cv2', 'mediapipe', 'moderngl', 'glfw', 'socket')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT).stdout
    assert out.strip() == "[]"


def test_a_whole_tour_opens_no_camera_no_socket_and_writes_no_file():
    """In its own process: anything that opens a device, a connection or a file for writing ends it."""
    code = """
import builtins, socket, sys
import cv2
def no(*a, **k): raise SystemExit(f"used: {a}")
cv2.VideoCapture = no
socket.socket.connect = socket.socket.bind = no
real = builtins.open
builtins.open = lambda f, mode="r", *a, **k: no(f, mode) if set(mode) & set("wax+") else real(f, mode, *a, **k)
from livewall.studio.engine import Session, Look
from livewall.studio.tours import Tour
s = Session("field", 1, Look(0.17)); t = Tour(s, ("field",), again=False)
while not t.over:
    s.advance(t.source(None), 1 / 30, 0.0); s.frame()
assert not {"mediapipe", "moderngl", "glfw"} & set(sys.modules)
print("alone", round(s.time))
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert out.stdout.strip() == "alone 20", out.stderr[-500:]


# ------------------------------------------------ time
def test_steps_are_the_same_at_every_frame_rate_and_a_stall_is_not_made_up_for():
    for fps in (24, 30, 60, 144):
        c = Steps(1 / 120)
        assert sum(c.due(1 / fps) for _ in range(fps * 3)) == pytest.approx(360, abs=1)
    c = Steps(1 / 120)
    assert c.due(60.0) == 12 and c.dropped == pytest.approx(59.9)
    c.paused = True
    assert c.due(5.0) == 0
    c.paused = False
    assert c.due(1 / 120) == 1                                # nothing was saved up


# ------------------------------------------------ hub
def test_a_slow_detector_is_not_a_silent_one():
    """Answers that take 0.11 s and come every 0.12 s are old when they come and older when the next one does. The hand is
    held through all of them, by one id; an answer about something long ago is not used."""
    hub, ids, seq = Hub(), set(), 0
    for i in range(240):
        now = i / 60
        if i % 7 == 6:
            seq += 1
            hub.take(Observation(seq, now - 0.11, now, CAMERA, (Hand(4, (0.5, 0.5)),)))
        c = hub.step(now, 1 / 60)
        if i > 6:
            assert len(c.hands) == 1 and not c.lost, i
            ids.add(c.hands[0].id)
    assert len(ids) == 1
    assert hub.take(Observation(seq + 1, now, now + 1.0, CAMERA, (Hand(4, (0.5, 0.5)),)))
    assert hub.step(now + 1.0, 1 / 60).hands == ()


def test_a_hand_that_was_lost_comes_back_as_another_one_also_if_its_source_does_not_say_so():
    hub = Hub()
    hub.take(told(1, (Hand(5, (0.5, 0.5)), Hand(6, (1.0, 0.5))), 0.0))
    first = hub.step(0.0, 0.01)
    assert {h.id for h in first.hands} == {5, 6}
    assert hub.step(0.3, 0.01).lost == {5, 6}
    hub.take(told(2, (Hand(5, (0.5, 0.5)), Hand(6, (1.0, 0.5))), 0.31))
    c = hub.step(0.31, 0.01)
    assert len(c.began) == 2 and not c.began & {5, 6} and {h.xy for h in c.hands} == {(0.5, 0.5), (1.0, 0.5)}
    hub.take(told(3, (Hand(6, (1.0, 0.5)),), 0.32))
    assert len(hub.step(0.32, 0.01).lost) == 1
    hub.take(told(4, (Hand(5, (0.5, 0.5)), Hand(6, (1.0, 0.5))), 0.33))
    again = hub.step(0.33, 0.01)
    assert len(again.began) == 1 and again.began.isdisjoint(c.began | {5, 6})


def test_a_hand_that_is_missing_in_one_picture_has_not_let_go():
    """Its pinch is over, and that is no release. Only one that was seen from the pinch to the open hand is one."""
    hub = Hub()
    for seq, pinch, seen, breaks, event in ((1, False, True, 0, ""), (2, True, True, 0, "pressed"), (3, False, False, 1, "broken"), (4, False, True, 1, ""),
                                            (5, True, True, 1, "pressed"), (6, False, True, 1, "released"), (7, True, True, 1, "pressed"),
                                            (8, False, True, 2, "broken"), (9, True, True, 2, "pressed"), (10, True, True, 3, "broken pressed")):
        hub.take(told(seq, (Hand(1, (0.5, 0.5), pinch=pinch, seen=seen, breaks=breaks),), seq / 30))
        c = hub.step(seq / 30, 1 / 30)
        assert " ".join(k for k in ("broken", "pressed", "released") if getattr(c, k)) == event, seq
        assert not c.lost and c.hands[0].id == 1


def test_an_old_answer_is_refused_and_a_silent_source_is_dropped_in_a_quarter_of_a_second():
    hub, h = Hub(), Hand(1, (0.5, 0.5))
    assert hub.take(told(2, [h], 1.0)) and not hub.take(told(1, [], 1.1)) and not hub.take(told(3, [], 0.9))
    assert hub.step(1.0, 1 / 120).began == {1}
    assert hub.step(1.0 + STALE - 0.01, 1 / 120).hands
    c = hub.step(1.0 + STALE + 0.01, 1 / 120)
    assert not c.hands and c.lost == {1} and not c.released


@pytest.mark.parametrize("fps", [30, 60, 144])
def test_the_hand_of_a_silent_source_is_gone_after_a_quarter_of_a_second_in_the_picture_too(fps):
    """Whenever its last answer came between two pictures."""
    for late in np.linspace(0, 1 / fps, 7):
        hub, now = Hub(), 1.0 + late
        hub.take(told(1, [Hand(1, (0.5, 0.5))], 1.0))
        while hub.step(now, 1 / fps).hands:
            now += 1 / fps
        assert now - 1.0 <= 0.25


@pytest.mark.parametrize("bad", [Hand(1, (math.nan, 0.5)), Hand(1, (0.5, 0.5), tip=(0.5, math.inf)), Hand(1, (0.5, 0.5), v=(math.nan, 0))])
def test_a_place_that_is_no_number_never_reaches_a_scene(bad):
    hub = Hub()
    hub.take(Observation(1, 0.0, 0.0, CAMERA, (Hand(1, (0.5, 0.5)),)))
    assert hub.step(0.0, DT).hands
    hub.take(Observation(2, 0.01, 0.01, CAMERA, (bad,)))
    assert not hub.step(0.01, DT).hands and not hub.seen.valid and hub.seen.reason
    hub.take(Observation(3, 0.02, 0.02, CAMERA, body=Body({"nose": (math.nan, 0.1)})))
    assert hub.step(0.02, DT).body is None


def test_looked_and_saw_nobody_is_not_the_same_as_could_not_look():
    hub = Hub()
    hub.take(told(1, [Hand(1, (0.5, 0.5), pinch=True)], 0.0))
    hub.step(0.0, 1 / 120)
    hub.take(told(2, [], 0.01))
    assert hub.fresh(0.02) and hub.step(0.02, 1 / 120).lost == {1}
    hub.take(told(3, [], 0.03, valid=False))
    assert not hub.fresh(0.03) and hub.ledger.totals(SCRIPT)["rejected"] == 1


def test_a_hand_that_comes_back_pinched_has_not_clicked_and_a_lost_one_has_not_let_go():
    hub, seen = Hub(), []
    for i, hands in enumerate([[Hand(1, (0.5, 0.5))], [Hand(1, (0.5, 0.5), pinch=True)], [], [Hand(2, (0.5, 0.5), pinch=True)],
                               [Hand(2, (0.5, 0.5))]]):
        hub.take(told(i + 1, hands, i / 30))
        seen.append(hub.step(i / 30, 1 / 120))
    assert [sorted(c.pressed) for c in seen] == [[], [1], [], [], []]
    assert [sorted(c.released) for c in seen] == [[], [], [], [], [2]]
    assert [sorted(c.lost) for c in seen] == [[], [], [1], [], []]
    assert [sorted(c.began) for c in seen] == [[1], [], [], [2], []]


def test_a_pinned_hand_stays_and_leaves_room_for_one_more():
    hub = Hub()
    hub.take(told(1, [Hand(1, (0.4, 0.5), (1.0, 0.0))], 0.0))
    hub.step(0.0, 1 / 120)
    assert hub.pin() is not None
    hub.take(told(2, [Hand(1, (1.2, 0.5)), Hand(2, (1.0, 0.9))], 0.1))
    c = hub.step(0.1, 1 / 120)
    assert sorted(h.xy for h in c.hands) == [(0.4, 0.5), (1.2, 0.5)] and [h.v for h in c.hands if h.pinned] == [(0.0, 0.0)]
    late = hub.step(9.0, 1 / 120)
    assert [h.pinned for h in late.hands] == [True]           # the operator put it there, no camera has to see it
    assert hub.unpin() and not hub.step(9.1, 1 / 120).hands


def test_the_other_hand_has_room_beside_a_pin_and_the_pinning_one_does_not_count_twice():
    hub, a, b = Hub(), Hand(1, (0.4, 0.5)), Hand(2, (1.3, 0.5))
    hub.take(told(1, (a, b), 0.0))
    hub.step(0.0, 0.01)
    pin = hub.pin()
    assert {h.xy for h in hub.step(0.01, 0.01).hands} == {(0.4, 0.5), (1.3, 0.5)}
    hub.take(told(2, (a,), 0.02))
    assert [h.id for h in hub.step(0.02, 0.01).hands] == [pin], "one source in one place"
    hub.take(told(3, (replace(a, xy=(0.6, 0.5)),), 0.03))
    assert {h.xy for h in hub.step(0.03, 0.01).hands} == {(0.4, 0.5), (0.6, 0.5)}, "it moved away: a hand like any other"
    hub.take(told(4, (replace(a, xy=(0.6, 0.5)), b), 0.04))
    assert (1.3, 0.5) not in {h.xy for h in hub.step(0.04, 0.01).hands}, "who came first goes on"


def test_a_hand_that_comes_back_on_top_of_its_own_pin_is_not_a_second_source():
    """The detector lost it for a moment, or the pointer left the window: it has another id then."""
    hub = Hub()
    hub.take(told(1, (Hand(1, (0.4, 0.5)),), 0.0))
    hub.step(0.0, 0.01)
    pin = hub.pin()
    hub.take(told(2, (), 0.02))
    hub.step(0.02, 0.01)
    for seq, name in ((3, 1), (4, 7)):                         # the source calls it the same, or something else
        hub.take(told(seq, (Hand(name, (0.41, 0.5)),), seq / 50))
        assert [h.id for h in hub.step(seq / 50, 0.01).hands] == [pin], "one source in one place"
    hub.take(told(5, (Hand(7, (0.6, 0.5)),), 0.1))
    assert {h.xy for h in hub.step(0.1, 0.01).hands} == {(0.4, 0.5), (0.6, 0.5)}


def test_a_hand_that_was_away_from_its_pin_and_is_pinned_again_is_beside_the_new_one():
    """What counts is where it was pinned last. And what an operator has put there is in no doubt, whatever the camera said of the hand."""
    hub, a = Hub(), Hand(1, (0.4, 0.5), sure=False)
    hub.take(told(1, (a,), 0.0))
    hub.step(0.0, 0.01)
    first = hub.pin()
    assert hub.pins[first].sure and not hub.hands[1].sure
    hub.take(told(2, (replace(a, xy=(0.42, 0.5)),), 0.02))    # still on it
    assert [h.id for h in hub.step(0.02, 0.01).hands] == [first]
    assert hub.unpin()
    assert [h.id for h in hub.step(0.03, 0.01).hands] == [1], "the pin is gone: the hand that lay on it counts again"
    hub.take(told(3, (replace(a, xy=(0.8, 0.5)),), 0.04))
    hub.step(0.04, 0.01)
    second = hub.pin()
    hub.take(told(4, (replace(a, xy=(0.82, 0.5)),), 0.06))
    assert [h.id for h in hub.step(0.06, 0.01).hands] == [second], "one source in one place"


def test_a_camera_hand_glides_and_a_mouse_hand_is_where_the_mouse_is():
    for source, there in ((CAMERA, False), (MOUSE, True)):
        hub = Hub()
        hub.take(told(1, [Hand(1, (0.5, 0.5))], 0.0, source=source))
        hub.step(0.0, 1 / 120)
        hub.take(told(2, [Hand(1, (0.6, 0.5))], 0.033, source=source))
        x = hub.step(0.034, 1 / 120).hands[0].xy[0]
        assert (x == 0.6) is there and 0.5 < x <= 0.6
        for i in range(12):
            x = hub.step(0.035 + i / 120, 1 / 120).hands[0].xy[0]
        assert x == pytest.approx(0.6, abs=0.002)


# ------------------------------------------------ which hand is which
def follow(track, pictures, dt=1 / 30):
    return [t.update(raw, i * dt) for t in [track] for i, raw in enumerate(pictures)]


def test_hands_that_cross_keep_their_names_although_the_detector_mixes_up_left_and_right():
    n = 40
    pictures = [[Raw((0.4 + 1.0 * i / n, 0.45), side="left"), Raw((1.4 - 1.0 * i / n, 0.55), side="right")] for i in range(n)]
    for i in range(18, 23):
        a, b = pictures[i]
        pictures[i] = [replace(b, side="left"), replace(a, side="right")]
    last = follow(Tracker(), pictures)[-1]
    assert [h.id for h in last] == [1, 2]
    assert last[0].xy[0] > 1.2 and last[1].xy[0] < 0.6


def test_a_short_gap_is_held_without_moving_and_a_long_one_is_a_new_hand():
    t = Tracker()
    for i in range(10):
        t.update([Raw((0.5 + 0.02 * i, 0.5), gap=0.1 if i else 0.8)], i / 30)
    assert t.hands()[0].pinch
    held = t.update([], 10 / 30)[0]
    assert held.id == 1 and not held.seen and not held.pinch and held.v == (0, 0)
    assert held.xy == t.update([], 11 / 30)[0].xy
    assert t.update([Raw((0.72, 0.5))], 12 / 30)[0].id == 1
    assert t.update([], 12 / 30 + BRIDGE + 0.05) == ()
    assert t.update([Raw((0.72, 0.5))], 1.0)[0].id == 2


def test_a_slow_detector_does_not_make_a_new_hand_of_every_answer():
    t = Tracker()
    ids = {t.update([Raw((0.4 + 0.05 * i, 0.5))], i * 0.18)[0].id for i in range(12)}
    assert ids == {1}
    assert t.update([Raw((1.0, 0.5))], 11 * 0.18 + 1.0)[0].id == 2                                # after a second without a look


def test_impossible_jumps_far_people_doubles_and_a_third_hand_are_not_followed():
    t = Tracker()
    t.update([Raw((0.3, 0.5)), Raw((0.31, 0.5), score=0.6)], 0.0)
    assert len(t.hands()) == 1
    ids = [h.id for h in t.update([Raw((1.6, 0.9))], 1 / 30)]
    assert ids == [1, 2] and not t.hands()[0].seen             # nobody is that fast: another hand
    t.update([Raw((0.3, 0.5)), Raw((1.6, 0.9)), Raw((0.9, 0.2), size=0.4), Raw((0.9, 0.7), size=0.01)], 2 / 30)
    assert [h.id for h in t.hands()] == [1, 2]
    before = t.hands()
    assert t.update([Raw((0.9, 0.9))], 1 / 30) == before       # an answer that comes late


def test_pinch_has_two_thresholds_and_needs_a_moment():
    t, seen = Tracker(), []
    gaps = [0.8, 0.2, 0.8, 0.2, 0.2, 0.2, 0.40, 0.40, 0.40, 0.40, 0.5, 0.5, 0.5, 0.5, 0.5]
    for i, g in enumerate(gaps):
        seen.append(t.update([Raw((0.5, 0.5), gap=g)], i / 30)[0].pinch)
    assert not any(seen[:5]) and all(seen[5:12]) and not seen[-1]


def test_a_still_hand_is_quiet_and_a_fast_one_is_not_late():
    rng, t = np.random.default_rng(1), Tracker()
    still = [t.update([Raw(tuple(rng.normal((0.8, 0.5), 0.003)))], i / 30)[0].xy for i in range(120)]
    assert np.std(np.array(still[30:]), 0).max() < 0.0021
    t = Tracker()
    fast = [t.update([Raw((0.1 + 1.5 * i / 30, 0.5))], i / 30)[0].xy[0] for i in range(30)]
    assert 0.1 + 1.5 * 29 / 30 - fast[-1] < 0.05               # one picture at 1.5 heights a second is 0.05


# ------------------------------------------------ reach
def test_the_part_of_the_picture_keeps_the_shape_of_the_wall_and_its_edge_is_soft():
    r = Reach(0.5, 0.5, 0.25, 4 / 3)
    x0, y0 = r(0.5, 0.5)
    assert (x0, y0) == pytest.approx((ASPECT / 2, 0.5))
    right, down = r(0.5 + 0.03, 0.5)[0] - x0, r(0.5, 0.5 + 0.04)[1] - y0
    assert right == pytest.approx(down, rel=1e-6)              # 0.03 of the width is 0.04 of the height at 4:3
    for u, v in ((-3, 0.5), (4, 0.5), (0.5, -3), (0.5, 4)):
        x, y = r(u, v)
        assert 0 <= x <= ASPECT and 0 <= y <= 1
    way = [r(u, 0.5)[0] for u in np.linspace(0, 1, 400)]
    assert (np.diff(way) >= 0).all()


def test_setup_fits_the_wall_to_a_seated_person_and_says_what_is_missing():
    s = Setup(16 / 9)
    assert s.missing() == ("trái", "phải", "cao", "thấp") and s.result() == Reach(shape=16 / 9)
    for a in np.linspace(0, 6 * math.pi, 300):
        s.take(0.6 + 0.13 * math.cos(a), 0.7 + 0.16 * math.sin(a))
    s.step(7.0)
    assert s.missing() == () and s.done()
    r = s.result()
    corners = [r(0.6 + sx * 0.125, 0.7 + sy * 0.155) for sx in (-1, 1) for sy in (-1, 1)]
    assert min(c[0] for c in corners) < 0.12 and max(c[0] for c in corners) > ASPECT - 0.12
    assert min(c[1] for c in corners) < 0.10 and max(c[1] for c in corners) > 0.90
    s.redo()
    for i in range(60):
        s.take(0.5 + 0.2 * math.sin(i / 5), 0.5)
    assert s.missing() == ("cao", "thấp") and not s.done()
    s.step(20.0)
    assert s.done() and s.result().half >= 0.1                 # it always ends
    s.mirror()
    assert s.result().x == pytest.approx(0.5, abs=0.02)
    s.redo()
    for u in np.linspace(0.6, 0.9, 40):
        s.take(u, 0.5)
    s.mirror()
    assert s.result().x == pytest.approx(0.25, abs=0.01)
    narrow = Setup(4 / 3)
    for a in np.linspace(0, 6 * math.pi, 300):
        narrow.take(0.5 + 0.13 * math.cos(a), 0.5 + 0.13 * math.sin(a))
    r = narrow.result()
    assert r.shape == 4 / 3 and r(0.5 + 0.12, 0.5)[0] > ASPECT - 0.12


# ------------------------------------------------ the mouse
def test_the_mouse_is_a_hand_that_stays_when_the_pointer_goes_to_a_button():
    m = Mouse()
    assert m.poll(0.0).hands == () and m.poll(0.0).valid
    m.move((0.5, 0.5))
    m.poll(0.0)
    m.move((0.6, 0.5))
    h = m.poll(0.1).hands[0]
    assert h.xy == (0.6, 0.5) and h.v[0] > 0 and not h.pinch
    m.move((2.2, 0.5))                                         # beside the picture
    m.button(True)
    assert m.poll(0.2).hands[0].xy == (0.6, 0.5) and m.poll(0.2).hands[0].pinch
    m.leave()
    assert m.poll(0.3).hands == ()
    m.move((0.1, 0.1))
    again = m.poll(0.4).hands[0]
    assert again.id != h.id and again.v == (0.0, 0.0) and not again.pinch


# ------------------------------------------------ the three states
def session(key="field", **k):
    return Session(key, 2, LOW, **k)


def run(s, source, seconds, fps=60):
    for _ in range(round(seconds * fps)):
        s.advance(source, 1 / fps, 0.0)


def test_the_answer_is_registered_before_the_explanation_and_only_the_teacher_can_skip_it():
    s = session()
    s.do("skip")
    assert s.state == EXPLORE
    s.do("next")
    assert s.state == PREDICT
    s.do("next")
    assert s.state == PREDICT and "chưa chọn" in s.said
    s.do("choose:2")
    s.do("next")
    assert s.state == EXPLAIN and s.answer.choice == 2 and not s.answer.skipped
    for _ in range(s.scene.pages - 1):
        s.do("next")
    assert s.page == s.scene.pages - 1
    s.do("next")
    assert s.state == EXPLORE and s.question is None
    s.do("next")
    s.do("skip")
    assert s.state == EXPLAIN and s.answer.skipped


def test_the_scene_stands_still_while_the_class_thinks():
    s = session()
    run(s, Script([Move(0, 60, ((0.5, 0.5),))]), 1.0)
    s.do("next")
    other = Script([Move(0, 60, ((1.0, 0.3),))])
    run(s, other, 1.6)                                         # there was one hand: the lights go over to two sources first
    x = s.scene.x.copy()
    run(s, other, 1.0)
    assert np.array_equal(x, s.scene.x)


def test_a_choice_needs_a_rest_or_a_click_and_a_hand_that_passes_chooses_nothing():
    s = session()
    s.do("next")
    x, y, w, h = lesson.plates(s.question)[2]
    middle = x + w / 2, y + h / 2
    run(s, Script([]), 0.1)
    s.hub.new_source()
    run(s, Script([Move(0, 0.5, (middle,))], begin=s.time), 0.7)
    assert s.answer is None
    s.hub.new_source()
    run(s, Script([Move(0, 3, (middle,))], begin=s.time), lesson.DWELL + 0.2)
    assert s.answer.choice == 2
    s.do("reset")
    s.do("next")
    s.hub.new_source()
    run(s, Script([Move(0, 3, (middle,), ((0.2, 0.4),))], begin=s.time), 0.4)
    assert s.answer.choice == 2                                # a pinch is a click


def test_a_hand_that_lay_there_when_the_question_came_has_not_chosen():
    s = session()
    s.do("next")
    x, y, w, h = lesson.plates(s.question)[2]
    s.do("reset")
    middle = x + w / 2, y + h / 2
    hand = Script([Move(0, 4, (middle,)), Move(4, 5, (middle, (0.2, 0.4))), Move(5, 9, ((0.2, 0.4), middle, middle))], begin=s.time)
    run(s, hand, 0.5)
    s.do("next")
    run(s, hand, 3.0)
    assert s.answer is None and s.over is None and s.rest == 0
    run(s, hand, 5.4)
    assert s.answer.choice == 2, "it went away and came back"
    s.do("reset")
    s.hub.new_source()
    click = Script([Move(0, 9, (middle,), ((1.0, 2.0),))], begin=s.time)
    run(s, click, 0.5)
    s.do("next")
    run(s, click, 1.0)
    assert s.answer.choice == 2, "or it clicked"


@pytest.mark.parametrize("fps", [10, 30, 60])
def test_a_hand_that_slides_from_the_choice_it_lay_on_to_another_one_means_that(fps):
    """The plates reach further than they look, so there is next to no room between them."""
    s = session()
    s.do("next")
    middle = [(x + w / 2, y + h / 2) for x, y, w, h in lesson.plates(s.question)]
    for first, then in ((0, 1), (0, 2), (2, 1), (1, 0)):
        s.do("reset")
        s.hub.new_source()
        hand = Script([Move(0.0, 1.0, (middle[first],) * 2), Move(1.0, 1.0 + 0.2, (middle[first], middle[then])), Move(1.2, 9.0, (middle[then],) * 2)],
                      begin=s.time)
        seen, step = {}, s.hub.step
        s.hub.step = lambda now, dt: one_name(step(now, dt), seen)
        run(s, hand, 0.4, fps)
        s.do("next")
        run(s, hand, 2.4, fps)
        s.hub.step = step
        assert s.answer and s.answer.choice == then, (first, then)


def one_name(c, seen):
    """The same hand all the time, as a camera has it: a Script calls every Move another hand."""
    return Controls(tuple(replace(h, id=1) for h in c.hands[:1]), frozenset(), frozenset())


def test_a_hand_that_is_lost_for_a_moment_lay_there_all_the_time():
    s = session()
    s.do("next")
    plates = [(x + w / 2, y + h / 2) for x, y, w, h in lesson.plates(s.question)]
    s.do("reset")
    hands = ()
    s.hub.step = lambda now, dt: Controls(hands)

    def rest(seconds, *now):
        nonlocal hands
        hands = now
        for _ in range(round(seconds / DT)):
            s._step(0.0)
    lies, again, other = (Hand(i, plates[0], tip=plates[0]) for i in (1, 2, 3))
    for before in ((), (lies,)):                               # not seen, or seen, at the moment of the question
        s.do("reset")
        rest(0.1, lies)
        rest(0.01, *before)
        s.do("next")
        rest(0.3, *before)
        rest(0.3)
        rest(3.0, again)
        assert s.answer is None, before
        rest(0.2, again, replace(other, xy=(0.2, 0.4), tip=(0.2, 0.4)))
        rest(1.2, again, other)
        assert s.answer.choice == 0, "one that comes from elsewhere means it"
    s.do("reset")
    rest(0.1, lies)
    s.do("next")
    rest(0.2, lies)
    rest(0.7)
    rest(1.2, again)
    assert s.answer.choice == 0, "nobody was there for a while: this is a new hand"


def test_a_place_can_be_the_answer():
    s = session()
    s.question = Question("Ở đâu?", place=(0.5, 0.5))
    s.state = PREDICT
    run(s, Script([Move(0, 9, ((0.7, 0.6),))], begin=s.time), 1.0)
    assert s.answer is None
    s.hub.new_source()
    run(s, Script([Move(0, 9, ((0.7, 0.6),))], begin=s.time), 1.5)
    assert s.answer.place == pytest.approx((0.7, 0.6))


def test_pause_saves_up_no_time_and_no_hand():
    s = session()
    script = Script([Move(0, 60, ((0.5, 0.5),))])
    run(s, script, 1.0)
    s.do("pause")
    t = s.time
    run(s, script, 2.0)
    assert s.time == t
    s.do("next")
    assert s.state == EXPLORE and "Space" in s.said
    s.do("pause")
    run(s, script, 1 / 60)
    assert s.time - t < 0.03 and s.last_controls.hands


def test_black_is_latched_over_scenes_resets_and_states_until_it_is_released():
    s = session()
    s.do("black")
    for what in ("next", "skip", "reset", "scene:field", "pause", "pause"):
        s.do(what)
        f = s.frame()
        assert f.dark and not f.art and not f.over
    s.do("black")
    assert s.frame().art


def test_another_scene_begins_without_the_old_hands_pins_and_pinches():
    s = session()
    run(s, Script([Move(0, 60, ((0.5, 0.5),), ((0, 60),))]), 0.5)
    s.do("pin")
    assert s.hub.pins
    s.do("scene:field")
    assert not s.hub.pins and not s.hub.hands and s.scene.sources == {} and s.state == EXPLORE


# ------------------------------------------------ the tour
def test_the_tour_plays_every_scene_and_goes_round():
    order, s = ORDER, Session(ORDER[0], 1, LOW)
    t, seen = tours.Tour(s, order), []
    for _ in range(30 * 25 * (len(order) + 1)):
        s.advance(t.source(None), 1 / 30, 0.0)
        if not seen or seen[-1][0] != s.key or s.time - seen[-1][1] > 21:
            seen.append((s.key, s.time))
        if len(seen) > len(order):
            break
    assert [k for k, _ in seen[:len(order)]] == list(order) and seen[len(order)][0] == order[0]


def test_every_rehearsal_is_a_lesson_of_15_to_20_seconds():
    for key in ORDER:
        script = Session(key, 1, LOW).scene.rehearsal()
        said = [c for _, c in script.waiting]
        assert 15 <= script.length <= 20 and said.count("next") >= 3 and any(c.startswith("choose") for c in said), key


# ------------------------------------------------ keys, panel
def test_every_key_has_a_button_with_the_same_command():
    v = panel.View(**look())
    seen = set()
    for change in ({}, {"state": PREDICT, "options": ("a", "b")}, {"camera": True, "good": False, "trouble": "x", "retry": "Thử lại camera"}, {"camera": True, "reach": True},
                   {"playing": True, "source": "Chuyển động mẫu"}, {"lost_wall": True}, {"setup": "vươn tay"}):
        _, buttons = panel.draw(panel.layout(1240, 680), replace(v, **change))
        seen |= {r[4] for r in buttons.rects}
    assert set(keys.KEYS.values()) - {"play"} <= seen | {"help"}


def look(**k):
    return {**dict(scene="field", state=EXPLORE, page=0, pages=4, answered=False, options=(), chosen=None,
                   actions=Session("field", 1, LOW).scene.actions, paused=False, black=False, calm=False, pinned=False, pinch=False,
                   mirror=True, playing=False, source="Chuột", good=True, status="đang ở trên hình", trouble="", camera=False, retry="", reach=False,
                   said="", pace="", wall="", lost_wall=False, setup="", guide=None, guide_box=None, help=False, over=None), **k}


@pytest.mark.parametrize("size", [(1240, 680), (1000, 600), (1900, 1000)])
def test_buttons_do_not_cover_each_other_or_leave_the_window(size):
    boxes = panel.layout(*size)
    _, buttons = panel.draw(boxes, panel.View(**look(state=PREDICT, options=("Về nguồn bên trái", "Vẫn đứng yên", "Phải"),
                                                     camera=True, good=False, trouble="Mất camera", lost_wall=True, playing=True,
                                                     retry="Thử lại camera", reach=True, guide=np.zeros((180, 240, 3), np.uint8))))
    art = boxes.art
    assert art[2] / art[3] == pytest.approx(16 / 9, rel=0.01)
    rects = [r[:4] for r in buttons.rects]
    for i, (x, y, w, h) in enumerate(rects):
        assert x >= 0 and y >= 0 and x + w <= size[0] and y + h <= size[1]
        for X, Y, W, H in (*rects[:i], art):
            assert x + w <= X or X + W <= x or y + h <= Y or Y + H <= y


@pytest.mark.parametrize("size", [(1240, 680), (1000, 600)])
def test_the_button_for_a_dark_wall_is_there_in_every_scene_and_state(size):
    boxes = panel.layout(*size)
    for key in ORDER:
        s = Session(key, 1, LOW)
        source = s.scene.rehearsal()
        for state in (EXPLORE, PREDICT, EXPLAIN):
            for _ in range(30 * 20):
                if s.state == state:
                    break
                s.advance(source, 1 / 30, 0.0)
            assert s.state == state, key
            _, buttons = panel.draw(boxes, panel.View(**look(scene=key, state=state, options=tuple(o.text for o in s.question.options) if s.question
                                                             else (), pages=s.scene.pages, actions=s.scene.actions)))
            rects = [r[:4] for r in buttons.rects]
            assert {f"act:{a.key}" for a in s.scene.actions} | {"black", "quit"} <= {r[4] for r in buttons.rects}
            for i, (x, y, w, h) in enumerate(rects):
                assert x >= 0 and y >= 0 and x + w <= size[0] and y + h <= size[1] and h >= 15, (key, state, buttons.rects[i])
                assert all(x + w <= X or X + W <= x or y + h <= Y or Y + H <= y for X, Y, W, H in rects[:i]), (key, state, buttons.rects[i])


def test_no_scene_takes_a_key_that_is_taken():
    for key in ORDER:
        own = [a.key for a in Session(key, 1, LOW).scene.actions]
        assert len(own) == len(set(own)) and not set(own) & keys.TAKEN, key


# ------------------------------------------------ how fast
def test_pace_tells_a_stall_from_a_steady_slowness_and_leaves_out_a_pause():
    p, t = Pace(), 0.0
    for i in range(200):
        t += 0.016 if i != 100 else 0.2
        p.picture(t, 0.005)
    n = p.numbers()
    assert n["p50"] == pytest.approx(16, abs=0.1) and n["p95"] < 17 and n["worst"] == pytest.approx(200) and n["late"] == 1
    assert n["delay p95"] is None
    p.rest()
    p.picture(t + 60, 0.005)
    assert p.numbers()["worst"] == pytest.approx(200)


def test_quality_goes_down_when_it_must_and_not_up_and_down():
    g = Governor()
    assert not any(g.picture(1 / 60) for _ in range(600)) and g.tier == 0
    changes = [i for i in range(400) if g.picture(0.045)]
    assert g.tier == len(TIERS) - 1 and changes[0] < 100
    ups = [i for i in range(20000) if g.picture(1 / 60)]
    assert len(ups) == 2 and ups[0] > 300
    assert not Governor(1, fixed=True).picture(0.1)
    assert not any(Governor().picture(3.0) for _ in range(200))                                   # a dragged window


@pytest.mark.parametrize("hertz", [24, 30, 50, 60, 144])
def test_a_slow_screen_is_not_a_slow_computer(hertz):
    g = Governor(hertz=hertz)
    assert not any(g.picture(1 / hertz * (1 + 0.1 * (i % 3 - 1))) for i in range(1200)) and g.tier == 0
    assert any(g.picture(2 / min(hertz, 60)) for i in range(120)) and g.tier == 1, "every second picture is late"


def test_every_tier_has_enough_lights_for_the_lesson():
    assert [t.amount for t in TIERS] == sorted((t.amount for t in TIERS), reverse=True) and TIERS[-1].amount >= 0.17


def test_the_plates_of_a_question_fit_on_the_wall():
    q = Question("?", tuple(Option(t, (0.5, 0.5)) for t in ("Về nguồn bên trái", "Vẫn đứng yên", "Về nguồn bên phải")))
    boxes = lesson.plates(q)
    assert boxes[0][0] >= 0.03 and boxes[-1][0] + boxes[-1][2] <= ASPECT - 0.03
    assert all(a[0] + a[2] < b[0] for a, b in zip(boxes, boxes[1:]))
    assert all(y + h <= 0.97 for _, y, _, h in boxes)


def test_states_have_vietnamese_names():
    assert list(engine.STATE_VI.values()) == ["Khám phá", "Dự đoán", "Giải thích"]


# ------------------------------------------------ what the independent check of the first version found
def test_a_choice_made_by_the_teacher_is_not_changed_back_by_a_hand_that_lies_there():
    from livewall.studio import lesson
    s = Session("field", 1, Look(0.17))
    s.do("next")
    plates = [(x + w / 2, y + h / 2) for x, y, w, h in lesson.plates(s.question)]
    s.hub.step = lambda now, dt: Controls((Hand(1, plates[at], tip=plates[at]),) if at is not None else ())
    at = None

    def rest(seconds):
        for _ in range(round(seconds / DT)):
            s._step(0.0)
    rest(0.1)
    at = 0
    rest(1.2)
    assert s.answer.choice == 0
    s.do("choose:2")
    rest(3.0)
    assert s.answer.choice == 2, "the hand has not moved: nobody has chosen anew"
    at = 1
    rest(1.2)
    assert s.answer.choice == 1, "a hand that goes to another choice and rests there means it"
    at, s.away = 0, True
    rest(3.0)
    assert s.answer.choice == 1 and s.over is None, "a pointer beside the picture has only crossed the choice"


def test_less_motion_is_less_motion():
    """In what a scene moves by itself and in how it answers a hand."""
    def speed(calm, hands):
        s = Session("field", 2, Look(0.17, calm=calm))
        s.hub.step = lambda now, dt: Controls(hands)
        out = []
        for i in range(360):
            s._step(0.0)
            out.append(s.scene.facts()["speed"])
        return np.mean(out[120:])
    for hands in ((), (Hand(1, (0.6, 0.5)),), (Hand(1, (0.6, 0.5)), Hand(2, (1.2, 0.5)))):
        assert speed(True, hands) < 0.7 * speed(False, hands), hands


def test_a_message_belongs_to_the_question_it_was_about():
    s = Session("field", 1, Look(0.17))
    s.do("next")
    s.do("next")
    assert "Lớp chưa chọn" in s.said
    s.do("reset")
    assert s.said == ""


def test_the_quality_goes_down_soon_even_with_two_pictures_a_second_and_never_in_a_frozen_picture():
    g = Governor()
    for _ in range(12):
        g.picture(0.5)
    assert g.tier == 1, "6 s, not 45"
    g = Governor()
    for i in range(40):
        g.picture(9.0 if i % 10 == 0 else 1 / 60)
    assert g.tier == 0, "somebody drags the window"


def test_a_number_is_not_parted_from_its_word():
    said = "Trong 2 giây: 21 con thấy bàn tay, 160 con đổi hướng. Không con nào dẫn đầu."
    for room in np.arange(0.5, 1.6, 0.05):
        rows = lesson.wrap(said, 0.034, room)
        assert " ".join(rows) == said and not any(row[-1].isdigit() for row in rows), rows
