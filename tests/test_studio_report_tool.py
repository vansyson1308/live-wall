"""tools/studio_report.py: its short parts, and the long one without a window."""
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from livewall.studio import record
from livewall.studio.contract import CAMERA
from livewall.studio.pace import TIERS, Run
from livewall.studio.render_cpu import CPU

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("studio_report", ROOT / "tools" / "studio_report.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run(tool, monkeypatch, out, *words) -> dict:
    monkeypatch.setattr(sys, "argv", ["studio_report.py", *words, "--out", str(out)])
    assert tool.main() == 0
    file, = out.glob(f"{words[0]}-*.json")
    return json.loads(file.read_text(encoding="utf-8"))


def test_an_answer_to_a_hand_and_a_silent_source(tool, monkeypatch, tmp_path):
    d = run(tool, monkeypatch, tmp_path, "response", "--scene", "field", "--times", "1")
    said, = d["scenes"]["field"]
    assert said["picture"] in (1, 2) and said["distance"] < 0.1 and "scene time" in d["clock"]
    assert d["command"].startswith("tools/studio_report.py response --scene field") and d["machine"]["packages"]["numpy"] and len(d["revision"]["code"]) == 64
    d = run(tool, monkeypatch, tmp_path, "silence", "--scene", "field")
    for name, row in d["result"].items():
        limit = 210 if " 50 ms" in name else 100               # 250 ms after the picture, and its answer came 150 after it
        assert len(row["ms"]) == 1 and limit - 1 <= row["most"] < 2000 and row["oldest at first use"] <= 250


def test_a_computer_that_never_has_a_hand_is_said_and_stops_nothing(tool, monkeypatch, tmp_path):
    """Every answer comes 300 ms after its picture, as when many programs run at once: older than a hand may be."""
    held = tool.Held
    monkeypatch.setattr(tool, "Held", lambda late: held(0.3))
    monkeypatch.setattr(tool, "PATIENCE", 1.2)
    d = run(tool, monkeypatch, tmp_path, "silence", "--scene", "light")
    assert all(n["ms"] == [] and n["most"] is None and "too slow" in n["not measured"]["light"] for n in d["result"].values())


def test_attempts_are_counted_and_what_was_called_off(tool, monkeypatch, tmp_path):
    d = run(tool, monkeypatch, tmp_path, "commits", "--times", "6")["result"]
    for key in ("orbits", "garden"):
        n = {kind: d[f"{key}: {kind}"] for kind in (*tool.GOOD, *tool.BAD)}
        assert all(r["attempts"] == 6 and r["false"] == 0 for r in n.values()), n
        assert (n["clear"]["done"], n["clear"]["called off"]) == (6, 0)
        assert n["a hand that is missing in 15 % of the pictures"]["called off"] >= 3
        assert n["gone for good while pinched"]["called off"] >= 4 and n["another hand is found in its place"]["called off"] >= 4
        for kind in ("it comes in pinched, and opens", "never quite closed"):
            assert n[kind]["called off"] == 0, "nothing was told, so nothing was called off"


def test_a_scene_again_and_again(tool, monkeypatch, tmp_path):
    before = tool.memory()                                    # the tests before this one leave some GB
    d = run(tool, monkeypatch, tmp_path, "cycles", "--scene", "light", "--times", "2")
    row = d["scenes"]["light"]
    assert d["clock"].startswith("ACCELERATED") and row["times"] == 2 and 10 < row["MB at the end"] <= row["most MB"] < before + 500
    assert row["handles"][0] == row["handles"][1] > 0 and row["threads"] >= 1


class Nowhere:
    """Windows that show nothing."""
    name, wall, wall_box, lost_wall, gone, size = "nowhere", None, None, False, False, (1240, 680)

    def __init__(self, title, tier, wall=None):
        assert wall is None
        self.tier, self.closed = tier, False

    def poll(self):
        return [], None, []

    def present(self, frame, image, box, sheet=None):
        pass

    def set_tier(self, tier):
        self.tier = tier

    def close(self):
        self.closed = True


def test_a_long_run_says_by_itself_that_the_wall_or_the_camera_went_away(tool):
    from types import SimpleNamespace as N
    studio, faults = N(windows=N(lost_wall=False), source=N()), []
    tool._lost(studio, faults, 1.0)
    assert not faults
    studio.windows.lost_wall = True
    tool._lost(studio, faults, 2.0), tool._lost(studio, faults, 3.0)
    studio.source.lost = True
    tool._lost(studio, faults, 4.0), tool._lost(studio, faults, 5.0)
    assert len(faults) == 2 and "wall" in faults[0] and "2.00" in faults[0] and "camera" in faults[1]


def test_a_short_soak_counts_what_it_shows_and_presses_keys(tool, monkeypatch, tmp_path):
    from livewall.studio import window_cv
    monkeypatch.setattr(window_cv, "Windows", Nowhere)
    d = run(tool, monkeypatch, tmp_path, "soak", "--renderer", "cpu", "--minutes", "0.12", "--every", "0.5", "--warm", "0.02")
    r = d["result"]
    assert d["clock"] == "wall time" and r["window"] == "nowhere" and not r["faults"] and r["scenes seen"]
    p = r["pace"]
    assert p["pictures"] >= sum(x["pictures"] for x in r["log"]) > 20 and sum(r["keys"].values()) >= 1
    own = p["the report's own"]["samples"]                    # the wait after every look, but no picture may come after the last one
    assert p["complete"] and p["seconds"] == pytest.approx(7.2, abs=1) and len(r["log"]) - own in (0, 1)
    assert p["all"]["samples"] == p["pictures"] - 1 == p["after the warm-up"]["samples"] + own and p["quality"][0][0] == 0
    assert set(r["tiers"]) <= set(range(1, len(TIERS) + 1)) and r["MB"]["trend per hour"] is not None


@pytest.mark.parametrize("ends", [None, "key", "window"])
def test_a_run_that_is_ended_by_somebody_is_not_a_whole_one(tool, monkeypatch, tmp_path, ends):
    """Q, or the window that is closed, 0.3 s before the end of a run of 2 + 0.5 s: so short a piece is missing, and it is said."""
    from livewall.studio import window_cv
    begin = []

    class Until(Nowhere):
        def poll(self):
            begin.append(time.perf_counter())
            late = begin[-1] - begin[0] > 2.2
            return ["q"] if ends == "key" and late else [], None, []

        gone = property(lambda self: ends == "window" and begin[-1] - begin[0] > 2.2)
    monkeypatch.setattr(window_cv, "Windows", Until)
    d = run(tool, monkeypatch, tmp_path, "pace", "--renderer", "cpu", "--scene", "field", "--tiers", "4", "--seconds", "0.5")
    row, = d["scenes"].values()
    assert row["complete"] is (ends is None) and row["wanted s"] == 2.5
    assert 1.7 < row["seconds"] < 2.5 if ends else 2.4 < row["seconds"] < 3.0


@pytest.mark.parametrize("quick", [False, True])
def test_a_profile_says_where_the_time_of_a_picture_goes(quick, tool, monkeypatch, tmp_path):
    """On a quick computer most pictures come between two steps of the simulation, and half of them have no time in it."""
    from livewall.studio import app, window_cv
    from livewall.studio.render_cpu import CPU

    class Draws(Nowhere):
        def __init__(self, title, tier, wall=None):
            super().__init__(title, tier, wall)
            self.renderer = CPU((320, 180), 0.5, True)
            if quick:
                self.renderer.draw = lambda frame: None

        def present(self, frame, image, box, sheet=None):
            self.renderer.draw(frame)
    monkeypatch.setattr(window_cv, "Windows", Draws)
    monkeypatch.setattr(tool, "WARM", 0.1)
    if quick:
        monkeypatch.setattr(app.panel, "draw", lambda boxes, view: (None, app.panel.Buttons()))
    panel = app.panel.draw
    d = run(tool, monkeypatch, tmp_path, "profile", "--renderer", "cpu", "--scene", "light", "--seconds", "0.6", "--tiers", "4")
    assert app.panel.draw is panel, "the next run has no clocks in it"
    (name, row), = d["scenes"].items()
    stages = row["window's thread, ms a picture"]
    assert name.startswith("light ") and row["pictures"] >= 2 and list(stages) == [*tool.Stages.ORDER, "one turn"]
    assert sum(s["share %"] for k, s in stages.items() if k != "one turn") == pytest.approx(100, abs=0.6), "nothing is left out or counted twice"
    assert stages["simulation"]["share %"] > 0 and stages["rest"]["p50"] >= 0 and "a camera picture, ms" not in row


def trial(**changes) -> dict:
    """The numbers of one trial that meets every goal by a little."""
    exact = {"fps": 30.0, "p95 ms": 40.0, "slowest 10 s": 30.0, "slowest 2 s": 20.0, "late %": 5.0, "standing %": 1.0, "longest ms": 500.0,
             "delay p95 ms": 80.0, "oldest ms": 250.0,
             "all hands %": 90.0, "all hands, % of the time": 90.0, "answers a second and hand": 10.0, "moving %": 75.0}
    n = {"complete": True, "seconds": 130.0, "wanted s": 130.0, "after the warm-up": {}, "camera picture to submission": {}, "held up": {}, "disturbed": []}
    return n | {k: v for k, v in changes.items() if k in n or k == "stopped before its end"} | {"exact": exact | {k: v for k, v in changes.items() if k in exact}}


def test_a_trial_is_judged_at_the_limits_and_a_missing_number_is_no_pass(tool):
    said = tool.judge(trial(), 2)
    assert len(said) == 15 and all(v.startswith("PASS") for v in said.values())
    assert len(tool.judge(trial(), None)) == 9, "a mouse has no camera to judge"
    for change, name in (({"fps": 29.9996}, "pictures a second"), ({"p95 ms": 40.0004}, "ms between two pictures, p95"),
                         ({"longest ms": 500.4}, "ms between two pictures, longest"), ({"slowest 10 s": 29.99}, "pictures a second, slowest 10 s"),
                         ({"slowest 2 s": 19.99}, "pictures a second, slowest 2 s"), ({"late %": 5.01}, "time in pictures that stood for more than 60 ms, %"),
                         ({"standing %": 1.01}, "time in pictures that stood for more than 100 ms, %"), ({"all hands, % of the time": 89.99}, "time with all hands, %"),
                         ({"delay p95 ms": 80.01}, "ms from the camera's picture to ours, p95"), ({"oldest ms": 250.3}, "oldest answer that a step used, ms"),
                         ({"all hands %": 89.99}, "pictures with all hands, %"), ({"answers a second and hand": 9.99}, "answers used a second and hand"),
                         ({"complete": False, "stopped before its end": "Mất camera"}, "whole trial")):
        said = tool.judge(trial(**change), 2)
        assert [k for k, v in said.items() if v.startswith("FAIL")] == [name], change
        assert all(str(v) in said[name] for v in change.values() if v is not False), "the number that failed is told, not one that looks like the limit"
    said = tool.judge(trial(**{"camera picture to submission": {"p95": None, "why": "3 samples"}, "delay p95 ms": None, "oldest ms": None}), 1)
    assert said["ms from the camera's picture to ours, p95"] == "INCONCLUSIVE: 3 samples"
    assert said["oldest answer that a step used, ms"].startswith("INCONCLUSIVE")
    for still in (74.99, None):                              # it may not be the computer's fault, but it is no trial with moving hands
        said = tool.judge(trial(**{"moving %": still}), 2)
        assert [(k, v.split(":")[0]) for k, v in said.items() if not v.startswith("PASS")] == [("of that, time in which as many hands as promised moved, %", "INCONCLUSIVE")]
    assert tool.judge(trial(seconds=128.9), None)["whole trial"].startswith("INCONCLUSIVE: its first picture came late"), "a shorter sample is no pass"
    assert tool.judge(trial(disturbed=["it was paused (second 11.0)"]), None)["nothing else in it"] == "INCONCLUSIVE: it was paused (second 11.0)"


GOOD = {"scene": "all", "trials": 3, "seconds": 120.0, "picture": None}


@pytest.mark.parametrize("a, box, bad, want", [
    ({}, True, None, "PASS"), ({}, True, "FAIL: 29.0", "FAIL"), ({}, True, "INCONCLUSIVE: 3 samples", "INCONCLUSIVE"), ({}, False, None, "INCONCLUSIVE"),
    ({"scene": "light"}, True, None, "INCONCLUSIVE"), ({"scene": "orbits"}, True, None, "INCONCLUSIVE"), ({"trials": 2}, True, None, "INCONCLUSIVE"),
    ({"seconds": 119.0}, True, None, "INCONCLUSIVE"), ({"picture": "a.jpg"}, True, None, "INCONCLUSIVE"), ({"scene": "light"}, True, "FAIL: 29.0", "FAIL")])
def test_only_the_whole_pilot_without_a_gap_is_a_pass(tool, a, box, bad, want):
    a = SimpleNamespace(**GOOD | a)
    judged = [{"whole trial": "PASS", "pictures a second": "PASS: 60, needs >= 30"} for _ in range(a.trials * (3 if a.scene == "all" else 1))]
    if bad:
        judged[-1]["pictures a second"] = bad
    said, why = tool.verdict(a, judged, (0, 0, 1280, 720) if box else None)
    assert said == want and bool(why) == (a != SimpleNamespace(**GOOD) or not box)
    assert tool.verdict(a, judged[:-1], (0, 0, 1280, 720))[0] != "PASS", "a trial that is not there is no pass"


class Simulated:
    """The real program at 25 ms a picture on a clock of our own; a dark or a paused picture takes 10 ms. keys: {second: key}, clicks
    and hangs (how long) the same way."""

    def __init__(self, tool, monkeypatch, gap=0.025, keys=None, box=(1366, 0, 1280, 720), lost=False, source=None, stop=None, clicks=None, hangs=None,
                 window="the whole screen"):
        from livewall.studio import app
        from livewall.studio.inputs.mouse import Mouse
        from livewall.studio.pace import Governor
        self.t, clock = 100.0, lambda: self.t
        monkeypatch.setattr(tool, "time", SimpleNamespace(perf_counter=clock, sleep=lambda s: None))
        monkeypatch.setattr(app.panel, "draw", lambda boxes, view: (None, app.panel.Buttons()))
        me, self.tiers = self, []

        def due(what: dict) -> list:
            return [what.pop(s) for s in sorted(what) if me.t >= self.begin + s]

        class W(Nowhere):
            def __init__(self):
                super().__init__("", None)
                me.begin, self.wall_box = me.t, box
                self.keys, self.clicks, self.hangs = dict(keys or {}), dict(clicks or {}), dict(hangs or {})
                self.wall, self.lost_wall = bool(box) and not lost, lost
                self.wall_window = lambda: window(me.t - me.begin) if callable(window) else box if window == "the whole screen" else window

            def poll(self):
                if stop is not None and me.t > me.begin + stop:
                    raise KeyboardInterrupt
                return due(self.keys), None, [(name, True) for name in due(self.clicks)]

            def present(self, frame, *_):
                me.t += sum(due(self.hangs)) + (0.010 if me.studio.session.black or me.studio.session.paused else gap)

        def studio(a, key, tier, given=None):
            me.tiers.append(tier)
            me.studio = app.Studio(tool.Session(key, 1, tool.Look(0.17)), given or source or Mouse(), W(), setup=False, governor=Governor(0, False), clock=clock)
            tool.OPEN[:] = [me.studio]
            return me.studio
        monkeypatch.setattr(tool, "_studio", studio)
        monkeypatch.setattr(tool, "WARMUP", 2.0)
        self.tool, self.a = tool, SimpleNamespace(**GOOD | {"seconds": 6.0, "webcam": None, "hands": None, "renderer": "gl", "box": box, "ask": False, "sofar": {}})

    def light(self) -> dict:
        self.a.scene, self.a.trials = "light", 1
        return self.tool.pilot(self.a)["trials"]["light 1"]


def test_a_trial_that_was_dark_paused_changed_or_not_on_the_wall_is_no_pass(tool, monkeypatch):
    slow = {"gap": 0.045}
    assert (tool.WARMUP, tool.LIMITS["fps"], tool.LIMITS["p95 ms"], tool.LIMITS["delay p95 ms"], tool.SIXTY) == (10.0, 30.0, 40.0, 80.0, 59.5)
    n = Simulated(tool, monkeypatch).light()
    assert 1.9 < n["warm-up"]["seconds"] < 2.1 and 5.9 < n["after the warm-up"]["seconds"] < 6.1
    assert n["judged"] == {
        "whole trial": "PASS", "nothing else in it": "PASS", "pictures a second": "PASS: 40.0, needs >= 30", "ms between two pictures, p95": "PASS: 25.0, needs <= 40",
        "pictures a second, slowest 10 s": "PASS: 40.0, needs >= 30", "pictures a second, slowest 2 s": "PASS: 40.0, needs >= 20",
        "time in pictures that stood for more than 60 ms, %": "PASS: 0.0, needs <= 5", "time in pictures that stood for more than 100 ms, %": "PASS: 0.0, needs <= 1",
        "ms between two pictures, longest": "PASS: 25.0, needs <= 500"}
    assert Simulated(tool, monkeypatch, **slow).light()["judged"]["pictures a second"].startswith("FAIL: 22.2")
    for how, what in ((slow | {"keys": {3: "b"}}, "the picture was dark (second 3"), (slow | {"keys": {1: "b"}}, "the picture was dark (second 2.0"),
                      (slow | {"keys": {3: " "}}, "it was paused (second 3"), ({"keys": {3: "7"}}, "another scene (second 3"),
                      ({"keys": {3: "u"}}, "another input (second 3"), ({"lost": True}, "no picture on the wall (second 2.0"),
                      ({"window": (1406, 40, 400, 225)}, "the wall's window did not fill its screen, 400x225 at 1406,40 instead of 1280x720 at 1366,0 (second 2.0"),
                      ({"window": lambda t: (1366, 0, 1280, 720) if t < 4 else (1366, 0, 640, 360)}, "640x360 at 1366,0 instead of 1280x720 at 1366,0 (second 4"),
                      ({"window": None}, "the wall's window did not fill its screen, of unknown size instead of 1280x720 at 1366,0 (second 2.0"),
                      ({"keys": {3: "l"}}, "a key or a button was used (second 3"), ({"clicks": {3: "right"}}, "a key or a button was used (second 3")):
        n = Simulated(tool, monkeypatch, **how).light()
        said = n["judged"]
        assert said["pictures a second"].startswith("PASS"), "that is why it has to be said"
        assert said["nothing else in it"].startswith("INCONCLUSIVE") and what in said["nothing else in it"], how


def test_the_window_of_the_wall_has_to_fill_its_screen(tool):
    box = (1366, 0, 1920, 1080)
    assert all(tool.covers(w, box) for w in (box, (1366, 1, 1920, 1079), (1367, 1, 1918, 1078), (0, 0, 3286, 1080)))
    assert not any(tool.covers(w, box) for w in (None, (1406, 40, 400, 225), (0, 0, 1366, 768), (1366, 0, 1920, 1040), (406, 0, 1920, 1080), (4000, 0, 1920, 1080),
                                                 (1366, 0, 1280, 720), (1366, 0, 1920, 1055), (5000, 5000, 1920, 1080), (-9000, -9000, 1920, 1080)))
    assert tool.covers((1366, 0, 1920, 1059), box), "98 %"


def test_a_wall_that_stands_still_for_long_is_no_pass_however_fast_the_rest_is(tool, monkeypatch):
    """An average and a p95 do not see one hang, nor one again and again, nor one bad part of two minutes."""
    def bad(**how):
        said = Simulated(tool, monkeypatch, **how).light()["judged"]
        assert said["pictures a second"].startswith("PASS") and said["ms between two pictures, p95"].startswith("PASS"), "that is why it needs the others"
        assert {v.split(":")[0] for v in said.values()} == {"PASS", "FAIL"}
        return {k: v for k, v in said.items() if v.startswith("FAIL")}
    long, stood = "ms between two pictures, longest", "time in pictures that stood for more than 100 ms, %"
    said = bad(gap=0.010, hangs={4: 1.5})
    assert said[long] == "FAIL: 1510.0, needs <= 500" and list(said)[-2:] == [stood, long]
    assert list(bad(gap=1 / 60, hangs={2.5: 0.12, 4.5: 0.12})) == [stood], "a short hang, and it comes back"
    assert long in bad(gap=1 / 60, hangs={4: 0.6})
    warm = Simulated(tool, monkeypatch, gap=0.010, hangs={0.5: 1.2}).light()["judged"]
    assert all(v.startswith("PASS") for v in warm.values()), "a lesson that is being opened is not judged"


def paced(*parts, hands=2) -> Run:
    """parts: (seconds, pictures a second, hands that are seen)."""
    run, t, begin = Run(0.0), 0.0, 0.0
    run.picture(0.0, 0.0, False, False, 0, parts[0][2])
    for seconds, fps, seen in parts:
        begin += seconds
        while t + 1 / fps < begin + 1e-6:
            t += 1 / fps
            run.picture(t, 0.0, False, False, 0, seen)
    return run


def test_what_a_slow_piece_does_wherever_it_is_and_however_often():
    exact = paced((66, 60, 2), (54, 3.5, 2)).exact()          # what the qc found: the average and the p95 are good
    assert exact["fps"] > 33 and exact["p95 ms"] < 40 and exact["slowest 10 s"] == pytest.approx(3.5) and 44 < exact["standing %"] < 46
    exact = paced((100, 60, 2), (20, 15, 2)).exact()
    assert exact["fps"] > 50 and exact["p95 ms"] < 70 and exact["slowest 10 s"] == pytest.approx(15) and exact["standing %"] == 0
    for slow in ((9.9, 60, 2), (4, 15, 2), (106.1, 60, 2)), ((116, 60, 2), (4, 15, 2)), ((4, 15, 2), (116, 60, 2)):
        assert paced(*slow).exact()["slowest 10 s"] == pytest.approx((4 * 15 + 6 * 60) / 10, rel=0.01), "wherever they are"
        assert paced(*slow).exact()["slowest 2 s"] == pytest.approx(15, rel=0.01)
    assert paced((6, 25, 0)).exact()["slowest 10 s"] == pytest.approx(25), "shorter than ten seconds: all of it"
    for fast, slow, fps in ((23.1, 5.9, 10.1), (34, 6, 15), (4, 1, 10.1), (3.2, 0.8, 10.1)):    # the reviewer's: what is fast around it hides it
        exact = paced(*[(fast, 60, 2), (slow, fps, 2)] * int(120 / (fast + slow))).exact()
        assert exact["p95 ms"] < 40 and exact["slowest 10 s"] > 30 and exact["standing %"] == 0 and exact["longest ms"] < 100
        assert exact["late %"] == pytest.approx(100 * slow / (fast + slow), abs=2)
        assert (exact["slowest 2 s"] < 20) == (slow > 2), "a single second is seen by how often it comes"
    assert paced((50, 60, 2), (2.1, 15, 2), (50, 60, 2)).exact()["slowest 2 s"] == pytest.approx(15, rel=0.01)
    assert paced((60, 60, 2), (60, 1 / 0.0501, 2)).exact()["late %"] == 0, "three pictures of a screen with 60: that is for the p95"
    stands = paced(*[(1, 60, 2), (0.12, 1 / 0.12, 2)] * 100).exact()
    assert stands["late %"] == stands["standing %"] == pytest.approx(100 * 0.12 / 1.12, abs=0.5), "more than 100 ms is a hang"
    late = Run(5.0)                                           # a slow start belongs to the warm-up
    for i in range(50):
        late.picture(i / 10, 0.0, False, False, 0, 0)
    for i in range(600):
        late.picture(4.9 + (i + 1) / 60, 0.0, False, False, 0, 0)
    assert late.exact()["slowest 10 s"] > 59 and late.exact()["slowest 2 s"] > 50 and late.exact()["late %"] == 0
    one = Run(0.0)
    one.picture(0.0, 0.0, False, False, 0, 0)
    for run in (one, Run(0.0)):
        assert all(run.exact()[k] is None for k in ("slowest 10 s", "slowest 2 s", "late %", "standing %"))


def test_hands_count_as_long_as_the_picture_that_has_them_stands():
    """The qc's other case: nobody was seen for 54 of 120 s, and 95 % of the pictures had both hands."""
    exact = paced((66, 60, 2), (54, 3.5, 0)).exact(0.0, 120.0, 2)
    assert exact["all hands %"] > 90 and exact["all hands, % of the time"] == pytest.approx(55, abs=0.5)
    exact = paced((60, 60, 2), (60, 60, 1)).exact(0.0, 120.0, 2)
    assert exact["all hands %"] == pytest.approx(50, abs=0.1) and exact["all hands, % of the time"] == pytest.approx(50, abs=0.1)
    assert paced((20, 60, 2)).exact(0.0, 20.0, 2)["all hands, % of the time"] == pytest.approx(100)


def test_the_p95_that_is_judged_is_of_the_numbers_themselves():
    run, t = Run(0.0), 0.0
    for i in range(401):
        run.picture(t, 0.0, False, False, 0, 0)
        t += 0.060 if i % 16 == 0 else 0.020                  # 6 of 100 are slow: the p95 sees them, a p90 does not
    exact = run.exact()
    assert exact["p95 ms"] == pytest.approx(60) and exact["longest ms"] == pytest.approx(60) and exact["fps"] == pytest.approx(400 / (t - 0.060))


class Eyes:
    """A camera that sees so many hands, 30 times a second, each answer 30 ms after its picture. They go to and fro."""
    kind, what, name, mode, mirror, index, shape, reason, lost, alive = CAMERA, "hands", "Camera 0", None, True, 0, 16 / 9, None, False, False

    def __init__(self, tool, hands: int, place=lambda i, t: 0.1 * np.sin(2 * t)):
        self.reach, self.count, self.took = tool.Reach(), {"pictures": 0, "answers": 0, "dropped": 0}, []
        self.tool, self.hands, self.last, self.place, self.begin = tool, hands, None, place, None

    def poll(self, now):
        self.begin = now if self.begin is None else self.begin
        hands = self.hands if isinstance(self.hands, int) else self.hands(now - self.begin)
        if self.last is None or now - self.last.result >= 1 / 30:
            self.count["answers"] += 1
            self.last = self.tool.Observation(self.count["answers"], now - 0.030, now, CAMERA,
                                              tuple(self.tool.Hand(i + 1, (0.3 + 0.4 * i, 0.5 + self.place(i, now - self.begin)))
                                                    for i in range(hands)))
        return self.last

    slow = picture = lambda self: None

    def silent(self, now):
        return now - self.last.result if self.last else 0.0

    def stop(self):
        pass

    close = stop


@pytest.mark.parametrize("seen, said", [(2, "PASS"), (1, "FAIL")])
def test_a_pilot_with_two_hands_wants_both_of_them(tool, monkeypatch, capsys, seen, said):
    monkeypatch.setattr(tool, "NOTE", dict(tool.NOTE))
    sim = Simulated(tool, monkeypatch, gap=0.010, source=Eyes(tool, seen))
    monkeypatch.setattr(tool, "_eyes", lambda a, key: (sim.studio.source if hasattr(sim, "studio") else Eyes(tool, seen), "hands", None))
    sim.a.scene, sim.a.trials, sim.a.webcam, sim.a.hands = "field", 1, 0, 2
    n = tool.pilot(sim.a)["trials"]["field 1"]
    assert n["judged"]["pictures with all hands, %"].startswith(said) and n["judged"]["answers used a second and hand"].startswith("PASS")
    assert sim.tiers == [None], "the program chooses the quality, as before a class"
    out = capsys.readouterr().out
    assert "Đo cấu hình: 2 bàn tay" in out and "KẾT LUẬN cho cấu hình 2 bàn tay" in out
    assert ("ms: lâu nhất không thấy đủ số bàn tay" in out) == (seen == 1), "a camera that is silent for 11 of 120 s still has its 90 %: it is said"


def test_hands_that_are_only_held_still_are_no_trial_with_moving_hands(tool, monkeypatch):
    monkeypatch.setattr(tool, "NOTE", dict(tool.NOTE))
    assert (tool.STEP, tool.REST, tool.SMOOTH) == (0.03, 5.0, 0.15)
    noise = np.random.default_rng(1).normal(0, 0.02, (2, 3000))
    monkeypatch.setattr(tool, "REST", 2.0)
    way = "of that, time in which as many hands as promised moved, %"
    for what, said, place in (("once a second", "PASS", lambda i, t: 0.1 * np.sin(2 * np.pi * t)), ("quick", "PASS", lambda i, t: 0.08 * np.sin(4 * np.pi * t)),
                              ("slow", "PASS", lambda i, t: 0.05 * t), ("still", "INCONCLUSIVE", lambda i, t: 0.0),
                              ("trembling", "INCONCLUSIVE", lambda i, t: 0.012 * (-1) ** int(30 * t)),
                              ("trembling a lot", "INCONCLUSIVE", lambda i, t: noise[i, int(100 * t) % 3000]),
                              ("one of them lies there", "INCONCLUSIVE", lambda i, t: 0.1 * np.sin(2 * t) * i),
                              ("4.3 s, and 2 of them are the warm-up's", "INCONCLUSIVE", lambda i, t: 0.1 * np.sin(12 * min(t, 4.3))),
                              ("still, and lost for 0.3 s now and then", "INCONCLUSIVE", lambda i, t: 0.0),
                              ("one of them now and then lost while both move", "PASS", lambda i, t: 0.1 * np.sin(6 * t))):
        lost = "lost" in what
        sim = Simulated(tool, monkeypatch, gap=0.010, source=(eyes := Eyes(tool, (lambda t: 2 if t % 2 > 0.3 else 0 if "0.3" in what else 1) if lost else 2, place)))
        sim.a.hands = 2
        n = tool._seen(sim.a, "field", None, eyes, 2.0, 6.0, lambda studio: tool.Watch(studio, sim.a.box, 2))
        assert {k: v.split(":")[0] for k, v in tool.judge(n, 2).items() if k == way or not v.startswith("PASS") and not lost} == {way: said}, what
        assert n["exact"]["moving %"] < 95 or not lost, what
    sim = Simulated(tool, monkeypatch, gap=0.010, source=(eyes := Eyes(tool, 2, lambda i, t: 0.1 * np.sin(2 * t) * i)))
    n = tool._seen(sim.a, "field", None, eyes, 2.0, 6.0, lambda studio: tool.Watch(studio, sim.a.box, 1))
    assert n["exact"]["moving %"] > 95, "one hand was promised; that the other one rests in the picture is nobody's fault"


def test_hands_without_a_camera_are_not_measured_as_a_mouse(tool, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(tool, "_studio", None)
    monkeypatch.setattr(sys, "argv", ["studio_report.py", "pilot", "--hands", "2", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="--webcam N"):
        tool.main()
    sim = Simulated(tool, monkeypatch)
    sim.light()
    out = capsys.readouterr().out
    assert sim.tiers == [None] and out.startswith("Đo cấu hình: chuột") and "KẾT LUẬN cho cấu hình chuột và bàn phím, không có bàn tay: " in out


def test_a_camera_that_stopped_is_a_fail_also_when_another_one_was_opened(tool, monkeypatch):
    old, new = Eyes(tool, 2), Eyes(tool, 2)
    monkeypatch.setattr(tool, "NOTE", dict(tool.NOTE))
    sim = Simulated(tool, monkeypatch, source=old)
    sim.a.hands = 2
    watched, look = [], tool.Watch.look

    def looks(self, now):
        look(self, now)
        watched.append(self)
        if now > 104 and not old.lost:
            old.reason, old.lost = "Mất camera", True
        elif now > 106 and self.studio.source is old:
            self.studio.source = new
    monkeypatch.setattr(tool.Watch, "look", looks)
    n = tool._seen(sim.a, "light", None, old, 2.0, 6.0, lambda studio: tool.Watch(studio, sim.a.box, 2))
    said = tool.judge(n, 2)
    assert said["whole trial"].startswith("FAIL: Mất camera (second 4") and "another input" in said["nothing else in it"]


def test_the_goal_of_60_is_told_beside_the_verdict_and_only_for_the_highest_quality(tool, monkeypatch):
    def goal(**how):
        return Simulated(tool, monkeypatch, **how).light()
    at_40, at_60 = goal(), goal(gap=1 / 59.94)
    name = "goal of 60 pictures a second at the highest quality"
    assert at_40[name]["reached"] is False and at_40[name]["fps"] == 40.0 and at_60[name]["reached"] is True
    assert set(at_60["judged"]) == set(at_40["judged"]) and not [k for k in at_60["judged"] if "goal" in k or "quality" in k]
    watch = tool.Watch(sim := Simulated(tool, monkeypatch).tool._studio(None, "light", None), None)
    run = sim.pace.run
    for i in range(100):
        run.picture(i / 60, 0.0, False, False, int(i > 50), 0)
    assert watch.said(0.0, 2.0)[name] | {"fps": 60} == {"reached": False, "fps": 60, "highest quality all the time": False, "note": "no part of the verdict"}


def test_a_run_that_is_stopped_or_fails_keeps_what_it_has_measured(tool, monkeypatch, tmp_path):
    def broken(a):
        a.sofar["light 1"] = {"judged": {"whole trial": "PASS", "pictures a second": f"{first}: 1"}}
        tool.OPEN[:] = [SimpleNamespace(pace=tool.Pace(), windows=Nowhere("", None), source=None, close=lambda: None)]
        raise ends
    monkeypatch.setitem(tool.PARTS, "pilot", broken)
    for n, (ends, first, verdict) in enumerate(((KeyboardInterrupt(), "PASS", "INCONCLUSIVE"), (OSError("the screen is gone"), "PASS", "INCONCLUSIVE"),
                                                (KeyboardInterrupt(), "FAIL", "FAIL"))):
        out = tmp_path / str(n)
        monkeypatch.setattr(sys, "argv", ["studio_report.py", "pilot", "--out", str(out)])
        if n == 1:
            with pytest.raises(OSError, match="the screen is gone"):
                tool.main()
        else:
            assert tool.main() == 130
        d = json.loads(next(out.glob("pilot-*.json")).read_text(encoding="utf-8"))
        assert d["complete"] is False and d["ended by"] == ("OSError" if n == 1 else "Ctrl+C") and d["verdict"] == verdict
        assert list(d["until then"]) == ["light 1"] and d["what was running"]["pictures"] == 0 and d["windows"]["renderer"] == "nowhere" and "revision" in d
        assert "the screen" not in json.dumps(d), "what an error says may hold a folder"


def test_a_pilot_that_is_too_short_says_so_and_never_passes(tool, monkeypatch, tmp_path, capsys):
    from livewall.studio import window_cv
    monkeypatch.setattr(window_cv, "Windows", Nowhere)
    monkeypatch.setattr(tool, "WARMUP", 0.2)
    monkeypatch.setattr(tool, "LIMITS", tool.LIMITS | {"fps": 1.0, "p95 ms": 5000.0})      # not the speed of this computer
    monkeypatch.setattr(tool, "OURS", tool.OURS | {"slowest 10 s": 1.0, "slowest 2 s": 0.5, "late %": 100.0, "standing %": 100.0, "longest ms": 5000.0})
    d = run(tool, monkeypatch, tmp_path, "pilot", "--renderer", "cpu", "--seconds", "0.8", "--trials", "2")
    r = d
    assert list(r["trials"]) == ["light 1", "light 2", "field 1", "field 2", "waves 1", "waves 2"] and r["profile"] == "mouse"
    assert r["verdict"] == "INCONCLUSIVE" and r["why"][0] == "2 trials of 0.8 s: the pilot needs 3 of 120 s" and len(r["why"]) == 2
    one = r["trials"]["field 2"]
    assert one["complete"] and 0.7 < one["after the warm-up"]["seconds"] < 1.5 and len(one["judged"]) == 9
    assert "không có bàn tay: INCONCLUSIVE" in capsys.readouterr().out and d["camera"] is None and d["windows"]["renderer"] == "nowhere"


def test_a_pilot_with_hands_wants_to_know_how_many_and_a_webcam_that_is_missing_is_no_pass(tool, monkeypatch, tmp_path):
    from livewall.studio.inputs import camera
    monkeypatch.setattr(sys, "argv", ["studio_report.py", "pilot", "--webcam", "0", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="--hands 1 hoặc --hands 2"):
        tool.main()
    monkeypatch.setattr(camera, "_detector", lambda what: lambda picture, now: [])
    monkeypatch.setattr(camera, "_open", lambda index, size: None)
    r = run(tool, monkeypatch, tmp_path, "pilot", "--webcam", "7", "--hands", "1", "--trials", "1", "--scene", "field")
    assert r["verdict"] == "INCONCLUSIVE" and r["trials"]["field 1"]["not measured"].startswith("Không mở được camera 7")


def test_before_each_trial_with_hands_they_are_told_how_many_how_far_and_how_often(tool, monkeypatch):
    told = []
    monkeypatch.setattr("builtins.input", lambda words: told.append(words) or "")
    monkeypatch.setattr(tool, "_needs_eyes", lambda a: None)
    monkeypatch.setattr(tool, "_eyes", lambda a, key: (None, None, None))
    monkeypatch.setattr(tool, "_seen", lambda *_: {"judged": {}})
    a = SimpleNamespace(webcam=0, picture=None, hands=2, ask=True, scene="waves", trials=2, seconds=120.0, box=None, sofar={}, renderer="cpu")
    assert tool.pilot(a)["verdict"] == "INCONCLUSIVE"         # two trials are not nine
    assert len(told) == 2 and list(a.sofar) == ["waves 1", "waves 2"]
    assert all(w in told[0] for w in ("giơ 2 bàn tay", "dời qua lại suốt 130 giây", "một phần tư chiều cao của tường", "2 đến 4 giây một lần"))


def test_the_projector_is_taken_only_after_the_question_of_the_studio(tool, monkeypatch, tmp_path):
    from livewall.studio import wall
    asked = []

    def no(display, *more):
        asked.append(display)
        raise wall.Refused("Người vận hành trả lời không")
    monkeypatch.setattr(wall, "taken", no)
    monkeypatch.setattr(sys, "argv", ["studio_report.py", "pace", "--display", "1", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="Chưa đo gì. Người vận hành trả lời không"):
        tool.main()
    assert asked == [1] and not list(tmp_path.iterdir())


def test_a_folder_that_takes_no_file_is_said_before_anything_is_measured(tool, monkeypatch, tmp_path):
    (there := tmp_path / "là một tệp").write_text("x", encoding="utf-8")
    monkeypatch.setitem(tool.PARTS, "pilot", lambda a: pytest.fail("20 minutes in front of the wall, for nothing"))
    monkeypatch.setattr(sys, "argv", ["studio_report.py", "pilot", "--out", str(there)])
    with pytest.raises(SystemExit, match="Chưa đo gì. Không ghi được vào thư mục"):
        tool.main()

    def refused(**_):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(tool.tempfile, "TemporaryFile", refused)                           # it is there, and takes nothing
    monkeypatch.setattr(sys, "argv", ["studio_report.py", "pilot", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="Permission denied"):
        tool.main()


def test_the_note_is_of_the_program_that_began_and_no_report_has_a_folder_of_anybody(tool, monkeypatch, tmp_path, capsys):
    began, folder = record.code(), "C:\\Users\\Nguyen Van A\\kho\\"
    monkeypatch.setattr(tool.time, "strftime", lambda *_: "20261227-000000")               # both in one second
    monkeypatch.setitem(tool.PARTS, "pilot", lambda a: {"verdict": "PASS", "trials": {"light 1": {"stopped before its end": f"Mất camera: {folder}x.dll"}}})
    d = run(tool, monkeypatch, tmp_path, "pilot")
    assert d["verdict"] == "PASS" and d["revision"]["code"] == began and "changed while it ran" not in d
    assert d["trials"]["light 1"]["stopped before its end"] == "Mất camera: x.dll"
    codes = iter([began, "0" * 64] * 2)
    monkeypatch.setattr(record, "code", lambda *_: next(codes))
    assert tool.main() == 0
    assert "KẾT LUẬN không còn là PASS mà là INCONCLUSIVE" in capsys.readouterr().out
    first, second = sorted(tmp_path.glob("pilot-*.json"), key=lambda f: len(f.name))
    d = json.loads(second.read_text(encoding="utf-8"))
    assert d["verdict"] == "INCONCLUSIVE" and d["revision"]["code"] == began and "changed while it ran" in d and json.loads(first.read_text(encoding="utf-8"))
    monkeypatch.setitem(tool.PARTS, "pilot", lambda a: {"verdict": "FAIL"})
    assert run(tool, monkeypatch, tmp_path / "bad", "pilot")["verdict"] == "FAIL", "what is bad does not get better by it"


@pytest.mark.parametrize("words", [["--picture", "C:/Users/somebody/me.jpg"], ["--picture=C:/Users/somebody/me.jpg"]])
def test_no_name_and_no_folder_of_anybody_is_in_the_result(tool, monkeypatch, tmp_path, words):
    monkeypatch.setitem(tool.PARTS, "camera", lambda a: {"clock": "wall time"})
    d = run(tool, monkeypatch, tmp_path / "somebody", "camera", *words, "--tiers", "4")
    assert "somebody" not in json.dumps(d) and d["command"] == "tools/studio_report.py camera --tiers 4 --picture <picture>"
    assert "revision" in d


def test_without_the_photograph_there_is_no_result(tool, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["studio_report.py", "camera", "--picture", str(tmp_path / "none.jpg"), "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="not a picture"):
        tool.main()
    assert not list(tmp_path.iterdir())


def test_without_a_webcam_there_is_no_report_and_the_reason_is_told(tool, monkeypatch, tmp_path):
    from livewall.studio.inputs import camera
    monkeypatch.setattr(camera, "_detector", lambda what: lambda picture, now: [])
    monkeypatch.setattr(camera, "_open", lambda index, size: None)
    monkeypatch.setattr(sys, "argv", ["studio_report.py", "camera", "--webcam", "7", "--renderer", "cpu", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="không ghi báo cáo. Không mở được camera 7"):
        tool.main()
    assert not list(tmp_path.iterdir())


def test_without_the_hand_model_the_command_that_fetches_it_is_named(tool, monkeypatch, tmp_path):
    from livewall.studio.inputs import camera

    def missing(what):
        raise camera.Unavailable("Model bàn tay: chưa tải. Chạy một lần khi có mạng: python -m livewall studio --prepare-models")
    monkeypatch.setattr(camera, "_detector", missing)
    monkeypatch.setattr(sys, "argv", ["studio_report.py", "camera", "--webcam", "0", "--renderer", "cpu", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="không ghi báo cáo. Model bàn tay: .* --prepare-models"):
        tool.main()
    assert not list(tmp_path.iterdir())


class Short:
    """A webcam whose cable is pulled out after `last` pictures."""
    def __init__(self, last):
        self.left = last

    def read(self):
        time.sleep(1 / 60)
        self.left -= 1
        return self.left > 0, np.zeros((72, 128, 3), np.uint8)

    def release(self):
        pass


def test_a_webcam_that_stops_is_told_in_the_result(tool, monkeypatch, tmp_path):
    from livewall.studio import window_cv
    from livewall.studio.inputs import camera
    monkeypatch.setattr(window_cv, "Windows", Nowhere)
    monkeypatch.setattr(camera, "_detector", lambda what: lambda picture, now: [])
    left = [Short(30), None]
    monkeypatch.setattr(camera, "_open", lambda index, size: left.pop(0))
    monkeypatch.setattr(tool, "_scenes", lambda a: ["field", "waves"])
    d = run(tool, monkeypatch, tmp_path, "camera", "--webcam", "0", "--renderer", "cpu", "--seconds", "0.5")
    f = d["result"]["field"]
    assert f["stopped before its end"].startswith("Mất camera") and f["pictures with somebody %"] == 0 and f["complete"] is False
    assert f["answers"]["used"] == 0 and f["camera picture to submission"]["p95"] is None and "0 samples" in f["camera picture to submission"]["why"]
    assert f["held up"]["all hands %"] is None and "--hands" in f["held up"]["why"]
    assert d["result"]["waves"]["not measured"].startswith("Không mở được camera 0")


class Drawn(Nowhere):
    """Windows that draw their picture and show it to nobody."""
    def __init__(self, title, tier, wall=None):
        super().__init__(title, tier)
        self.renderer = CPU((160, 90), 1.0, False)

    def present(self, frame, image, box, sheet=None):
        self.renderer.draw(frame)

    def close(self):
        self.closed = True
        self.gone = True


def test_the_keys_during_a_question(tool, monkeypatch, tmp_path):
    from livewall.studio import window_cv
    monkeypatch.setattr(window_cv, "Windows", Drawn)
    d = run(tool, monkeypatch, tmp_path, "keys", "--scene", "light", "--renderer", "cpu", "--times", "1")
    row = d["scenes"]["light"]
    assert d["clock"] == "wall time" and [row[k]["samples"] for k in ("B with E", "B after E", "Q after E", "E to the question")] == [1, 1, 1, 2]
    assert all(0 < row[k]["max"] < 5000 for k in ("B with E", "B after E", "Q after E"))
