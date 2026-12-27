"""tools/studio_report.py: its short parts, and the long one without a window."""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from livewall.studio.pace import TIERS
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


def test_a_profile_says_where_the_time_of_a_picture_goes(tool, monkeypatch, tmp_path):
    from livewall.studio import app, window_cv
    from livewall.studio.render_cpu import CPU

    class Draws(Nowhere):
        def __init__(self, title, tier, wall=None):
            super().__init__(title, tier, wall)
            self.renderer = CPU((320, 180), 0.5, True)

        def present(self, frame, image, box, sheet=None):
            self.renderer.draw(frame)
    monkeypatch.setattr(window_cv, "Windows", Draws)
    monkeypatch.setattr(tool, "WARM", 0.1)
    panel = app.panel.draw
    d = run(tool, monkeypatch, tmp_path, "profile", "--renderer", "cpu", "--scene", "light", "--seconds", "0.6", "--tiers", "4")
    assert app.panel.draw is panel, "the next run has no clocks in it"
    (name, row), = d["scenes"].items()
    stages = row["window's thread, ms a picture"]
    assert name.startswith("light ") and row["pictures"] >= 2 and list(stages) == [*tool.Stages.ORDER, "one turn"]
    assert sum(s["share %"] for k, s in stages.items() if k != "one turn") == pytest.approx(100, abs=0.6), "nothing is left out or counted twice"
    assert stages["simulation"]["p50"] > 0 and stages["rest"]["p50"] >= 0 and "a camera picture, ms" not in row


def trial(**changes) -> dict:
    """The numbers of one trial that meets every goal by a little."""
    n = {"complete": True, "seconds": 130.0, "wanted s": 130.0, "after the warm-up": {"fps": 30.0, "p95": 40.0},
         "camera picture to submission": {"p95": 80.0}, "oldest answer at a step ms": 250,
         "held up": {"all hands %": 90.0, "answers a second and hand": 10.0}}
    return n | changes


def test_a_trial_is_judged_at_the_limits_and_a_missing_number_is_no_pass(tool):
    said = tool.judge(trial(), 2)
    assert len(said) == 7 and all(v.startswith("PASS") for v in said.values())
    assert len(tool.judge(trial(), None)) == 3, "a mouse has no camera to judge"
    for change, name in (({"after the warm-up": {"fps": 29.99, "p95": 40.0}}, "pictures a second"),
                         ({"after the warm-up": {"fps": 30.0, "p95": 40.1}}, "ms between two pictures, p95"),
                         ({"camera picture to submission": {"p95": 80.1}}, "ms from the camera's picture to ours, p95"),
                         ({"oldest answer at a step ms": 251}, "oldest answer that a step used, ms"),
                         ({"held up": {"all hands %": 89.9, "answers a second and hand": 10.0}}, "pictures with all hands, %"),
                         ({"held up": {"all hands %": 90.0, "answers a second and hand": 9.9}}, "answers used a second and hand"),
                         ({"complete": False, "stopped before its end": "Mất camera"}, "whole trial")):
        said = tool.judge(trial(**change), 2)
        assert [k for k, v in said.items() if v.startswith("FAIL")] == [name], change
    said = tool.judge(trial(**{"camera picture to submission": {"p95": None, "why": "3 samples"}, "oldest answer at a step ms": None}), 1)
    assert said["ms from the camera's picture to ours, p95"] == "INCONCLUSIVE: 3 samples"
    assert said["oldest answer that a step used, ms"].startswith("INCONCLUSIVE")
    assert tool.judge(trial(seconds=128.9), None)["whole trial"].startswith("INCONCLUSIVE: its first picture came late"), "a shorter sample is no pass"


def test_a_pilot_that_is_too_short_says_so_and_never_passes(tool, monkeypatch, tmp_path, capsys):
    from livewall.studio import window_cv
    monkeypatch.setattr(window_cv, "Windows", Nowhere)
    monkeypatch.setattr(tool, "WARMUP", 0.2)
    monkeypatch.setattr(tool, "LIMITS", tool.LIMITS | {"fps": 1.0, "p95 ms": 5000.0})      # not the speed of this computer
    d = run(tool, monkeypatch, tmp_path, "pilot", "--renderer", "cpu", "--seconds", "0.8", "--trials", "2")
    r = d
    assert list(r["trials"]) == ["light 1", "light 2", "field 1", "field 2", "waves 1", "waves 2"] and r["profile"] == "mouse"
    assert r["verdict"] == "INCONCLUSIVE" and r["why"] == ["2 trials of 0.8 s: the pilot needs 3 of 120 s"]
    one = r["trials"]["field 2"]
    assert one["complete"] and 0.7 < one["after the warm-up"]["seconds"] < 1.5 and len(one["judged"]) == 3
    assert "KẾT LUẬN: INCONCLUSIVE" in capsys.readouterr().out and d["camera"] is None and d["windows"]["renderer"] == "nowhere"


def test_a_pilot_with_hands_wants_to_know_how_many_and_a_webcam_that_is_missing_is_no_pass(tool, monkeypatch, tmp_path):
    from livewall.studio.inputs import camera
    monkeypatch.setattr(sys, "argv", ["studio_report.py", "pilot", "--webcam", "0", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="--hands 1 hoặc --hands 2"):
        tool.main()
    monkeypatch.setattr(camera, "_detector", lambda what: lambda picture, now: [])
    monkeypatch.setattr(camera, "_open", lambda index, size: None)
    r = run(tool, monkeypatch, tmp_path, "pilot", "--webcam", "7", "--hands", "1", "--trials", "1", "--scene", "field")
    assert r["verdict"] == "INCONCLUSIVE" and r["trials"]["field 1"]["not measured"].startswith("Không mở được camera 7")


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
