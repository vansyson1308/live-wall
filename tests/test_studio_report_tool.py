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
    assert d["command"].startswith("tools/studio_report.py response --scene field") and d["machine"]["packages"]["numpy"]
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

    def __init__(self, title, tier):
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
    def __init__(self, title, tier):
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
