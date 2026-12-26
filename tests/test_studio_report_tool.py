"""tools/studio_report.py: its short parts, and the long one without a window."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from livewall.studio.pace import TIERS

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
    for row in d["result"].values():
        assert len(row["ms"]) == 1 and d["limit ms"] - 1 <= row["most"] < 2000


def test_a_scene_again_and_again(tool, monkeypatch, tmp_path):
    d = run(tool, monkeypatch, tmp_path, "cycles", "--scene", "light", "--times", "2")
    row = d["scenes"]["light"]
    assert d["clock"].startswith("ACCELERATED") and row["times"] == 2 and 10 < row["MB at the end"] <= row["most MB"] < 5000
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
    assert r["pictures"] >= sum(x["pictures"] for x in r["log"]) > 20 and sum(r["keys"].values()) >= 1
    assert set(r["tiers"]) <= set(range(1, len(TIERS) + 1)) and r["MB"]["trend per hour"] is not None


def test_the_file_of_a_photograph_is_not_named(tool, monkeypatch, tmp_path):
    monkeypatch.setitem(tool.PARTS, "camera", lambda a: {"clock": "wall time"})
    d = run(tool, monkeypatch, tmp_path, "camera", "--picture", "somebody.jpg")
    assert "somebody" not in json.dumps(d) and "<picture>" in d["command"]
