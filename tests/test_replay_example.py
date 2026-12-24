"""The example of `python -m livewall replay --example`: still what its generator makes, and marked as synthetic."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from livewall import evidence, hardware
from livewall.poslog import read_log
from livewall.replay import timeline
from livewall.replay.main import EXAMPLE

ROOT = Path(__file__).resolve().parents[1]
LOG, ROOM = EXAMPLE


def test_the_generator_still_makes_the_same_bytes(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "tools/make_replay_example.py"), str(tmp_path)], check=True,
                   capture_output=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
    made = sorted(tmp_path.iterdir())
    assert [f.name for f in made] == [ROOM.name, LOG.name, LOG.name + ".manifest.json"]
    for f in made:
        assert f.read_bytes() == (LOG.parent / f.name).read_bytes(), f.name


def test_it_has_everything_a_real_log_can_have():
    rows, trial = read_log(LOG), timeline.load(LOG, ROOM)
    assert not rows.measured[:30].any() and rows.status[0] == "no ball"                    # before the ball is seen
    assert 3 <= rows.status.count("ball (coasting)") <= 6 and rows.status[-1] == "no ball"
    steps = np.diff(rows.t)
    assert (steps > 0.1).sum() == 1 and 0.014 < np.median(steps) < 0.019 and steps.min() > 0.014
    assert len(trial.runs) == 3 and np.isfinite(rows.marker_t).sum() > rows.measured.sum() - 10
    flight = (rows.t > 1.36) & (rows.t < 1.89)
    bend = np.polyfit(rows.t[flight], rows.xy[flight, 1], 2)
    left = rows.xy[flight, 1] - np.polyval(bend, rows.t[flight])
    assert abs(2 * bend[0] + 9.81) < 0.5 and 0.001 < left.std() < 0.004                    # a throw, with noise


def test_the_room_is_written_like_a_real_one():
    room = hardware.read_room(ROOM)
    report = SimpleNamespace(H_cam_from_proj=np.array(room["H_cam_from_proj"]), rms_proj_px=0.2)
    real = hardware.make_room(report, room["image_size"], room["marks_m"], room["marks_px"])
    assert {**room, "synthetic": 0}.keys() == {**real, "synthetic": 0}.keys()
    np.testing.assert_allclose(room["H_img_from_world"], real["H_img_from_world"], rtol=1e-6)


def test_it_says_that_it_is_synthetic_and_belongs_together():
    assert all("synthetic" in f.name for f in EXAMPLE) and "synthetic" in json.loads(ROOM.read_text())
    assert all("synthetic example" in c for c in read_log(LOG).calibration)
    assert evidence.calibration_link(LOG, ROOM)[0] == "verified" and timeline.load(LOG, ROOM).synthetic
    assert "not a measurement" in (LOG.parent / "README.md").read_text(encoding="utf-8")


def test_a_checkout_on_windows_does_not_change_the_bytes():
    """The manifest has their SHA-256, and a log with other line endings is refused."""
    assert "* -text" in (LOG.parent / ".gitattributes").read_text()
    assert not any(b"\r" in f.read_bytes() for f in LOG.parent.iterdir())
