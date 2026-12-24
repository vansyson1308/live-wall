"""Makes livewall/replay/example/: a synthetic throw in the format of a real log, and a room for it. Development only.

    python tools/make_replay_example.py [folder]      a new folder; by default it writes over the one in the package

No camera and no projector were used. The files are written by the functions that write the real ones
(hardware.PositionLog, hardware.make_room, evidence.write_manifest), from a throw that is calculated here: 60 pictures
per second +-1 ms, position noise with an SD of 2 mm per axis, g = 9.81 m/s^2, no air drag. The marker columns are the
true path 60 ms later with an error (SD 8 mm): no predictor ran. tests/test_replay_example.py checks that the bytes
stay the same, so everything that changes from run to run or from computer to computer is fixed or rounded.
"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from livewall import evidence, hardware
from livewall.geometry import apply_h

ROOM, LOG = "synthetic_room.json", "synthetic_throw.csv"
WORDS = "synthetic example: calculated, no camera and no projector were used"
MARKS_M = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 1.5], [0.0, 1.5]])
IMG_FROM_WALL = np.array([[281.0, 9.0, 205.0], [-6.0, -272.0, 590.0], [0.004, 0.012, 1.0]])   # a camera beside it
WALL_FROM_PROJ = np.array([[0.0032, 6e-5, -0.55], [4e-5, -0.0032, 1.88], [1e-5, -2e-5, 1.0]])   # a skewed projector
MADE, MTP_S = "2026-01-01 00:00", 0.060

# The throw: seconds from the first picture, wall metres.
SEEN_S, SWING_S, THROWN_S, CAUGHT_S, HIDDEN_S, END_S = 0.6, 1.1, 1.35, 2.21, 2.75, 3.1
HAND, V0, G = np.array([0.55, 0.40]), np.array([2.2, 4.1]), np.array([0.0, -9.81])
COASTS_S = 1.90, 1.98        # somebody walks through the picture on the way down
SILENT_S = 2.45, 2.55        # the camera sends nothing


def path(t: float) -> np.ndarray:
    """Held, swung, in free flight, caught and held."""
    swing = THROWN_S - SWING_S
    if t < THROWN_S:
        return HAND + V0 * (max(t - SWING_S, 0.0) ** 2 - swing ** 2) / (2 * swing)
    s = min(t, CAUGHT_S) - THROWN_S
    p = HAND + V0 * s + G * s * s / 2
    return p if t <= CAUGHT_S else p + (V0 + G * s) * 0.04 * (1 - np.exp((CAUGHT_S - t) / 0.04))


def make(out: Path) -> None:
    def digits(m, n=7):                                       # the same text on every computer
        return [[float(f"{v:.{n}g}") for v in row] for row in np.asarray(m)]

    H = IMG_FROM_WALL @ WALL_FROM_PROJ
    report = SimpleNamespace(H_cam_from_proj=H / H[2, 2], rms_proj_px=0.2)
    room = hardware.make_room(report, (1280, 720), MARKS_M, np.round(apply_h(IMG_FROM_WALL, MARKS_M), 2))
    room.update({k: digits(room[k]) for k in ("H_img_from_world", "H_cam_from_proj")}, made=MADE)
    evidence.write_new(out / ROOM, evidence.to_json({"synthetic": WORDS, **room}))

    rng = np.random.RandomState(3)                            # numpy promises that its numbers stay, not default_rng's
    log = hardware.PositionLog(out / LOG, 1000 * MTP_S, "assumed", f"{ROOM} made {MADE}")
    missed, before = 99, None
    for k in range(round(60 * END_S)):
        t = k / 60 + rng.uniform(-0.001, 0.001)
        noise, late, wait = rng.normal(0, 0.002, 2), rng.normal(0, 0.008, 2), rng.uniform(0.004, 0.009)
        if SILENT_S[0] <= t < SILENT_S[1]:
            continue
        coasts, there = COASTS_S[0] <= t < COASTS_S[1], SEEN_S <= t < HIDDEN_S
        r = SimpleNamespace(status="ball (coasting)" if coasts else "ball" if there else "no ball",
                            ball_m=path(t) + noise if there else None, marker_m=None, reason=None)
        missed = 0 if r.status == "ball" else missed + 1
        if there and t - SEEN_S > 0.05 and missed < 4:
            r.marker_m = path(t + MTP_S) + late
        else:
            r.reason = "no usable position in the 110 ms before the target time" if t > SEEN_S else "no position yet"
        log.add(t, r, None if before is None else t - before - 1 / 60 + wait, "; " + WORDS)
        before = t
    log.close()
    evidence.utc = lambda: "2026-01-01T00:00:00Z"
    evidence.write_manifest(out / LOG, "position_log", session="synthetic", trial="synthetic-throw",
                            calibration=out / ROOM, settings={"synthetic": WORDS})


if __name__ == "__main__":
    if len(sys.argv) > 1:
        make(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            make(Path(tmp))
            to = Path(__file__).resolve().parents[1] / "livewall" / "replay" / "example"
            for f in Path(tmp).iterdir():
                (to / f.name).write_bytes(f.read_bytes())
