"""Reading the position log of `app --projector --log-positions` (livewall/hardware.py writes it). Agent-owned.

read_log(path) -> PositionRows, or ValueError with the line and the reason. Nothing is repaired, guessed or filled in: a
file that a spreadsheet has saved again, that ends in the middle of a row or that contradicts itself is refused. A
number must look exactly as the app writes it (4 decimals for times and positions, 1 for the wait): 1.5400 that was read
with a decimal comma comes back as 15400, and 1.54 may be 1.5449. Exchanged columns or an edited digit cannot be noticed
here: that is what the manifest is for (evidence.py). What the columns mean is in the docstring of livewall/hardware.py.
The two points that matter most here:

- Only a row with status "ball" has a measured position (`measured`). A coasting tracker, a lost ball and the marker's
  position never stand in for one: `xy` is NaN there.
- `t` is when the app got the picture. The camera took it earlier, by an unknown time that is the same in every row for
  which the app had to wait. `waited_ms` is NaN where the log has no wait.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from livewall.hardware import LOG_COLUMNS

STATUSES = ("ball", "ball (coasting)", "no ball", "no frame")
MAX_BYTES = 200 << 20                                         # about 6 hours; a longer file is no position log
FORMATS = {"picture_time_s": ".4f", "waited_for_picture_ms": ".1f", "measured_x_m": ".4f", "measured_y_m": ".4f",
           "marker_time_s": ".4f", "marker_x_m": ".4f", "marker_y_m": ".4f", "motion_to_photon_ms": "g"}
_NUMBER = re.compile(r"-?\d+(\.\d+)?(e[+-]\d+)?")            # float() also takes "nan", "1_000" and spaces
_NEVER = re.compile(r'["#\t\r\v\f\0\x1c-\x1f]')              # PositionLog replaces them
_NOTE = re.compile(r"; pictures of .*")                       # added to the calibration while the size is another one


@dataclass(frozen=True, eq=False)
class PositionRows:
    t: np.ndarray                 # s from the first picture; never decreases
    waited_ms: np.ndarray         # NaN: none in the log
    status: tuple[str, ...]
    xy: np.ndarray                # n x 2, wall metres; NaN where nothing was measured
    marker_t: np.ndarray          # NaN: no marker
    marker_xy: np.ndarray         # n x 2, a prediction for marker_t
    no_marker_reason: tuple[str, ...]
    motion_to_photon_ms: float
    motion_to_photon_source: str
    calibration: tuple[str, ...]  # one text per row: the app adds a note when the picture is not as in the calibration

    @property
    def measured(self) -> np.ndarray:
        return np.isfinite(self.xy[:, 0])

    def __len__(self) -> int:
        return len(self.t)


def read_log(path) -> PositionRows:
    p = Path(path)
    try:
        if p.stat().st_size > MAX_BYTES:
            raise ValueError(f"{p.name}: too large for a position log")
        raw = p.read_bytes()
    except OSError as e:
        raise ValueError(f"cannot read {p}: {e.strerror or e}") from e
    return parse_log(raw, p.name)


def parse_log(raw: bytes, name: str = "the log") -> PositionRows:
    def refuse(line, why):
        raise ValueError(f"{name}, line {line}: {why}")

    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise ValueError(f"{name} is not a position log as the app writes it (letters that are not ASCII)") from None
    if not text.endswith("\n"):
        raise ValueError(f"{name} ends in the middle of a row" if text else f"{name} is empty")
    lines = text[:-1].split("\n")
    if lines[0] != ",".join(LOG_COLUMNS):
        refuse(1, "these are not the columns of a position log. Has another program saved it again?")
    if len(lines) < 2:
        raise ValueError(f"{name} has no rows")
    for i, line in enumerate(lines[1:]):
        if m := _NEVER.search(line):
            refuse(i + 2, f"the app never writes {m[0]!r}. Has another program saved it again?")
    rows = []
    for i, line in enumerate(lines[1:]):
        c = line.split(",")
        if len(c) != len(LOG_COLUMNS):
            refuse(i + 2, f"{len(c)} cells instead of {len(LOG_COLUMNS)}")
        c = dict(zip(LOG_COLUMNS, c))
        n = {}
        for k, form in FORMATS.items():
            if c[k] and not _NUMBER.fullmatch(c[k]):
                refuse(i + 2, f"{k} is {c[k]!r}, not a number")
            n[k] = float(c[k]) if c[k] else np.nan
            if c[k] and f"{n[k]:{form}}" != c[k]:
                refuse(i + 2, f"{k} is {c[k]!r}, the app writes it like {1.54:{form}}. Has another program saved it?")
        if c["frame"] != str(i):
            refuse(i + 2, f"frame {c['frame']!r} where {i} should be: rows are missing or in another order")
        if not n["picture_time_s"] >= (rows[-1]["picture_time_s"] if rows else 0):
            refuse(i + 2, "picture_time_s is missing or goes back")
        if not i and n["picture_time_s"]:
            refuse(i + 2, "the first picture is not at 0 s: the beginning is missing")
        if n["waited_for_picture_ms"] < 0:
            refuse(i + 2, "a negative wait")
        if c["status"] not in STATUSES:
            refuse(i + 2, f"unknown status {c['status']!r}")
        ball = np.isfinite([n["measured_x_m"], n["measured_y_m"]])
        if ball.any() != ball.all() or ball.any() != (c["status"] == "ball"):
            refuse(i + 2, "status and measured position contradict each other")
        marker = np.isfinite([n["marker_time_s"], n["marker_x_m"], n["marker_y_m"]])
        if marker.any() != marker.all() or marker.any() and c["no_marker_reason"]:
            refuse(i + 2, "half a marker, or a marker and a reason for none")
        if not marker.any() and not c["no_marker_reason"]:
            refuse(i + 2, "no marker and no reason for it")
        mtp_s = n["motion_to_photon_ms"] / 1000
        if not mtp_s > 0:
            refuse(i + 2, "no motion-to-photon time")
        late = n["marker_time_s"] - n["picture_time_s"] - mtp_s                 # rounded: 4 decimals, and 6 digits (g)
        if marker.any() and abs(late) > 1.01e-4 + 5e-6 * mtp_s + 1e-12 * n["picture_time_s"]:
            refuse(i + 2, "marker_time_s is not picture_time_s and the motion-to-photon time")
        now = c["motion_to_photon_ms"], c["motion_to_photon_source"], _NOTE.sub("", c["calibration"])
        if rows and now[:2] != origin[:2]:
            refuse(i + 2, "another motion-to-photon time than in the rows before: two logs in one file?")
        if rows and now[2] != origin[2]:
            refuse(i + 2, "another calibration than in the rows before: two logs in one file, or half a row?")
        origin = now
        rows.append({**c, **n})

    def col(*names):
        a = np.array([[r[k] for k in names] for r in rows], float)
        a = a[:, 0] if len(names) == 1 else a
        a.setflags(write=False)
        return a

    return PositionRows(t=col("picture_time_s"), waited_ms=col("waited_for_picture_ms"),
                        status=tuple(r["status"] for r in rows), xy=col("measured_x_m", "measured_y_m"),
                        marker_t=col("marker_time_s"), marker_xy=col("marker_x_m", "marker_y_m"),
                        no_marker_reason=tuple(r["no_marker_reason"] for r in rows),
                        motion_to_photon_ms=rows[0]["motion_to_photon_ms"], motion_to_photon_source=origin[1],
                        calibration=tuple(r["calibration"] for r in rows))
