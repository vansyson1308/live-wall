"""The recorded trial: ask it what was measured at source time t. Agent-owned (system side).

    trial = load("throw.csv", "room.json")       a Trial, or NotEnough / ValueError with the reason
    trial.at(t) -> State                         the same t gives the same State, whatever was asked before

Source time is `picture_time_s` of the log: seconds from the first picture. Nothing here knows how fast it is played.

What was measured. Only a row with status "ball" has a position. An unbroken run is a row of measurements, each at most
GAP_STEPS normal intervals and never more than MAX_STEP_S after the one before. So one picture that is missing, or one
without a measured ball, ends the run: no line joins two runs and nothing is filled in. At a steady 60 fps that is a
step of more than 25 ms.

The normal interval of a step is the median of the NEAR steps up to it, or of the NEAR from it on if that is longer. It
is not one number for the log, because a camera goes from 60 to 30 pictures a second when the ball leaves the light, and
a computer can be slow for a while. For a few steps after such a change one missing picture can go unnoticed. Rows
without a ball do not count: how slow it was then says nothing about the throw.

How long a measurement stands. Inside a run until the next row, at the end of a run for the normal interval and not past
the next row; never longer than MAX_STEP_S. After that State has no position, but a reason. The position is the measured
one, not one between two rows: a cursor moves in steps of the camera's pictures, also in slow motion.

Velocity. LiveKinematics gets the measured rows of the log with their own times, and is reset at the start of every run.
So there is none in the first samples of a run (its warm-up, 9 samples), and none from across a gap. It is in metres per
second of the real throw. The speed of the replay is not known here and cannot change it.

The marked rectangle (`rect`) is the one of the 4 tape marks of the calibration, for the diagram. It is inside the
projected picture and does not say where the picture is: that is spatial.py.

NotEnough: the log names another calibration (`link` is "unverified" if nobody can say). It has no run of MIN_RUN
measurements: too few for any velocity, and no path to look at. Or nowhere MIN_RUN of them came at 25 a second (SLOW_S):
then the path between two measurements is a guess. Damaged: there is no such file, the log is not the one that its
manifest was written for, or that manifest cannot be used.

`video`: no row says how long the app waited for its picture, as only `app --video` writes it. Such a log comes from a
film and not from a session at the wall. It can be shown, and the picture says what it is.
"""
from __future__ import annotations

import math
import re
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from livewall import hardware
from livewall.evidence import calibration_link, manifest_of
from livewall.kinematics import LiveKinematics
from livewall.poslog import PositionRows, read_log
from livewall.projector import MAX_COORD_M

GAP_STEPS = 1.5              # one missing picture makes 2; a camera's jitter does not reach half an interval
MAX_STEP_S = 0.050           # whatever is normal for the log: a ball at 3 m/s flies 15 cm in this time
SLOW_S = 0.040               # to the millisecond: at least 25 pictures a second
NEAR = 9
MIN_RUN = LiveKinematics().window
LEAD_S = 0.5                 # the replay starts this long before the first measurement, if the log does
OLD = "the last measurement is too old"
BEFORE, AFTER = "before the first picture", "after the last picture"


class NotEnough(ValueError):
    """The log cannot be shown. The text is for the operator, `vi` for the class."""

    def __init__(self, text: str, vi: str):
        super().__init__(text)
        self.vi = vi


class Damaged(NotEnough):
    """The log is not there, or it or its manifest is not as it was written: a fault of the files, not a throw that was
    measured badly."""


@dataclass(frozen=True)
class State:
    """What the log says about source time t. Positions in wall metres, x right, y up."""
    t: float                                      # the source time that was asked for
    row: int | None                               # row of the log whose measurement stands at t. None: there is none
    xy_m: tuple[float, float] | None              # its position
    v_mps: tuple[float, float] | None             # its velocity, None if unknown
    why: str | None                               # why there is no position; None if there is one
    v_why: str | None                             # why there is no velocity; None if there is one
    trail: tuple[tuple[int, int], ...]            # the runs so far: trial.xy[first:stop] of each, never joined
    markers: int                                  # how many of trial.marker_xy were due by t (diagnosis only)


@dataclass(frozen=True, eq=False)
class Trial:
    """One recorded log. All arrays are read-only, one entry per row of the log."""
    t: np.ndarray
    xy: np.ndarray                                # n x 2, wall metres; NaN where nothing was measured
    status: tuple[str, ...]
    until: np.ndarray                             # the measurement of row i stands for t[i] <= t < until[i]
    runs: tuple[tuple[int, int], ...]             # unbroken runs of measurements, [first, stop) rows
    v: np.ndarray                                 # n x 2, m/s; NaN: unknown
    v_why: tuple[str | None, ...]
    marker_t: np.ndarray                          # only the rows with a marker: the moment it was for ...
    marker_xy: np.ndarray                         # ... and where the ball was expected then: a prediction
    frame_s: float                                # the normal interval between two pictures of the runs
    rect: tuple[float, float, float, float]       # x, y of the bottom left mark, width, height (m)
    start_s: float                                # what is worth playing: LEAD_S before the first measurement ...
    end_s: float                                  # ... until the last one no longer stands
    link: str                                     # "verified" or "unverified": does the calibration belong to the log?
    link_why: str
    synthetic: bool                               # the room file says that no camera was used
    video: bool                                   # the pictures came from a film, not from a camera at the wall

    def at(self, t: float) -> State:
        t = float(t)
        if not math.isfinite(t):
            raise ValueError(f"no source time: {t}")
        i = bisect_right(self.t, t) - 1
        trail = tuple((a, min(b, i + 1)) for a, b in self.runs if a <= i)
        markers = bisect_right(self.marker_t, t)
        if i >= 0 and self.t[i] <= t < self.until[i]:
            v = None if self.v_why[i] else tuple(self.v[i].tolist())
            return State(t, i, tuple(self.xy[i].tolist()), v, None, self.v_why[i], trail, markers)
        why = BEFORE if i < 0 else self.status[i] if self.status[i] != "ball" else \
            OLD if i + 1 < len(self.t) else AFTER
        return State(t, None, None, None, why, why, trail, markers)

    def uv(self, xy_m) -> tuple[float, float]:
        """(u, v_down): 0..1 across the marked rectangle from the left, and down from its top. Outside it is outside
        0..1, never moved to the edge."""
        x, y, w, h = self.rect
        return (float(xy_m[0]) - x) / w, 1 - (float(xy_m[1]) - y) / h


def load(log, calib) -> Trial:
    """The Trial of a position log and the calibration it was made with."""
    room, log = hardware.read_room(calib), Path(log)
    if not log.is_file():
        raise Damaged(f"there is no file {log}", "Không tìm thấy bản ghi")
    try:
        manifest_of(log)                                      # calibration_link calls these files a mismatch too
    except ValueError as e:
        raise Damaged(str(e), "Bản ghi hoặc tệp mô tả đi kèm đã bị thay đổi hoặc hỏng") from e
    link = calibration_link(log, calib)
    if link[0] != "mismatch" and log.stat().st_size < 1000 \
            and log.read_bytes().strip() in (b"", ",".join(hardware.LOG_COLUMNS).encode()):
        raise NotEnough(f"{log.name} has no rows: no picture came from the camera",
                        "Bản ghi trống: camera chưa gửi hình nào")
    rows = read_log(log) if link[0] != "mismatch" else None
    if rows and link[0] == "unverified":                      # an older log has only the words of its last column
        made = re.search(r" made (\d{4}-\d\d-\d\d \d\d:\d\d)", rows.calibration[0])
        if made and room.get("made", made[1]) != made[1]:
            link = "mismatch", (f"{log.name} was made with a calibration of {made[1]}, {Path(calib).name} is of "
                                f"{room['made']}")
    if link[0] == "mismatch":
        raise NotEnough(link[1], "Bản ghi này không đi cùng tệp hiệu chuẩn đã chọn")
    return make_trial(rows, room, link)


def make_trial(rows: PositionRows, room: dict, link=("unverified", "nobody said which calibration it had")) -> Trial:
    t, xy, ball = np.array(rows.t, float), np.array(rows.xy, float), rows.measured
    if not ball.any():
        raise NotEnough("no row of the log has a measured position", "Không đo được vị trí nào của bóng")
    if np.nanmax(np.abs(xy)) > MAX_COORD_M:
        raise ValueError(f"a position more than {MAX_COORD_M:g} m away: these are not wall metres")
    steps, both = np.diff(t), ball[:-1] & ball[1:]
    moved = both & (steps > 0)
    normal = np.full(len(steps), np.nan)
    normal[moved] = _normal(steps[moved])
    joined = both & (steps <= np.fmin(GAP_STEPS * normal, MAX_STEP_S) + 1e-9)       # one that came twice is no gap
    first, last = ball & ~np.r_[False, joined], ball & ~np.r_[joined, False]
    runs = tuple(zip(np.flatnonzero(first).tolist(), (np.flatnonzero(last) + 1).tolist()))
    longest, n = max(b - a for a, b in runs), MIN_RUN - 1
    if longest <= n:
        raise (too_slow(np.median(steps[moved])) if moved.any() else None) or NotEnough(
            f"at most {longest} measured positions without a gap, {MIN_RUN} are needed",
            f"Bóng chỉ được đo {longest} lần liên tiếp, cần ít nhất {MIN_RUN} lần")
    if no := too_slow(min((t[a + n:b] - t[a:b - n]).min() / n for a, b in runs if b - a > n)):
        raise no
    if not (joined & moved).any():
        raise NotEnough("the measurements all have the same time", "Bản ghi quá ngắn")
    frame_s = float(np.median(steps[joined & moved]))
    stands = np.r_[frame_s, np.where(moved, np.fmin(normal, MAX_STEP_S), frame_s)]
    until = np.r_[t[1:], np.inf]
    until[last] = np.minimum(until, t + stands)[last]
    until[~ball] = t[~ball]
    v, v_why = _velocities(t, xy, runs)
    due = np.isfinite(rows.marker_t)
    seen = np.flatnonzero(ball)
    for a in (arrays := (t, xy, until, v, np.array(rows.marker_t[due]), np.array(rows.marker_xy[due]))):
        a.setflags(write=False)
    t, xy, until, v, marker_t, marker_xy = arrays
    return Trial(t=t, xy=xy, status=tuple(rows.status), until=until, runs=runs, v=v, v_why=v_why, marker_t=marker_t,
                 marker_xy=marker_xy, frame_s=frame_s, rect=rect_of(room),
                 start_s=max(float(t[0]), float(t[seen[0]]) - LEAD_S), end_s=float(until[seen[-1]]),
                 link=link[0], link_why=link[1], synthetic=bool(room.get("synthetic")),
                 video=not np.isfinite(rows.waited_ms).any())


def too_slow(step_s: float) -> NotEnough | None:
    """The reason, if this mean interval between two pictures is too long for a path."""
    if round(step_s, 3) <= SLOW_S:
        return None
    fps = round(1 / step_s, 1)
    return NotEnough(f"only {fps:g} pictures a second where the ball was measured, {1 / SLOW_S:.0f} are needed: is the "
                     "computer busy, or the light too dim for the camera?",
                     f"Máy chỉ kịp {fps:g} hình mỗi giây, cần ít nhất {1 / SLOW_S:.0f}".replace(".", ","))


def _normal(steps: np.ndarray) -> np.ndarray:
    """The normal interval at each of these steps."""
    if not len(steps):
        return steps
    k, i = min(NEAR, len(steps)), np.arange(len(steps))
    block = np.median(np.lib.stride_tricks.sliding_window_view(steps, k), axis=1)
    return np.maximum(block[np.maximum(i - k + 1, 0)], block[np.minimum(i, len(block) - 1)])


def _velocities(t, xy, runs):
    """LiveKinematics on the measured rows, reset at every run: (n x 2 m/s, why there is none for each row)."""
    v, why = np.full(xy.shape, np.nan), ["no measured position"] * len(t)
    live = LiveKinematics(max_gap_s=MAX_STEP_S + 1e-6)                          # inside a run it sees no gap of its own
    for a, b in runs:
        live.reset()
        for i in range(a, b):
            got = live.push(t[i], xy[i])
            why[i] = live.reason
            if got is not None:
                v[i] = got
    return v, tuple(why)


def rect_of(room: dict) -> tuple[float, float, float, float]:
    """x, y of the bottom left tape mark, width and height of the rectangle of the 4 marks (m)."""
    try:
        marks = room["marks_m"] if "marks_m" in room else [[0, 0], [room["width_m"], room["height_m"]]]
        marks = np.asarray(marks, float)
        (x, y), (w, h) = marks.min(0).tolist(), np.ptp(marks, 0).tolist()
    except (KeyError, TypeError, ValueError):
        w = h = math.nan
    if not (0 < w < MAX_COORD_M and 0 < h < MAX_COORD_M):
        raise ValueError("the calibration does not say how large the rectangle of the 4 marks is: calibrate again")
    return x, y, w, h
