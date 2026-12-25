"""The log as a path that a time can be looked up in (HANDOFF section 5, steps 3 and 7). Pure functions, wall metres.

path_of(rows) -> Path, or Refused. A row without a wait, or with less than half of the usual wait, is older than its time
says: it is `late`. That can only be told if the computer was once so busy that a wait fell below a quarter of the median;
a log without such a moment is refused, because its late rows look like good ones.

look_up(path, at) says for each time which two rows of the ORIGINAL log enclose it, and only then asks about these rows:

    LATE       one of them is late: this time is not used at all
    OUTSIDE    before the first or after the last row
    LOST       one of them has no measured position (lost ball, coasting tracker)
    GAP        they are more than MAX_GAP_S apart: no picture came
    MEASURED   the position in between, on the straight line

The order matters. A late row is never dropped first: its neighbours would then look like neighbours of each other, and a
time beside it like an ordinary one. A time that falls on a row exactly needs that row only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from livewall.hardware import Refused

MAX_GAP_S = 0.025            # never a straight line over more than this
MIN_WAIT_SHARE = 0.25        # the smallest wait must be below this share of the median, or late rows cannot be told ...
LATE_SHARE = 0.5             # ... and a row with less than this share is late
MEASURED, LATE, OUTSIDE, LOST, GAP = "measured", "late row", "outside the log", "no measured position", "gap in the log"
TICK_S = 1e-6                # the log's times have four decimals: 0.0250 apart is not more than 25 ms


@dataclass(frozen=True, eq=False)
class Path:
    t: np.ndarray             # s
    xy: np.ndarray            # n x 2, m; NaN where nothing was measured
    late: np.ndarray          # bool
    median_wait_ms: float = float("nan")
    least_wait_ms: float = float("nan")


def path_of(rows) -> Path:
    """The Path of poslog.PositionRows. Refused if the late rows cannot be told from the others."""
    wait = rows.waited_ms[np.isfinite(rows.waited_ms)]
    if len(wait) < 2:
        raise Refused("the log has no waiting times: its late rows cannot be told from good ones")
    median, least = float(np.median(wait)), float(wait.min())
    if not least < MIN_WAIT_SHARE * median:
        raise Refused(f"the smallest wait for a picture is {least:.1f} ms, not below a quarter of the median "
                      f"({median:.1f} ms): late rows cannot be told from good ones. In every log the computer must be made "
                      "very busy once, for a second. If it was, calibrate with a smaller picture and film again")
    step = float(np.median(np.diff(rows.t))) if len(rows) > 1 else np.inf
    if step > MAX_GAP_S + TICK_S:
        raise Refused(f"the log has a picture every {1000 * step:.0f} ms only. More than {1000 * MAX_GAP_S:.0f} ms are "
                      "never bridged, so no click could be compared: the camera must deliver 60 pictures per second "
                      "(more light, 1280x720 or less)")
    late = ~(rows.waited_ms >= LATE_SHARE * median)           # also where there is none
    return Path(rows.t, rows.xy, late, median, least)


def brackets(t, at) -> tuple[np.ndarray, np.ndarray]:
    """The rows (first, second) that enclose each time; the same row twice for a time that falls on it; -1, -1 outside."""
    at = np.asarray(at, float)
    a = np.searchsorted(t, at, side="right") - 1
    b = np.minimum(a + 1, len(t) - 1)
    out = (a < 0) | (at > t[-1])
    a = np.where(out, 0, a)
    b = np.where(t[a] == at, a, b)
    return np.where(out, -1, a), np.where(out, -1, b)


def look_up(path: Path, at) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(state of each time, position or NaN, its two rows)."""
    a, b = brackets(path.t, at)
    step = path.t[b] - path.t[a]
    f = np.where(step > 0, (at - path.t[a]) / np.where(step > 0, step, 1), 0.0)
    xy = path.xy[a] + f[:, None] * (path.xy[b] - path.xy[a])
    lost = np.isnan(path.xy[a, 0]) | np.isnan(path.xy[b, 0])
    state = np.select([a < 0, path.late[a] | path.late[b], lost, step > MAX_GAP_S + TICK_S],
                      [OUTSIDE, LATE, LOST, GAP], MEASURED)
    return state, np.where((state == MEASURED)[:, None], xy, np.nan), np.stack([a, b], 1)
