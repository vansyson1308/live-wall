"""What `compare` will say about the waiting times of a log, said when `app --projector` ends: in the room, where the ball can
be thrown again, and not at home after 200 clicks.

Only the times are looked at, with the rules of `rows` and the limits of `report`. Whether the motion can be compared, and
whether a film fits to this log, nobody knows before the clicks. So the line never says more than "usable as far as its times
go", and it says nothing about where the log has the ball: whoever clicks later must not know that.

The share is that of the time in which the ball was measured, because a click needs a ball that can be seen. The film may show
a part of this time only, so what `compare` counts in the end can be more or less.
"""
from __future__ import annotations

import numpy as np

from livewall.compare import report, rows
from livewall.hardware import Refused
from livewall.poslog import read_log

AFTER = "Film and motion are judged after the clicks"


def line(path) -> str:
    """One line for the operator about the position log at `path`, which is closed."""
    try:
        share = beside_late_rows(rows.path_of(read_log(path)))
        if share is None:
            raise Refused("the ball was never measured in it")
    except (Refused, ValueError) as e:                        # whole: its end helps who did make the computer busy
        return f"for compare: this log will be refused: {e}. Record again now"
    percent = f"{100 * share:.0f} %"
    if share > 1 - report.LEAST_USED:
        return (f"for compare: this log will probably be refused: {percent} of the time with a measured ball lies beside late "
                "rows, this computer was too busy. Close other programs, make it busy only before the motion, and record "
                "again now")
    if share > report.MANY_LATE:
        return (f"for compare: usable as far as its times go, but about {percent} of the clicks will be lost beside late rows: "
                f"better record once more. {AFTER}")
    return f"for compare: usable as far as its times go, {percent} beside late rows. {AFTER}"


def beside_late_rows(path: rows.Path) -> float | None:
    """The share of the time with a measured ball in which rows.look_up calls every moment late; None without such a time.
    Between two rows its answer is the same everywhere, so one moment stands for all. The ball counts as there if one of the
    two rows has measured it."""
    long, measured = np.diff(path.t), np.isfinite(path.xy[:, 0])
    state, _, _ = rows.look_up(path, path.t[:-1] + long / 2)
    long = np.where(measured[:-1] | measured[1:], long, 0)
    return float(long[state == rows.LATE].sum() / long.sum()) if long.sum() else None
