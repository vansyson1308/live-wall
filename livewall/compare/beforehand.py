"""What `compare` will say about the waiting times of a log, said when `app --projector` ends: in the room, where the ball can
be thrown again, and not at home after 200 clicks.

Only the times are looked at, with the rules of `rows` and the limits of `report`. Whether the motion can be compared, and
whether a film fits to this log, nobody knows before the clicks. The line says when something was wrong, never where the
ball was: whoever clicks later must not know that.

Clicks are lost beside late rows (they are left out) and in gaps, where the camera left out a picture (they count as
infinitely far). The film shows a part of the log, and which one the app cannot know. A share of the whole log misleads both
ways: a minute in good order hides a bad throw, and a busy second that nobody filmed looks like a bad log. So the worst
FILM_S decide, and the line says when the bad time was: the operator knows when the film ran.
"""
from __future__ import annotations

from math import ceil, floor

import numpy as np

from livewall.compare import report, rows
from livewall.hardware import Refused
from livewall.poslog import read_log

FILM_S = 4.0                 # with the ball in view: about one motion. MANY_LATE of it is less than half of the 0.83 s that 200
                             # clicks need at 240 fps: with a "usable" log a film in ONE piece, at up to 240 fps, with the ball
                             # measured, does not lose half of its clicks. Below about 2 s it can still be refused: the rest shows
                             # too little motion. So can short throws that are marked one by one
AT_ONCE_MS = 1.0             # no camera is waited for: the picture was there already
AGAIN, BETTER = "for compare: record again now: ", "for compare: better once more: "
WHY = {rows.LATE: ("this computer was too busy (close other programs)", "be left out"),
       rows.GAP: ("the camera left out pictures (more light, 1280x720 or less)", "count as infinitely far")}


def line(path) -> str:
    """One line for the operator about the position log at `path`, which is closed: what to do, then why."""
    try:
        log = read_log(path)
        found = worst(rows.path_of(log))
    except ValueError as e:
        return f"{AGAIN}this log will be refused: {e}"
    except Refused as e:                                      # its end helps who did make the computer busy for a second
        wait = log.waited_ms[np.isfinite(log.waited_ms)]
        return AGAIN + ("this computer was too busy the whole time, nearly every picture had to wait for it: close other "
                        "programs, or calibrate with a smaller picture" if len(wait) and np.median(wait) < AT_ONCE_MS else
                        f"this log will be refused: {e}")
    if found is None:
        return f"{AGAIN}this log will be refused: the ball was never measured in it"
    percent, state, film, times = found
    if percent <= 100 * report.MANY_LATE:
        return (f"for compare: usable as far as its times go: at most {percent} % of the clicks lost in any {film:.2g} s. Film "
                "and motion are judged after the clicks")
    why, lost = WHY[state]
    # with more than this beside late rows compare refuses, with this many in gaps the median is infinite
    verdict = AGAIN if percent >= 100 * (1 - report.LEAST_USED) else BETTER
    times = times if len(times) <= 3 else [(times[0][0], times[-1][1])]
    when = " and between ".join(f"{ceil(a - 1e-6)} and {floor(b + 1e-6)} s" for a, b in times)
    return (f"{verdict}{why}: up to {percent} % of the clicks in {film:.2g} s would {lost}, between {when} before the app ended. "
            "If you did not film then, its times are good")


def worst(path: rows.Path) -> tuple[int, str, float, list] | None:
    """(% of the clicks lost in the worst FILM_S; to what most of them; the seconds looked at, fewer if the ball was not in
    view for so long; every time in which a film loses more than MANY_LATE, from and to, s before the last picture). None if
    the ball was never measured. Between two rows rows.look_up says the same everywhere, so one moment stands for all.
    Time without a measured ball does not count: mostly it was not in view. A ball that only the phone saw is missed here. But
    after a hole the tracker does not find the ball at once, so a hole with the ball at one end is a gap: look_up calls it lost,
    and compare counts both as infinitely far."""
    long, ball = np.diff(path.t), np.isfinite(path.xy[:, 0])
    state, _, _ = rows.look_up(path, path.t[:-1] + long / 2)
    state = np.where((state == rows.LOST) & (long > rows.MAX_GAP_S + rows.TICK_S), rows.GAP, state)
    long = np.where(ball[:-1] | ball[1:], long, 0)
    seen, late, gap = (np.r_[0, np.cumsum(np.where(k, long, 0))] for k in (True, state == rows.LATE, state == rows.GAP))
    if not seen[-1]:
        return None
    film = min(FILM_S, seen[-1])
    late, gap = (v - np.interp(seen - film, seen, v) for v in (late, gap))        # in the film that ends at each row
    percent = np.ceil(100 * (late + gap) / film - 1e-6)
    i, times = percent.argmax(), []
    if len(bad := np.flatnonzero(percent > 100 * report.MANY_LATE)):
        lost = np.flatnonzero((long > 0) & np.isin(state, (rows.LATE, rows.GAP)))
        apart = np.diff(bad) > 1                              # a film in between is good: first and last lost moment of each
        a = path.t[lost[np.searchsorted(seen[lost + 1], seen[bad[np.r_[True, apart]]] - film, "right")]]
        b = path.t[lost[np.searchsorted(lost, bad[np.r_[apart, True]]) - 1] + 1]
        apart = a[1:] > b[:-1]
        times = [(float(v), float(w)) for v, w in path.t[-1] - np.c_[a[np.r_[True, apart]], b[np.r_[apart, True]]]]
    return int(percent[i]), rows.LATE if late[i] >= gap[i] else rows.GAP, float(film), times
