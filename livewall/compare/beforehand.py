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

FILM_S = 4.0                 # with the ball in view: about one motion. 200 clicks need 0.83 s of it at 240 fps, and MANY_LATE of
                             # 4 s is less than half of that: no film, however short, is refused for the times of a "usable" log
AT_ONCE_MS = 1.0             # no camera is waited for: the picture was there already
AGAIN, BETTER = "for compare: record again now: ", "for compare: better once more: "
WHY = {rows.LATE: ("this computer was too busy (close other programs)", "be left out"),
       rows.GAP: ("the camera left out pictures (more light, 1280x720 or less)", "count as infinitely far")}


def line(path) -> str:
    """One line for the operator about the position log at `path`, which is closed: what to do, then why."""
    try:
        log = read_log(path)
        wait = log.waited_ms[np.isfinite(log.waited_ms)]
        if len(wait) and np.median(wait) < AT_ONCE_MS:
            return AGAIN + ("this computer was too busy the whole time, nearly every picture had to wait for it: close other "
                            "programs, or calibrate with a smaller picture")
        if (found := worst(rows.path_of(log))) is None:
            raise Refused("the ball was never measured in it")
    except (Refused, ValueError) as e:                        # whole: its end helps who did make the computer busy
        return f"{AGAIN}this log will be refused: {e}"
    percent, state, film, begin, end = found
    if percent <= 100 * report.MANY_LATE:
        return (f"for compare: usable as far as its times go: at most {percent} % of the clicks lost in any {film:.2g} s. Film "
                "and motion are judged after the clicks")
    why, lost = WHY[state]
    # with more than this beside late rows compare refuses, with this many in gaps the median is infinite
    verdict = AGAIN if percent >= 100 * (1 - report.LEAST_USED) else BETTER
    return (f"{verdict}{why}: up to {percent} % of the clicks in {film:.2g} s would {lost}, between {ceil(begin - 1e-6)} and "
            f"{floor(end + 1e-6)} s before the end. If you did not film then, the log can be used")


def worst(path: rows.Path) -> tuple[int, str, float, float, float] | None:
    """(% of the clicks lost in the worst FILM_S; to what most of them; the seconds looked at, fewer if the ball was not in
    view for so long; begin and end of all the time in which a film loses more than MANY_LATE, s before the last picture).
    None if the ball was never measured. Time without a ball does not count: nobody can click there. Between two rows
    rows.look_up says the same everywhere, so one moment stands for all."""
    long, ball = np.diff(path.t), np.isfinite(path.xy[:, 0])
    state, _, _ = rows.look_up(path, path.t[:-1] + long / 2)
    long = np.where(ball[:-1] | ball[1:], long, 0)
    seen, late, gap = (np.r_[0, np.cumsum(np.where(k, long, 0))] for k in (True, state == rows.LATE, state == rows.GAP))
    if not seen[-1]:
        return None
    film = min(FILM_S, seen[-1])
    late, gap = (v - np.interp(seen - film, seen, v) for v in (late, gap))        # in the film that ends at each row
    percent = np.ceil(100 * (late + gap) / film - 1e-6)
    i, begin, end = percent.argmax(), 0.0, 0.0
    if len(bad := np.flatnonzero(percent > 100 * report.MANY_LATE)):
        lost = np.flatnonzero((long > 0) & np.isin(state, (rows.LATE, rows.GAP)))
        lost = lost[(seen[lost + 1] > seen[bad[0]] - film) & (lost < bad[-1])]
        begin, end = path.t[-1] - path.t[[lost[0], lost[-1] + 1]]
    return int(percent[i]), rows.LATE if late[i] >= gap[i] else rows.GAP, float(film), float(begin), float(end)
