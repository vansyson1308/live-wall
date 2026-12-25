"""The preset "Con lắc nhanh nhất ở đâu?" of the lesson: one clean swing of a ball on a string. Agent-owned.

    parts = propose(trial)            rows (first, stop) from one turning point to the next, clean swings first
    s = examine(trial, first, stop)   a Swing. s.why: why there is no answer from this part, None if there is one
    result(trial, s)                  the two lines for the class: where it was fastest, and the three speeds
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from livewall.replay import draw
from livewall.replay.flight import SHORT, G, time_dots
from livewall.replay.gravity import HOLE
from livewall.replay.timeline import Trial, too_slow

TITLE, QUESTION = "Con lắc nhanh nhất ở đâu?", "Chấm thưa nhất ở đâu?"
PLACES = {"left": "Trái", "middle": "Giữa", "right": "Phải"}
IN = "bên trái", "giữa", "bên phải"
NO_SWING, SMALL = "Không giống một lượt vung trọn của con lắc", "Con lắc vung quá nhẹ"
SAME = "Chênh lệch nhỏ hơn sai số đo"
VI = NO_SWING, SMALL, SAME
# The limits come from simulated swings: 0.5 to 1.6 m, 10 to 40 degrees, 30 and 60 pictures/s, noise 2 to 4 mm.
TURN_M = 0.05                # x must come back this far: then it was a turning point, and no noise
MIN_ROWS, MIN_DOTS = 12, 5   # four dots have only three distances to compare
EDGE_S = 0.1                 # from an end of the part to the turning point: one time dot
OFF_M = 0.010                # 95 % of the swings are less than 7.5 mm off; half circles and hands mostly more than 10
RISE_M = 0.015               # below it the noise is a tenth of the height of the ends, and says nothing about a hand
RISE = 0.87, 1.15            # height of the ends / that of a pendulum: 0.86 to 1.08 for 98 % of swings along the wall;
#                              1.3 with a plane turned by 30 degrees, 1.9 by 45. 20 degrees make a speed 6 % too small
STILL = 0.2                  # m/s; the error of the speed at the ends is below 0.18 for 99 %
CLOSE = 0.3                  # m/s; the error in the middle is below 0.21 for 95 %, below 0.28 for 99 %


@dataclass(frozen=True)
class Swing:
    first: int                                    # rows of the trial, [first, stop); both ends are turning points
    stop: int
    why: str | None                               # why there is no answer, for the operator
    vi: str | None                                # ... and for the class
    places: tuple[int, ...] = ()                  # rows: at the left end, halfway between the ends, at the right end

    @property
    def top(self) -> int | None:
        """As that of a Flight: None says that there is no answer."""
        return self.places[1] if self.places else None


def _fit(t, xy):
    """The half period that fits best, with x a cosine in time and y one of twice the frequency: (its turning points,
    how far its ends are above its middle, how far they are in a pendulum of this width and time, RMS). In metres."""
    mid, fits = (t[0] + t[-1]) / 2, []
    for w in np.pi / (t[-1] - t[0]) * np.linspace(0.8, 1.25, 46):
        A = np.c_[np.ones_like(t), np.cos(w * (t - mid)), np.sin(w * (t - mid))]
        c = np.linalg.lstsq(A, xy[:, 0], rcond=None)[0]
        fits.append((((xy[:, 0] - A @ c) ** 2).sum(), w, c))
    rss, w, (_, p, q) = min(fits, key=lambda f: f[0])
    turns = mid + (math.atan2(q, p) + np.pi * np.arange(-2, 3)) / w
    begins = float(turns[abs(turns - t[0]).argmin()])
    A = np.c_[np.ones_like(t), np.cos(w * (t - begins)), np.cos(2 * w * (t - begins))]
    d = np.linalg.lstsq(A, xy[:, 1], rcond=None)[0]
    off = math.sqrt((rss + ((xy[:, 1] - A @ d) ** 2).sum()) / (2 * len(t) - 7))
    return (begins, begins + math.pi / w), 2 * d[2], w * w * (p * p + q * q) / (2 * G), off


def place_of(rect, xy_m) -> str:
    """The third of the marked rectangle in which a click is."""
    return tuple(PLACES)[min(2, max(0, int(3 * (xy_m[0] - rect[0]) / rect[2])))]


def position(rect, place: str, trial: Trial | None, s: Swing | None) -> tuple[float, float]:
    """Where the guess is drawn: below that place of the swing, where it hides no dot; without a swing in that third."""
    i = tuple(PLACES).index(place)
    return float(trial.xy[s.places[i], 0]) if s and s.places else rect[0] + rect[2] * (i + 0.5) / 3, \
        rect[1] + 0.15 * rect[3]


def near(trial: Trial, s: Swing) -> tuple[float, float, float, float]:
    """The piece of the wall round this part, twice as wide as high, for a picture in which its dots are apart."""
    lo, hi = (f(trial.xy[s.first:s.stop], axis=0) for f in (np.nanmin, np.nanmax))
    w = max(2.0, math.ceil(6 * max((hi - lo) * (1, 2)))) / 5
    return (lo[0] + hi[0] - w) / 2, (lo[1] + hi[1] - w / 2) / 2, w, w / 2


def guessed(place: str, before: bool) -> str:
    return f"{'Dự đoán' if before else 'Đoán sau khi đo'}: {PLACES[place].lower()}"


def propose(trial: Trial) -> tuple[tuple[int, int], ...]:
    """Unbroken parts from one turning point to the next: the clean swings first, and the widest of them. The others stay
    in the list, and `examine` says why they are none."""
    found = []
    for a, b in trial.runs:
        x, ends, way = trial.xy[a:b, 0], [0], 0.0
        for i in range(1, b - a):
            if (x[i] - x[ends[-1]]) * way > 0:
                ends[-1] = i
            elif abs(x[i] - x[ends[-1]]) > TURN_M:
                way = math.copysign(1, x[i] - x[ends[-1]])
                ends.append(i)
        for i, j in zip(ends[1:-1], ends[2:-1]):              # the first and the last of them may be no turning point
            if j - i + 1 >= MIN_ROWS:
                turns = _fit(trial.t[a + i:a + j + 1], trial.xy[a + i:a + j + 1])[0]
                i, j = (int(abs(trial.t[a:b] - u).argmin()) for u in turns)
                found.append((a + i, a + j + 1))
    return tuple(sorted(found, key=lambda p: (examine(trial, *p).why is not None,
                                              -abs(np.subtract(*trial.xy[[p[0], p[1] - 1], 0])))))


def examine(trial: Trial, first: int, stop: int) -> Swing:
    """Is this part one clean swing?"""
    def no(why, vi):
        return Swing(first, stop, why, vi)
    if not any(a <= first and stop <= b for a, b in trial.runs):
        return no("the ball was not measured in every picture of this part", HOLE)
    t, xy = trial.t[first:stop], trial.xy[first:stop]
    if slow := len(t) > 1 and too_slow(float(np.median(np.diff(t)))):
        return no(str(slow), slow.vi)
    if len(t) < MIN_ROWS or len(time_dots(trial, first, stop)[1]) < MIN_DOTS:
        return no(f"too few: {len(t)} measurements, at least {MIN_ROWS} and {MIN_DOTS} time dots are needed", SHORT)
    turns, rise, due, off = _fit(t, xy)
    if max(abs(turns[0] - t[0]), abs(turns[1] - t[-1])) > EDGE_S:
        return no("it is not from one turning point to the next", NO_SWING)
    if off > OFF_M:
        return no(f"the measurements are {1000 * off:.0f} mm off a swing, more than {1000 * OFF_M:.0f}", NO_SWING)
    if due < RISE_M:
        return no("the swing is so small that a hand could do the same", SMALL)
    if not RISE[0] <= rise / due <= RISE[1]:
        return no(f"the ends are {1000 * rise:.0f} mm above the middle, {1000 * due:.0f} in a pendulum along the wall: "
                  "moved by a hand, or towards the camera?", NO_SWING)
    middle = first + int(abs(xy[:, 0] - (xy[0, 0] + xy[-1, 0]) / 2).argmin())
    return Swing(first, stop, None, None, tuple(sorted((first, middle, stop - 1), key=lambda r: trial.xy[r, 0])))


def result(trial: Trial, s: Swing) -> tuple[str, str]:
    """For the class, from the speeds that LiveKinematics has for the three places."""
    v = [None if trial.v_why[r] else float(np.hypot(*trial.v[r])) for r in s.places]
    said = ", ".join(f"{name} " + ("chưa rõ" if u is None else "gần 0" if u < STILL else
                                   f"{u:.1f} m/s".replace(".", ",")) for name, u in zip(PLACES.values(), v))
    if None in v:
        return draw.NOT_ENOUGH, said
    second, most = sorted(v)[1:]
    return SAME if most - second < CLOSE else f"Đo được: nhanh nhất ở {IN[v.index(most)]}", said
