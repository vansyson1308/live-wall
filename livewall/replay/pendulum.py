"""The preset "Con lắc nhanh nhất ở đâu?" of the lesson: one clean swing of a ball on a string. Agent-owned.

    parts = propose(trial)            rows (first, stop) from one turning point to the next, clean swings first
    s = examine(trial, first, stop)   a Swing. s.why: why there is no answer from this part, None if there is one
    result(trial, s)                  the two lines for the class: where it was fastest, and the three speeds

The speeds are those of LiveKinematics, each one only if it agrees with the swing it was measured in: see flight.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from livewall.replay import draw
from livewall.replay.flight import AGREE, CAUSES, SHORT, G, time_dots
from livewall.replay.gravity import HOLE
from livewall.replay.timeline import Trial, too_slow

TITLE, QUESTION = "Con lắc nhanh nhất ở đâu?", "Chấm thưa nhất ở đâu?"
PLACES = {"left": "Trái", "middle": "Giữa", "right": "Phải"}
NO_SWING = "Không giống một lượt vung trọn của con lắc"
SMALL, WIDE = "Con lắc vung quá nhẹ", "Con lắc vung quá rộng"
SAME = "Chênh lệch nhỏ hơn sai số đo"
VI = NO_SWING, SMALL, WIDE, SAME
# The limits come from simulated swings: 0.5 to 1.6 m, 10 to 40 degrees, 30 and 60 pictures/s, noise 2 to 4 mm.
TURN_M = 0.05                # x must come back this far: then it was a turning point, and no noise
MIN_ROWS, MIN_DOTS = 12, 5   # four dots have only three distances to compare
NEAR_S = 0.2                 # the turning point is looked for in the measurements this near to it
EDGE_S = 0.1                 # from an end of the part to the turning point: one time dot
OFF_M = 0.010                # 95 % of the swings are less than 7.5 mm off; half circles and hands mostly more than 10
RISE_M = 0.015               # below it the noise is a tenth of the height of the ends, and says nothing about a hand
RISE = 0.87, 1.15            # height of the ends / that of a pendulum: 0.86 to 1.08 for 98 % of swings along the wall;
#                              1.3 with a plane turned by 30 degrees, 1.9 by 45. 20 degrees make a speed 6 % too small
WIDE_DEG = 40, 75            # so wide a swing is no cosine any more; 45 to 80 degrees look like this. Half a circle: 90
STILL, STILL_S = 0.2, 0.05   # m/s, s: 99 % of the speeds measured at a turning point are below STILL up to 25 degrees,
#                              and below STILL_S times the acceleration there in wider swings
CLOSE = 0.3                  # m/s; the error in the middle is below 0.21 for 95 %, below 0.28 for 99 %


@dataclass(frozen=True)
class Swing:
    first: int                                    # rows of the trial, [first, stop); both ends are turning points
    stop: int
    why: str | None                               # why there is no answer, for the operator
    vi: str | None                                # ... and for the class
    places: tuple[int, ...] = ()                  # rows: at the left end, halfway between the ends, at the right end
    fast: float = 0.0                             # m/s in the middle of the best cosine: only to check the measured one

    @property
    def top(self) -> int | None:
        """As that of a Flight: None says that there is no answer."""
        return self.places[1] if self.places else None


def _turn(trial: Trial, row: int) -> int | None:
    """The measurement at the turning point near this row: at the vertex of a parabola through x there. None if there is
    none among the measurements of this run. (The ends of the best cosine lie up to 0.07 s inside a wide swing.)"""
    a, b = next(r for r in trial.runs if r[0] <= row < r[1])
    been = set()
    while row not in been:                                            # again round the better place, until it stays
        been.add(row)
        t = trial.t[a:b] - trial.t[row]
        near = np.flatnonzero(abs(t) <= NEAR_S)
        if len(near) < MIN_DOTS:
            return None
        bend, slope, _ = np.polyfit(t[near], trial.xy[a + near, 0], 2)
        off = -slope / (2 * bend) if bend else math.inf
        i = near[abs(t[near] - off).argmin()]
        row, beside = a + int(i), abs(t[i] - off)
    return row if beside <= trial.frame_s else None


def _fit(t, xy):
    """The half period that fits best, with x a cosine in time and y one of twice the frequency: (how far its ends are
    above its middle, how far they are in a pendulum of this width and time, RMS, half its width, all in metres; its
    speed in the middle, with the third harmonic that a wide swing has: simulated never more than 0.1 m/s off)."""
    mid, fits = (t[0] + t[-1]) / 2, []
    for w in np.pi / (t[-1] - t[0]) * np.linspace(0.8, 1.25, 46):
        A = np.c_[np.ones_like(t), np.cos(w * (t - mid)), np.sin(w * (t - mid))]
        c = np.linalg.lstsq(A, xy[:, 0], rcond=None)[0]
        fits.append((((xy[:, 0] - A @ c) ** 2).sum(), w, c))
    rss, w, (_, p, q) = min(fits, key=lambda f: f[0])
    phase = w * (t - mid) - math.atan2(q, p)
    A = np.c_[np.ones_like(t), np.cos(phase), np.cos(2 * phase)]
    d = np.linalg.lstsq(A, xy[:, 1], rcond=None)[0]
    off = math.sqrt((rss + ((xy[:, 1] - A @ d) ** 2).sum()) / (2 * len(t) - 7))
    _, a, b = np.linalg.lstsq(np.c_[np.ones_like(t), np.cos(phase), np.cos(3 * phase)], xy[:, 0], rcond=None)[0]
    return 2 * d[2], w * w * (p * p + q * q) / (2 * G), off, math.hypot(p, q), float(w * abs(a - 3 * b))


def place_of(rect, xy_m) -> str:
    """The third of the marked rectangle in which a click is."""
    return tuple(PLACES)[min(2, max(0, int(3 * (xy_m[0] - rect[0]) / rect[2])))]


def position(rect, place: str, trial: Trial | None, s: Swing | None) -> tuple[float, float]:
    """Where the guess is drawn: below that place of the swing, where it hides no dot; without a swing in that third."""
    i = tuple(PLACES).index(place)
    return float(trial.xy[s.places[i], 0]) if s and s.places else rect[0] + rect[2] * (i + 0.5) / 3, \
        rect[1] + (0.15 if s is None or s.places else 0.1) * rect[3]            # a refused one may hang low


def near(trial: Trial, s: Swing) -> tuple[float, float, float, float]:
    """The piece of the wall round this part, twice as wide as high, for a picture in which its dots are apart."""
    lo, hi = (f(trial.xy[s.first:s.stop], axis=0) for f in (np.nanmin, np.nanmax))
    w = max(2.0, math.ceil(6 * max((hi - lo) * (1, 2)))) / 5
    return (lo[0] + hi[0] - w) / 2, (lo[1] + hi[1] - w / 2) / 2, w, w / 2


def guessed(place: str, before: bool) -> str:
    return f"{'Dự đoán' if before else 'Đoán sau khi đo'}: {PLACES[place].lower()}"


def propose(trial: Trial) -> tuple[tuple[int, int], ...]:
    """Parts from one turning point to the next: the clean swings first, of them those with all three speeds, and then
    the widest. The others stay in the list, also those with a hole, and `examine` says why they are none."""
    seen = np.flatnonzero(~np.isnan(trial.xy[:, 0]))
    x, ends, way = trial.xy[:, 0], [seen[0]], 0.0
    for i in seen[1:]:
        if (x[i] - x[ends[-1]]) * way > 0:
            ends[-1] = i
        elif abs(x[i] - x[ends[-1]]) > TURN_M:
            way = math.copysign(1, x[i] - x[ends[-1]])
            ends.append(i)
    turns = [int(e if (at := _turn(trial, e)) is None else at) for e in ends[1:-1]]     # the outer two may be none
    found = [(i, j + 1) for i, j in zip(turns, turns[1:]) if i < j]

    def order(part):
        s = examine(trial, *part)
        return s.why is not None, speeds(trial, s)[0].count(None), -abs(x[part[0]] - x[part[1] - 1])
    return tuple(sorted(found, key=order))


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
    turns = [_turn(trial, row) for row in (first, stop - 1)]
    if None in turns or max(abs(trial.t[turns] - t[[0, -1]])) > EDGE_S:
        return no("it is not from one turning point to the next", NO_SWING)
    rise, due, off, half, fast = _fit(t, xy)
    degrees = 2 * math.degrees(math.atan2(rise, half))
    if off > OFF_M and RISE[0] <= rise / due <= RISE[1] and WIDE_DEG[0] < degrees < WIDE_DEG[1]:
        return no("it swings too wide: let it go lower, below 45 degrees", WIDE)
    if off > OFF_M:
        return no(f"the measurements are {1000 * off:.0f} mm off a swing, more than {1000 * OFF_M:.0f}", NO_SWING)
    if due < RISE_M:
        return no("the swing is so small that a hand could do the same", SMALL)
    if not RISE[0] <= rise / due <= RISE[1]:
        return no(f"the ends are {1000 * rise:.0f} mm above the middle, {1000 * due:.0f} in a pendulum along the wall: "
                  "moved by a hand, or towards the camera?", NO_SWING)
    middle = first + int(abs(xy[:, 0] - trial.xy[turns, 0].mean()).argmin())
    return Swing(first, stop, None, None, tuple(sorted((*turns, middle), key=lambda r: trial.xy[r, 0])), fast)


def _still(trial: Trial, s: Swing) -> float:
    """A speed below this is what LiveKinematics has for a ball that turns round in this swing."""
    left, _, right = s.places
    pull = (trial.xy[right, 0] - trial.xy[left, 0]) / 2 * (math.pi / (trial.t[right] - trial.t[left])) ** 2      # m/s^2
    return max(STILL, STILL_S * abs(pull))


def speeds(trial: Trial, s: Swing) -> tuple[list[float | None], str]:
    """(those of LiveKinematics at the three places; why there is none at some of them, for the operator). None also if
    it does not agree with the swing: `fast` in the middle, and at the ends the ball stands. So an end is never the
    fastest place: the class then gets no answer, as with every None."""
    v, why, causes = [], [], ""
    for place, row, due in zip(PLACES, s.places, (0, s.fast, 0)):
        u = None if trial.v_why[row] else float(np.hypot(*trial.v[row]))
        if u is None:
            why.append(f"no speed is known at the {place}")
        elif abs(u - due) > (AGREE if due else max(AGREE, _still(trial, s))):
            why.append(f"{u:.1f} m/s at the {place}, {due:.1f} fits the swing")
            u, causes = None, f": {CAUSES}"
        v.append(u)
    return v, "; ".join(why) + causes


def result(trial: Trial, s: Swing) -> tuple[str, str]:
    """For the class, from the speeds that are known."""
    v, still = speeds(trial, s)[0], _still(trial, s)
    said = ", ".join(f"{name} " + ("chưa rõ" if u is None else "gần 0" if u < still else
                                   f"{u:.1f} m/s".replace(".", ",")) for name, u in zip(PLACES.values(), v))
    if None in v:
        return draw.NOT_ENOUGH, said
    return SAME if v[1] - max(v[0], v[2]) < CLOSE else "Đo được: nhanh nhất ở giữa", said
