"""Which part of the camera picture is the whole wall. Agent-owned (system side).

    r = Reach()                       a middle-sized part, for a start without a setup
    r(u, v)                           place in the camera picture (0..1 each, already mirrored) -> canvas units

The part has the shape of the wall, so a circle of the hand is a circle on the wall. Towards its edge it gets soft: the
last tenth of the wall takes longer to reach, and a hand far outside stays at the edge instead of jumping off.

Setup collects how far a person reaches comfortably, seated or standing, with one hand or two, and fits the part to it, so
that every corner of the wall can be reached. It lives only as long as the program: it is no calibration of LiveWall, and
none is read or written.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from livewall.studio.contract import ASPECT

LEAST, MOST = 0.10, 0.48                                      # half the height of the part, share of the picture's height
SOFT = 0.88                                                   # from here on, towards the edge, it gets soft
SIDES = "trái", "phải", "cao", "thấp"


@dataclass(frozen=True)
class Reach:
    x: float = 0.5                                            # middle, share of the picture's width
    y: float = 0.45
    half: float = 0.30                                        # half the height, share of the picture's height
    shape: float = 16 / 9                                     # width by height of the camera picture

    def __call__(self, u: float, v: float) -> tuple[float, float]:
        x = (u - self.x) * self.shape / (self.half * ASPECT)
        y = (v - self.y) / self.half
        return ASPECT / 2 * (1 + _soft(x)), 0.5 * (1 + _soft(y))

    def box(self) -> tuple[float, float, float, float]:
        """left, top, right, bottom in shares of the picture: for the framing guide."""
        w = self.half * ASPECT / self.shape
        return self.x - w, self.y - self.half, self.x + w, self.y + self.half


def _soft(t: float) -> float:
    a = abs(t)
    if a <= SOFT:
        return t
    return math.copysign(SOFT + (1 - SOFT) * math.tanh((a - SOFT) / (1 - SOFT) * 0.75), t)


class Setup:
    """15 to 30 seconds: reach to the left, the right, up and down as far as it is comfortable."""

    LONG = 20.0

    def __init__(self, shape: float = 16 / 9):
        self.shape = shape
        self.redo()

    def redo(self) -> None:
        self.places = []                                      # (u, v); the camera's thread adds, the window's one reads
        self.seconds = 0.0

    def take(self, u: float, v: float) -> None:
        self.places.append((u, v))

    def mirror(self) -> None:
        """Left and right were exchanged: also in what is there already."""
        self.places = [(1 - u, v) for u, v in self.places]

    def step(self, dt: float) -> None:
        self.seconds += dt

    def _range(self, places):
        u, v = map(sorted, zip(*places))                      # without the outer 2 %: one wrong place does not decide
        n = len(places) - 1
        return u[int(0.02 * n)], u[math.ceil(0.98 * n)], v[int(0.02 * n)], v[math.ceil(0.98 * n)]

    def missing(self) -> tuple[str, ...]:
        """Directions in which the hand has not moved enough yet, in words for the wall."""
        places = list(self.places)
        if len(places) < 15:
            return SIDES
        l, r, t, b = self._range(places)
        need = 0.20                                           # of the picture's height
        return (() if (r - l) * self.shape >= need else SIDES[:2]) + (() if b - t >= need else SIDES[2:])

    def done(self) -> bool:
        return self.seconds >= self.LONG or (self.seconds >= 6.0 and not self.missing() and self._settled())

    def _settled(self) -> bool:
        """The last quarter brought nothing new."""
        u, v = zip(*self.places) if self.places else ((), ())
        k = len(u) - max(len(u) // 4, 20)
        if k < 20:
            return False
        return (min(u[k:]) > min(u[:k]) - 0.02 and max(u[k:]) < max(u[:k]) + 0.02 and min(v[k:]) > min(v[:k]) - 0.02
                and max(v[k:]) < max(v[:k]) + 0.02)

    def result(self) -> Reach:
        """The largest part with the shape of the wall whose edges are inside what was reached. Too little seen: the
        smallest part that still works, round the middle of it."""
        places = list(self.places)
        if len(places) < 15:
            return Reach(shape=self.shape)
        l, r, t, b = self._range(places)
        half = min((b - t) / 2, (r - l) * self.shape / 2 / ASPECT)
        return Reach((l + r) / 2, (t + b) / 2, min(max(half * 0.95, LEAST), MOST), self.shape)
