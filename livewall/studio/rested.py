"""Where a hand last stayed. Agent-owned (system side).

    r = Rested(point)          a hand came in here
    r.see(point)               once for every step of DT
    r.place()                  where it stood still, or swayed, before it went out of the picture; None if it never did

What a hand puts somewhere on a page of the explanation stays where that hand rested, not where it went out: a pointer on its
way to the buttons, an arm that is let down.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from livewall.studio.scenes.base import DT

STILL, SLOW = 0.3, 0.15                                       # s, canvas units per s: slower than that for so long is standing still
WAY = 2.0                                                     # seconds: longer than anybody takes on the way out
SWAY, ROUND = 0.5, 0.07                                       # so many seconds in so small a circle is a place too


class Rested:
    def __init__(self, at, rest: tuple | None = None):
        """rest: where it stood still under another name."""
        self.near, self.slow, self.rest, self.ago = tuple(at), 0.0, rest, math.inf
        self.way = deque(maxlen=round(WAY / DT))

    def see(self, at) -> None:
        self.way.append(tuple(at))
        self.near = tuple(n + (p - n) * (1 - math.exp(-DT / 0.05)) for n, p in zip(self.near, at))
        self.slow = self.slow + DT if math.dist(self.near, at) < 0.05 * SLOW else 0.0
        self.ago += DT
        if self.slow > STILL:
            self.rest, self.ago = tuple(at), 0.0

    def place(self, way_out: float = WAY) -> tuple[float, float] | None:
        """Where it stood still; if that is longer ago than a way out takes, the middle of where it swayed since then.
        A pointer waits over a button on its way out. A hand does not: way_out = 0."""
        return self.ago > way_out and self._swayed() or self.rest

    def _swayed(self) -> tuple[float, float] | None:
        way, n = np.array(self.way)[-round(min(self.ago, WAY) / DT):], round(SWAY / DT)
        for end in range(len(way), n - 1, -4):
            part = way[end - n:end]
            middle = np.median(part, axis=0)                  # and not the mean: the first steps of the way out are in it
            if np.hypot(*(part - middle).T).max() <= ROUND:
                return tuple(map(float, middle))
        return None
