"""How fast the pictures come, how long a hand takes to get into one, and what is drawn if they come too slowly.
Agent-owned (system side).

What is measured ends when a picture is handed to the system ("submission"): when it is on the wall is not known here.
Governor gives fewer particles, a coarser light and no bloom. The simulation of a lesson never changes with it.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tier:
    name: str
    amount: float                                             # of the particles
    scale: float                                              # of the light's width and height
    samples: int
    bloom: bool


TIERS = (Tier("cao", 1.0, 1.0, 4, True), Tier("vừa", 0.6, 1.0, 2, True), Tier("thấp", 0.34, 0.75, 0, True),
         Tier("rất thấp", 0.17, 0.5, 0, False))


class Pace:
    def __init__(self, keep: int = 600):
        self.gaps, self.work = deque(maxlen=keep), deque(maxlen=keep)
        self.delays = deque(maxlen=keep)                      # arrival of a camera picture -> submission of ours
        self.pictures = self.late = 0
        self.worst = 0.0
        self._last = None
        self._seen = 0

    def picture(self, now: float, work: float, observation=None) -> None:
        if self._last is not None:
            gap = now - self._last
            self.gaps.append(gap)
            self.worst = max(self.worst, gap)
            self.late += gap > 0.040
        self._last = now
        self.work.append(work)
        self.pictures += 1
        if observation is not None and observation.valid and observation.seq != self._seen:
            self._seen = observation.seq
            self.delays.append(now - observation.captured)

    def rest(self) -> None:
        """After something that was meant to take long: not a slow picture."""
        self._last = None

    def numbers(self) -> dict:
        """Milliseconds; None where there is nothing to say yet."""
        def at(values, q):
            return round(1000 * float(np.percentile(values, q)), 1) if len(values) >= 5 else None
        gaps = list(self.gaps)
        return {"fps": round(len(gaps) / sum(gaps), 1) if gaps and sum(gaps) else None, "p50": at(gaps, 50), "p95": at(gaps, 95),
                "p99": at(gaps, 99), "worst": round(1000 * self.worst, 1) if gaps else None, "late": self.late,
                "work p95": at(self.work, 95), "delay p50": at(self.delays, 50), "delay p95": at(self.delays, 95)}


class Governor:
    """Chooses the tier. Down when one picture in four takes half as long again as the screen gives it, up again only after
    a long time without a late one, and at most twice. hertz: of the screen. One with 30 pictures a second is no slow
    computer, and one with 144 does not ask for more than 60."""

    WINDOW, LONG = 90, 540                                    # pictures
    FEW, SECONDS = 12, 3.0                                    # on a very slow computer: so many, if they took so long

    def __init__(self, tier: int = 0, fixed: bool = False, hertz: float = 60.0):
        self.tier, self.fixed, self.first = tier, fixed, tier
        self.gaps = deque(maxlen=self.LONG)
        self.rises = 0
        self.pace(hertz)

    def pace(self, hertz: float) -> None:
        self.due = 1 / min(max(hertz, 24.0), 60.0)

    def picture(self, gap: float) -> bool:
        """True if the tier has just changed. gap: seconds since the last picture."""
        if self.fixed or gap > 1.5:                           # a dragged window is not a slow computer
            return False
        self.gaps.append(gap)
        n = len(self.gaps)
        if (n >= self.WINDOW or n >= self.FEW and sum(self.gaps) >= self.SECONDS) and self.tier + 1 < len(TIERS):
            if np.percentile(list(self.gaps)[-self.WINDOW:], 75) > 1.47 * self.due:
                return self._to(self.tier + 1)
        if n == self.LONG and self.tier > self.first and self.rises < 2 and np.percentile(self.gaps, 95) < 1.15 * self.due:
            self.rises += 1
            return self._to(self.tier - 1)
        return False

    def _to(self, tier: int) -> bool:
        self.tier = tier
        self.gaps.clear()
        return True
