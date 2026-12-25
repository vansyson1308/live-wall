"""Hands from a written trace, in the time of the scene. Agent-owned (system side).

    Script([Move(1.0, 4.0, [(0.5, 0.5), (0.9, 0.4)]), ...], cues=[(5.0, "next"), (7.0, "choose:1")])

It goes the way of every other source: Observation, hub, scene. It is shown as "Chuyển động mẫu" and is never put in the
place of a camera. The same trace gives the same picture at every frame rate, because it is asked at every step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from livewall.studio.contract import SCRIPT, Body, Hand, Observation


@dataclass(frozen=True)
class Move:
    """One hand from `start` to `end` seconds along places, in equal times, smoothly. pinch: (from, to) in seconds."""
    start: float
    end: float
    way: tuple
    pinch: tuple = ()
    hand: int = 0

    def at(self, t: float):
        way = self.way
        if len(way) == 1:
            return way[0]
        s = min(max((t - self.start) / (self.end - self.start), 0.0), 1.0) * (len(way) - 1)
        i = min(int(s), len(way) - 2)
        u = s - i
        p = [way[max(i - 1, 0)], way[i], way[i + 1], way[min(i + 2, len(way) - 1)]]           # Catmull-Rom
        return tuple(0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u ** 3)
                     for a, b, c, d in zip(*p))


class Script:
    kind, name = SCRIPT, "Chuyển động mẫu"

    def __init__(self, moves=(), cues=(), length: float | None = None, body=None, begin: float = 0.0,
                 enter: float | None = None):
        self.moves = tuple(moves)
        self.waiting = sorted(cues, key=lambda c: c[0])
        self.length = length if length is not None else max([m.end for m in self.moves] + [t for t, _ in self.waiting],
                                                            default=0.0)
        self.body, self.begin = body, begin                   # body(t) -> joints or None
        self.enter = min([m.start for m in self.moves], default=0.0) if enter is None else enter
        self._seq = 0

    def poll(self, now: float) -> Observation:
        t, h = now - self.begin, 1e-3
        self._seq += 1
        hands = []
        for i, m in enumerate(self.moves):
            if m.start <= t < m.end:
                (x, y), (x0, y0) = m.at(t), m.at(t - h)
                pinch = any(a <= t < b for a, b in m.pinch)
                hands.append(Hand(i + 1, (x, y), ((x - x0) / h, (y - y0) / h), (x, y), pinch))
        joints = self.body(t) if self.body else None
        return Observation(self._seq, now, now, SCRIPT, tuple(hands), Body(dict(joints)) if joints else None)

    def cues(self, now: float) -> list[str]:
        """The commands that are due now, each once."""
        out = []
        while self.waiting and self.waiting[0][0] <= now - self.begin + 1e-9:
            out.append(self.waiting.pop(0)[1])
        return out

    def over(self, now: float) -> bool:
        return now - self.begin >= self.length

    def close(self) -> None:
        pass


def circle(middle, radius: float, turns: float, n: int = 24, start: float = 0.0) -> tuple:
    a = [start + 2 * math.pi * turns * i / n for i in range(n + 1)]
    return tuple((middle[0] + radius * math.cos(b), middle[1] + radius * math.sin(b)) for b in a)
