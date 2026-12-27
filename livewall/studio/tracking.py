"""Which hand is which, from one camera picture to the next. Agent-owned (system side).

    t = Tracker()
    hands = t.update(raw, now)          raw: what the detector found in this picture, in canvas units

At most two hands are followed. Each keeps its id while it is seen where it could have moved to; "left" and "right" are a
hint only, a detector mixes them up when hands cross. A hand that is missing in one or two pictures stays at its last place
for BRIDGE seconds of looking, marked `seen=False`: its light does not jump, but it moves nothing. After that it is gone for good: what
comes back has a new id.

A pinch is only what was seen from its beginning to its end: an open hand, then the pinch, then the open hand again, and every
picture between those two. A hand that was missing in one, or that may be another hand (`sure=False`: the two came so near that
they may have changed places, or a pinched hand is suddenly elsewhere), has let go of nothing. Its pinch is broken off, and
there is none before it was seen open again. Only its pinch and its ink are broken off: where the hand is, it goes on pulling
and pushing, for that is the same whichever of the two it is.

Jitter is smoothed with a filter whose cut-off rises with the speed (Casiez, Roussel, Vogel 2012, "1 Euro filter"): a still
hand stands still, a fast one is hardly delayed. Nothing is predicted for the picture; the prediction in `_match` only says
which hand is which.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from livewall.studio.contract import Hand

HANDS = 2
BRIDGE = 0.12
SLOWEST = 0.30                   # seconds between two pictures: a slow laptop looks seldom, the hand is still the same
FASTEST = 6.0                    # canvas units a second: nobody moves a hand faster across the picture
SMALL = 0.035                    # palm, share of the camera picture's height: smaller ones are people further back
PINCH_ON, PINCH_OFF = 0.30, 0.45                              # thumb tip to index tip in the picture, in palms
SETTLE_ON, SETTLE_OFF = 0.05, 0.08                            # seconds that it has to last
DOUBT, SLOWER = 0.12, 0.05       # canvas units: how much worse the other way round has to fit; more if pictures are longer apart (s)
JUMP, JUMPS = 0.03, 1.6          # canvas units, and a second: as far as a pinched hand may be from where it is expected


@dataclass(frozen=True)
class Raw:
    """One hand of one picture."""
    xy: tuple[float, float]                                   # middle of the palm, canvas units
    tip: tuple[float, float] | None = None
    gap: float | None = None                                  # thumb tip to index tip, in palm lengths
    size: float = 1.0                                         # palm length, share of the picture's height
    side: str | None = None
    score: float = 1.0


class OneEuro:
    """For a point. cut: Hz at rest, rise: how much faster the filter gets per canvas unit a second."""

    def __init__(self, cut: float = 1.6, rise: float = 7.0, slope: float = 2.5):
        self.cut, self.rise, self.slope = cut, rise, slope
        self.x = None
        self.v = (0.0, 0.0)

    def __call__(self, p, dt: float) -> tuple[float, float]:
        if self.x is None or dt <= 0:
            self.x = self.x or tuple(p)
            return self.x
        k = _share(self.slope, dt)
        self.v = tuple(v + k * ((a - b) / dt - v) for v, a, b in zip(self.v, p, self.x))
        k = _share(self.cut + self.rise * math.hypot(*self.v), dt)
        self.x = tuple(b + k * (a - b) for a, b in zip(p, self.x))
        return self.x


def _share(cut: float, dt: float) -> float:
    r = 2 * math.pi * cut * dt
    return r / (r + 1)


class _Track:
    def __init__(self, id: int, raw: Raw, now: float):
        self.id, self.side, self.score = id, raw.side, raw.score
        self.palm, self.finger = OneEuro(), OneEuro()
        self.xy = self.palm(raw.xy, 0)
        self.tip = self.finger(raw.tip, 0) if raw.tip else None
        self.at, self.raw_xy = now, raw.xy
        self.pinch, self._since, self.seen = False, None, True
        self.sure, self.breaks = True, 0
        self._open = raw.gap is not None and raw.gap >= PINCH_OFF                             # seen open since the last break

    def lose(self, seen: bool) -> None:
        """Not in this picture, or in doubt. An open hand that is only missing may come back pinched: that is still a pinch."""
        self.breaks += seen or self.seen                      # once for a gap, not for every picture of it
        self._open = self._open and not (seen or self.pinch)
        self.seen, self.sure, self.pinch, self._since = seen, self.sure and not seen, False, None

    def take(self, raw: Raw, now: float) -> None:
        dt = now - self.at
        self.xy = self.palm(raw.xy, dt)
        self.tip = self.finger(raw.tip, dt) if raw.tip else None
        self.at, self.raw_xy, self.score, self.seen, self.sure = now, raw.xy, raw.score, True, True
        self.side = raw.side or self.side
        self._pinch(raw.gap, now)

    def _pinch(self, gap: float | None, now: float) -> None:
        if gap is None:                                       # the fingers are not seen: that is no open hand
            if self.pinch:
                self.lose(seen=True)
            return
        self._open = self._open or gap >= PINCH_OFF
        want = self._open and gap < (PINCH_OFF if self.pinch else PINCH_ON)
        if want == self.pinch:
            self._since = None
        elif self._since is None:
            self._since = now
        elif now - self._since >= (SETTLE_ON if want else SETTLE_OFF) - 1e-9:
            self.pinch, self._since = want, None

    def cost(self, raw: Raw, now: float) -> float | None:
        """How badly raw fits, in canvas units; None: it cannot be the same hand."""
        dt = min(max(now - self.at, 1e-3), 0.25)
        if math.dist(raw.xy, self.raw_xy) > 0.06 + FASTEST * dt:
            return None
        guess = tuple(a + v * min(dt, 0.1) for a, v in zip(self.raw_xy, self.palm.v))
        return math.dist(raw.xy, guess) + (0.03 if raw.side and self.side and raw.side != self.side else 0.0)

    def hand(self) -> Hand:
        return Hand(self.id, self.xy, self.palm.v if self.seen else (0.0, 0.0), self.tip, self.pinch and self.seen, self.side,
                    score=self.score, seen=self.seen, at=self.at, sure=self.sure, breaks=self.breaks)


class Tracker:
    def __init__(self):
        self.tracks: list[_Track] = []
        self._next = 0
        self.now = -math.inf

    def update(self, raw, now: float) -> tuple[Hand, ...]:
        """The hands after the picture of `now`. A picture that is older than the last one changes nothing."""
        if now <= self.now:
            return self.hands()
        self.now = now
        raw = [r for r in raw if r.size >= SMALL]
        self.tracks = [t for t in self.tracks if now - t.at <= SLOWEST]                       # nobody looked for so long
        left = self._match(raw, now)
        self.tracks = [t for t in self.tracks if t.seen or now - t.at <= BRIDGE + 1e-9]       # looked, and not there
        for r in sorted(left, key=lambda r: -r.size)[:HANDS - len(self.tracks)]:              # the nearest person first
            if all(math.dist(r.xy, t.raw_xy) > 0.05 for t in self.tracks):                    # one hand found twice
                self._next += 1
                self.tracks.append(_Track(self._next, r, now))
        return self.hands()

    def _match(self, raw: list[Raw], now: float) -> list[Raw]:
        """Give every track its hand, with the least cost in all; returns the hands that are left."""
        best, cheapest = {}, math.inf
        for pairs in _pairs(len(self.tracks), len(raw)):
            costs = [self.tracks[i].cost(raw[j], now) for i, j in pairs]
            if None in costs:
                continue
            total = sum(costs) + 10.0 * (len(self.tracks) - len(pairs))
            if total < cheapest:
                best, cheapest = dict(pairs), total
        doubt = [i for i in best if self._doubt(i, best, raw, now)]
        for i, t in enumerate(self.tracks):
            if i not in best:
                t.lose(seen=False)
            else:
                t.take(raw[best[i]], now)
                if i in doubt:
                    t.lose(seen=True)
        return [r for j, r in enumerate(raw) if j not in best.values()]

    def _doubt(self, i: int, best: dict[int, int], raw: list[Raw], now: float) -> bool:
        """Could hand i as well be another one? It could if it fits nearly as well when the two hands are exchanged, or if one
        hand is there for two tracks, or two for this one (but not one hand that was found twice). And one that was pinched is
        in doubt if it is too far from where it was going: another hand may have been found in its place."""
        def cost(i, j):
            c = self.tracks[i].cost(raw[j], now)
            return math.inf if c is None else c
        j, t = best[i], self.tracks[i]
        doubt = DOUBT * max(1.0, (now - t.at) / SLOWER)
        if t.pinch and cost(i, j) > JUMP + JUMPS * (now - t.at):
            return True
        for k in range(len(self.tracks)):
            if k != i and (cost(i, best[k]) + cost(k, j) - cost(i, j) - cost(k, best[k]) if k in best else cost(k, j) - cost(i, j)) < doubt:
                return True
        return any(j2 not in best.values() and math.dist(raw[j2].xy, raw[j].xy) > 0.05 and cost(i, j2) - cost(i, j) < doubt
                   for j2 in range(len(raw)))

    def hands(self) -> tuple[Hand, ...]:
        return tuple(t.hand() for t in self.tracks)


def _pairs(tracks: int, raws: int):
    """Every way to give some of the tracks one raw hand each."""
    if tracks == 0:
        yield ()
        return
    for rest in _pairs(tracks - 1, raws):
        yield rest
        for j in range(raws):
            if all(j != k for _, k in rest):
                yield (*rest, (tracks - 1, j))
