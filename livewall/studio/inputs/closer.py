"""Where in the camera picture to look for hands. Agent-owned (system side).

The model for hands has two halves. One searches: it shrinks what it gets to 192 points on a side first, so in a whole
picture the hand of somebody two metres away is a few points and is not found (docs/studio/REPORT.md, "How far away?"). The
other one reads a hand whose place is known, from the full picture, and is quicker. So:

    look = Closer(follow, search)   follow: HANDS models for one hand each, that remember; search: one that does not.
                                    Each is model(bgr, seconds) -> hands as in camera.hand_numbers, in shares of what it got
    hands = look(bgr, seconds)      the same, places and sizes in shares of the whole picture

Every hand that is known has a model of its own. That one gets a square around the place where the hand should be now, so for
the model the hand stands still, however far away it is and however fast it moves. As long as a hand is missing, parts of
the picture are searched in turn: all of it, large squares, small ones. What a search has found is told only after the next
picture has found it again: a small part of a wall can look like a hand once.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np

HANDS = 2
ROOM = 6.0                       # side of the square around a hand, in palms
WIDER = 1.4                      # that square for the second look at the same picture, if the first one found nothing
MISSES = 4                       # pictures in which a hand is looked for where it should be, before it is given up
SAME = 0.8                       # palms: two answers nearer to each other than this are one hand
HIDE = 1.7                       # palms around the other hand that a model does not get to see until it has found its own
STEP = 0.55                      # side of the small squares of the search, share of the picture's height
FITS = 0.09, 0.40                # size of a palm that the search finds, share of the part's longer side
TURNS = {0: (2, 1), 1: (1, 2), 2: (1, 24)}                    # hands known: parts searched in every so many-th picture
NEARER = 1.5                     # so much larger than one of two known hands: somebody has come nearer and gets the place


@dataclass
class _Known:
    model: int
    x: float                                                  # middle of the palm, heights of the picture
    y: float
    size: float                                               # palm, heights of the picture
    at: float
    vx: float = 0.0
    vy: float = 0.0
    told: bool = False
    missed: int = 0

    def guess(self, now: float) -> tuple[float, float]:
        dt = min(now - self.at, 0.15)
        return self.x + self.vx * dt, self.y + self.vy * dt


def turns(shape: float) -> list[tuple[float, float, float] | None]:
    """The parts of the search: (left, top, side) in heights of the picture; None: all of it."""
    out: list = [None]
    for side in (min(1.0, shape), STEP):
        across = max(math.ceil((shape - side) / (0.80 * side) - 1e-6), 0) + 1
        down = max(math.ceil((1 - side) / (0.80 * side) - 1e-6), 0) + 1
        out += [((shape - side) * i / max(across - 1, 1), (1 - side) * j / max(down - 1, 1), side)
                for i in range(across) for j in range(down)]
    return out


class Closer:
    def __init__(self, follow, search):
        self.follow, self.search = list(follow)[:HANDS], search
        self.known: list[_Known] = []
        self._turn = self._count = 0

    def __call__(self, bgr, now: float) -> list[dict]:
        shape = bgr.shape[1] / bgr.shape[0]
        out = self._go_on(bgr, now, shape)
        self._begin(self._new(bgr, now, shape), now, shape)
        return out

    def close(self) -> None:
        for m in (*self.follow, self.search):
            getattr(m, "close", lambda: None)()

    # ------------------------------------------------ the hands that are known
    def _go_on(self, bgr, now: float, shape: float) -> list[dict]:
        def ask(k):
            x, y = k.guess(now)
            hide = [o for o in self.known if o is not k] if k.missed or not k.told else []
            model, side = self.follow[k.model], k.size * ROOM
            found = _look(model, bgr, (x - side / 2, y - side / 2, side), now, hide)
            if not found:                                     # it stopped or turned: now the model searches, and wider
                side *= WIDER
                found = _look(model, bgr, (k.x - side / 2, k.y - side / 2, side), now, hide)
            return (_far(found[0], (x, y), shape), found[0]) if found else (math.inf, None)

        answers = _at_once(ask, self.known)
        out = []
        for i, (k, (far, h)) in enumerate(zip(self.known, answers)):
            taken = any(o is not None and j != i and _far(o, _place(h, shape), shape) < SAME * k.size and d < far
                        for j, (d, o) in enumerate(answers)) if h else True
            if taken or far > ROOM / 2 * k.size:              # nothing, or its model has gone over to the other hand
                k.missed += 1
                continue
            (x, y), dt = _place(h, shape), max(now - k.at, 1e-3)
            k.vx, k.vy = (x - k.x) / dt, (y - k.y) / dt
            k.x, k.y, k.size, k.at, k.told, k.missed = x, y, h["size"], now, True, 0
            out.append(h)
        self.known = [k for k in self.known if k.missed <= (MISSES if k.told else 0)]
        return out

    # ------------------------------------------------ and the others
    def _new(self, bgr, now: float, shape: float) -> list[dict]:
        parts, every = TURNS[len(self.known)]
        self._count += 1
        if self._count % every:
            return []
        where = turns(shape)
        if self.known:                                        # the other hand of the same person is about as large
            size = min(k.size for k in self.known) * (NEARER if len(self.known) == HANDS else 1)
            side = lambda p: p[2] if p else max(shape, 1)     # noqa: E731
            where = [p for p in where if FITS[0] <= size / side(p) <= FITS[1]] or where
            if len(self.known) == HANDS:                      # seldom, so only the few large ones
                where = [p for p in where if side(p) == max(map(side, where))]
        found = []
        for i in range(parts):
            found += _look(self.search, bgr, where[(self._turn + i) % len(where)], now)
        self._turn += parts
        return found

    def _begin(self, found: list[dict], now: float, shape: float) -> None:
        for h in sorted(found, key=lambda h: -h["size"]):     # the nearest person first
            x, y = _place(h, shape)
            if any(math.hypot(x - k.x, y - k.y) < SAME * max(k.size, h["size"]) + math.hypot(k.vx, k.vy) * (now - k.at)
                   for k in self.known):
                continue
            if len(self.known) == HANDS:
                far = min(self.known, key=lambda k: k.size)
                if h["size"] < NEARER * far.size:
                    return
                self.known.remove(far)
            free = next(i for i in range(HANDS) if all(k.model != i for k in self.known))
            self.known.append(_Known(free, x, y, h["size"], now))


# ------------------------------------------------ help
def _place(h: dict, shape: float) -> tuple[float, float]:
    return h["palm"][0] * shape, h["palm"][1]


def _far(h: dict, place, shape: float) -> float:
    return math.dist(_place(h, shape), place)


def _at_once(ask, of: list) -> list:
    """ask(x) for each x, all at the same time. Not a pool: a model that hangs in one would keep the program from ending."""
    out: list = [None] * len(of)

    def one(i):
        try:
            out[i] = ask(of[i]), None
        except Exception as e:                                # noqa: BLE001  the caller gets it
            out[i] = None, e
    others = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(1, len(of))]
    for t in others:
        t.start()
    if of:
        one(0)
    for t in others:
        t.join()
    for _, e in out:
        if e is not None:
            raise e
    return [answer for answer, _ in out]


def _look(model, bgr, part, now: float, hide=()) -> list[dict]:
    """What the model finds in the part (left, top, side; in heights), told in shares of the whole picture. What lies outside
    the picture is black: a dark picture must still count as dark (camera._brighter)."""
    if part is None:
        return model(bgr, now)
    high, wide = bgr.shape[:2]
    side = max(round(part[2] * high), 16)
    x, y = round(part[0] * high), round(part[1] * high)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + side, wide), min(y + side, high)
    if x1 <= x0 or y1 <= y0:
        return []
    cut = np.zeros((side, side, 3), np.uint8)
    cut[y0 - y:y1 - y, x0 - x:x1 - x] = bgr[y0:y1, x0:x1]
    for k in hide:
        r, (u, v) = HIDE * k.size * high, (k.x * high - x, k.y * high - y)
        if math.hypot(u - side / 2, v - side / 2) > r:        # its own hand is not under it
            cut[max(round(v - r), 0):max(round(v + r), 0), max(round(u - r), 0):max(round(u + r), 0)] = 0
    out = []
    for h in model(cut, now):
        (px, py), (tx, ty) = h["palm"], h["tip"]
        out.append({**h, "palm": ((x + px * side) / wide, (y + py * side) / high),
                    "tip": ((x + tx * side) / wide, (y + ty * side) / high), "size": h["size"] * side / high})
    return out
