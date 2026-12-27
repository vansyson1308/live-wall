"""From the answers of a source to what a scene gets in one step. Agent-owned (system side).

    hub.take(observation, now)       the newest answer, if there is one; older or repeated ones are refused, and those that no
                                     clock can have made: they stand in nobody's way
    hub.passed(observation)          an answer that was looked at for something else (the setup of the reach)
    controls = hub.step(now, dt)     the hands that count now, and what happened to them since the last step

An answer is worth something until STALE seconds after it came, and never longer than AGE after the picture that it is about:
whatever happened in between, a slow detector, a slow question or a slow window, no hand moves anything that is older. After
that every hand of the source is lost, whether the camera was pulled out, the detector hangs or a person went away: a scene
never keeps a force that nobody holds. A hand that is held over a gap (`seen=False`) is as old as the picture that last had it.
After `forget`, for another scene, a reset, the end of a pause or of a dark wall, only what was seen in a later picture counts: neither
an answer to an earlier one, nor a hand that a later one only holds.
What became of every answer is written down in `ledger` (ledger.py).

A hand that is lost has not let go: its id goes to `lost`, not to `released`. One that comes back has a new id and starts
anew, also if its source still calls it by the old one: what it does then is never joined to what it did before. One that was
missing for a single picture, or may be the other hand, keeps its id, and is in `broken`: its pinch ends there, not in `released`.

A hand that put down a pinned source, or that comes in on top of one, is not counted beside it before it has moved AWAY: two
sources in one place would be one of twice the strength, and the other hand would have no room.

Between two answers of a camera (30 a second) a hand glides to its newest place, 20 ms behind it, so that it does not move
in jerks on a screen with 60 pictures a second. Nothing is predicted.
"""
from __future__ import annotations

import math
from dataclasses import replace

from livewall.studio.contract import ASPECT, CAMERA, NOTHING, Controls, Hand, Observation
from livewall.studio.ledger import Ledger

STALE = 0.21                                                  # and one more picture: gone after 0.25 s at 30 pictures a second
AGE = 0.25                                                    # from the arrival of the picture to the step that uses it
AHEAD = 0.05                                                  # an answer that came while this picture was made; more: another clock
AWAY = 0.08                                                   # canvas units
GLIDE = 0.020
HANDS = 2
PIN = 1_000_000                                               # ids of pinned hands begin here


def fresh(o: Observation | None, now: float) -> bool:
    """Is this answer worth anything now?"""
    return o is not None and o.valid and -AHEAD <= now - o.result <= STALE + 1e-9 and now - o.captured <= AGE + 1e-9


class Hub:
    def __init__(self):
        self.seen: Observation | None = None
        self._given: Observation | None = None                # what was offered last, used or not, and the highest number so far
        self._newest = -1
        self.hands: dict[int, Hand] = {}
        self.pins: dict[int, Hand] = {}
        self.body = None
        self.ledger = Ledger()
        self._seq = -1
        self.dark = False                                     # nobody sees what a hand does: then it does nothing, but for a pin
        self.purpose = "explore"                              # what the hands of the next step are for: the state of the lesson
        self._next_pin = PIN
        self._from: dict[int, tuple[float, float]] = {}       # hands that lie on a pinned source, and where that is
        self._names: dict[int, int] = {}                      # what the source calls a hand -> its id here
        self._highest = 0
        self._pressed: set[int] = set()                       # pinches that were already told
        self._told: set[int] = set()
        self._breaks: dict[int, int] = {}                     # of every hand of the last step
        self._now = self._after = -math.inf                   # the last step, and the end of what is not to count any more

    # ------------------------------------------------ in
    def take(self, o: Observation | None, now: float = math.inf) -> bool:
        """True if o is new and is used from now on. now: later than this nothing can have been answered."""
        if o is None or o is self._given:
            return False
        self._given = o
        if o.seq <= self._newest:
            self.ledger.again(o)
            return False
        self._newest = o.seq
        before = self.seen.captured if self.seen else -math.inf                            # a camera's picture is answered once
        if not o.captured <= o.result <= now + AHEAD or o.captured < before or o.captured == before and o.source == CAMERA:
            self.ledger.refused(o)
            return False
        if not all(math.isfinite(v) for h in o.hands for v in (*h.xy, *h.point, *h.v)) or not all(
                math.isfinite(v) for xy in (o.body.joints.values() if o.body else ()) for v in xy):
            o = replace(o, hands=(), body=None, valid=False, reason="Nguồn gửi số hỏng")
        self.ledger.came(o)
        self.seen = o
        return True

    def passed(self, o: Observation | None) -> None:
        if o is not None and o.seq > self._newest:
            self._given, self._newest = o, o.seq
            self.ledger.passed(o)
            self.seen = replace(o, hands=(), body=None, valid=False)                        # nor does the one before it move anything now

    def forget(self, pins: bool = True, now: float = -math.inf) -> None:
        """Another scene, another source, a reset, the end of a pause: no hand and no pinch goes over, and what a hand did up to
        now does not count either when its answer comes only after this. now: without it, the last step or the last answer is the
        end; after a pause both are older than the key."""
        self.hands, self.body = {}, None
        self._after = max(self._now, now, self.seen.result if self.seen else -math.inf)
        self._seq = self._newest
        if pins:
            self.unpin()
        self._pressed, self._told, self._breaks = set(), set(), {}

    def new_source(self) -> None:
        self.forget()
        self.ledger.new_source()
        self.seen, self._names, self._given, self._newest = None, {}, None, -1
        self._now, self._after, self._seq = -math.inf, -math.inf, -1                          # it has its own clock and numbers

    # ------------------------------------------------ pinned hands
    def pin(self, id: int | None = None, now: float | None = None) -> int | None:
        """Leave a source where this hand (or the first one) is. None if there is no hand, or no room for another. A hand of a
        camera has to be seen in the newest answer, and is where it is there: since the last step the window may have stood
        still for a while. now: that answer must not be too old then. A pointer is where it was."""
        there = self.hands
        if there and self.seen.source == CAMERA:
            newest = {self._names.get(h.id): h for h in self.seen.hands if h.seen} if now is None or self.fresh(now) else {}
            there = {i: newest[i] for i in self.hands if i in newest}
        id = next(iter(there), None) if id is None else id
        if id not in there or len(self.pins) >= HANDS:
            return None
        self._next_pin += 1
        self.pins[self._next_pin] = replace(there[id], id=self._next_pin, v=(0.0, 0.0), pinned=True, side=None, sure=True)
        self._from[id] = there[id].xy
        return self._next_pin

    def unpin(self) -> bool:
        had = bool(self.pins)
        self.pins, self._from = {}, {}
        return had

    # ------------------------------------------------ out
    def fresh(self, now: float) -> bool:
        """Is the newest answer worth anything now?"""
        return fresh(self.seen, now)

    def observed(self, now: float) -> int:
        """Hands that count now and were seen in the newest answer (or one body): none that is held, pinned or too old, and
        none of the last step that the newest answer has no longer: while a question is made there is no step."""
        if not self.fresh(now):
            return 0
        return min(*(sum(h.seen for h in hands) for hands in (self.hands.values(), self.seen.hands))) or int(
            None not in (self.body, self.seen.body))

    def _counted(self, seen) -> dict[int, Hand]:
        """The hands that there is room for, by their ids here. Who counted in the last step goes on counting."""
        there = {}
        for h in sorted(seen, key=lambda h: h.id):
            id = self._names.get(h.id)
            if id is None:                                    # new, or back after it was lost
                self._highest = id = max(h.id, self._highest + 1)
                on = next((p.xy for p in self.pins.values() if math.dist(p.xy, h.xy) <= AWAY), None)
                if on:                                        # as a rule the hand that pinned it, seen again
                    self._from[id] = on
            there[h.id] = id
        self._names = there
        named = [replace(h, id=there[h.id]) if there[h.id] != h.id else h for h in seen]
        self._from = {id: xy for id, xy in self._from.items() if id in there.values()}
        for h in named:
            if h.id in self._from and math.dist(h.xy, self._from[h.id]) > AWAY:
                del self._from[h.id]
        free = [h for h in named if h.id not in self._from]
        free.sort(key=lambda h: h.id not in self.hands)
        return {h.id: h for h in free[:HANDS - len(self.pins)]}

    def step(self, now: float, dt: float) -> Controls:
        self._now = now
        o, fresh = self.seen, self.fresh(now)
        use = fresh and not self.dark and o.captured >= self._after and o.seq > self._seq
        aims = self._counted([h for h in o.hands if h.at is None or now - h.at <= AGE + 1e-9 and h.at >= self._after] if use else ())
        k = 1.0 if o is None or o.source != CAMERA else 1 - math.exp(-dt / GLIDE)
        hands = {}
        for id, aim in aims.items():
            old = self.hands.get(id)
            hands[id] = aim if old is None or k >= 1 else replace(
                aim, xy=_toward(old.xy, aim.xy, k), tip=aim.tip if old.tip is None or aim.tip is None else
                _toward(old.tip, aim.tip, k))
        self.hands, self.body = hands, o.body if use else None
        self.ledger.asked(now, fresh, sum(h.seen for h in hands.values()) or int(self.body is not None), self.purpose)
        every = {**self.pins, **hands}
        pinching = {id for id, h in every.items() if h.pinch}
        began, lost = every.keys() - self._told, self._told - every.keys()
        broken = {id for id, h in every.items() if h.breaks != self._breaks.get(id, h.breaks)}
        pressed = pinching - (self._pressed - broken) - began                    # one that comes in already pinched has not clicked
        released = {id for id in self._pressed - pinching - broken if id in every}
        self._told, self._pressed, self._breaks = set(every), pinching, {id: h.breaks for id, h in every.items()}
        if not every and self.body is None and not lost:
            return NOTHING
        return Controls(tuple(sorted(every.values(), key=lambda h: h.id)), self.body, frozenset(began), frozenset(lost),
                        frozenset(pressed), frozenset(released), frozenset(broken))


def _toward(a, b, k: float) -> tuple[float, float]:
    return a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k


def inside(xy) -> tuple[float, float]:
    """The nearest place on the canvas."""
    return min(max(xy[0], 0.0), ASPECT), min(max(xy[1], 0.0), 1.0)
