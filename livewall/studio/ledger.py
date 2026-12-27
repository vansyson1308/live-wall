"""What became of every answer of a source: from the picture that a camera took to the picture of ours that shows it.
Agent-owned (system side).

    ledger.came(o)                     the hub has a new answer
    ledger.asked(now, fresh, hands)    a step of the simulation asked for hands
    use = ledger.submitted(True)       a picture was handed to the system; use: the answer that is in one for the first time

An answer has one fate, and only one:

    rejected     could not look, numbers that are none, times that no clock gives, or no newer picture than the one before
    nobody       looked, and no hand and no body was there
    bridged      only hands that are not in this picture: they stand for a moment where they were last seen
    expired      somebody was there, but the answer was too old whenever a step asked (hub.AGE, hub.STALE)
    superseded   the next answer came before a step asked: the window was busy, paused, or the reach was being set up
    aside        a step asked in time and the hand did not count: it lies on the source that it pinned, the wall was dark, or its
                 picture is from before another scene, a reset or the end of a pause
    used         a step got a hand or a body that was seen in this picture
        presented    and the next picture of ours was handed over with it
        hidden       and that picture was dark, or was not handed over, or the answer had grown too old before the last step of
                     it. It is not told later, with the darkness in its age

    answers = rejected + nobody + bridged + expired + superseded + aside + used + waiting
    used    = presented + hidden + (0 or 1 that is not submitted yet)
    answers = numbered               what the sources themselves have counted: the highest number of every generation, added up.
                                     It comes from their numbers and not from the fates, so an answer that is lost here, or
                                     counted twice, is found

The same answer again (`again`) is no answer. A source that is opened anew counts from 1 again: its answers are told apart by
the generation. What a camera takes and drops before anybody looks at it is counted there (Camera.count).
"""
from __future__ import annotations

from dataclasses import dataclass

FATES = "rejected", "nobody", "bridged", "expired", "superseded", "aside", "used"
SHOWN = "presented", "hidden"
COUNTS = "answers", *FATES, *SHOWN, "again", "numbered"


@dataclass(frozen=True)
class Use:
    """One answer, used for the first time. All times of one clock."""
    generation: int
    seq: int
    source: str
    captured: float                                           # the picture arrived
    result: float                                             # the answer was there
    used: float                                               # a step got it
    purpose: str                                              # explore, predict, explain: what the hand could do then
    hands: int                                                # seen in it and used; a body without hands counts as one


class Ledger:
    def __init__(self):
        self.generation = 0
        self.count: dict[str, dict[str, int]] = {}            # kind of source -> fate -> how many
        self.pending: Use | None = None                       # used, and not in a picture yet
        self._o = None                                        # the answer whose fate is open
        self._maybe = None                                    # its fate if nothing better happens
        self._last = 0                                        # its number

    def _add(self, source: str, fate: str, n: int = 1) -> None:
        row = self.count.setdefault(source, dict.fromkeys(COUNTS, 0))
        row[fate] += n
        if fate in FATES:
            row["answers"] += n

    def _settle(self) -> None:
        if self._o is not None:
            self._add(self._o.source, self._maybe or "superseded")
        self._o = self._maybe = None

    # ------------------------------------------------ in
    def new_source(self) -> None:
        self._settle()
        self._hide()
        self.generation, self._last = self.generation + 1, 0

    def _number(self, o) -> None:
        """Answers that were overwritten before anybody here saw them."""
        if o.seq > self._last:
            self._add(o.source, "numbered", o.seq - self._last)
            if o.seq - self._last > 1:
                self._add(o.source, "superseded", o.seq - self._last - 1)
            self._last = o.seq

    def again(self, o) -> None:
        self._add(o.source, "again")

    def refused(self, o) -> None:
        """A new answer that is not used at all; the one before it stays."""
        self._number(o)
        self._add(o.source, "rejected")

    def passed(self, o) -> None:
        """One that was looked at for something else than the lesson: no step will ask for it."""
        self._settle()
        self._number(o)
        self._add(o.source, "superseded" if o.valid else "rejected")

    def came(self, o) -> None:
        self._settle()
        self._number(o)
        if not o.valid:
            self._add(o.source, "rejected")
        elif not o.hands and o.body is None:
            self._add(o.source, "nobody")
        elif o.body is None and not any(h.seen for h in o.hands):
            self._add(o.source, "bridged")
        else:
            self._o = o

    # ------------------------------------------------ through
    def asked(self, now: float, fresh: bool, hands: int, purpose: str = "explore") -> None:
        """hands: seen in the newest answer and given to this step, or 1 for a body."""
        o = self._o
        if o is not None or not (fresh and hands):
            self._hide()                                      # an earlier one that no picture has shown, and none will
        if o is None:
            return
        if fresh and hands:
            self._add(o.source, "used")
            self.pending = Use(self.generation, o.seq, o.source, o.captured, o.result, now, purpose, hands)
            self._o = self._maybe = None
        elif fresh:
            self._maybe = "aside"
        elif self._maybe is None:
            self._maybe = "expired"

    # ------------------------------------------------ out
    def _hide(self) -> None:
        if self.pending is not None:
            self._add(self.pending.source, "hidden")
            self.pending = None

    def submitted(self, visible: bool) -> Use | None:
        """A picture was made. visible: it was handed over, and not dark."""
        use = self.pending
        if use is None:
            return None
        if not visible:
            self._hide()
            return None
        self._add(use.source, "presented")
        self.pending = None
        return use

    def totals(self, source: str) -> dict[str, int]:
        """The counts of one kind of source, and what is still open now."""
        row = dict(self.count.get(source) or dict.fromkeys(COUNTS, 0))
        row["waiting"] = int(self._o is not None and self._o.source == source)
        row["answers"] += row["waiting"]
        return row
