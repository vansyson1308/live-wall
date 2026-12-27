"""How fast the pictures come, how long a hand takes to get into one, and what is drawn if they come too slowly.
Agent-owned (system side).

What is measured ends when a picture is handed to the system ("submission"): when it is on the wall is not known here.
Governor gives fewer particles, a coarser light and no bloom. The simulation of a lesson never changes with it.

Pace is what the operator reads during a lesson: the last 600 pictures, without the waits that were meant to be long. Run is
the whole of it, every picture and every wait, for a report: nothing is left out of `all`, and what belongs to the warm-up, to
a change (another scene, page, input or quality), to a picture that stands still, and to the report itself (it looks at the
memory) is told apart beside it. A number that has too few samples is None, with the reason.
"""
from __future__ import annotations

from array import array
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


WARMUP, STEADY, CHANGE, STILL, REPORT = range(5)              # what a wait between two pictures belongs to
CHANGING = 0.5                                                # seconds after a change that still belong to it
SLOW, SMOOTH = 0.040, 0.020                                   # seconds between two pictures: the least a pilot needs, 60 a second
LATE, STANDS = 0.060, 0.100                                   # s: longer than three pictures of a screen with 60 a second; a hang
COUNTS = STEADY, CHANGE, STILL                                # everything but the warm-up and the report's own work
NEED = {"p50": 5, "p95": 20, "p99": 100}                      # samples; with fewer, a percentile is only the largest one


def spread(seconds) -> dict:
    """Percentiles in ms, and why one is missing."""
    v = np.asarray(seconds, float)
    out = {"samples": len(v)} | {q: round(1000 * float(np.percentile(v, int(q[1:]))), 1) if len(v) >= n else None for q, n in NEED.items()}
    out["max"] = round(1000 * float(v.max()), 1) if len(v) else None
    if missing := [q for q, n in NEED.items() if len(v) < n]:
        out["why"] = f"{', '.join(missing)}: {len(v)} samples, needs {', '.join(str(NEED[q]) for q in missing)}"
    return out


class Run:
    """Every picture that was handed over, from the first to the last."""
    KEEP = 2_000_000                                          # pictures: more than nine hours at 60 a second, 40 MB; and hands
                                                              # used, 30 MB in two hours with 25 answers a second

    def __init__(self, warm: float = 0.0):
        self.warm = warm                                      # seconds from the first picture on that are warm-up
        self.at, self.work = array("d"), array("f")
        self.phase, self.tier, self.seen = array("b"), array("b"), array("b")
        self.uses = []                                        # (submitted, arrival -> step, arrival -> submission, purpose, hands)
        self.notes: list[tuple[float, str]] = []              # what changed, and when
        self.left_out = 0
        self.darks = []                                       # of every B that made the wall dark, seconds to the hand-over of the
                                                              # first dark picture: since the program took the key, and since it
                                                              # had looked for keys the last time before: longer it cannot be

    def picture(self, now: float, work: float, still: bool, changed: bool, tier: int, seen: int, report: bool = False) -> None:
        if len(self.at) >= self.KEEP:
            self.left_out += 1
            return
        begin = self.at[0] if self.at else now
        self.at.append(now)
        self.work.append(work)
        self.tier.append(tier)
        self.seen.append(min(seen, 100))
        self.phase.append(REPORT if report else WARMUP if now - begin < self.warm else CHANGE if changed else STILL if still else STEADY)

    def use(self, now: float, use) -> None:
        if len(self.uses) < self.KEEP:
            self.uses.append((now, use.used - use.captured, now - use.captured, use.purpose, use.hands))

    def note(self, now: float, what: str) -> None:
        if len(self.notes) < 10_000:
            self.notes.append((now, what))

    # ------------------------------------------------ what is told
    def waits(self, *phases) -> np.ndarray:
        """Seconds between two pictures, of the pictures that ended in one of these phases (none: all)."""
        gaps = np.diff(np.array(self.at))
        return gaps[np.isin(np.array(self.phase)[1:], phases)] if phases and len(gaps) else gaps

    def pictures(self, *phases) -> dict:
        w = self.waits(*phases)
        total = float(w.sum())
        share = {f"over {round(1000 * limit)} ms %": round(100 * float(np.mean(w > limit)), 2) if len(w) else None for limit in (SMOOTH, SLOW)}
        return {"seconds": round(total, 3), "fps": round(len(w) / total, 2) if total else None} | spread(w) | share

    def exact(self, begin: float = 0.0, end: float = 0.0, hands: int | None = None) -> dict:
        """What is judged, before anything is rounded: 40.04 ms is more than 40. None: too few samples."""
        def p95(seconds):
            return 1000 * float(np.percentile(seconds, 95)) if len(seconds) >= NEED["p95"] else None
        w, first = self.waits(*COUNTS), self.at[0] if self.at else 0.0
        took = float(w.sum())
        out = {"fps": len(w) / took if took else None, "p95 ms": p95(w), "longest ms": 1000 * float(w.max()) if len(w) else None,
               "slowest 10 s": self._slowest(w, 10.0), "slowest 2 s": self._slowest(w, 2.0)}
        for name, limit in (("late %", LATE), ("standing %", STANDS)):                      # of the time: a p95 counts pictures, and where it is
            out[name] = 100 * float(w[w > limit].sum()) / took if took else None            # slow there are few of them
        if hands:
            held = self._held(begin, end, hands)
            out |= {"delay p95 ms": p95([u[2] for u in self.uses if u[0] - first >= self.warm]),
                    "oldest ms": 1000 * max(u[1] for u in self.uses) if self.uses else None,
                    "all hands %": held and held[1], "answers a second and hand": held and held[2], "all hands, % of the time": held and held[4]}
        return out

    @staticmethod
    def _slowest(waits, long: float) -> float | None:
        """Pictures a second in the slowest stretch of so many seconds, wherever it begins; of all if there is not so much. The
        average of two minutes does not see one bad one of them."""
        t = np.concatenate(([0.0], np.cumsum(waits)))
        if t[-1] <= long:
            return len(waits) / float(t[-1]) if t[-1] else None
        first = np.arange(np.searchsorted(t, t[-1] - long + 1e-9, "right"))
        last = np.searchsorted(t, t[first] + long - 1e-9)
        return float(np.min((last - first) / (t[last] - t[first])))

    def _held(self, begin: float, end: float, hands: int) -> tuple | None:
        """(pictures between two times, % of them with all hands, answers a second and hand, longest time without all of them, % of the
        time with all of them: a picture that stands for a second and has none counts there for a second)"""
        at = np.array(self.at)
        inside = (at >= begin) & (at <= end)
        n, seen = int(inside.sum()), np.array(self.seen)[inside]
        if n < NEED["p95"] or end <= begin or hands < 1:
            return None
        longest = without = every = 0.0
        for s, stood in zip(seen, np.diff([begin, *at[inside][1:], end])):                  # each one until the next one comes
            every, without = (every + stood, 0.0) if s >= hands else (every, without + stood)
            longest = max(longest, without)
        got = sum(min(u[4], hands) for u in self.uses if begin <= u[0] <= end)
        return n, 100 * float(np.mean(seen >= hands)), got / hands / (end - begin), longest, 100 * every / (end - begin)

    def coverage(self, begin: float, end: float, hands: int) -> dict:
        """Between two times in which somebody held up `hands` hands: in how many pictures did all of them count, seen in an
        answer that was not too old, and how many different answers a second did one hand get?"""
        held = self._held(begin, end, hands)
        if held is None:
            n = sum(begin <= t <= end for t in self.at)
            return {"pictures": n, "all hands %": None, "answers a second and hand": None, "longest without ms": None,
                    "why": f"{n} pictures in the interval, needs {NEED['p95']}"}
        n, share, often, longest, every = held
        return {"pictures": n, "seconds": round(end - begin, 3), "hands": hands, "all hands %": round(share, 1), "all hands, % of the time": round(every, 1),
                "answers a second and hand": round(often, 1), "longest without ms": round(1000 * longest)}

    def numbers(self) -> dict:
        begin = self.at[0] if self.at else 0.0
        uses = [u for u in self.uses if u[0] - begin >= self.warm]                         # as the pictures: after the warm-up
        tiers = [(round(t - begin, 1), int(q) + 1) for i, (t, q) in enumerate(zip(self.at, self.tier)) if i == 0 or q != self.tier[i - 1]]
        out = {"pictures": len(self.at), "seconds": round(self.at[-1] - begin, 3) if self.at else 0.0, "all": self.pictures(),
               "after the warm-up": self.pictures(*COUNTS), "steady": self.pictures(STEADY), "changes": self.pictures(CHANGE),
               "standing still": self.pictures(STILL), "warm-up": self.pictures(WARMUP), "the report's own": self.pictures(REPORT), "work": spread(self.work), "quality": tiers,
               "camera picture to step": spread([u[1] for u in uses]), "camera picture to submission": spread([u[2] for u in uses]),
               "to submission by purpose": {p: spread([u[2] for u in uses if u[3] == p]) for p in sorted({u[3] for u in uses})},
               "hands used in the warm-up": len(self.uses) - len(uses),
               "key to dark picture": spread([a for a, _ in self.darks]), "key to dark picture, at most": spread([b for _, b in self.darks]),
               "what changed": [(round(t - begin, 1), what) for t, what in self.notes]}
        return out | ({"left out": f"{self.left_out} pictures after the first {self.KEEP}"} if self.left_out else {})


class Pace:
    def __init__(self, keep: int = 600, warm: float = 0.0):
        self.run = Run(warm)
        self._change = -1.0                                   # until then what is slow belongs to a change
        self._report = False
        self.gaps, self.work = deque(maxlen=keep), deque(maxlen=keep)
        self.delays = deque(maxlen=keep)                      # arrival of a camera picture -> submission of ours
        self.pictures = self.late = 0
        self.worst = 0.0
        self._last = None

    def picture(self, now: float, work: float, use=None, *, still: bool = False, tier: int = 0, seen: int = 0) -> None:
        """A picture was handed over. use: the answer of a camera that is in one for the first time (Ledger.submitted). still:
        paused or dark. seen: hands that count in it and were seen in an answer that is not too old."""
        self.run.picture(now, work, still, now - work <= self._change, tier, seen, self._report)
        self._report = False
        if self._last is not None:
            gap = now - self._last
            self.gaps.append(gap)
            self.worst = max(self.worst, gap)
            self.late += gap > 0.040
        self._last = now
        self.work.append(work)
        self.pictures += 1
        if use is not None:
            self.delays.append(now - use.captured)
            self.run.use(now, use)

    def rest(self) -> None:
        """After something that was meant to take long: not a slow picture. The run keeps it, as part of a change."""
        self._last = None

    def looked(self) -> None:
        """A report has looked at the system: the wait until the next picture is its own."""
        self.rest()
        self._report = True

    def change(self, now: float, what: str | None = None) -> None:
        """Another scene, page, input or quality begins now: this picture and the next ones belong to that."""
        self._change = now + CHANGING
        if what:
            self.run.note(now, what)

    def numbers(self) -> dict:
        """Milliseconds; None where there are too few samples to say it (NEED)."""
        def at(values, q):
            return round(1000 * float(np.percentile(values, q)), 1) if len(values) >= NEED[f"p{q}"] else None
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
