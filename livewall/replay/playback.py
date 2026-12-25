"""Which source time is on now. Agent-owned (system side).

A Playback is a value: every action gives a new one and leaves the old one as it is. `now` is a monotonic time in
seconds, always given by the caller: nothing here reads a clock.

    p = begin(trial.start_s, trial.end_s, speed=0.25)
    p = p.play(now) ... p.pause(now), p.toggle(now), p.seek(t, now), p.restart(now), p.at_speed(1.0, now)
    p = p.until(end_s, now)     another end, e.g. to go on after a stop on the way: nothing jumps
    p.at(now)       source time, held between start_s and end_s
    p.running(now)  does the source time move? False when paused and at the end
    p.epoch         goes up when the source time jumps (seek, restart, another trial): whoever keeps a history of what
                    was shown forgets it then. It does not go up for a pause or another speed

The source time is computed from an anchor, (now, source time) of the last action. It is not the sum of display frames:
a slow or uneven display skips, and does not play slower. A pause, however long, and another speed set a new anchor at
the source time that is on, so they do not move it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

SPEED_KEYS = {"1": 1.0, "f": 1.0, "4": 0.25, "s": 0.25}           # "full" and "slow": not every keyboard types digits


@dataclass(frozen=True)
class Playback:
    start_s: float
    end_s: float
    speed: float
    playing: bool                                 # play was pressed last, not pause. At the end see `running`
    epoch: int
    anchor_now: float
    anchor_t: float

    def __post_init__(self):
        if not (math.isfinite(self.start_s) and math.isfinite(self.end_s) and self.start_s <= self.end_s):
            raise ValueError(f"nothing to play from {self.start_s} s to {self.end_s} s")
        if not (math.isfinite(self.speed) and self.speed > 0):
            raise ValueError(f"speed must be more than 0, not {self.speed}")

    def _exact(self, now: float) -> float:
        t = self.anchor_t + (max(0.0, now - self.anchor_now) * self.speed if self.playing else 0.0)
        return min(max(t, self.start_s), self.end_s)

    def at(self, now: float) -> float:
        """Source time, to the microsecond: far below the log's 0.1 ms, and the same at every speed."""
        return min(max(round(self._exact(now), 6), self.start_s), self.end_s)

    def ended(self, now: float) -> bool:
        return self._exact(now) >= self.end_s

    def running(self, now: float) -> bool:
        return self.playing and not self.ended(now)

    def _from(self, t: float, now: float, **more) -> "Playback":
        return replace(self, anchor_now=now, anchor_t=min(max(t, self.start_s), self.end_s), **more)

    def play(self, now: float) -> "Playback":
        """Go on. At the end: once more from the start."""
        return self.restart(now, True) if self.ended(now) else self._from(self._exact(now), now, playing=True)

    def pause(self, now: float) -> "Playback":
        return self._from(self._exact(now), now, playing=False)

    def toggle(self, now: float) -> "Playback":
        return self.pause(now) if self.running(now) else self.play(now)

    def at_speed(self, speed: float, now: float) -> "Playback":
        return self._from(self._exact(now), now, speed=speed)

    def seek(self, t: float, now: float) -> "Playback":
        """Jump to source time t. It goes on from there if it was moving, and stands there if it was not."""
        return self._from(t, now, playing=self.running(now), epoch=self.epoch + 1)

    def restart(self, now: float, playing: bool | None = None) -> "Playback":
        """Back to the start: playing if play was pressed last, also when it has reached the end."""
        return self._from(self.start_s, now, playing=self.playing if playing is None else playing, epoch=self.epoch + 1)

    def until(self, end_s: float, now: float) -> "Playback":
        """The same trial up to another end. A later one lets it go on from where it stands."""
        return replace(self, end_s=end_s, anchor_now=now, anchor_t=min(self._exact(now), end_s))

    def another(self, start_s: float, end_s: float, now: float) -> "Playback":
        """Another trial with the same speed: paused at its start."""
        return Playback(start_s, end_s, self.speed, False, self.epoch + 1, now, start_s)


def begin(start_s: float, end_s: float, speed: float = 1.0) -> Playback:
    """Paused at the start."""
    return Playback(start_s, end_s, speed, False, 0, 0.0, start_s)
