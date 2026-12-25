"""Time of a scene: fixed steps, whatever the screen does. Agent-owned (system side).

    clock = Steps(1 / 120)
    for _ in range(clock.due(seconds_since_last_picture)): scene.step(...)
    scene.draw(frame, clock.part)          0..1: how far the picture is between the last two steps

After a stall (a window is dragged, the laptop slept) at most LONGEST seconds are made up for, the rest is dropped and
counted: a scene slows down for a moment, it never jumps or explodes. Paused means that nothing is due and nothing is saved
up.
"""
from __future__ import annotations

LONGEST = 0.1


class Steps:
    def __init__(self, dt: float, longest: float = LONGEST):
        self.dt, self.longest = dt, longest
        self.left = self.time = self.dropped = 0.0
        self.steps = 0
        self.paused = False

    def due(self, elapsed: float) -> int:
        """How many steps to make now."""
        if self.paused:
            return 0
        elapsed = max(elapsed, 0.0)
        take = min(elapsed, self.longest)
        self.dropped += elapsed - take
        self.left += take
        n = int(self.left / self.dt + 1e-9)
        self.left = max(self.left - n * self.dt, 0.0)
        self.steps += n
        self.time = self.steps * self.dt
        return n

    @property
    def part(self) -> float:
        return 1.0 if self.paused else min(self.left / self.dt, 1.0)

    def restart(self) -> None:
        self.left = self.time = self.dropped = 0.0
        self.steps = 0
