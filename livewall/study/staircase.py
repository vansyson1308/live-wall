"""Adaptive psychophysics for the threshold study (docs/STUDY_PROTOCOL.md, Study A).

Transformed up-down staircase (Levitt 1971): 1-up / 3-down converges on the stimulus level
detected ~79.4% of the time. Steps are multiplicative (log space) because latency and
spatial-error thresholds are ratio-scaled. A simulated 2AFC observer lets us validate the
procedure (bias, trials needed) before any child sits in front of the wall.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TARGET_P_1UP3DOWN = 0.5 ** (1 / 3)  # 0.7937


@dataclass
class Staircase:
    start: float
    step_factor: float = 1.5          # multiplicative step before the 2nd reversal
    final_step_factor: float = 1.2    # after it
    n_down: int = 3
    max_reversals: int = 12
    use_last_reversals: int = 8
    lo: float = 1e-6
    hi: float = 1e6
    level: float = field(init=False)
    _streak: int = field(default=0, init=False)
    _dir: int = field(default=0, init=False)
    reversals: list = field(default_factory=list, init=False)
    history: list = field(default_factory=list, init=False)

    def __post_init__(self):
        self.level = self.start

    @property
    def done(self) -> bool:
        return len(self.reversals) >= self.max_reversals

    def update(self, correct: bool):
        self.history.append((self.level, bool(correct)))
        f = self.step_factor if len(self.reversals) < 2 else self.final_step_factor
        move = 0
        if correct:
            self._streak += 1
            if self._streak >= self.n_down:
                move, self._streak = -1, 0
        else:
            move, self._streak = +1, 0
        if move:
            if self._dir and move != self._dir:
                self.reversals.append(self.level)
            self._dir = move
            self.level = float(np.clip(self.level * (f if move > 0 else 1 / f), self.lo, self.hi))

    def threshold(self) -> float:
        r = self.reversals[-self.use_last_reversals:]
        if not r:
            return float("nan")
        return float(np.exp(np.mean(np.log(r))))  # geometric mean of reversal levels


@dataclass
class SimulatedObserver:
    """2AFC Weibull observer: P(correct) = 0.5 + (0.5 - lapse) * (1 - exp(-(x/alpha)^beta))."""
    alpha: float
    beta: float = 2.5
    lapse: float = 0.02
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    def p_correct(self, x):
        return 0.5 + (0.5 - self.lapse) * (1 - np.exp(-(np.asarray(x) / self.alpha) ** self.beta))

    def respond(self, x) -> bool:
        return bool(self.rng.random() < self.p_correct(x))

    def level_at(self, p: float) -> float:
        """Inverse psychometric function (ground truth threshold for a target p)."""
        q = (p - 0.5) / (0.5 - self.lapse)
        return float(self.alpha * (-np.log(1 - q)) ** (1 / self.beta))


def run_simulated(observer: SimulatedObserver, start: float, **kw) -> tuple[float, int]:
    s = Staircase(start=start, **kw)
    while not s.done and len(s.history) < 400:
        s.update(observer.respond(s.level))
    return s.threshold(), len(s.history)
