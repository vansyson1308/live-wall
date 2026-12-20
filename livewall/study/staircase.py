"""Adaptive psychophysics for the threshold study (docs/STUDY_PROTOCOL.md, Study A).

Transformed up-down staircase (Levitt 1971): 1-up / 3-down converges on the stimulus level
detected ~79.4% of the time. Steps are multiplicative (log space) because latency and
spatial-error thresholds are ratio-scaled. A simulated 2AFC observer lets us validate the
procedure (bias, trials needed) before any child sits in front of the wall.

Run length and estimator (gates AC-3.5/3.6/3.8):
- Budget, not reversal count, ends a run. A child can do about 80 trials per condition in one
  lesson block, so `max_trials` (default 80) is a hard cap: no run ever asks for more. Stopping
  at a fixed number of reversals instead leaves budget unused on runs that reverse quickly and
  overruns the budget on runs that reverse slowly (the old 12-reversal rule needed up to ~110
  trials). `max_reversals` remains as an optional earlier stop.
- In simulation the estimate's error is almost all run-to-run noise (per-observer systematic
  offset sd ~0.02 in log units vs. ~0.15 noise for 12 reversals), so precision comes from
  averaging more of the tracking phase. With a fixed step the noise falls roughly with the
  number of tracking trials, which is why the run uses the whole budget.
- The first `coarse_reversals` reversals happen while the staircase is still descending from the
  start (2-4x above threshold) with the coarse step; their levels depend on the start and on the
  coarse step, not only on the observer, so they are dropped. Every reversal made with the final
  step is used (not only a fixed last-k), and an even number is kept (the oldest dropped if odd)
  so peaks and troughs pair up and the half-step offset between them cancels.
- Fewer than 2 final-step reversals -> no estimate (None + reason; `threshold()` gives NaN).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TARGET_P_1UP3DOWN = 0.5 ** (1 / 3)  # 0.7937


@dataclass
class Staircase:
    start: float
    step_factor: float = 1.5          # multiplicative step before the `coarse_reversals`-th reversal
    final_step_factor: float = 1.2    # after it
    n_down: int = 3
    max_trials: int | None = 80       # hard cap: the per-condition budget of one lesson block
    max_reversals: int | None = None  # optional earlier stop
    coarse_reversals: int = 2         # reversals made with the coarse step; not used by the estimate
    use_last_reversals: int | None = None  # set: estimate from the last k reversals instead
    lo: float = 1e-6
    hi: float = 1e6
    level: float = field(init=False)
    _streak: int = field(default=0, init=False)
    _dir: int = field(default=0, init=False)
    reversals: list = field(default_factory=list, init=False)
    history: list = field(default_factory=list, init=False)

    def __post_init__(self):
        if self.max_trials is None and self.max_reversals is None:
            raise ValueError("a staircase needs max_trials or max_reversals to end")
        self.level = self.start

    @property
    def done(self) -> bool:
        if self.max_trials is not None and len(self.history) >= self.max_trials:
            return True
        return self.max_reversals is not None and len(self.reversals) >= self.max_reversals

    def update(self, correct: bool):
        self.history.append((self.level, bool(correct)))
        f = self.step_factor if len(self.reversals) < self.coarse_reversals else self.final_step_factor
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

    def used_reversals(self) -> list:
        """Reversal levels the estimate averages (see module docstring)."""
        if self.use_last_reversals:
            return list(self.reversals[-self.use_last_reversals:])
        r = list(self.reversals[self.coarse_reversals:])
        return r[1:] if len(r) % 2 else r

    def estimate(self) -> tuple[float | None, str]:
        """(threshold, reason): geometric mean of `used_reversals()`, or None when it cannot be defended."""
        r = self.used_reversals()
        need = 1 if self.use_last_reversals else 2
        if len(r) < need:
            return None, (f"{len(self.reversals)} reversals, fewer than {need} usable "
                          f"(first {self.coarse_reversals} are coarse-step)")
        return float(np.exp(np.mean(np.log(r)))), f"geometric mean of {len(r)} reversals"

    def threshold(self) -> float:
        """Float form of `estimate()`: NaN when there is no defensible estimate."""
        v, _ = self.estimate()
        return float("nan") if v is None else v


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
