"""One time offset between a film and a log, from the shape of the two paths. Pure functions, metres and seconds.

Sign:  time of the log = time of the film + offset.  So what the camera and the driver add to the log's times (picture_time_s
is when the app got the picture) makes the offset larger, and is taken out with it.

Why not the smallest distance. A log that is 3 cm off to the right looks perfect 30 ms later if the ball rolls to the right
at 1 m/s. So the distance itself is never made small. Looked for is the offset at which the difference between
log and click is the same vector for all clicks, whatever that vector is (up to MAX_BIAS_M); the vector then stays in the
score. Only a change of speed or direction can tell the offset in this way. Where there is none, `find` says so.

What an offset costs: the mean of the squared distance between each click's difference and that common vector, where
nothing counts more than CAP_M (a click on something else, a ball lost by the tracker). All offsets are judged on the
same clicks. In the first search, over all offsets, every click counts for each of them: one that has no measured position
there costs CAP_M. The fine search uses the clicks that are measured all along it, the comparison of two offsets those
that are measured at both. Where these are fewer than half of the best one's, two offsets cannot be compared click by
click; then the other one is judged on its own clicks. An offset with fewer than MIN_CLICKS says nothing.

When an offset counts as found (else `problem` says why not, and how to film again):

1. The paths fit: what is left (`spread`) is at most the limit of AC-6.4 itself. With more, the log shows another
   motion, or the system is worse than the limit in a way that changes along the path. And the log covers at least half
   of the clicks in time: with less the median is infinite whatever the offset, and swings outside of the log are not seen.
2. No other offset fits about as well. Each one more than NEAR_S away must cost more than the best, by more than
     (SCALE_ERR x how far the clicks lie apart)^2    what film metres and log metres that differ by 1 % can do for a wrong
                                                     offset, for example one swing of a pendulum too early
     + 3 SD of what chance can do.                   from this film: residuals times the difference of the two paths
   A pendulum whose period fits again, a ball at rest and an even roll one way all fail here. "Cannot be compared" is
   not "does not fit": an offset judged on its own clicks counts too, unless the ball rests in them, which fits anywhere.
3. The offset is known well enough. `unsure` is 3 SD from chance, and what a difference of 1 % between the metres (or
   0.6 degrees between the directions) of film and log can move it. For small errors
     offset error = -mean((v - mean v) . e) / mean(|v - mean v|^2)        v: speed at each click, e: what is left there
   so it grows as the speed gets more even. What matters is the result: the median distance is computed for the offsets
   within +-unsure, and it may differ by at most TOLERANCE_M, a tenth of the limit. The range goes into the report.
4. The two clocks run equally fast. With a rate as a second unknown the median may change by TOLERANCE_M at most.
   The rate is never used to correct anything; the median that it gives is part of the range in the report.

Chance: neighbouring clicks can be wrong together (a finger over the ball, a bend of the lens), so the sums are taken over
blocks of BLOCK clicks. That these limits are enough was tried on simulated films only (see the pull request).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from livewall.compare.rows import MAX_GAP_S, TICK_S, Path
from livewall.compare.score import errors, median

LIMIT_M = 0.02               # AC-6.4
TOLERANCE_M = LIMIT_M / 10
STEP_S, FINE_S = 0.004, 1e-4                                  # 4 ms: 1.2 cm at 3 m/s, so no minimum lies between two steps
NEAR_S = 0.1                 # what is nearer than this to the best offset is the same minimum: a ball does not turn faster
SLOPE_S = 0.02               # speeds are taken over +-20 ms: noise of the log, 1-3 mm, is then below 0.1 m/s
CAP_M = 0.05
MAX_BIAS_M = 0.10
MIN_CLICKS = 50              # a quarter of them
SCALE_ERR = 0.01             # each mark is clicked to about 0.5 cm of 300 in film and calibration, and lenses bend
BLOCK = 10
CHUNK = 200                  # offsets at a time


@dataclass(frozen=True)
class Fit:
    problem: str | None = None            # why there is no offset; then the numbers are for looking only
    offset: float | None = None           # s
    unsure: float | None = None           # +- s
    spread: float | None = None           # m
    bias: tuple | None = None             # the common vector, log minus click, m
    clicks: int = 0                       # with a measured position at this offset
    rival: tuple | None = None            # (offset s, spread m) of the one that comes closest
    rate: float | None = None             # seconds of the log in a second of the film; 1 is assumed, never used
    medians: tuple | None = None          # (lowest, highest) median distance, m, within +-unsure and with the rate free


class _Line:
    """The log as straight lines between measured rows, x + iy; NaN where rows.look_up measures nothing."""

    def __init__(self, path: Path):
        z, step = path.xy[:, 0] + 1j * path.xy[:, 1], np.diff(path.t)
        ok = np.isfinite(z.real) & ~path.late
        ok = ok[:-1] & ok[1:] & (step > 0) & (step <= MAX_GAP_S + TICK_S)
        self.t, self.z = path.t, np.where(ok, z[:-1], np.nan)
        self.slope = np.where(ok, np.diff(z) / np.where(ok, step, 1), np.nan)

    def __call__(self, at):
        k = np.clip(np.searchsorted(self.t, at, side="right") - 1, 0, len(self.t) - 2)
        z = self.z[k] + (at - self.t[k]) * self.slope[k]
        return np.where((at >= self.t[0]) & (at <= self.t[-1]), z, np.nan)


def _shorten(z, most: float):
    return z * np.minimum(1, most / np.maximum(np.abs(z), 1e-12))


def _common(r) -> tuple[np.ndarray, np.ndarray]:
    """r: differences, offsets x clicks. (the common vector of each offset, what every click costs there)."""
    r = np.where(np.isfinite(r.real), r, complex(np.nan, np.nan))                  # nan + 0j would have a height
    middle = np.maximum(np.isfinite(r.real).sum(1) - 1, 0)[:, None] // 2
    c = sum(f * np.take_along_axis(np.sort(part, 1), middle, 1) for f, part in ((1, r.real), (1j, r.imag)))
    c, z = np.nan_to_num(c), np.nan_to_num(r, nan=1e6)
    for _ in range(4):                                        # the mean of those that lie nearer than the cap
        c = _shorten(c, MAX_BIAS_M)
        near = np.abs(z - c) < CAP_M
        c = np.where(near.any(1, keepdims=True), (z * near).sum(1, keepdims=True) / np.maximum(near.sum(1, keepdims=True), 1), c)
    c = _shorten(c, MAX_BIAS_M)
    return c, np.minimum(np.abs(z - c), CAP_M) ** 2


def _blocks(x) -> np.ndarray:
    """SD of the sum of x along its last axis, when BLOCK neighbours can be wrong together."""
    return np.sqrt((np.add.reduceat(x, np.arange(0, x.shape[-1], BLOCK), axis=-1) ** 2).sum(-1))


def find(t, xy, path: Path, low: float | None = None, high: float | None = None) -> Fit:
    """The offset between clicks (time on the film's clock in rising order, place in m) and the log. low, high: search
    only there; by default everywhere where film and log have a moment in common."""
    t, p, line = np.asarray(t, float), np.asarray(xy, float) @ (1, 1j), _Line(path)
    low, high = path.t[0] - t[-1] if low is None else low, path.t[-1] - t[0] if high is None else high
    tries = low + STEP_S * np.arange(int((high - low) / STEP_S + 1e-6) + 1)

    def differences(offsets):
        return line(t + np.asarray(offsets)[:, None]) - p

    cost, n = np.full(len(tries), np.inf), np.zeros(len(tries), int)
    for k in range(0, len(tries), CHUNK):
        r = differences(tries[k:k + CHUNK])
        n[k:k + CHUNK] = np.isfinite(r.real).sum(1)
        enough = n[k:k + CHUNK] >= MIN_CLICKS
        if enough.any():
            cost[k:k + CHUNK][enough] = _common(r[enough])[1].mean(1)
    if not np.isfinite(cost).any():
        return Fit(f"at no time offset does the log have a measured position for {MIN_CLICKS} of the {len(t)} clicks: "
                   "is it the log of this film, did the app run before and after it, and did it see the ball?")
    around = tries[np.argmin(cost)] + np.arange(-1.5 * STEP_S, 1.5 * STEP_S + FINE_S / 2, FINE_S)
    r = differences(around)
    r = r[:, np.isfinite(r.real).all(0)]
    if r.shape[1] < MIN_CLICKS:
        return Fit("the log loses the ball too often to compare its path with the film's. If it is the log of this film, "
                   "most clicks have no measured position, and that alone is over the limit of AC-6.4")
    best = float(around[np.argmin(_common(r)[1].mean(1))])

    r = differences([best])
    c, own = (v[0] for v in _common(r))
    seen, e = np.isfinite(r[0].real), np.nan_to_num(r[0] - c, nan=np.inf)
    fits = np.abs(e) < CAP_M
    spread = float(np.sqrt(own[seen].mean()))
    fit = dict(offset=best, spread=spread, bias=(float(c[0].real), float(c[0].imag)), clicks=int(seen.sum()))
    v = np.subtract(*differences([best + SLOPE_S, best - SLOPE_S])) / (2 * SLOPE_S)
    k = fits & np.isfinite(v.real)
    if spread > LIMIT_M or k.sum() < MIN_CLICKS:
        return Fit("the two paths do not fit together at any time offset: at the best one they still differ by "
                   f"{100 * spread:.1f} cm (a constant distance not counted), and the limit is {100 * LIMIT_M:.0f} cm. Is it "
                   "the log of this film? Are the marks the same and the film's clock right? If all that is so, the system "
                   "is worse than the limit", **fit)

    covered = float(np.mean((t + best >= path.t[0]) & (t + best <= path.t[-1])))
    if covered < 0.5:
        return Fit(f"the log covers only {100 * covered:.0f} % of the clicks in time, at the offset that fits best. Is it "
                   "the log of this film? The app must run before, during and after the film", **fit)

    far = np.flatnonzero((np.abs(tries - best) > NEAR_S) & (n >= MIN_CLICKS))
    rival, clear = None, np.zeros(0)
    if len(far):
        extra, clear = (np.concatenate(v) for v in zip(*(
            _compare(differences(tries[j]), p, np.where(fits, e, 0), np.where(seen, own, 0), seen)
            for j in np.array_split(far, len(far) // CHUNK + 1))))
        clear = clear - (SCALE_ERR * np.std(p)) ** 2
        j = int(np.argmin(clear))
        if np.isfinite(clear[j]):
            rival = float(tries[far[j]]), float(np.sqrt(max(spread ** 2 + extra[j], 0)))
    fit["rival"] = rival
    if rival and clear.min() <= 0:
        beside = np.abs(tries[far[clear <= 0]] - best).min() < 1.5 * NEAR_S
        if beside and np.std(p) < CAP_M:
            why = "the ball hardly moves in this film, so every offset fits. A ball at rest is compared with the tape instead"
        elif beside:
            why = "the ball moves one way at an even speed, or too slowly: an error of the position and of the time look the same"
        else:
            why = (f"the motion repeats itself: at {rival[0]:.2f} s the paths fit about as well ({100 * rival[1]:.1f} cm) as at "
                   f"{best:.2f} s ({100 * spread:.1f} cm)")
        return Fit(f"the time offset cannot be told: {why}. {AGAIN}", **fit)
    if min(best - tries[0], tries[-1] - best) < 2 * STEP_S:
        return Fit("the best time offset is at the edge of what film and log have in common: let the app run before and "
                   f"after the film. {AGAIN}", **fit)

    # 3 and 4: what the clock can do to the result
    v, e, q, s = v[k], e[k] - e[k].mean(), p[k] - p[k].mean(), t[k] - t[k].mean()
    dv = v - v.mean()
    power = (np.abs(dv) ** 2).mean()
    chance = _blocks((dv.conj() * e).real) / len(e) / power
    metres = np.sqrt((abs((dv * q.conj()).mean()) ** 2 + abs((dv * q).mean()) ** 2) / 2) / power       # |cov(v, place)|
    fit["unsure"] = unsure = float(np.hypot(3 * chance, SCALE_ERR * metres))
    sv = s * v
    columns = np.stack([dv, sv - sv.mean()], 1)
    shift, rate = np.linalg.lstsq(np.r_[columns.real, columns.imag], -np.r_[e.real, e.imag], rcond=None)[0]
    fit["rate"] = float(1 + rate)

    def result(offset):
        return median(errors(path, t, xy, offset).distance)

    here, drifted = result(best), result(best + shift + rate * (t - t[k].mean()))
    inside = [here] + [result(best + f * unsure) for f in np.linspace(-1, 1, 9)]
    fit["medians"] = min(*inside, drifted), max(*inside, drifted)
    if max(_apart(here, m) for m in inside) > TOLERANCE_M:
        return Fit(f"the time offset is known to +-{1000 * unsure:.1f} ms only, and in that range the median distance goes "
                   f"from {100 * min(inside):.2f} to {100 * max(inside):.2f} cm: the speed of the ball changes too little. "
                   f"{AGAIN}", **fit)
    if _apart(here, drifted) > TOLERANCE_M:
        return Fit(f"the clocks of film and log drift apart: a second of the film is {1 + rate:.4f} s of the log. Take the "
                   "original film with its own times and not a slowed-down copy, check --capture-fps, or film for a shorter "
                   "time", **fit)
    return Fit(None, **fit)


AGAIN = ("Film again: the ball must turn back or fly. Wave it to and fro by hand for two seconds before a throw or a roll. A "
         "pendulum must be held still and let go in the film, or stopped by hand, so that no part of the path looks like another")


def _apart(a: float, b: float) -> float:
    return 0.0 if a == b else abs(a - b)                      # two infinite medians are the same


def _compare(r, p, e, own, seen) -> tuple[np.ndarray, np.ndarray]:
    """Other offsets with the best one: (what the other costs more, the same less 3 SD of chance). On the clicks that are
    measured at both, or, where they are too few, each on its own ones: if the other is the true one, it leaves what the best
    one leaves. Infinite for an offset that says nothing. r: differences of the others; p: the clicks; e, own: what is
    left and what it costs at the best."""
    there = np.isfinite(r.real)
    paired = (there & seen).sum(1) >= max(MIN_CLICKS, seen.sum() / 2)
    use = np.where(paired[:, None], there & seen, there)
    n = np.maximum(use.sum(1), 1)
    c, cost = _common(np.where(use, r, np.nan))
    each = cost - np.where(paired[:, None], own, own[seen].mean())
    extra = np.where(use, each, 0).sum(1) / n
    path = _shorten(np.where(use & seen, np.nan_to_num(r - c) - e, 0), CAP_M)      # how far the two paths lie apart
    alone = _blocks(own[seen] - own[seen].mean()) * np.sqrt((1 / n + 1 / seen.sum()) / seen.sum())
    chance = np.where(paired, 2 * _blocks((path.conj() * e).real) / n, alone)
    middle = np.where(use, p, 0).sum(1, keepdims=True) / n[:, None]
    moves = np.where(use, np.abs(p - middle) ** 2, 0).sum(1) / n > CAP_M ** 2
    return extra, np.where((n >= MIN_CLICKS) & (paired | moves), extra - 3 * chance, np.inf)
