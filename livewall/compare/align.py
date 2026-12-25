"""One time offset between a film and a log, from the shape of the two paths. Pure functions, metres and seconds.

Sign:  time of the log = time of the film + offset.  Film and log have no common clock. So a delay that is always the same
cannot be told from the offset: it makes the offset larger and is NOT in the distance afterwards. That holds for the camera
and its driver (picture_time_s is when the app got the picture), and just as well for a tracker that shows where the ball
was 80 ms ago. `g2g` measures camera and projector without the tracker; only the green ring in the film shows the tracker's
delay too.

Why not the smallest distance. A log that is 3 cm off to the right looks perfect 30 ms later if the ball rolls to the right
at 1 m/s. So the distance itself is never made small. Looked for is the offset at which the difference between
log and click is the same vector for all clicks, whatever that vector is (up to MAX_BIAS_M); the vector then stays in the
score. Only a change of speed or direction can tell the offset in this way. Where there is none, `find` says so.

What an offset costs: the mean of the squared distance between each click's difference and that common vector, where
nothing counts more than CAP_M (a click on something else, a ball lost by the tracker). All offsets are judged on the
same clicks. In the first search, over all offsets, every click counts for each of them: one that has no measured position
there costs CAP_M. Near the best one the search goes on with the measured clicks alone: at the end with those that are
measured at all the offsets looked at. Two offsets are compared on those that are measured at both. Where these are too few
(below MIN_CLICKS, or half of the best one's), each offset is judged on its own clicks. An offset with fewer than MIN_CLICKS
says nothing.

A ball that the tracker loses is an error of the system and no reason for a refusal: MIN_CLICKS measured ones are enough for
the offset, the others then make the median worse, up to infinite. `missing` counts the clicks without a position, by reason,
also when there is a problem, so that a lost ball and a mistake of the operator can be told apart.

When an offset counts as found (else `problem` says why not, and how to film again):

1. The paths fit: what is left (`spread`) is at most the limit of AC-6.4 itself. With more, the log shows another
   motion, or the system is worse than the limit in a way that changes along the path, or everywhere by more than MAX_BIAS_M.
   And the log covers at least half of the clicks in time: with less, swings outside of the log are not seen.
2. The ball moves in the clicks that have a measured position and fit there. If it moves by less than CAP_M (SD), every
   offset fits: so it is with a ball at rest, and also with one that the tracker lost whenever it moved.
3. No other offset fits about as well. Each one more than NEAR_S away must cost more than the best, by more than
     (SCALE_ERR x how far the clicks lie apart)^2    what film metres and log metres that differ by 2 % can do for a wrong
                                                     offset, for example one swing of a pendulum too early
     + 3 SD of what chance can do.                   from this film: residuals times the difference of the two paths
   A pendulum whose period fits again and an even roll one way fail here. "Cannot be compared" is not "does not fit": an
   offset judged on its own clicks counts too, unless the ball rests in them, which fits anywhere (hence 2 before this).
4. The offset is known well enough. `unsure` is 3 SD from chance, and what a difference of 2 % between the metres (or
   1.1 degrees between the directions) of film and log can move it. For small errors
     offset error = -mean((v - mean v) . e) / mean(|v - mean v|^2)        v: speed at each click, e: what is left there
   so it grows as the speed gets more even. What matters is the result: the median distance of the measured clicks is computed
   for the offsets within +-unsure, and it may differ by at most TOLERANCE_M, a tenth of the limit.
5. The two clocks run equally fast. With a rate as a second unknown the same median may change by TOLERANCE_M at most.
   The rate is never used to correct anything. In the result, `unsure` also holds what it does at the ends of the film. The
   report warns when it differs from 1 by more than `rate_unsure`, which is found like `unsure`. With less than that it can
   also be the metres that differ: up a slope and back the two look the same.

`medians` is the range of the median distance of ALL clicks for 4 and 5. With few clicks lost it is narrow. When nearly half of
them are, the median hangs on the worst of the measured ones, and the range is wide or ends at infinity: that is the ball's
loss and not the clock's, so it is shown and refuses nothing.

Chance: neighbouring clicks can be wrong together (a finger over the ball, a bend of the lens), so the sums are taken over
blocks of BLOCK clicks. That these limits are enough was tried on simulated films only (see the pull request).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from livewall.compare.rows import LOST, MAX_GAP_S, MEASURED, TICK_S, Path, look_up
from livewall.compare.score import errors, median

LIMIT_M = 0.02               # AC-6.4
TOLERANCE_M = LIMIT_M / 10
STEP_S, FINE_S = 0.004, 1e-4                                  # 4 ms: 1.2 cm at 3 m/s, so no minimum lies between two steps
NEAR_S = 0.1                 # what is nearer than this to the best offset is the same minimum: a ball does not turn faster
SLOPE_S = 0.02               # speeds are taken over +-20 ms: noise of the log, 1-3 mm, is then below 0.1 m/s
CAP_M = 0.05
MAX_BIAS_M = 0.10
MIN_CLICKS = 50              # a quarter of them
SCALE_ERR = 0.02             # the metres of film and log: marks are clicked by hand in both, lenses bend, and AC-6.6 allows it
BLOCK = 10
CHUNK = 200                  # offsets at a time


@dataclass(frozen=True)
class Fit:
    problem: str | None = None            # why there is no offset; then the numbers are for looking only
    offset: float | None = None           # s
    unsure: float | None = None           # +- s, for every moment of the film
    spread: float | None = None           # m
    bias: tuple | None = None             # the common vector, log minus click, m
    clicks: int = 0                       # with a measured position at this offset (without one: at the best for this)
    missing: dict = field(default_factory=dict)       # the others: rows.LATE, OUTSIDE, LOST or GAP -> how many
    rival: tuple | None = None            # (offset s, spread m) of the one that comes closest
    rate: float | None = None             # seconds of the log in a second of the film; 1 is assumed, never used
    rate_unsure: float | None = None      # +-
    medians: tuple | None = None          # (lowest, highest) median distance, m, for all that the clocks can do


class _Line:
    """The log as straight lines between measured rows, x + iy; NaN where rows.look_up measures nothing. bridge: also over
    rows that are lost or late, up to this many seconds. Good enough for a speed, never for a place."""

    def __init__(self, path: Path, bridge: float | None = None):
        t, z = path.t, path.xy[:, 0] + 1j * path.xy[:, 1]
        ok = np.isfinite(z.real) & ~path.late
        if bridge:
            t, z, ok = t[ok], z[ok], ok[ok]
        step = np.diff(t)
        ok = ok[:-1] & ok[1:] & (step > 0) & (step <= (bridge or MAX_GAP_S) + TICK_S)
        self.t, self.z = t, np.where(ok, z[:-1], np.nan)
        self.slope = np.where(ok, np.diff(z) / np.where(ok, step, 1), np.nan)

    def __call__(self, at):
        k = np.clip(np.searchsorted(self.t, at, side="right") - 1, 0, len(self.t) - 2)
        z = self.z[k] + (at - self.t[k]) * self.slope[k]
        return np.where((at >= self.t[0]) & (at <= self.t[-1]), z, np.nan)


def _shorten(z, most: float):
    return z * np.minimum(1, most / np.maximum(np.abs(z), 1e-12))


def _common(r, most: float = MAX_BIAS_M) -> tuple[np.ndarray, np.ndarray]:
    """r: differences, offsets x clicks. (the common vector of each offset, at most this long; what every click costs there)."""
    r = np.where(np.isfinite(r.real), r, complex(np.nan, np.nan))                  # nan + 0j would have a height
    middle = np.maximum(np.isfinite(r.real).sum(1) - 1, 0)[:, None] // 2
    c = sum(f * np.take_along_axis(np.sort(part, 1), middle, 1) for f, part in ((1, r.real), (1j, r.imag)))
    c, z = np.nan_to_num(c), np.nan_to_num(r, nan=1e6)
    for _ in range(4):                                        # the mean of those that lie nearer than the cap
        c = _shorten(c, most)
        near = np.abs(z - c) < CAP_M
        c = np.where(near.any(1, keepdims=True), (z * near).sum(1, keepdims=True) / np.maximum(near.sum(1, keepdims=True), 1), c)
    c = _shorten(c, most)
    return c, np.minimum(np.abs(z - c), CAP_M) ** 2


def _blocks(x) -> np.ndarray:
    """SD of the sum of x along its last axis, when BLOCK neighbours can be wrong together."""
    return np.sqrt((np.add.reduceat(x, np.arange(0, x.shape[-1], BLOCK), axis=-1) ** 2).sum(-1))


def _search(differences, tries, most: float = MAX_BIAS_M) -> tuple[float | None, np.ndarray]:
    """(the offset that costs least, None if none has MIN_CLICKS; how many clicks are measured at each of `tries`)."""
    cost, n = np.full(len(tries), np.inf), np.zeros(len(tries), int)
    for k in range(0, len(tries), CHUNK):
        r = differences(tries[k:k + CHUNK])
        n[k:k + CHUNK] = np.isfinite(r.real).sum(1)
        enough = n[k:k + CHUNK] >= MIN_CLICKS
        if enough.any():
            cost[k:k + CHUNK][enough] = _common(r[enough], most)[1].mean(1)
    if not np.isfinite(cost).any():
        return None, n
    first = np.argmin(cost)                                   # now without the CAP_M of those that are not measured: it
    own = cost - (1 - n / r.shape[1]) * CAP_M ** 2            # draws the offset to where a few more are measured
    near = (np.abs(tries - tries[first]) <= NEAR_S) & (n >= max(MIN_CLICKS, n[first] / 2))
    first = np.argmin(np.where(near, own / np.maximum(n, 1), np.inf))
    around = tries[first] + np.arange(-1.5 * STEP_S, 1.5 * STEP_S + FINE_S / 2, FINE_S)
    r = differences(around)
    all_along = np.isfinite(r.real).all(0)
    r = r[:, all_along] if all_along.sum() >= MIN_CLICKS else r
    there = np.isfinite(r.real)
    cost = np.where(there, _common(r, most)[1], 0).sum(1) / np.maximum(there.sum(1), 1)
    return float(around[np.argmin(np.where(there.sum(1) >= MIN_CLICKS, cost, np.inf))]), n


def find(t, xy, path: Path, low: float | None = None, high: float | None = None) -> Fit:
    """The offset between clicks (time on the film's clock in rising order, place in m) and the log. low, high: search
    only there; by default everywhere where film and log have a moment in common."""
    t, p, line = np.asarray(t, float), np.asarray(xy, float) @ (1, 1j), _Line(path)
    low, high = path.t[0] - t[-1] if low is None else low, path.t[-1] - t[0] if high is None else high
    tries = low + STEP_S * np.arange(int((high - low) / STEP_S + 1e-6) + 1)

    def differences(offsets):
        return line(t + np.asarray(offsets)[:, None]) - p

    def missing(offset):
        return {k: v for k, v in sorted(Counter(map(str, look_up(path, t + offset)[0])).items()) if k != MEASURED}

    best, n = _search(differences, tries)
    if best is None:
        gone = missing(tries[np.argmax(n)])
        return Fit(f"at no time offset does the log have a measured position for {MIN_CLICKS} of the {len(t)} clicks, at the "
                   f"best one for {n.max()} ({_counts(gone)}). Is it the log of this film, and did the app run before, during "
                   "and after it? If so, the system lost the ball: that is no mistake of the clicks",
                   clicks=int(n.max()), missing=gone)

    r = differences([best])
    c, own = (v[0] for v in _common(r))
    seen, e = np.isfinite(r[0].real), np.nan_to_num(r[0] - c, nan=np.inf)
    spread = float(np.sqrt(own[seen].mean()))
    fit = dict(offset=best, spread=spread, bias=(float(c[0].real), float(c[0].imag)), clicks=int(seen.sum()),
               missing=missing(best))
    few = "" if seen.sum() > 0.75 * len(t) else (f". Only {seen.sum()} of the {len(t)} clicks have a measured position there "
                                                 f"({_counts(fit['missing'])}), which makes it harder to tell")
    if spread > LIMIT_M or abs(c[0]) > 0.999 * MAX_BIAS_M:    # the second: the common vector was cut off
        if far := _far_away(differences, tries, p):
            x, y = (100 * v for v in far["bias"])
            return Fit("the paths of film and log fit together only if the whole log is moved: all of it lies "
                       f"({x:+.1f}, {y:+.1f}) cm from the clicks. More than {100 * MAX_BIAS_M:.0f} cm is not taken for an error "
                       "of the tracker: is it the log of this film, are the four marks in it those of the calibration, and was "
                       "nothing moved since? If all is right, the system is worse than the limit",
                       **far, missing=missing(far["offset"]))
    if spread > LIMIT_M and fit["missing"].get(LOST, 0) > len(t) / 4:
        return Fit(f"at the time offset that fits best only {seen.sum()} of the {len(t)} clicks have a measured position "
                   f"({_counts(fit['missing'])}), and there the two paths still differ by {100 * spread:.1f} cm: either the system "
                   "loses the ball too often to find the right offset, or this is not the log of this film", **fit)
    if spread > LIMIT_M:
        return Fit("the two paths do not fit together at any time offset: at the best one they still differ by "
                   f"{100 * spread:.1f} cm (a constant distance not counted), and the limit is {100 * LIMIT_M:.0f} cm. Is it "
                   "the log of this film, or were many clicks beside the ball? Are the marks the same and the film's "
                   f"clock right? If all that is so, the system is worse than the limit{few}", **fit)

    covered = float(np.mean((t + best >= path.t[0]) & (t + best <= path.t[-1])))
    if covered < 0.5:
        return Fit(f"the log covers only {100 * covered:.0f} % of the clicks in time, at the offset that fits best. Is it "
                   "the log of this film? The app must run before, during and after the film", **fit)
    fits, speed = np.abs(e) < CAP_M, _Line(path, NEAR_S)
    if np.std(p[fits]) < CAP_M:                               # fits: one wild click would look like a motion
        others = fit["missing"] | {f"more than {100 * CAP_M:.0f} cm off": n for n in [int((seen & ~fits).sum())] if n}
        where, lost = "this film", ""
        if np.std(p) >= CAP_M:
            where = f"the {fits.sum()} of {len(t)} clicks that have a measured position and fit (the others: {_counts(others)})"
            lost = ". If it moved in the film, the system lost it then, and that is no mistake of the clicks"
        return Fit(f"the time offset cannot be told: the ball hardly moves in {where}: it stays "
                   f"{100 * np.std(p[fits]):.1f} cm from its mean place (RMS), and below {100 * CAP_M:.0f} cm every "
                   "offset fits. Film a larger motion, e.g. a swing of 10 cm or more to each side. A ball at rest is "
                   f"compared with the tape instead{lost}", **fit)
    v = (speed(t + best + SLOPE_S) - speed(t + best - SLOPE_S)) / (2 * SLOPE_S)
    k = fits & np.isfinite(v.real)
    if k.sum() < MIN_CLICKS:
        return Fit(f"the log has too few measured positions to find the time offset: {k.sum()} of the {len(t)} clicks can be "
                   f"used for it ({_counts(fit['missing'])}), {MIN_CLICKS} are needed. That is no mistake of the clicks", **fit)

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
        if beside:
            return Fit(f"{WAVE} Here the time offset cannot be told: the ball moves one way at an even speed, or too slowly, and "
                       f"then an error of the position and one of the time look the same{few}", **fit)
        return Fit(f"the time offset cannot be told: the motion repeats itself: at {rival[0]:.2f} s the paths fit about as well "
                   f"({100 * rival[1]:.1f} cm) as at {best:.2f} s ({100 * spread:.1f} cm){few}. {AGAIN}", **fit)
    if min(best - tries[0], tries[-1] - best) < 2 * STEP_S:
        return Fit("the best time offset is at the edge of what film and log have in common. Film again, and let the app run "
                   "before and after the film", **fit)

    # 4 and 5: what the clock can do to the result
    v, e, q, s = v[k], e[k] - e[k].mean(), p[k] - p[k].mean(), t - t[k].mean()
    dv, sv = v - v.mean(), s[k] * v - (s[k] * v).mean()
    fit["unsure"] = unsure = _unsure(dv, e, q)
    columns = np.stack([dv, sv], 1)
    shift, rate = np.linalg.lstsq(np.r_[columns.real, columns.imag], -np.r_[e.real, e.imag], rcond=None)[0]
    alone = sv - dv * (dv.conj() * sv).real.sum() / (np.abs(dv) ** 2).sum()             # what a rate does and an offset does not
    fit["rate"], fit["rate_unsure"] = float(1 + rate), _unsure(alone, e + shift * dv + rate * sv, q)

    def result(offset) -> tuple[float, float]:
        d = errors(path, t, xy, offset).distance
        return median(d), median(d[np.isfinite(d)])           # of all that count, of the measured ones

    within, drift = unsure * np.linspace(-1, 1, 41), shift + rate * s
    here, drifted = result(best), result(best + drift)
    inside = [here] + [result(best + d) for d in within]
    all_of = [m[0] for m in (*inside, drifted, *(result(best + drift + d) for d in within))]
    fit["medians"] = min(all_of), max(all_of)
    measured = np.array([m[1] for m in inside])
    if not np.abs(measured - here[1]).max() <= TOLERANCE_M:                # also if one is NaN: no click is measured there
        return Fit(f"{WAVE} Here the speed of the ball changes too little: the time offset is known to +-{1000 * unsure:.1f} ms "
                   f"only, and in that range the median distance of the measured clicks goes from {100 * np.nanmin(measured):.2f} "
                   f"to {100 * np.nanmax(measured):.2f} cm{few}", **fit)
    fit["unsure"] = unsure + float(np.abs(drift).max())
    if abs(here[1] - drifted[1]) <= TOLERANCE_M:
        return Fit(None, **fit)
    if abs(rate) <= fit["rate_unsure"]:
        return Fit(f"{WAVE} Here either a second of the film is {1 + rate:.4f} s of the log, or the metres of film and log "
                   f"differ: with this motion the two look the same, and the median distance depends on it{few}", **fit)
    return Fit(f"the clocks of film and log drift apart: a second of the film is {1 + rate:.4f} s of the log. Take the original "
               "film with its own times and not a slowed-down copy, check --capture-fps, or film for a shorter time", **fit)


WAVE = ("A throw or a roll alone is often not enough: wave the ball to and fro by hand for three or four seconds, then throw or "
        "roll it.")
AGAIN = ("Film again, so that no part of the path looks like another: hold the pendulum still and let it go in the film, or stop "
         "it by hand. Wave a ball by hand unevenly, for three or four seconds before a throw or a roll")


def _counts(missing: dict) -> str:
    return ", ".join(f"{k}: {n}" for k, n in missing.items())


def _far_away(differences, tries, p) -> dict | None:
    """The fit when the log may lie any distance away from the clicks: if it lies more than MAX_BIAS_M away, and fits on half of
    the clicks, in which the ball moves. For the reason of a refusal only: two motions of a kind can look alike in this way."""
    best, _ = _search(differences, tries, np.inf)
    r = differences([best])
    c, own = (v[0] for v in _common(r, np.inf))
    seen = np.isfinite(r[0].real)
    spread = float(np.sqrt(own[seen].mean()))
    if spread > LIMIT_M or abs(c[0]) <= MAX_BIAS_M or seen.mean() < 0.5 or np.std(p[seen]) < CAP_M:
        return None
    return dict(offset=best, spread=spread, bias=(float(c[0].real), float(c[0].imag)), clicks=int(seen.sum()))


def _unsure(w, e, q) -> float:
    """How far off the factor of w can be that is fitted to what is left (e), all without their means: 3 SD of chance, and what a
    difference of SCALE_ERR between the metres of film and log does at the places q."""
    power = (np.abs(w) ** 2).mean()
    chance = _blocks((w.conj() * e).real) / len(e) / power
    metres = np.sqrt((abs((w * q.conj()).mean()) ** 2 + abs((w * q).mean()) ** 2) / 2) / power
    return float(np.hypot(3 * chance, SCALE_ERR * metres))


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
