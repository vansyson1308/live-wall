"""Which part of a log is a free flight, and where its highest measured point is. Agent-owned (system side).

    parts = propose(trial)            rows (first, stop) that look like a free flight, or a piece of one, longest first
    f = examine(trial, first, stop)   a Flight. f.why: why this part gets no score, None if it gets one

A log also has the ball in a hand, on the floor, and more than one throw. A computer cannot know what the ball did: a
hand can move like a flight for a third of a second. So `propose` only proposes, and the operator chooses.

Looks like a free flight: at least 25 pictures a second in this part, x and y are both a parabola in time, and
- at least MIN_S long, with MIN_ROWS measurements and no gap longer than GAP_S between two of them,
- the measurements are off the parabola by at most OFF_M (RMS),
- downward the acceleration is within DOWN, sideways at most ACROSS (m/s^2),
- it does not go on beyond this part as something else. A release, a hit and a catch are sudden. But if the ball also
  flies towards the camera, it seems to go faster and faster, smoothly: no parabola as a whole, but for half a second a
  piece of it looks like one, with a top at the wrong place. So the part is followed on both sides for as long as the
  measurements go on smoothly, and along all of that the acceleration may change by at most BEND.
Where the limits come from. Simulated throws of the 66 mm ball, 20 to 60 g (its weight is not known), 2.5 to 6 m/s and
35 to 90 degrees up, with air drag, 2 or 4 mm noise (SD), 30 and 60 pictures per second, 0.3 to 0.9 s long. For 99 % of
those in the plane of the wall, downward 9.4 to 11.1 and sideways up to 1.1 were found: drag adds to the weight while
the ball rises. The limits leave some room for the scale of a calibration (3 % of it is 0.3). They are not a measurement
of g, and were not tuned to a real log.

BEND was chosen with other simulated attempts: a ball in a hand, pushed and let go within 10 to 50 ms, flying 5 to 30 cm
in front of the wall, caught, bouncing or hitting something, seen from 3 to 5 m. Of the parts that looked like a free
flight, 99 % of those along the wall are below 2, and 97 % of those with 1 m/s towards the camera or away from it are
above. Then 300 new attempts for each speed and distance of the camera: `lesson` lets through 94 % of the throws along
the wall; 5, 23 and 44 % (camera 3, 4 and 5 m away) of those with 0.5 m/s towards the camera or away from it, 2 % with
1 m/s, 0.3 % with 2 or 3 m/s. So a slow approach is not noticed.

Two more limits, simulated too, 200 throws each with a camera 4 m away:
- If the ball was measured only for 0.4 s round the top, there is little to follow: 17 % of the throws with 1 m/s
  towards the camera or away from it get a score, half of them with a top more than 14 cm beside the real one, and
  "± 5 cm" beside it. With 0.6 s it is 1 of 200.
- A ball that flies along the wall, but 30 to 80 cm in front of it, gets a score like any other (83 %). Its top is seen
  8 cm beside its place (median; 95 %: 22 cm), also with "± 5 cm".
A very light ball (8 g) is refused at 4 to 6 m/s in 95 % of 120 throws: its path is no parabola. Its bounce is one.

The highest supported measurement. `top` is the row of the highest measurement of the part: a sample, not a fitted top.
It counts only if the ball was seen to rise to it and to fall from it without a gap: `near` are the measurements round
it that are lower by no more than BAND times the noise (the noise is how far this part is off its parabola). Each of
them could be the highest one by chance. If they reach a gap or an end of the part, the ball may have been higher there,
and there is no top. How far they reach sideways, or half a step between two pictures if that is more, is `spread_m`:
what the distance to a guess is worth. In time that is `spread_s`. In 97 % of the simulated throws the real top was
within it. It knows nothing of an error of the calibration, nor of how far from the wall the ball was: with 5 to 30 cm,
a camera 4 m away sees the top 5 cm beside its place (median; 95 %: 14 cm).

A velocity must agree with the motion it was measured in. The velocity that is shown is that of LiveKinematics, from the
last pictures only. If the ball was measured 2 cm beside its place in a few of them (something in front of it, or the
ring on it because the delay was set wrong), it is wrong by up to 1.4 m/s, and the part still looks like a flight. The
parabola of the whole part hardly moves: `v_mps`, simulated 0.04 m/s off at most, 0.11 with a wrong delay. It is only
the check, and is not shown. AGREE was chosen with simulated throws and swings without such a fault: it refuses no throw
at 60 pictures per second, no swing below 35 degrees and a tenth of those above 45. At 30 pictures per second it refuses
a tenth of the throws: their top is less than 0.25 s after the hand, and what LiveKinematics has there is wrong.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from livewall.replay.timeline import Trial, too_slow

MIN_S, MIN_ROWS, GAP_S = 0.3, 9, 0.3
OFF_M, DOWN, ACROSS = 0.010, (8.8, 11.8), 1.5
SEED_S, SEED_ROWS = 0.2, 6   # the search begins with parts that are at least as long as both
STRAY = 3.0                  # an end that is further off the parabola than this many times the RMS is not part of it
MIN_NOISE_M = 0.001          # a log has 0.1 mm steps, and no camera is this good
BAND = 2.0
BEND, ON = 2.0, 4.0          # m/s^3; and a neighbour within this many times the noise goes on smoothly
G = 9.81
AGREE = 0.25                 # m/s
CAUSES = "a string or hand in front of the ball, or --motion-to-photon-ms wrong?"

SHORT = "Đoạn này quá ngắn"
NOT_FREE = "Đường đo được không giống bóng bay tự do"
NO_TOP = "Không đo được bóng ở quanh đỉnh"
VI = SHORT, NOT_FREE, NO_TOP


@dataclass(frozen=True)
class Flight:
    first: int                                    # rows of the trial, [first, stop); both ends are measurements
    stop: int
    why: str | None                               # why there is no score, for the operator
    vi: str | None                                # ... and for the class
    top: int | None = None                        # row of the highest supported measurement
    spread_m: float = 0.0
    spread_s: float = 0.0
    v_mps: tuple[float, float] = (0.0, 0.0)       # of the parabola at `top`: only to check the measured velocity

    def no_speed(self, trial: Trial) -> str | None:
        """Why the velocity that LiveKinematics has for the top is not shown, None if it is."""
        if trial.v_why[self.top]:
            return trial.v_why[self.top]
        x, y = trial.v[self.top].tolist()
        if math.dist((x, y), self.v_mps) <= AGREE:
            return None
        return f"{math.hypot(x, y):.1f} m/s, {math.hypot(*self.v_mps):.1f} fits the flight: just left the hand, {CAUSES}"


def _fit(t, xy):
    """(downward acceleration, sideways acceleration, RMS off the parabola in m, how far off each one is)"""
    s = t - t.mean()
    A = np.c_[s * s, s, np.ones_like(s)]
    c, *_ = np.linalg.lstsq(A, xy, rcond=None)
    off = np.linalg.norm(xy - A @ c, axis=1)
    return -2 * c[0, 1], 2 * c[0, 0], float(np.sqrt((off ** 2).sum() / max(2 * len(t) - 6, 1))), off


def _free(t, xy) -> str | None:
    """Why these measurements are no free flight."""
    down, across, off, _ = _fit(t, xy)
    if off > OFF_M:
        return f"the measurements are {1000 * off:.0f} mm off a parabola, more than {1000 * OFF_M:.0f}"
    if not DOWN[0] <= down <= DOWN[1]:
        return f"not like a free fall: {down:.1f} m/s^2 downward"
    if abs(across) > ACROSS:
        return f"not like a free fall: {abs(across):.1f} m/s^2 sideways"
    return None


def _bend(t, xy, a: int, b: int) -> float:
    """How fast the acceleration changes (m/s^3, less 2 SD) along [a, b) and all that goes on from it smoothly."""
    while True:
        mid = t[a:b].mean()
        A = np.vander(t[a:b] - mid, 4)
        P = np.linalg.pinv(A)
        c = P @ xy[a:b]
        noise = max(float(np.sqrt(((xy[a:b] - A @ c) ** 2).sum() / (2 * (b - a) - 8))), MIN_NOISE_M)

        def goes_on(n, end):
            if not 0 <= n < len(t) or abs(t[n] - t[end]) > GAP_S:
                return False
            u = np.vander([t[n] - mid], 4)[0]
            return bool(np.linalg.norm(xy[n] - u @ c) <= ON * noise * np.sqrt(1 + ((u @ P) ** 2).sum()))
        before, after = goes_on(a - 1, a), goes_on(b, b - 1)
        if not before and not after:
            return float(6 * np.linalg.norm(c[0]) - 2 * 6 * noise * np.sqrt(2) * np.linalg.norm(P[0]))
        a, b = a - before, b + after


def propose(trial: Trial) -> tuple[tuple[int, int], ...]:
    """Parts that look like a free flight, the longest first. They do not overlap. Also those that do only without what
    goes on from them: `examine` says that they are no flight, and why. If they were left out, a throw that is refused
    would not be seen, and its bounce would be taken for it."""
    rows = np.flatnonzero(~np.isnan(trial.xy[:, 0]))
    t, xy = trial.t[rows], trial.xy[rows]
    last = np.flatnonzero(np.r_[np.diff(t) > GAP_S, True]) + 1        # where nothing joins two measurements any more
    found, i = [], 0
    while i < len(t):
        end = int(last[np.searchsorted(last, i, "right")])
        j = i + max(int(np.searchsorted(t[i:end], t[i] + SEED_S)), SEED_ROWS)
        if j < end and not _free(t[i:j], xy[i:j]):
            while j < end and _fit(t[i:j + 1], xy[i:j + 1])[3][-1] <= 2 * OFF_M and not _free(t[i:j + 1], xy[i:j + 1]):
                j += 1
            a, b = _trim(t, xy, i, j)
            if _long(t[a:b]) and not _free(t[a:b], xy[a:b]):
                found.append((int(rows[a]), int(rows[b - 1]) + 1))
                i = b
                continue
        i += 1
    return tuple(sorted(found, key=lambda p: trial.t[p[0]] - trial.t[p[1] - 1]))


def _long(t) -> bool:
    return len(t) >= MIN_ROWS and t[-1] - t[0] >= MIN_S


def _trim(t, xy, a: int, b: int) -> tuple[int, int]:
    """Without the measurements at the two ends that are off the parabola of the others: the hand, or the floor."""
    while b - a > MIN_ROWS:
        *_, rms, off = _fit(t[a:b], xy[a:b])
        limit = STRAY * max(rms, MIN_NOISE_M)
        if max(off[0], off[-1]) <= limit:
            break
        a, b = (a + 1, b) if off[0] > off[-1] else (a, b - 1)
    return a, b


def examine(trial: Trial, first: int, stop: int) -> Flight:
    """Is this part a free flight, and does it have a highest supported measurement?"""
    rows = first + np.flatnonzero(~np.isnan(trial.xy[first:stop, 0]))
    t, xy = trial.t[rows], trial.xy[rows]
    if not _long(t):
        return Flight(first, stop, f"{len(t)} measurements are too few: at least {MIN_ROWS} in {MIN_S:g} s", SHORT)
    step = _step(trial, rows)
    if no := too_slow(step):
        return Flight(first, stop, str(no), no.vi)
    if why := _free(t, xy):
        return Flight(first, stop, why, NOT_FREE)
    seen = np.flatnonzero(~np.isnan(trial.xy[:, 0]))
    bend = _bend(trial.t[seen], trial.xy[seen], *np.searchsorted(seen, (rows[0], rows[-1] + 1)).tolist())
    if bend > BEND:
        return Flight(first, stop, f"the acceleration changes by {bend:.0f} m/s^3 along the path: thrown towards the "
                                   "camera, still in a hand, or a very light ball?", NOT_FREE)
    noise = max(_fit(t, xy)[2], MIN_NOISE_M)
    top = int(rows[xy[:, 1].argmax()])
    near = rows[xy[:, 1] >= trial.xy[top, 1] - BAND * noise]
    a, b = next((a, b) for a, b in trial.runs if a <= top < b)
    if near[0] <= max(a, first) or near[-1] >= min(b, stop) - 1:
        return Flight(first, stop, "the ball was not measured on both sides of its highest point", NO_TOP)
    x, y = trial.xy[near, 0] - trial.xy[top, 0], trial.xy[top - 1:top + 2, 0]
    v = np.polyfit(t - trial.t[top], xy, 2)[1]
    return Flight(first, stop, None, None, top, float(max(abs(x).max(), abs(np.diff(y)).max() / 2)),
                  float(max(abs(trial.t[near] - trial.t[top]).max(), step / 2)), tuple(v.tolist()))


def _step(trial: Trial, rows, middle=np.median) -> float:
    """The normal interval between two pictures in this part of the log."""
    steps = np.diff(trial.t[rows])[np.diff(rows) == 1]
    return float(middle(steps)) if len(steps) else trial.frame_s


def time_dots(trial: Trial, first: int, stop: int) -> tuple[float, tuple[int, ...]]:
    """(step in s, rows): the measurements nearest to equal steps of the original time. A step without one, in a gap, is
    left out: nothing is filled in. The step is 0.1 s if a whole number of pictures fits into it, or at least 5, else
    0.2 s. So a dot is never more than a tenth of a step beside its time, and the distances show the speed."""
    rows = first + np.flatnonzero(~np.isnan(trial.xy[first:stop, 0]))
    frame_s = _step(trial, rows, np.mean)                             # the median of uneven steps is not the rate
    n = 0.1 / frame_s
    step = 0.1 if abs(n - round(n)) < 0.05 or n >= 4.95 else 0.2
    due = np.arange(trial.t[first], trial.t[stop - 1] + frame_s / 2, step)
    near = rows[abs(trial.t[rows][None] - due[:, None]).argmin(axis=1)]
    unbroken = np.any([(trial.t[a] <= due) & (due <= trial.t[b - 1]) for a, b in trial.runs], axis=0)
    return step, tuple(near[unbroken | (abs(trial.t[near] - due) <= frame_s / 2)].tolist())
