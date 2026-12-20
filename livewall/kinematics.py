"""System-side kinematics: what the wall computes live from the tracked positions.

NOT protected — improving the live estimator is part of the work (backlog). Scoring lives in
livewall/metrics/kinematics.py and only sees what this code displays.

`LiveKinematics` is the velocity the wall displays. It is causal: the value shown at frame k uses
samples up to k only. Model: tracked position = smooth motion + white measurement noise, broken by
kinks (releases, bounces, landings). The estimate is a local polynomial fit evaluated at the newest
sample (the hardest point: largest noise and bias), with four data-driven choices:

1. Noise. The position noise SD is measured online from the residual of extrapolating each sample
   from the three before it (third differences when the sampling is regular). Smooth motion adds
   nothing measurable there (jerk x h^3 is ~0.05 mm for a pendulum at 60 fps); kinks are trimmed.
2. Window length. The fit is a cubic: the bias of a fitted endpoint derivative grows like (m h)^2
   for a quadratic and (m h)^3 for a cubic, so at the same bias the cubic can use a much longer span
   and average more noise. Reference motion: classroom pendulums of 1.0-1.5 m released from 20-35
   deg with light damping (0.02-0.1 /s), nonlinear equation of motion, scored where |v| > 0.3 m/s
   as the referee does. This is the family the bench simulates (its scene ranges, not its seeds).
   At the wall camera's noise (60 fps, 1.05 mm = 0.23 px at 215 px/m) the previous 9-sample
   quadratic has an RMS bias of 1.7% of the speed and noise 3.3%; a cubic over 21 samples has about
   the same bias (1.6%) and 30% less noise (2.3%). 21 samples minimise noise + bias for that family
   (20-21 are within 1% of the best RMS; a single 1.0-1.25 m, 27 deg pendulum would give 20). In
   general m* = 21 (sigma / 1.05 mm)^(2/9) (h / (1/60 s))^(-8/9) (noise ~ sigma^2 / (h^2 m^3),
   bias^2 ~ (m h)^6); checked against the numerical optimum of the family for 0.5-4.2 mm (within one
   sample). It follows the measured noise and frame rate.
   Curvature. 21 samples suit the family's curvature only. Faster or more curved motion (a 60-90 deg
   swing, a pendulum shorter than 1 m, a 1 Hz oscillation) has more bias at the same span; with a
   fixed 21 it was 12-35% worse than the 9-sample quadratic (PR #14 review). The cubic's endpoint
   bias scales with the fourth derivative, so m* ~ F4^(-2/9) for a fourth-derivative scale F4, and
   the quadratic's with the third (point 4: n_c ~ F3^(-2/7)). Both are measured online. Every push, the
   third derivative of the least-squares cubic over the unadapted span, with the measured noise's
   share of its square removed. F3 = root of the smaller of two medians of that: over the last 150
   pushes (a swing's cycle) and over the last span's worth (so that motion that has just become
   gentler, a ball released mid-swing, is followed within a span). F4 = F3^1.5 / V^0.5, with V the
   root of the median squared displayed speed, exact for a sinusoid (x''' ~ A w^3, x'''' ~ A w^4,
   v ~ A w); a fourth derivative measured directly is too noisy. m* and n_c are multiplied by
   (F4 / 32.7 m/s^4)^(-2/9) and (F3 / 11.0 m/s^3)^(-2/7) when that shortens them (see Limits); 32.7
   and 11.0 are the medians over 200 members of the family (fixed seed, 4 s clips; bootstrap SD 1.0
   and 0.2; 3 s or 6 s clips give 29.9-32.2 and 10.4-10.6) measured this way. For eight pendulums in
   and out of the family (0.25-1.5 m, 20-60 deg) the numerically best m* and n_c are within about
   one sample of these laws (unit-tested on four, over the pushes from 2 s on), shortening m* to
   13-15 for a 1 m, 60 deg swing or a 0.25-0.5 m pendulum. Until 60 pushes have been measured the
   spans are unadapted.
   The measurement restarts (everything measured so far is dropped) on a gap, on a jump in velocity
   at a kink placed by point 3(b) (the quadratics on either side of the cut disagree on the velocity
   there by more than 4 SD, more than 0.3 m/s and more than half the speed on either side: a throw,
   a catch, a bounce), and after a span's worth of pushes at rest (displayed speed under 0.3 m/s).
   Each starts a new motion, whose curvature the previous one says nothing about. Without the
   restarts a throw after fast swinging (a 0.5 m pendulum from 60 deg, then a 0.5 s gap, or held
   for 0.3-1 s) got spans shortened for the swing: 1.33-1.37 x the 9-sample quadratic's error from
   the flight's 9th sample (PR #14 review, round 3); with them 0.63-0.79 x, and 1.01 x after a
   release mid-swing (no jump in velocity there: the short median follows it; unit-tested, <= 1.1 x).
3. Kinks. The window must not reach across a release, bounce or landing.
   (a) Growth. Starting from the newest `window` samples (the anchor: a quadratic, the previous
   estimator) the window grows one older sample at a time, up to m*, while the added sample agrees
   with the backward extrapolation of the cubic fitted to the newer samples (5 SD) and the cubic
   velocity of the grown window agrees with the anchor velocity (4 SD of their difference). Both use
   the measured noise. The levels are judgement calls, not derived: well beyond Gaussian noise (about
   2 x m* tests per frame) while allowing for the heavier-than-Gaussian tails of tracker errors. On
   the bench (S1) they stop the growth early in 2.5% of the scored pendulum frames and 0.7% of the
   incline frames. A jump in velocity (a throw, a bounce) fails at the first sample before it.
   (b) Placing a stop. A jump in acceleration bends the path only by a/2 (k h)^2 at the k-th sample
   before it, so the tests fire some samples late. When the growth stops early, the kink is placed
   by two-phase least squares: for each cut c from the stop point down to the anchor, a quadratic on
   the newest c samples plus a quadratic on the older ones up to `window` samples past the stop
   point; the cut with the smallest total residual is kept (the change-point estimate). It is kept
   only if this broken model explains those samples at least as well as a smooth one with as many
   coefficients, a quintic (Mallows' Cp: 2 x 3 coefficients per axis plus the cut, against 6 per
   axis). Otherwise the stop came from curvature or noise, not a kink: the window grown so far is
   used if it holds at least n_c samples, else the anchor. Without this guard, on strongly curved
   motion a "kink" was placed 10-20 samples back and fitted with a quadratic, worse than the anchor
   (most of the excess above). A cubic as the smooth model still let many of those through (1 m, 60
   deg swing, before the curvature scaling: 1.18 x the 9-sample quadratic's error, 1.02 with the
   quintic).
   (c) Onsets. A gentle start (a ball let go from rest on an incline, a = 1.5-3.3 m/s^2) does not stop
   the growth at all: over 21 samples a cubic absorbs the bend to about 2 SD, yet it shifts the
   endpoint velocity by a similar 2 SD. A generic test cannot separate this from a pendulum's
   curvature, so the onset is tested with its own model, over the window plus `window` older
   samples: uniform motion (rest included) up to an onset, then the same motion plus constant
   acceleration (position and velocity continuous). If the onset term exceeds 4 SD and the onset
   model explains those samples at least as well as a cubic (Mallows' Cp: 3 coefficients per axis
   plus the onset time against 4 per axis), only the samples after the onset are kept. Curved
   motion fits a cubic better than a switched-on acceleration, so this does not fire on pendulums
   (no window changed in 480 synthetic pendulum swings with Gaussian, Student-t or contaminated
   noise, nor in the bench's S1 pendulum clips). The look-back of `window` samples and the 4 SD
   level are judgement calls.
4. Order. The cubic over m* samples when the window reached m*. On a shorter window the quadratic or
   the cubic, per axis, whichever has the lower estimated risk: on the same samples v_cubic = v_quad +
   (the orthonormal cubic coefficient) x a constant, so the cubic wins when that coefficient's squared
   z exceeds 2 (Mallows' Cp). Below n_c samples the cubic never pays for the reference family (its
   true cubic term is far below the noise there, so choosing it on noise only adds variance) and the
   quadratic is used: n_c = 14 at 1.05 mm and 60 fps (the first window where the cubic's RMS beats
   the quadratic's for the family), n_c = 14 (sigma / 1.05 mm)^(2/7) (h / (1/60 s))^(-6/7) (bias^2
   of the quadratic ~ (n h)^4 against the extra variance of the cubic ~ sigma^2 / (h^2 n^3)), scaled
   with the measured curvature (point 2). So for the first n_c samples after a release the quadratic
   is used, exact for free flight.

Inputs. A sample with a non-finite time or position, or a time not after the previous sample (by
at least MIN_STEP_S = 1 us), is ignored (None for that push, nothing stored); a gap, or the clock
jumping back, by more than `max_gap_s` restarts the window. The noise estimate only ever holds
finite residuals.

Limits. For the first `window` samples after a kink the anchor itself spans it, as with the previous
estimator. The onset test needs at least 3 samples before the window (none right after a gap). A
very gentle onset is placed less precisely: at a = 1.5 m/s^2, 12-16 samples after the start, the
worst 5% of the windows still hold 5-8 samples from before it. Their bend is below the noise: the
error stays below the 9-sample quadratic's (unit-tested from the 9th to the 30th sample after
releases with a = 1.5, 3.3 and 9.8 m/s^2 and after a throw).
Curvature (point 2). The error is not below the 9-sample quadratic's everywhere. For periods under
about 1.5 s the gain is small or nil: m* cannot go below window + 4 = 13 samples, about the optimum
for a 1 s period, and the growth then stops early on many frames (0.25 m and 0.5 m pendulums at 35
deg: 1.02 and 0.99 x its error; 1 Hz, 0.2 m oscillation: 0.96 x; unit test: at most 1.1 x on a 60
deg swing and on that oscillation). The spans only shorten: for gentler motion than the family
the best span is longer (24 for a 1.5 m, 20 deg swing), a gain not taken, a judgement call (a longer
window reaches further back across a kink before the tests can see it). The adaptation starts after
60 measured pushes (about 1.3 s at 60 fps after a start, a gap, a jump in velocity or a rest; on
the bench only the 3 s pendulum clips run that long); until then the unadapted spans and the guard
of point 3(b) apply. It follows motion that becomes gentler within a span, motion that becomes more
curved with the lag of the median over 150 pushes. A restart on smooth motion (a kink placed on a
strongly curved swing, or heavy-tailed noise) delays the adaptation by 60 pushes: 3 in 15,120 pushes
with Gaussian noise and 18 with Student-t (3 dof) noise, over 14 pendulums (0.25-1.5 m, 20-90 deg)
and 1-2 Hz oscillations at the wall camera's noise. Heavier tails give more, a known limit (the
reviewer's sets, PR #14 round 4): with Student-t noise 3.0-37 per 1000 pushes (60 and 120 fps, 1.05
and 3 mm); with 3% outliers 8.3 per 1000 at 60 fps and 48 at 120 fps, the curvature then unavailable
11% and 24% of the time after 2 s. Against no jump restarts the mean error is 0-3% higher at 60 fps
(worst clip 1.16 x) and 3-7% higher at 120 fps (worst 1.57 x). Near rest the speed V is floored at
0.3 m/s (the referee's threshold, a judgement call), which can only lengthen the span towards the
unadapted one.
Frame rate. The span laws are unit-tested at 30 and 60 fps, the rates the spec targets, and the
curvature scaling at 60 fps. At 120 fps the unadapted span is 39 samples, too long for fast swings
until the adaptation starts (push 96, 0.8 s): before that, 2.1-2.3 x the 9-sample quadratic's error
on 0.5-1 m, 90 deg swings; over 3 s up to 1.5 x on 60-90 deg swings of 0.25-1 m (0.3-0.9 x on 15-35
deg). In-family at 120 fps with 2.5-4 mm noise it is 9-23% worse than PR #14's first revision,
2b600d7 (2-5% at 60 fps).
Cost. The design quantities depend on the sample times only and are cached by them, but a hit needs
the whole window's times to repeat: frame times exactly k / fps, as in the bench. Hardware
timestamps (jitter, drift) always miss. On a miss, thread CPU per push on the development machine
with +-1 ms jitter (4000 pushes, one run; runs differ by up to about 30%): in-family pendulum p50
0.46, p95 0.82, p99 1.10, max 1.7 ms; 1 m, 70 deg swing 0.70, 1.19, 1.65, 3.8 ms; kinks every 0.5 s
at 17 mm noise 0.95, 1.58, 1.92, 2.4 ms. The 9-sample quadratic takes about 0.03 ms.
Walk mode (floor.WalkEstimator, 30 fps, ~17 mm noise) uses the same constants: m* is then about 21
samples (0.7 s; the reference family's own optimum at that noise and rate is 21 too), the
walker's speed changes are 0.8 s raised-cosine ramps, smooth on that scale, and a unit test checks
that the error stays below the 9-sample quadratic's there. The constants were not derived for gait.
"""
from __future__ import annotations

import math
from collections import deque
from functools import lru_cache

import numpy as np
from scipy.signal import savgol_filter

# Cubic span for the reference pendulum family at the wall camera's noise and frame rate
# (docstring, point 2).
CUBIC_REF_SAMPLES, CUBIC_REF_SIGMA_M, CUBIC_REF_DT_S = 21, 1.05e-3, 1 / 60
# Shortest window on which the cubic beats the quadratic for that family (docstring, point 4).
CUBIC_MIN_REF_SAMPLES = 14
# The family's curvature scales, as measured online by LiveKinematics.curvature() (docstring,
# point 2): median over the family's members of F3 (m/s^3) and F4 (m/s^4).
CURVATURE_REF_F3, CURVATURE_REF_F4 = 11.0, 32.7
# Below this RMS speed the motion is near rest and has no time scale (docstring, point 2).
CURVATURE_SPEED_FLOOR_MPS = 0.3
# Shortest accepted step between sample times; a shorter one counts as a repeated time (docstring,
# Inputs). Far below any frame period, far above the 1 ps to which design keys round the times.
MIN_STEP_S = 1e-6


def velocity(t: np.ndarray, xy: np.ndarray, window: int = 9, poly: int = 2, max_gap: float = 1.6) -> np.ndarray:
    """Offline Savitzky–Golay derivative, separately on each run of samples without gaps (a gap =
    spacing > max_gap x median spacing). Runs shorter than the window get NaN."""
    t = np.asarray(t, float)
    xy = np.asarray(xy, float)
    out = np.full_like(xy, np.nan)
    if len(t) < poly + 2:
        return out
    dt = float(np.median(np.diff(t)))
    cuts = np.where(np.diff(t) > max_gap * dt)[0] + 1
    for seg in np.split(np.arange(len(t)), cuts):
        w = min(window, len(seg) - (1 - len(seg) % 2))
        if w >= poly + 2 and w >= 5:
            out[seg] = savgol_filter(xy[seg], w, poly, deriv=1, delta=dt, axis=0)
    return out


def _key(tau) -> bytes:
    """Cache key of a set of sample times: rounded to 1 ps, far below any frame-time precision.
    Every design quantity below (it depends on the times, not on the positions) is computed from
    these rounded times, so a result never depends on what is in the cache."""
    return np.asarray(tau, float).round(12).tobytes()


def _times(key: bytes) -> np.ndarray:
    return np.frombuffer(key, float)


def _frozen(*arrays):
    for a in arrays:
        a.flags.writeable = False
    return arrays if len(arrays) > 1 else arrays[0]


def _median(a) -> float:
    """np.median of a 1-D array, via a partial sort (same value, less overhead)."""
    a = np.asarray(a, float).ravel()
    k = a.size // 2
    if a.size % 2:
        return float(np.partition(a, k)[k])
    p = np.partition(a, [k - 1, k])
    return float((p[k - 1] + p[k]) / 2)


@lru_cache(maxsize=256)
def _lagrange_weights(key: bytes) -> np.ndarray:
    t0, t1, t2, tq = _times(key).tolist()
    try:
        l0 = (tq - t1) * (tq - t2) / ((t0 - t1) * (t0 - t2))
        l1 = (tq - t0) * (tq - t2) / ((t1 - t0) * (t1 - t2))
        l2 = (tq - t0) * (tq - t1) / ((t2 - t0) * (t2 - t1))
    except ZeroDivisionError:                                 # a repeated node: no residual
        return _frozen(np.full(4, np.nan))
    return _frozen(np.array([-l0, -l1, -l2, 1.0]) / math.sqrt(1.0 + l0 * l0 + l1 * l1 + l2 * l2))


def extrapolation_residual(t, x) -> np.ndarray:
    """Residual of x[3] against the quadratic through the three samples before it, divided by its
    SD in units of the noise SD (white noise of SD s gives residuals of SD s, for any spacing).
    NaN if two of the first three times coincide (to 1 ps). t: (4,), x: (4, d) -> (d,)."""
    t = np.asarray(t, float)
    return _lagrange_weights(_key(t - t[3])) @ np.asarray(x, float)


def robust_sigma(residuals) -> float | None:
    """Noise SD from noise-scaled residuals: RMS after dropping values beyond 4 robust SDs (kinks).
    Non-finite values are ignored. None with fewer than 6 finite residuals."""
    r = np.asarray(residuals, float).ravel()
    r = r[np.isfinite(r)]
    if r.size < 6:
        return None
    s_mad = 1.4826 * _median(np.abs(r))
    keep = np.abs(r) <= 4.0 * s_mad
    if not keep.any():
        return s_mad
    return float(np.sqrt(np.mean(r[keep] ** 2)))


def _finite_or(x, default: float) -> float:
    x = float(x)
    return x if math.isfinite(x) else default


def cubic_span(sigma: float, dt: float, lo: int = 13, hi: int = 41, curvature: float = 1.0) -> int:
    """Noise-aware cubic window in samples (module docstring, point 2), clamped to [lo, hi].
    `curvature` = F4 / CURVATURE_REF_F4 (above 1 it shortens the span). A non-finite input falls
    back to the reference value."""
    sigma, dt = _finite_or(sigma, CUBIC_REF_SIGMA_M), _finite_or(dt, CUBIC_REF_DT_S)
    curvature = max(_finite_or(curvature, 1.0), 1e-9)
    m = CUBIC_REF_SAMPLES * (max(sigma, 1e-9) / CUBIC_REF_SIGMA_M) ** (2 / 9) \
        * (max(dt, 1e-6) / CUBIC_REF_DT_S) ** (-8 / 9) * curvature ** (-2 / 9)
    return min(max(int(round(m)), lo), hi)


def cubic_min_span(sigma: float, dt: float, curvature: float = 1.0) -> int:
    """Shortest window (samples) on which the cubic may be chosen over the quadratic (point 4).
    `curvature` = F3 / CURVATURE_REF_F3 (above 1 it shortens it). A non-finite input falls back to
    the reference value."""
    sigma, dt = _finite_or(sigma, CUBIC_REF_SIGMA_M), _finite_or(dt, CUBIC_REF_DT_S)
    curvature = max(_finite_or(curvature, 1.0), 1e-9)
    m = CUBIC_MIN_REF_SAMPLES * (max(sigma, 1e-9) / CUBIC_REF_SIGMA_M) ** (2 / 7) \
        * (max(dt, 1e-6) / CUBIC_REF_DT_S) ** (-6 / 7) * curvature ** (-2 / 7)
    return int(round(m))


@lru_cache(maxsize=1024)
def _poly_basis(key: bytes, order: int) -> np.ndarray:
    tau = _times(key)
    s = max(float(np.ptp(tau)), 1e-12)
    q, _ = np.linalg.qr(np.vander((tau - tau[0]) / s, order + 1, increasing=True))
    return _frozen(q)


def polynomial_rss(tau: np.ndarray, x: np.ndarray, order: int) -> float:
    """Residual sum of squares of the least-squares polynomial of `order` through (tau, x), all axes."""
    q = _poly_basis(_key(tau), order)
    x = np.asarray(x, float).reshape(len(q), -1)
    r = x - q @ (q.T @ x)
    return float((r * r).sum())


def split_quadratic_rss(tau: np.ndarray, x: np.ndarray, cuts) -> np.ndarray:
    """Per cut c: residual sum of squares (all axes) of the least-squares quadratic through the first
    c samples plus that of the one through the rest; polynomial_rss on each part, for all cuts at
    once."""
    Q, M = _split_design(_key(tau), np.asarray(cuts, int).tobytes())
    X = np.asarray(x, float).reshape(Q.shape[1], -1)[None] * M          # (2K, n, d), rows outside zero
    R = X - Q @ (Q.transpose(0, 2, 1) @ X)
    return (R * R).sum((1, 2)).reshape(2, -1).sum(0)


@lru_cache(maxsize=256)
def _split_design(key: bytes, cuts_key: bytes):
    """Orthonormal quadratic bases of each part of each cut (as _poly_basis: times shifted to the
    part's first sample and scaled by its span), rows outside the part zero; and the row masks."""
    tau = _times(key)
    n = len(tau)
    cuts = np.frombuffer(cuts_key, int)
    first = np.concatenate([np.zeros_like(cuts), cuts])
    last = np.concatenate([cuts, np.full_like(cuts, n)])                # parts [first, last)
    rows = np.arange(n)
    M = ((rows >= first[:, None]) & (rows < last[:, None])).astype(float)[:, :, None]
    t0 = tau[first]
    span = np.maximum(np.abs(tau[last - 1] - t0), 1e-12)
    u = (tau[None, :] - t0[:, None]) / span[:, None]
    q, _ = np.linalg.qr(np.stack([np.ones_like(u), u, u * u], 2) * M)
    return _frozen(q, M)


def onset_fit(tau: np.ndarray, x: np.ndarray, cuts) -> tuple[np.ndarray, np.ndarray]:
    """Fit of an acceleration onset: uniform motion (a line; rest included) up to an onset time, then
    the same line plus a/2 (tau - tau_k)^2, i.e. position and velocity continuous, acceleration
    switched on. tau newest first (tau <= 0); the onset for cut c lies midway between samples c-1
    and c, so the newest c samples are after it. Returns, per cut, the residual sum of squares (all
    axes) and the z of the onset term per axis for unit noise SD (divide by sigma)."""
    return _onset_and_cubic(tau, x, cuts)[:2]


def _onset_and_cubic(tau: np.ndarray, x: np.ndarray, cuts):
    """onset_fit, plus the residual sum of squares of the least-squares cubic through the same
    samples (polynomial_rss(tau, x, 3)), from one design: the line's residual E, then per cut the
    onset term orthogonalised against the line (unit norm, Hn) takes c = Hn E out of it."""
    Q, Hn = _onset_design(_key(tau), np.asarray(cuts, int).tobytes())
    X = np.asarray(x, float).reshape(len(Q), -1)
    E = X - Q[:, :2] @ (Q[:, :2].T @ X)                                  # residual of the line
    c = Hn @ E                                                           # (K, d): z for unit noise
    R = E[None] - Hn[:, :, None] * c[:, None, :]
    Ec = E - Q[:, 2:] @ (Q[:, 2:].T @ E)                                 # residual of the cubic
    return (R * R).sum((1, 2)), c, float((Ec * Ec).sum())


@lru_cache(maxsize=256)
def _onset_design(key: bytes, cuts_key: bytes):
    u = _times(key)
    u = u / max(float(-u.min()), 1e-12)
    cuts = np.frombuffer(cuts_key, int)
    uk = 0.5 * (u[cuts - 1] + u[cuts])
    hinge = np.clip(u[None, :] - uk[:, None], 0, None) ** 2               # (K, n): after the onset
    Q, _ = np.linalg.qr(np.vander(u, 4, increasing=True))                 # 1, u: the line; + u^2, u^3
    h = hinge - (hinge @ Q[:, :2]) @ Q[:, :2].T
    return _frozen(Q, h / np.maximum(np.sqrt((h * h).sum(1)), 1e-300)[:, None])


def cubic_term_z2(tau: np.ndarray, x: np.ndarray, sigma: float) -> np.ndarray:
    """Squared z of the cubic term of a cubic fit (its orthonormal coefficient / noise SD), per axis.
    On the same samples, v_cubic = v_quad + that coefficient x a known constant, so the cubic has the
    lower risk exactly when the cubic term's squared size exceeds its noise variance: z^2 - 1 > 1."""
    q3 = _cubic_term_basis(_key(tau))
    return (q3 @ np.asarray(x, float).reshape(len(q3), -1)) ** 2 / max(sigma, 1e-12) ** 2


@lru_cache(maxsize=256)
def _cubic_term_basis(key: bytes) -> np.ndarray:
    tau = _times(key)
    s = max(float(-np.min(tau)), 1e-12)
    q, _ = np.linalg.qr(np.vander(tau / s, 4, increasing=True))
    return _frozen(np.ascontiguousarray(q[:, 3]))


def endpoint_slope_weights(tau: np.ndarray, order: int) -> np.ndarray:
    """Weights w with w @ x = derivative at tau = 0 of the least-squares polynomial of `order`
    through (tau, x). tau <= 0, any spacing."""
    return _fit_weights(_key(tau), order, 1)


@lru_cache(maxsize=512)
def _fit_weights(key: bytes, order: int, deriv: int) -> np.ndarray:
    """Weights of the deriv-th derivative at tau = 0 of the least-squares polynomial of `order`."""
    S, s = _fit_solution(key, order)
    return _frozen(S[deriv] * math.factorial(deriv) / s ** deriv)


@lru_cache(maxsize=256)
def _fit_solution(key: bytes, order: int):
    """Least-squares polynomial coefficients = S @ x in the scaled time tau / s (s = -min tau);
    shared by every derivative of the same fit (the velocity shown and the curvature measurement
    often use the same samples)."""
    tau = _times(key)
    s = max(float(-np.min(tau)), 1e-12)
    A = np.vander(tau / s, order + 1, increasing=True)
    return np.linalg.solve(A.T @ A, A.T), s                    # normal equations: tau/s in [-1, 0]


def third_derivative_weights(tau: np.ndarray) -> np.ndarray:
    """Weights w with w @ x = third derivative of the least-squares cubic through (tau, x)."""
    return _fit_weights(_key(tau), 3, 3)


class LiveKinematics:
    """Causal displayed velocity (see the module docstring). push(t, xy) -> velocity | None.

    Returns None until `window` samples have arrived since the last gap (a gap = more than
    `max_gap_s` between samples, or the clock jumping back by more than that). After a gap nothing
    from before it is used for the velocity; only the noise estimate, a property of the camera, is
    kept. A sample with a non-finite time or position, or a time not after the previous sample (by
    at least MIN_STEP_S), is invalid: that push returns None and the sample is not stored. `reason`
    says why the last push returned None (None after a value). `reset()` forgets everything.
    `last_window` / `last_order` tell which fit produced the last value (diagnostics, tests)."""

    def __init__(self, window: int = 9, max_gap_s: float = 0.05, max_window: int = 41,
                 gamma: float = 4.0, gamma_sample: float = 5.0, noise_history: int = 150):
        self.window = max(5, int(window))          # anchor = samples needed before showing anything
        self.max_gap_s = max_gap_s
        self.max_window = max(int(max_window), self.window)
        self.gamma, self.gamma_sample = gamma, gamma_sample
        self.t: deque = deque(maxlen=self.max_window)
        self.xy: deque = deque(maxlen=self.max_window)
        self._res: deque = deque(maxlen=2 * noise_history)   # noise-scaled residuals (both axes)
        self._d3: deque = deque(maxlen=noise_history)         # squared 3rd derivative, noise removed
        self._v2: deque = deque(maxlen=noise_history)         # squared speed shown
        self._still = 0                                         # pushes in a row near rest
        self._span_ref = CUBIC_REF_SAMPLES                      # span the curvature is measured on
        self.last_window, self.last_order, self.last_span = 0, 0, 0
        self.reason: str | None = "no samples yet"

    def reset(self):
        self.t.clear()
        self.xy.clear()
        self._res.clear()
        self._restart_curvature()
        self.last_window, self.last_order, self.last_span = 0, 0, 0
        self.reason = "no samples yet"

    def _restart_curvature(self):
        """Forget the curvature measured so far (module docstring, point 2): a gap, a jump in
        velocity or a rest starts a new motion."""
        self._d3.clear()
        self._v2.clear()
        self._still = 0

    def sigma(self) -> float | None:
        """Current estimate of the position noise SD (units of xy)."""
        return robust_sigma(self._res)

    def curvature(self) -> tuple[float, float] | None:
        """Online curvature scales of the motion (module docstring, point 2): F3 = root of the median
        squared third-derivative estimate (noise removed), the smaller of that over the last pushes
        (up to `noise_history`) and over the last span's worth of them, and F4 = F3^1.5 / V^0.5,
        V = root of the median squared speed shown (at least CURVATURE_SPEED_FLOOR_MPS). None until
        60 pushes have been measured since the last restart (gap, jump in velocity, rest)."""
        if len(self._d3) < 60:
            return None
        d3 = np.fromiter(self._d3, float, len(self._d3))
        f3 = math.sqrt(max(min(_median(d3), _median(d3[-self._span_ref:])), 0.0))
        v = max(float(np.sqrt(_median(self._v2))), CURVATURE_SPEED_FLOOR_MPS)
        return f3, f3 ** 1.5 / v ** 0.5

    def push(self, t: float, xy_m) -> np.ndarray | None:
        self.last_window, self.last_order = 0, 0
        t = float(t)
        p = np.asarray(xy_m, float).ravel()
        if not (np.isfinite(t) and np.isfinite(p).all()) or (self.xy and p.shape != self.xy[-1].shape):
            self.reason = "invalid sample (non-finite time or position, or wrong size): ignored"
            return None
        if self.t:
            step = t - self.t[-1]
            if abs(step) > self.max_gap_s:                  # a gap, or the clock jumped back: restart
                self.t.clear()
                self.xy.clear()
                self._restart_curvature()
            elif step < MIN_STEP_S:
                self.reason = "time not after the previous sample: sample ignored"
                return None
        self.t.append(t)
        self.xy.append(p)
        if len(self.t) >= 4:
            r = extrapolation_residual(list(self.t)[-4:], list(self.xy)[-4:])
            self._res.extend(r[np.isfinite(r)])
        if len(self.t) < self.window:
            self.reason = f"{len(self.t)} of {self.window} samples since the last gap"
            return None
        s = self.sigma()
        sig = max(s if s is not None and np.isfinite(s) else 0.0, 1e-12)
        tt = np.array(self.t)[::-1] - self.t[-1]           # newest first, tau <= 0
        P = np.array(self.xy)[::-1]
        dt = _median(-np.diff(tt))
        lo, hi = self.window + 4, self.max_window
        m_ref = cubic_span(sig, dt, lo=lo, hi=hi)              # span the curvature is measured on
        self._span_ref = m_ref
        c = self.curvature()
        k3, k4 = (1.0, 1.0) if c is None else (max(1.0, c[0] / CURVATURE_REF_F3),
                                               max(1.0, c[1] / CURVATURE_REF_F4))
        m_star = cubic_span(sig, dt, lo=lo, hi=hi, curvature=k4)
        n_c = cubic_min_span(sig, dt, curvature=k3)
        n = self._valid_window(tt[:m_star], P[:m_star], sig)
        if n < m_star:                                          # early stop (point 3b)
            cut = self._locate_kink(tt, P, n, sig)
            if cut is not None and self._velocity_jump(tt, P, cut, min(len(tt), n + self.window), sig):
                self._restart_curvature()                       # a throw, catch or bounce (point 2)
                m_star, n_c = m_ref, cubic_min_span(sig, dt)
            n = cut if cut is not None else (n if n >= n_c else self.window)
        n = self._onset_cut(tt, P, n, sig)
        T, Q = tt[:n], P[:n]
        if n >= m_star:
            order = np.full(Q.shape[1], 3)
        elif n >= n_c:
            order = np.where(cubic_term_z2(T, Q, sig) > 2.0, 3, 2)
        else:
            order = np.full(Q.shape[1], 2)
        self.last_window, self.last_order, self.last_span = n, int(order.max()), m_star
        self.reason = None
        v = np.empty(Q.shape[1])
        for k in (2, 3):
            if (order == k).any():
                v[order == k] = (endpoint_slope_weights(T, k) @ Q)[order == k]
        if len(tt) >= m_ref:                                    # curvature measurement (point 2)
            w3 = third_derivative_weights(tt[:m_ref])
            d3 = w3 @ P[:m_ref]
            self._d3.append(float(d3 @ d3 - len(d3) * sig ** 2 * (w3 @ w3)))
            self._v2.append(float(v @ v))
        self._still = self._still + 1 if float(v @ v) < CURVATURE_SPEED_FLOOR_MPS ** 2 else 0
        if self._still >= m_ref:                                # at rest over a whole span (point 2)
            self._restart_curvature()
        return v

    def _locate_kink(self, tt: np.ndarray, P: np.ndarray, n: int, sig: float) -> int | None:
        """Growth stopped at n (sample n, 0 = newest, failed a test). Module docstring, point 3(b):
        change-point estimate of a kink, the cut c in [window, n] minimising the residual of a
        quadratic on the newest c samples plus a quadratic on samples c..n+window-1. The cut is
        returned only if that broken model beats a smooth one with as many coefficients (a quintic
        over the same samples) by Mallows' Cp; None when it does not (the stop came from curvature
        or noise, not a kink) or when there are too few samples past the stop point."""
        r = min(len(tt), n + self.window)
        if r - n < 4:
            return None
        rss = split_quadratic_rss(tt[:r], P[:r], np.arange(self.window, n + 1))
        j = int(np.argmin(rss))
        d = P.shape[1]
        cp_kink = rss[j] / sig ** 2 + 2 * (6 * d + 1)            # 2 x 3 coefficients per axis + cut
        cp_smooth = polynomial_rss(tt[:r], P[:r], 5) / sig ** 2 + 2 * 6 * d
        return self.window + j if cp_kink <= cp_smooth else None

    def _velocity_jump(self, tt: np.ndarray, P: np.ndarray, c: int, r: int, sig: float) -> bool:
        """Module docstring, point 2: the two quadratics of a located kink (the newest c samples, and
        samples c..r-1) disagree on the velocity at the kink by more than `gamma` SD, by more than
        0.3 m/s and by more than half the speed on either side: a jump in velocity (a throw, a
        catch, a bounce), not a bend."""
        tk = 0.5 * (tt[c - 1] + tt[c])
        w_new = -endpoint_slope_weights(tk - tt[:c], 2)        # slope at tk, fitted on the newer side
        w_old = endpoint_slope_weights(tt[c:r] - tk, 2)
        v_new, v_old = w_new @ P[:c], w_old @ P[c:r]
        dv = v_new - v_old
        return bool(np.abs(dv).max() > self.gamma * sig * np.sqrt(w_new @ w_new + w_old @ w_old)
                    and dv @ dv > max(CURVATURE_SPEED_FLOOR_MPS ** 2,
                                      0.25 * max(v_new @ v_new, v_old @ v_old)))

    def _onset_cut(self, tt: np.ndarray, P: np.ndarray, n: int, sig: float) -> int:
        """Module docstring, point 3(c): if the window plus `window` older samples are explained by an
        acceleration onset (onset term beyond `gamma` SD, and Mallows' Cp no worse than a cubic over
        the same samples), keep only the samples after the onset."""
        r = min(len(tt), n + self.window)
        if r - n < 3 or n < self.window:
            return n
        cuts = np.arange(self.window, n + 1)
        rss, z, rss_cubic = _onset_and_cubic(tt[:r], P[:r], cuts)
        j = int(np.argmin(rss))
        d = P.shape[1]
        if np.abs(z[j]).max() / sig <= self.gamma:
            return n
        cp_onset = rss[j] / sig ** 2 + 2 * (3 * d + 1)          # 3 coefficients per axis + onset time
        cp_cubic = rss_cubic / sig ** 2 + 2 * 4 * d
        return int(cuts[j]) if cp_onset <= cp_cubic else n

    def _valid_window(self, tt: np.ndarray, P: np.ndarray, sig: float) -> int:
        """Largest m (window <= m <= len) such that every one-sample extension from the anchor
        passed both tests; stops at the first failure, so a kink is never stepped over."""
        nb, a = len(tt), self.window
        if nb <= a:
            return nb
        db, nrm_b, g, nrm_a = _growth_design(_key(tt), a)
        zb = np.abs(db @ P).max(1) / (sig * nrm_b)
        za = np.abs(P[a:nb] - g @ P).max(1) / (sig * nrm_a)
        bad = np.flatnonzero((za > self.gamma_sample) | (zb > self.gamma))
        return int(nb if bad.size == 0 else a + bad[0])



@lru_cache(maxsize=256)
def _growth_design(key: bytes, a: int):
    """Design part of the growth tests (LiveKinematics._valid_window) for sample times tt (newest
    first) and anchor a: weights of test (b) (cubic velocity on m = a+1..nb minus the anchor's) and
    of test (a) (sample m+1 predicted by the cubic on the newest m, m = a..nb-1), with the norms
    that turn them into SDs."""
    tt = _times(key)
    nb = len(tt)
    s = max(-tt[-1], 1e-12)                                           # time scale (conditioning)
    A = np.vander(tt / s, 4, increasing=True)                         # cubic design, newest first
    C = np.cumsum(A[:, :, None] * A[:, None, :], axis=0)              # A^T A over the newest m rows
    ms = np.arange(a, nb + 1)
    G = np.linalg.inv(C[ms - 1])                                      # (k, 4, 4)
    mask = (np.arange(nb)[None, :] < ms[:, None]).astype(float)       # (k, nb)
    W = (G @ A.T) * mask[:, None, :]                                  # cubic coefficients = W @ P
    w1 = W[:, 1, :] / s                                               # endpoint velocity weights
    Aq = A[:a, :3]
    wa = np.zeros(nb)
    wa[:a] = np.linalg.solve(Aq.T @ Aq, Aq.T)[1] / s                  # anchor: quadratic, newest a
    db = w1[1:] - wa                                                  # (b): cubic on m minus anchor
    g = (A[ms[:-1], None, :] @ W[:-1])[:, 0, :]                       # (a): prediction weights
    return _frozen(db, np.sqrt((db ** 2).sum(1)), g, np.sqrt(1.0 + (g ** 2).sum(1)))
