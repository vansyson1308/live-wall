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
3. Kinks. The window must not reach across a release, bounce or landing.
   (a) Growth. Starting from the newest `window` samples (the anchor: a quadratic, the previous
   estimator) the window grows one older sample at a time, up to m*, while the added sample agrees
   with the backward extrapolation of the cubic fitted to the newer samples (5 SD) and the cubic
   velocity of the grown window agrees with the anchor velocity (4 SD of their difference). Both use
   the measured noise. The levels are judgement calls, not derived: well beyond Gaussian noise (about
   2 x m* tests per frame) while allowing for the heavier-than-Gaussian tails of tracker errors. On
   the bench (S1) they stop the growth early in 2.6% of the scored pendulum frames and 0.7% of the
   incline frames. A jump in velocity (a throw, a bounce) fails at the first sample before it.
   (b) Placing a stop. A jump in acceleration bends the path only by a/2 (k h)^2 at the k-th sample
   before it, so the tests fire some samples late. When the growth stops early, the kink is placed
   by two-phase least squares: for each cut c from the stop point down to the anchor, a quadratic on
   the newest c samples plus a quadratic on the older ones up to `window` samples past the stop
   point; the cut with the smallest total residual is kept (the change-point estimate).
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
   of the quadratic ~ (n h)^4 against the extra variance of the cubic ~ sigma^2 / (h^2 n^3)). So for
   the first n_c samples after a release the quadratic is used, exact for free flight.

Inputs. A sample with a non-finite time or position, or a time not after the previous sample, is
ignored (None for that push, nothing stored); a gap, or the clock jumping back, by more than
`max_gap_s` restarts the window. The noise estimate only ever holds finite residuals.

Limits. For the first `window` samples after a kink the anchor itself spans it, as with the previous
estimator. The onset test needs at least 3 samples before the window (none right after a gap). A
very gentle onset is placed less precisely: at a = 1.5 m/s^2, 12-16 samples after the start, the
worst 5% of the windows still hold 5-8 samples from before it. Their bend is below the noise: the
error stays below the 9-sample quadratic's (unit-tested from the 9th to the 30th sample after
releases with a = 1.5, 3.3 and 9.8 m/s^2 and after a throw).
Walk mode (floor.WalkEstimator, 30 fps, ~17 mm noise) uses the same constants: m* is then about 21
samples (0.7 s; the reference family's own optimum at that noise and rate is 21 too), the
walker's speed changes are 0.8 s raised-cosine ramps, smooth on that scale, and a unit test checks
that the error stays below the 9-sample quadratic's there. The constants were not derived for gait.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy.signal import savgol_filter

# Cubic span for the reference pendulum family at the wall camera's noise and frame rate
# (docstring, point 2).
CUBIC_REF_SAMPLES, CUBIC_REF_SIGMA_M, CUBIC_REF_DT_S = 21, 1.05e-3, 1 / 60
# Shortest window on which the cubic beats the quadratic for that family (docstring, point 4).
CUBIC_MIN_REF_SAMPLES = 14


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


def extrapolation_residual(t, x) -> np.ndarray:
    """Residual of x[3] against the quadratic through the three samples before it, divided by its
    SD in units of the noise SD (white noise of SD s gives residuals of SD s, for any spacing).
    t: (4,), x: (4, d) -> (d,)."""
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    nodes, tq = t[:3], t[3]
    lag = np.array([np.prod([(tq - nodes[j]) / (nodes[i] - nodes[j]) for j in range(3) if j != i])
                    for i in range(3)])
    return (x[3] - lag @ x[:3]) / np.sqrt(1.0 + lag @ lag)


def robust_sigma(residuals) -> float | None:
    """Noise SD from noise-scaled residuals: RMS after dropping values beyond 4 robust SDs (kinks).
    Non-finite values are ignored. None with fewer than 6 finite residuals."""
    r = np.asarray(residuals, float).ravel()
    r = r[np.isfinite(r)]
    if r.size < 6:
        return None
    s_mad = 1.4826 * float(np.median(np.abs(r)))
    keep = np.abs(r) <= 4.0 * s_mad
    if not keep.any():
        return s_mad
    return float(np.sqrt(np.mean(r[keep] ** 2)))


def _finite_or(x, default: float) -> float:
    x = float(x)
    return x if np.isfinite(x) else default


def cubic_span(sigma: float, dt: float, lo: int = 13, hi: int = 41) -> int:
    """Noise-aware cubic window in samples (module docstring, point 2), clamped to [lo, hi].
    A non-finite sigma or dt falls back to the reference value."""
    sigma, dt = _finite_or(sigma, CUBIC_REF_SIGMA_M), _finite_or(dt, CUBIC_REF_DT_S)
    m = CUBIC_REF_SAMPLES * (max(sigma, 1e-9) / CUBIC_REF_SIGMA_M) ** (2 / 9) \
        * (max(dt, 1e-6) / CUBIC_REF_DT_S) ** (-8 / 9)
    return int(np.clip(round(m), lo, hi))


def cubic_min_span(sigma: float, dt: float) -> int:
    """Shortest window (samples) on which the cubic may be chosen over the quadratic (point 4).
    A non-finite sigma or dt falls back to the reference value."""
    sigma, dt = _finite_or(sigma, CUBIC_REF_SIGMA_M), _finite_or(dt, CUBIC_REF_DT_S)
    m = CUBIC_MIN_REF_SAMPLES * (max(sigma, 1e-9) / CUBIC_REF_SIGMA_M) ** (2 / 7) \
        * (max(dt, 1e-6) / CUBIC_REF_DT_S) ** (-6 / 7)
    return int(round(m))


def polynomial_rss(tau: np.ndarray, x: np.ndarray, order: int) -> float:
    """Residual sum of squares of the least-squares polynomial of `order` through (tau, x), all axes."""
    tau = np.asarray(tau, float)
    s = max(float(np.ptp(tau)), 1e-12)
    A = np.vander((tau - tau[0]) / s, order + 1, increasing=True)
    x = np.asarray(x, float).reshape(len(tau), -1)
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    return float(((x - A @ coef) ** 2).sum())


def onset_fit(tau: np.ndarray, x: np.ndarray, cuts) -> tuple[np.ndarray, np.ndarray]:
    """Fit of an acceleration onset: uniform motion (a line; rest included) up to an onset time, then
    the same line plus a/2 (tau - tau_k)^2, i.e. position and velocity continuous, acceleration
    switched on. tau newest first (tau <= 0); the onset for cut c lies midway between samples c-1
    and c, so the newest c samples are after it. Returns, per cut, the residual sum of squares (all
    axes) and the z of the onset term per axis for unit noise SD (divide by sigma)."""
    tau = np.asarray(tau, float)
    u = tau / max(float(-tau.min()), 1e-12)
    X = np.asarray(x, float).reshape(len(u), -1)
    cuts = np.asarray(cuts, int)
    uk = 0.5 * (u[cuts - 1] + u[cuts])
    hinge = np.clip(u[None, :] - uk[:, None], 0, None) ** 2               # (K, n): after the onset
    D = np.stack([np.ones_like(hinge), np.broadcast_to(u, hinge.shape), hinge], 2)   # (K, n, 3)
    Dt = D.transpose(0, 2, 1)
    Gi = np.linalg.inv(Dt @ D)
    B = Gi @ (Dt @ X)                                                    # (K, 3, d) coefficients
    rss = ((X[None] - D @ B) ** 2).sum((1, 2))
    return rss, B[:, 2, :] / np.sqrt(Gi[:, 2, 2])[:, None]


def cubic_term_z2(tau: np.ndarray, x: np.ndarray, sigma: float) -> np.ndarray:
    """Squared z of the cubic term of a cubic fit (its orthonormal coefficient / noise SD), per axis.
    On the same samples, v_cubic = v_quad + that coefficient x a known constant, so the cubic has the
    lower risk exactly when the cubic term's squared size exceeds its noise variance: z^2 - 1 > 1."""
    s = max(float(-np.min(tau)), 1e-12)
    q, _ = np.linalg.qr(np.vander(np.asarray(tau, float) / s, 4, increasing=True))
    return (q[:, 3] @ np.asarray(x, float).reshape(len(tau), -1)) ** 2 / max(sigma, 1e-12) ** 2


def endpoint_slope_weights(tau: np.ndarray, order: int) -> np.ndarray:
    """Weights w with w @ x = derivative at tau = 0 of the least-squares polynomial of `order`
    through (tau, x). tau <= 0, any spacing."""
    s = max(float(-np.min(tau)), 1e-12)
    A = np.vander(np.asarray(tau, float) / s, order + 1, increasing=True)
    return np.linalg.solve(A.T @ A, A.T)[1] / s                # normal equations: tau/s in [-1, 0]


class LiveKinematics:
    """Causal displayed velocity (see the module docstring). push(t, xy) -> velocity | None.

    Returns None until `window` samples have arrived since the last gap (a gap = more than
    `max_gap_s` between samples, or the clock jumping back by more than that). After a gap nothing
    from before it is used for the velocity; only the noise estimate, a property of the camera, is
    kept. A sample with a non-finite time or position, or a time not after the previous sample, is
    invalid: that push returns None and the sample is not stored. `reason` says why the last push
    returned None (None after a value). `reset()` forgets everything. `last_window` / `last_order`
    tell which fit produced the last value (diagnostics, tests)."""

    def __init__(self, window: int = 9, max_gap_s: float = 0.05, max_window: int = 41,
                 gamma: float = 4.0, gamma_sample: float = 5.0, noise_history: int = 150):
        self.window = max(5, int(window))          # anchor = samples needed before showing anything
        self.max_gap_s = max_gap_s
        self.max_window = max(int(max_window), self.window)
        self.gamma, self.gamma_sample = gamma, gamma_sample
        self.t: deque = deque(maxlen=self.max_window)
        self.xy: deque = deque(maxlen=self.max_window)
        self._res: deque = deque(maxlen=2 * noise_history)   # noise-scaled residuals (both axes)
        self.last_window, self.last_order = 0, 0
        self.reason: str | None = "no samples yet"

    def reset(self):
        self.t.clear()
        self.xy.clear()
        self._res.clear()
        self.last_window, self.last_order = 0, 0
        self.reason = "no samples yet"

    def sigma(self) -> float | None:
        """Current estimate of the position noise SD (units of xy)."""
        return robust_sigma(self._res)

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
            elif step <= 0:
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
        dt = float(np.median(-np.diff(tt)))
        m_star = min(cubic_span(sig, dt, lo=self.window + 4, hi=self.max_window), self.max_window)
        n = self._valid_window(tt[:m_star], P[:m_star], sig)
        if n < m_star:
            n = self._locate_kink(tt, P, n)
        n = self._onset_cut(tt, P, n, sig)
        tt, P = tt[:n], P[:n]
        if n >= m_star:
            order = np.full(P.shape[1], 3)
        elif n >= cubic_min_span(sig, dt):
            order = np.where(cubic_term_z2(tt, P, sig) > 2.0, 3, 2)
        else:
            order = np.full(P.shape[1], 2)
        self.last_window, self.last_order = n, int(order.max())
        self.reason = None
        v = np.empty(P.shape[1])
        for k in (2, 3):
            if (order == k).any():
                v[order == k] = (endpoint_slope_weights(tt, k) @ P)[order == k]
        return v

    def _locate_kink(self, tt: np.ndarray, P: np.ndarray, n: int) -> int:
        """Growth stopped at n (sample n, 0 = newest, failed a test). Change-point estimate of the kink
        (module docstring, point 3): the cut c in [window, n] minimising the residual of a quadratic
        on the newest c samples plus a quadratic on samples c..n+window-1. Keeps n when there are
        too few samples past the stop point to fit the older side."""
        r = min(len(tt), n + self.window)
        if r - n < 4:
            return n
        rss = [polynomial_rss(tt[:c], P[:c], 2) + polynomial_rss(tt[c:r], P[c:r], 2)
               for c in range(self.window, n + 1)]
        return self.window + int(np.argmin(rss))

    def _onset_cut(self, tt: np.ndarray, P: np.ndarray, n: int, sig: float) -> int:
        """Module docstring, point 3(c): if the window plus `window` older samples are explained by an
        acceleration onset (onset term beyond `gamma` SD, and Mallows' Cp no worse than a cubic over
        the same samples), keep only the samples after the onset."""
        r = min(len(tt), n + self.window)
        if r - n < 3 or n < self.window:
            return n
        cuts = np.arange(self.window, n + 1)
        rss, z = onset_fit(tt[:r], P[:r], cuts)
        j = int(np.argmin(rss))
        d = P.shape[1]
        cp_onset = rss[j] / sig ** 2 + 2 * (3 * d + 1)          # 3 coefficients per axis + onset time
        cp_cubic = polynomial_rss(tt[:r], P[:r], 3) / sig ** 2 + 2 * 4 * d
        if np.abs(z[j]).max() / sig > self.gamma and cp_onset <= cp_cubic:
            return int(cuts[j])
        return n

    def _valid_window(self, tt: np.ndarray, P: np.ndarray, sig: float) -> int:
        """Largest m (window <= m <= len) such that every one-sample extension from the anchor
        passed both tests; stops at the first failure, so a kink is never stepped over."""
        nb, a = len(tt), self.window
        if nb <= a:
            return nb
        s = max(-tt[-1], 1e-12)                                           # time scale (conditioning)
        A = np.vander(tt / s, 4, increasing=True)                         # cubic design, newest first
        C = np.cumsum(A[:, :, None] * A[:, None, :], axis=0)              # A^T A over the newest m rows
        ms = np.arange(a, nb + 1)
        G = np.linalg.inv(C[ms - 1])                                      # (k, 4, 4)
        mask = (np.arange(nb)[None, :] < ms[:, None]).astype(float)       # (k, nb)
        W = np.einsum("kij,nj,kn->kin", G, A, mask)                       # cubic coefficients = W @ P
        w1 = W[:, 1, :] / s                                               # endpoint velocity weights
        Aq = A[:a, :3]
        wa = np.zeros(nb)
        wa[:a] = np.linalg.solve(Aq.T @ Aq, Aq.T)[1] / s                  # anchor: quadratic, newest a
        # (b) cubic velocity on m = a+1..nb vs the anchor, in SDs of the difference
        zb = np.abs((w1[1:] - wa) @ P).max(1) / (sig * np.sqrt(((w1[1:] - wa) ** 2).sum(1)))
        # (a) the (m+1)-th newest sample vs the cubic fitted to the newest m, m = a..nb-1,
        # extrapolated one sample back, in SDs of the prediction error
        g = np.einsum("kj,kjn->kn", A[ms[:-1]], W[:-1])                   # prediction weights
        za = np.abs(P[ms[:-1]] - g @ P).max(1) / (sig * np.sqrt(1.0 + (g ** 2).sum(1)))
        bad = np.flatnonzero((za > self.gamma_sample) | (zb > self.gamma))
        return int(nb if bad.size == 0 else a + bad[0])
