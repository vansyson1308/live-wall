"""System-side kinematics: what the wall computes live from the tracked positions.

NOT protected — improving the live estimator is part of the work (backlog). Scoring lives in
livewall/metrics/kinematics.py and only sees what this code displays.

`LiveKinematics` is the velocity the wall displays. It is causal: the value shown at frame k uses
samples up to k only. Model: tracked position = smooth motion + white measurement noise. The
estimate is a local polynomial fit evaluated at the newest sample (the hardest point: largest noise
and bias), with four data-driven choices:

1. Noise. The position noise SD is measured online from the residual of extrapolating each sample
   from the three before it (third differences when the sampling is regular). Smooth motion adds
   nothing measurable there (jerk x h^3 is ~0.05 mm for a pendulum at 60 fps); kinks are trimmed.
2. Window length. The fit is a cubic: the bias of a fitted endpoint derivative grows like (m h)^2
   for a quadratic and (m h)^3 for a cubic, so at the same bias the cubic can use a much longer span
   and average more noise. For the reference classroom pendulum (analytic, 1.0-1.25 m, 27 deg,
   scored where |v| > 0.3 m/s as the referee does) the previous 9-sample quadratic has an RMS bias of
   2.0% of the speed and noise 0.042 m/s at 1.05 mm; a cubic over 21 samples has about the same bias
   (2.2%) and 30% less noise (0.029 m/s). About 21 samples minimise noise + bias for that pendulum at
   the wall camera's noise (60 fps, 1.05 mm = 0.23 px at 215 px/m; the optimum is flat: 19-22 samples
   are within 1% of the best RMS); in general
   m* = 21 (sigma / 1.05 mm)^(2/9) (h / (1/60 s))^(-8/9) (noise ~ sigma^2 / (h^2 m^3),
   bias^2 ~ (m h)^6), so it follows the measured noise and frame rate.
3. Kinks. Before the cubic may use m* samples, the window must be free of a release, bounce or
   landing. Starting from the newest `window` samples (the anchor: a quadratic, the previous
   estimator) the window grows one older sample at a time while (a) the added sample agrees with the
   backward extrapolation of the cubic fitted to the newer samples (5 SD: single tracker errors have
   heavier tails than a Gaussian) and (b) the cubic velocity of the grown window agrees with the
   anchor velocity (4 SD of their difference). Both use the measured noise.
   A jump in velocity (a throw) fails test (a) at the first sample before it. A jump in acceleration
   (a ball let go from rest) bends the path only by a/2 (k h)^2 at the k-th sample before it, so the
   tests fire 2-3 samples too late and those samples, at the old end of the window where they weigh
   most, would bias the velocity. So when the growth stops early, the kink is placed by two-phase
   least squares: for each cut c from the stop point down to the anchor, a quadratic on the newest c
   samples plus a quadratic on the older ones up to `window` samples past the stop point; the cut
   with the smallest total residual is kept (the change-point estimate). With no kink the cut lands
   anywhere and only costs samples; on the bench (S1) noise or strong curvature stops the growth
   early in 2.6% of the scored pendulum frames and 0.7% of the incline frames.
4. Order. The cubic over m* samples when the window reached m*. On a shorter window the quadratic or
   the cubic, per axis, whichever has the lower estimated risk: on the same samples v_cubic = v_quad +
   (the orthonormal cubic coefficient) x a constant, so the cubic wins when that coefficient's squared
   z exceeds 2 (Mallows' Cp). Below n_c samples the cubic never pays for the reference pendulum
   (its true cubic term is far below the noise there, so choosing it on noise only adds variance) and
   the quadratic is used: n_c = 14 at 1.05 mm and 60 fps, n_c = 14 (sigma / 1.05 mm)^(2/7)
   (h / (1/60 s))^(-6/7) (bias^2 of the quadratic ~ (n h)^4 against the extra variance of the cubic
   ~ sigma^2 / (h^2 n^3)), from the same reference as m*. So for the first n_c samples after a
   release the quadratic is used, exact for free flight.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy.signal import savgol_filter

# Cubic span for the reference pendulum at the wall camera's noise and frame rate (module docstring).
CUBIC_REF_SAMPLES, CUBIC_REF_SIGMA_M, CUBIC_REF_DT_S = 21, 1.05e-3, 1 / 60
# Shortest window on which the cubic can beat the quadratic for that pendulum (point 4).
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
    None with fewer than 6 residuals."""
    r = np.asarray(residuals, float).ravel()
    if r.size < 6:
        return None
    s_mad = 1.4826 * float(np.median(np.abs(r)))
    keep = np.abs(r) <= 4.0 * s_mad
    if not keep.any():
        return s_mad
    return float(np.sqrt(np.mean(r[keep] ** 2)))


def cubic_span(sigma: float, dt: float, lo: int = 13, hi: int = 41) -> int:
    """Noise-aware cubic window in samples (module docstring, point 2), clamped to [lo, hi]."""
    m = CUBIC_REF_SAMPLES * (max(sigma, 1e-9) / CUBIC_REF_SIGMA_M) ** (2 / 9) \
        * (max(dt, 1e-6) / CUBIC_REF_DT_S) ** (-8 / 9)
    return int(np.clip(round(m), lo, hi))


def cubic_min_span(sigma: float, dt: float) -> int:
    """Shortest window (samples) on which the cubic may be chosen over the quadratic (point 4)."""
    m = CUBIC_MIN_REF_SAMPLES * (max(sigma, 1e-9) / CUBIC_REF_SIGMA_M) ** (2 / 7) \
        * (max(dt, 1e-6) / CUBIC_REF_DT_S) ** (-6 / 7)
    return int(round(m))


def quadratic_rss(tau: np.ndarray, x: np.ndarray) -> float:
    """Residual sum of squares of the least-squares quadratic through (tau, x), all axes."""
    tau = np.asarray(tau, float)
    s = max(float(np.ptp(tau)), 1e-12)
    A = np.vander((tau - tau[0]) / s, 3, increasing=True)
    x = np.asarray(x, float).reshape(len(tau), -1)
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    return float(((x - A @ coef) ** 2).sum())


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
    `max_gap_s` between samples). After a gap nothing from before it is used for the velocity; only
    the noise estimate, a property of the camera, is kept. `reset()` forgets everything.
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
        self.last_window, self.last_order = 0, 0

    def reset(self):
        self.t.clear()
        self.xy.clear()
        self._res.clear()
        self.last_window, self.last_order = 0, 0

    def sigma(self) -> float | None:
        """Current estimate of the position noise SD (units of xy)."""
        return robust_sigma(self._res)

    def push(self, t: float, xy_m) -> np.ndarray | None:
        if self.t and t - self.t[-1] > self.max_gap_s:
            self.t.clear()
            self.xy.clear()
        self.t.append(float(t))
        self.xy.append(np.asarray(xy_m, float).ravel())
        if len(self.t) >= 4:
            self._res.extend(extrapolation_residual(list(self.t)[-4:], list(self.xy)[-4:]))
        self.last_window, self.last_order = 0, 0
        if len(self.t) < self.window:
            return None
        sig = max(self.sigma() or 0.0, 1e-12)
        tt = np.array(self.t)[::-1] - self.t[-1]           # newest first, tau <= 0
        P = np.array(self.xy)[::-1]
        dt = float(np.median(-np.diff(tt)))
        m_star = min(cubic_span(sig, dt, lo=self.window + 4, hi=self.max_window), self.max_window)
        n = self._valid_window(tt[:m_star], P[:m_star], sig)
        if n < m_star:
            n = self._locate_kink(tt, P, n)
        tt, P = tt[:n], P[:n]
        if n >= m_star:
            order = np.full(P.shape[1], 3)
        elif n >= cubic_min_span(sig, dt):
            order = np.where(cubic_term_z2(tt, P, sig) > 2.0, 3, 2)
        else:
            order = np.full(P.shape[1], 2)
        self.last_window, self.last_order = n, int(order.max())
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
        rss = [quadratic_rss(tt[:c], P[:c]) + quadratic_rss(tt[c:r], P[c:r])
               for c in range(self.window, n + 1)]
        return self.window + int(np.argmin(rss))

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
