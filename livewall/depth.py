"""Off-plane 3D position of the ball. Agent-owned (system side). Gates AC-2.16..2.20.

The camera is calibrated (intrinsics + pose relative to the wall, from the projector-camera
calibration in M5). The ball's diameter is known (it is our kit ball: an accidental ruler, MAGE), so
its apparent radius gives metric depth: Z = f * R / r. WildTrack3D (arXiv 2612.12963) predicts the 3D
centre as a projected offset plus a depth correction; the same structure works here with depth from
size instead of a 1.28 B-parameter network (which stays offline, D-004).

Positions (`push`): still the plane-only baseline. It ignores depth and intersects the viewing ray
with the wall plane (z = 0). It is right only for O3 (on the wall); 3D lifting is AC-2.16..2.18 work.

Planarity flag (`planar` / `planarity`, AC-2.19): answered from depth-from-size alone. "Planar" means
the ball's distance from the wall varies by less than PLANAR_SD_M (SD over the clip, ACCEPTANCE §2c).
The camera looks along the wall normal, so the distance from the wall is cam.pos[2] - Z and its SD is
the SD of the depth Z = f R / r.

  * Radius expected. `radius_px` is the MINOR semi-axis of the ball's image: for a pinhole camera it
    is f R / Z whatever the off-axis angle theta. An area-equivalent (or mean) radius grows off axis
    as 1 / sqrt(cos theta) (+2% at 16 deg, +7.5% at 30 deg) and would read as 7-25 cm of depth change
    when the ball crosses the image; convert it before pushing.
  * Model. A linear trend in time is fitted to the radius (least squares in pixels, where detector
    noise is homoscedastic). In free flight nothing pushes the ball along a horizontal optical axis,
    so its depth, and to first order its radius, moves linearly in time. The radius noise is not
    assumed: it is the residual SD s of the fit (nu = n - 2 degrees of freedom).
  * Bound in pixels. Near the bound the depth varies by ~1% of the distance, so Z = fR/r is affine in
    r to that precision: SD_Z = bound  <=>  SD_r = B_r = bound * rbar^2 / (f R).
  * Trend test. With the orthonormal trend coefficient c (QR of [1, t]), the fitted radius SD is
    |c| / sqrt(n) and c ~ N(mu, sigma^2). H0: |mu| <= b = sqrt(n) B_r (linear depth SD <= bound).
    (c - b) / s is Student t(nu) at the boundary, so p = P(t > (|c| - b)/s) + P(t < (-|c| - b)/s),
    and p < PLANAR_ALPHA -> not planar. The size at the bound is PLANAR_ALPHA (the second term keeps
    it there when the bound is small against the noise), and as the noise vanishes the rule tends to
    "fitted SD > bound". A significant linear trend is a lower bound on the depth variation (the
    linear fit is a projection of the depth curve), so this answer stands even if the depth curve
    is not linear: unmodelled curvature only inflates s.
  * A "planar" answer needs three things, otherwise None + reason:
    1. no significant linear trend above the bound (trend test);
    2. resolution: with the (1 - PLANAR_ALPHA) upper confidence bound sigma_hi on the radius noise,
       the standard error of the linear depth SD must not exceed the bound (sqrt(n) B_r / sigma_hi
       >= 1); a non-significant result from a clip that cannot resolve 3 cm says nothing;
    3. linearity: the trend test only sees the linear part of the depth curve. A ball that goes out
       and comes back, or a pendulum swinging toward the camera, has little linear trend but a large
       depth SD, and its unmodelled depth curve leaves smooth residuals. Two lack-of-fit checks on
       the time-ordered residuals, combined by Bonferroni at LINEARITY_ALPHA: the F test of a
       quadratic term (one bend: out and back, half a swing) and the von Neumann ratio
       d = sum(diff(e)^2) / sum(e^2) tested for d < E[d] (any smooth curve, oscillations; exact mean
       and variance of d under white noise for this design, beta approximation on [0, 4]). A stricter
       level than the trend test because a false trigger only withholds a correct "planar" answer
       (about 1% of planar clips become None).
    The reason then states what was tested and the depth SD the clip detects with POWER probability.
  * Radius bias. A per-clip multiplicative radius bias (1 + b) (blur, thresholding) scales every
    depth by 1 / (1 + b): the mean distance moves (3.5 cm for 1% at 3.5 m) but the depth SD only
    scales by 1 / (1 + b), i.e. the effective bound becomes bound * (1 + b) (0.3 mm for 1%). The test
    uses depth variation only (the constant term is a nuisance parameter); no correction is made.
  * Invalid input. Frames whose radius is None, NaN, inf, <= 0, too large for a float or not a number,
    or whose time is not finite, are left out (no forward fill). Fewer than 3 valid frames, no time
    span, zero residual (constant or quantised radii: no noise estimate) unless the exact trend
    already exceeds the bound, or values outside float range -> None + reason.

Limits: no outlier rejection on the radius (a glitch inflates s and lowers power, or adds leverage at
the clip ends); radius noise correlated in time, or a bias that changes with speed (motion blur),
breaks the i.i.d. noise model (the linearity check then withholds "planar", but a "not planar" can be
wrong); near the bound the power is limited (n = 33 frames on the wall at 3.5 m with 0.2 px noise:
a linear depth SD of about 7 cm is detected 80% of the time, 4 cm only ~20%), and a smooth curve
whose depth SD is not far above the bound passes the linearity check about as often (a 15 cm
out-and-back in 0.55 s, depth SD 4.8 cm, is still called planar about half the time). The trend is
fitted to the radius, not to the depth: a straight depth line gives a radius curved as 1 / Z, which
the linearity check only sees when the radius noise is below ~0.01 px; it then answers None, never a
wrong "planar".
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import special    # distribution functions (scipy.stats is ~100x slower per call)

BALL_RADIUS_M = 0.033   # the kit ball; same value the catalogue lists as ball_diameter / 2
PLANAR_SD_M = 0.03      # planar <=> distance from the wall varies less than this (SD), ACCEPTANCE §2c
PLANAR_ALPHA = 0.05     # one-sided level of the trend test and of the noise upper bound
LINEARITY_ALPHA = 0.01  # level of the lack-of-fit check (Bonferroni of two tests) guarding "planar"
POWER = 0.80            # the reported detectable depth SD is the one found with this probability
ROUNDOFF = 1e-9         # residual radius SD below this fraction of the radius = no noise (round-off)


@dataclass(frozen=True)
class PlanarityTest:
    """End-of-clip planarity decision with the numbers behind it (nan where not computed)."""
    planar: bool | None       # True planar, False not planar, None cannot tell (see reason)
    reason: str
    n: int                    # frames with a valid radius
    depth_sd_m: float         # SD over the clip of the fitted (linear-trend) depth curve f R / r_fit(t)
    depth_se_m: float         # standard error of the linear depth SD (its noise floor)
    p_value: float            # trend test: P(as large a trend | linear depth SD = bound); < alpha -> False
    detectable_sd_m: float    # linear depth SD detected with probability POWER by this clip
    resolution: float         # bound / upper-confidence depth SE; >= 1 needed to answer "planar"
    linearity_p: float        # lack-of-fit p of the linear trend; < LINEARITY_ALPHA -> not linear
    radius_noise_px: float    # residual SD of the radius fit
    wall_distance_m: float    # mean distance of the ball from the wall (shifted by any radius bias)


def _result(planar, reason, n, **kw) -> PlanarityTest:
    vals = dict(depth_sd_m=math.nan, depth_se_m=math.nan, p_value=math.nan, detectable_sd_m=math.nan,
                resolution=math.nan, linearity_p=math.nan, radius_noise_px=math.nan,
                wall_distance_m=math.nan)
    vals.update(kw)
    return PlanarityTest(planar, reason, n, **vals)


def planarity_test(t, radius_px, f_px: float, cam_distance_m: float, *, ball_radius_m=BALL_RADIUS_M,
                   bound_m=PLANAR_SD_M, alpha=PLANAR_ALPHA,
                   linearity_alpha=LINEARITY_ALPHA) -> PlanarityTest:
    """Does the distance from the wall vary by less than bound_m (SD) over the clip? From radii only.

    t: frame times (s); radius_px: minor semi-axis of the ball's image per frame (None/NaN/inf/<=0 =
    no radius); cam_distance_m: distance of the camera from the wall plane (only for wall_distance_m).
    """
    t = np.asarray([_finite_or_nan(v) for v in np.ravel(np.asarray(t, object))], float)
    r = np.asarray([_as_radius(v) for v in np.ravel(np.asarray(radius_px, object))], float)
    if t.shape != r.shape:
        raise ValueError("t and radius_px must have the same length")
    if not bound_m >= 0:
        raise ValueError("bound_m must be >= 0")
    ok = np.isfinite(t) & np.isfinite(r)
    order = np.argsort(t[ok], kind="stable")
    t, r = t[ok][order], r[ok][order]
    n = len(r)
    nu = n - 2
    if nu < 1:
        return _result(None, f"too few frames with a valid radius: {n}, need >= 3", n)
    span = float(np.ptp(t))
    if not span > 0:
        return _result(None, "no time span: all valid frames share one timestamp", n)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        fR = np.float64(f_px) * ball_radius_m
        tau = (t - t.mean()) / (span / 2)
        Q, _ = np.linalg.qr(np.column_stack([np.ones(n), tau]))     # column 0: constant
        c = Q.T @ r
        r_fit = Q @ c
        e = r - r_fit
        s2 = (e @ e) / nu
        rbar = r.mean()
        sd_r = abs(c[1]) / math.sqrt(n)                              # SD of the fitted radius line
        b_r = bound_m * rbar ** 2 / fR                               # the bound in radius px
        z_fit = fR / r_fit
        depth_sd = np.std(z_fit) if np.all(r_fit > 0) else np.nan
        wall = cam_distance_m - np.mean(z_fit) if np.all(r_fit > 0) else np.nan
    if not all(np.isfinite(v) for v in (rbar, s2, c[1], b_r, fR)) or not rbar > 0:
        return _result(None, "radius values outside the numeric range", n)
    common = dict(depth_sd_m=float(depth_sd), wall_distance_m=float(wall),
                  radius_noise_px=math.sqrt(s2))
    cm = bound_m * 100

    if not s2 > (ROUNDOFF * rbar) ** 2:      # zero residual: constant, quantised or synthetic radii
        if sd_r > b_r:
            return _result(False, f"radii follow an exact linear trend whose depth SD "
                                  f"{depth_sd * 100:.1f} cm exceeds {cm:.0f} cm", n,
                           depth_se_m=0.0, p_value=0.0, **common)
        return _result(None, "zero residual (constant or quantised radii): no noise estimate, "
                             "cannot tell", n, **common)

    se_r = math.sqrt(s2 / n)
    p = float(special.stdtr(nu, -(sd_r - b_r) / se_r) + special.stdtr(nu, (-sd_r - b_r) / se_r))
    if not 0.0 <= p <= 1.0:
        return _result(None, "trend statistic not computable", n, **common)
    se_depth = se_r * float(fR / rbar ** 2)
    detectable = bound_m + float(special.stdtrit(nu, 1 - alpha) + special.stdtrit(nu, POWER)) * se_depth
    se_hi_r = math.sqrt(nu * s2 / special.chdtri(nu, 1 - alpha) / n)   # (1 - alpha) upper bound on se_r
    resolution = float(b_r / se_hi_r)
    lin_p = _linearity_p(e, Q, tau)
    common.update(depth_se_m=se_depth, p_value=p, detectable_sd_m=float(detectable),
                  resolution=resolution, linearity_p=lin_p)
    if p < alpha:
        return _result(False, f"significant linear depth trend above {cm:.0f} cm "
                              f"(fitted SD {depth_sd * 100:.1f} cm, p={p:.2g})", n, **common)
    if resolution < 1.0:
        return _result(None, f"radius too noisy to resolve {cm:.0f} cm in this clip "
                             f"(depth SE up to {se_hi_r * float(fR / rbar ** 2) * 100:.1f} cm)", n, **common)
    if not math.isfinite(lin_p):
        return _result(None, "linearity of the depth curve not testable (too few frames)", n, **common)
    if lin_p < linearity_alpha:
        return _result(None, f"depth curve departs from a linear trend or the noise is correlated "
                             f"(lack of fit of the linear trend, p={lin_p:.2g}): planarity not verified",
                       n, **common)
    return _result(True, f"no significant linear depth trend above {cm:.0f} cm (fitted SD "
                         f"{depth_sd * 100:.1f} cm, p={p:.2g}; an SD of {detectable * 100:.1f} cm would be "
                         f"found {POWER:.0%} of the time) and no significant departure from a linear "
                         f"trend (quadratic term, residual autocorrelation: p={lin_p:.2g})", n, **common)


def _linearity_p(e, Q, tau) -> float:
    """Lack-of-fit p-value of the linear radius trend: Bonferroni of two classic checks on the
    time-ordered residuals e (Q: orthonormal basis of [1, tau]); small = the depth curve is not linear
    (or the noise is correlated):
      * quadratic term: nested F test of adding tau^2 (one bend: out and back, half a swing);
      * von Neumann ratio d = sum(diff(e)^2) / sum(e^2) tested for d < E[d] (any smooth curve,
        oscillations): exact mean and variance of d under white noise for this design (Durbin &
        Watson), beta approximation on [0, 4].
    nan when neither check is defined (too few frames)."""
    n, k = Q.shape
    ee = float(e @ e)
    if not ee > 0:
        return math.nan
    ps = []
    q = tau ** 2 - Q @ (Q.T @ tau ** 2)              # quadratic direction orthogonal to [1, tau]
    qq = float(q @ q)
    if n - k - 1 >= 1 and qq > 1e-12 * n:
        c2 = float(q @ e) ** 2 / qq                  # residual sum of squares explained by tau^2
        rest = max(ee - c2, 0.0) / (n - k - 1)
        ps.append(float(special.fdtrc(1, n - k - 1, c2 / rest)) if rest > 0 else 0.0)
    m = n - k
    if m >= 2:
        d = float(np.sum(np.diff(e) ** 2) / ee)
        DQ = np.diff(Q, axis=0)                      # D Q, D = first differences ((n-1) x n)
        AQ = np.zeros_like(Q)                        # A Q = D'D Q
        AQ[:-1] -= DQ
        AQ[1:] += DQ
        QAQ = DQ.T @ DQ
        tr_ma = 2.0 * (n - 1) - float(np.trace(QAQ))                       # tr(A) - tr(Q'AQ)
        tr_ma2 = (6.0 * n - 8) - 2 * float(np.sum(AQ ** 2)) + float(np.sum(QAQ ** 2))
        mean = tr_ma / m
        var = 2 * (m * tr_ma2 - tr_ma ** 2) / (m ** 2 * (m + 2))
        mu, v = mean / 4, var / 16
        if var > 0 and 0 < mu < 1 and v < mu * (1 - mu):
            kk = mu * (1 - mu) / v - 1
            ps.append(float(special.betainc(mu * kk, (1 - mu) * kk, min(max(d / 4, 0.0), 1.0))))
    return min(1.0, len(ps) * min(ps)) if ps else math.nan


class OffPlaneEstimator:
    def __init__(self, cam):
        self.cam = cam              # has f_px, cx, cy, pos (camera centre, world m; looks along -z)
        self.track = []
        self._t = []                # time and apparent radius of every pushed frame (invalid -> NaN)
        self._r = []

    def push(self, t: float, centre_px, radius_px: float):
        """-> (x, y, z) metres in the wall frame, or None. radius_px: minor semi-axis (see module)."""
        u, v = centre_px
        d = self.cam.pos[2]                         # depth of the wall plane
        x = self.cam.pos[0] + (u - self.cam.cx) * d / self.cam.f_px
        y = self.cam.pos[1] - (v - self.cam.cy) * d / self.cam.f_px
        p = (x, y, 0.0)
        self.track.append((t, p))
        self._t.append(_finite_or_nan(t))
        self._r.append(_as_radius(radius_px))
        return p

    def planarity(self) -> PlanarityTest:
        """Planarity decision on the frames pushed so far (at the end of a clip: the whole clip)."""
        return planarity_test(self._t, self._r, self.cam.f_px, self.cam.pos[2])

    def planar(self) -> bool | None:
        """End of clip: does the ball move in a plane parallel to the wall (2D graphs valid)?
        None when the radii cannot tell; the reason is in `planarity()`."""
        return self.planarity().planar


def _finite_or_nan(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError, OverflowError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def _as_radius(v) -> float:
    x = _finite_or_nan(v)
    return x if x > 0 else math.nan
