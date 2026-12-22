"""Off-plane 3D position of the ball. Agent-owned (system side). Gates AC-2.16..2.20, 2.23.

The camera is calibrated (intrinsics + pose relative to the wall, from the projector-camera
calibration in M5). The ball's diameter is known (it is our kit ball: an accidental ruler, MAGE), so
its apparent radius gives metric depth: Z = f * R / r. WildTrack3D (arXiv 2612.12963) predicts the 3D
centre as a projected offset plus a depth correction; the same structure works here with depth from
size instead of a 1.28 B-parameter network (which stays offline, D-004).

Positions (`push`, AC-2.16..2.18, 2.20, 2.23): the ball centre is put on its viewing ray at a depth
estimated from the radii seen so far. One radius gives the depth to ~9 cm only (0.2 px on 7.5 px at
3.5 m), and on the wall the wall's own depth is far better than any radius, so the depth is a
Bayesian average of two explanations of the recent radii (`depth_posterior`):

  * On the wall: the depth is the camera-wall distance D. The radii may be off by a constant factor
    (blur, threshold; RADIUS_BIAS_SD, up to ~1%), which also covers that the centre of a ball touching
    the wall is one ball radius in front of it (3.3 cm = 0.9% of 3.5 m); like the 2D pipeline, such a
    ball is shown in the wall plane.
  * Off the wall: the distance from the wall is a straight line in time. Nothing pushes a thrown ball
    horizontally, so this is exact in free flight (drag ignored), and a swing parallel to the wall is
    the case of zero slope. The ball must be between the wall and NEAR_FRAC * D from the camera at
    both ends of the frames used. Priors: any distance equally likely, speed along the axis N(0,
    VZ_SD_MPS).
  The line is fitted to the radii in pixels (Gauss-Newton on r = f R / Z(t)), where the noise is
  homoscedastic; the noise SD starts at RADIUS_SD_PX (worth NOISE_DOF frames) and is corrected by the
  fit residuals. Each explanation is weighted by its marginal likelihood (this penalises the line for
  its two free parameters) times its prior (P_WALL). The mean depth is what is lifted.
  * Changing its mind. When the evidence turns, the posterior moves by up to ~20 cm of depth within a
    few frames. From SETTLE_S after the ball appeared the shown depth therefore follows the estimated
    speed along the axis and closes the remaining difference with time constant SETTLE_S, so a change
    of decision (or a restart, below) is a glide, not a jump. Nothing already shown is revised.
  * When the straight line is wrong (bounce, a hand holding the ball, a swing toward the camera): the
    mean of the newest 4, 8 and 16 radii is compared with the line fitted to the frames before them;
    beyond BREAK_Z standard errors those frames start a new line (the older ones are dropped).
    Until then (about 0.1 s after a bounce) the depth is extrapolated wrongly, and it lags for a ball
    whose speed along the axis keeps changing (numbers in tests/test_depth.py). Frames older than
    WINDOW_S are always dropped.
  * Gravity is not used. The image acceleration together with g = 9.81 would give the depth to under
    1%, but then the g measured from the shown track would be the g that was put in.
  * None + `reason` (never a held or extrapolated position): centre, radius or time missing or not
    finite; time not increasing; a radius smaller than the ball on the wall can show, or larger than
    NEAR_FRAC allows (partly hidden, or not our ball); a single radius more than GLITCH_Z standard
    errors off the line (MAX_REJECTS in a row are believed and start a new line). A gap longer than
    GAP_S, or a clock that jumps back by more than that, starts a new track with no memory.
  Limits: the radius bias cannot be observed off the wall and goes straight into the position (1% =
  3.5 cm at 3.5 m, and 1% of g and speed). Close to the wall (3.5 m from the camera, 0.2 px noise) a
  ball hanging 5 cm in front of it is mostly shown on the wall; at 10 cm the difference is typically
  seen after 0.2 s, at 15 cm after 0.06 s; a ball leaving the wall at 1 m/s is shown on it for 0.2 s.
  A radius error that drifts in time (motion blur, light) reads as motion along the axis.

Planarity flag (`planar` / `planarity`, AC-2.19): answered from depth-from-size alone. "Planar" means
the ball's distance from the wall varies by less than PLANAR_SD_M (SD over the clip, ACCEPTANCE §2c).
The camera looks along the wall normal, so the distance from the wall is cam.pos[2] - Z and its SD is
the SD of the depth Z = f R / r.

  * The clip. A session has no end, so the clip is the last PLANAR_S seconds in which the ball was seen:
    longer than what the wall's graph shows (3 s) and than every clip of the bench (3.5 s). `t_from`,
    `t_to` say which frames the answer speaks about.
      - Only a frame that shows the ball changes the clip. After a throw the answer stays until the ball
        is seen again; `t_to` says how old it is.
      - The end of a throw alone varies too little to be found (its last 0.3 s at 0.5 m/s: SD 4 cm). A
        finished piece of the track (a gap above GAP_S ends it) is therefore kept or dropped as a whole:
        it goes when the ball has been seen for PLANAR_S after it, not when a glimpse of the ball comes
        long after it. The piece still going on loses its oldest frames one by one.
      - A ball not seen for more than PLANAR_S, or a clock that jumps back by more than GAP_S, starts a
        new clip. A repeated or late time is left out, as for the position.
    So at most 2 PLANAR_S of frames are stored (8 s x the frame rate). Older frames are forgotten on
    purpose: once a hand has carried the ball off the wall, "all frames so far" would never be planar
    again. The price: a steady drift slower than 2.6 cm/s (SD 3 cm within PLANAR_S) is not reported,
    however far it goes in the end, and just above 3 cm a 4 s clip has less power than a longer one
    (swing toward the camera, period 2 s, seen for 10 s, depth SD 3.5 / 5 / 6 / 8 cm: called planar in
    50 / 5 / 0.3 / 0% of 800 runs; with all frames 6 / 0 / 0 / 0%). As in every short clip, the first
    part of a throw can still look planar: show `detectable_sd_m`, `t_from`, `t_to` with the answer.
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
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy import special    # distribution functions (scipy.stats is ~100x slower per call)

BALL_RADIUS_M = 0.033   # the kit ball; same value the catalogue lists as ball_diameter / 2
PLANAR_SD_M = 0.03      # planar <=> distance from the wall varies less than this (SD), ACCEPTANCE §2c
PLANAR_S = 4.0          # ... over this many seconds of seen ball: what `planarity()` speaks about
PLANAR_ALPHA = 0.05     # one-sided level of the trend test and of the noise upper bound
LINEARITY_ALPHA = 0.01  # level of the lack-of-fit check (Bonferroni of two tests) guarding "planar"
POWER = 0.80            # the reported detectable depth SD is the one found with this probability
ROUNDOFF = 1e-9         # residual radius SD below this fraction of the radius = no noise (round-off)

# live depth (OffPlaneEstimator.push)
RADIUS_SD_PX = 0.2      # nominal radius noise of the detector (ACCEPTANCE §2c), corrected by the residuals
NOISE_DOF = 10          # the nominal noise counts as this many frames of evidence
RADIUS_BIAS_SD = 0.006  # SD of the constant radius factor: uniform within +-1%
P_WALL = 0.75           # prior: the ball is on the wall (what LiveWall is for) unless the radii say otherwise
VZ_SD_MPS = 2.0         # prior SD of the speed along the optical axis: a throw across a classroom
NEAR_FRAC = 0.25        # nearest ball considered, as a fraction of the camera-wall distance
WINDOW_S = 1.5          # radii older than this are not used
SETTLE_S = 0.1          # the shown depth is the plain estimate this long, then glides with this time constant
GAP_S = 0.1             # longer without a usable frame: new track
GLITCH_Z = 5.0          # one radius this many standard errors off the line is held back
BREAK_Z = 4.0           # the mean of several newest radii this far off the older ones' line: new line
BREAK_FRAMES = (4, 8, 16)   # how many newest frames are compared with the line of the older ones
MAX_REJECTS = 3         # so many rejected radii in a row are not a glitch
_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)


@dataclass(frozen=True)
class PlanarityTest:
    """Planarity decision for one clip with the numbers behind it (nan where not computed)."""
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
    t_from: float             # times (s) of the first and the last of the n frames: the answer speaks
    t_to: float               # about this span only


def _result(planar, reason, t, **kw) -> PlanarityTest:
    """t: times of the valid frames, in order."""
    vals = dict(depth_sd_m=math.nan, depth_se_m=math.nan, p_value=math.nan, detectable_sd_m=math.nan,
                resolution=math.nan, linearity_p=math.nan, radius_noise_px=math.nan,
                wall_distance_m=math.nan, t_from=float(t[0]) if len(t) else math.nan,
                t_to=float(t[-1]) if len(t) else math.nan)
    vals.update(kw)
    return PlanarityTest(planar, reason, len(t), **vals)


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
        return _result(None, f"too few frames with a valid radius: {n}, need >= 3", t)
    span = float(np.ptp(t))
    if not span > 0:
        return _result(None, "no time span: all valid frames share one timestamp", t)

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
        return _result(None, "radius values outside the numeric range", t)
    common = dict(depth_sd_m=float(depth_sd), wall_distance_m=float(wall),
                  radius_noise_px=math.sqrt(s2))
    cm = bound_m * 100

    if not s2 > (ROUNDOFF * rbar) ** 2:      # zero residual: constant, quantised or synthetic radii
        if sd_r > b_r:
            return _result(False, f"radii follow an exact linear trend whose depth SD "
                                  f"{depth_sd * 100:.1f} cm exceeds {cm:.0f} cm", t,
                           depth_se_m=0.0, p_value=0.0, **common)
        return _result(None, "zero residual (constant or quantised radii): no noise estimate, "
                             "cannot tell", t, **common)

    se_r = math.sqrt(s2 / n)
    p = float(special.stdtr(nu, -(sd_r - b_r) / se_r) + special.stdtr(nu, (-sd_r - b_r) / se_r))
    if not 0.0 <= p <= 1.0:
        return _result(None, "trend statistic not computable", t, **common)
    se_depth = se_r * float(fR / rbar ** 2)
    detectable = bound_m + float(special.stdtrit(nu, 1 - alpha) + special.stdtrit(nu, POWER)) * se_depth
    se_hi_r = math.sqrt(nu * s2 / special.chdtri(nu, 1 - alpha) / n)   # (1 - alpha) upper bound on se_r
    resolution = float(b_r / se_hi_r)
    lin_p = _linearity_p(e, Q, tau)
    common.update(depth_se_m=se_depth, p_value=p, detectable_sd_m=float(detectable),
                  resolution=resolution, linearity_p=lin_p)
    if p < alpha:
        return _result(False, f"significant linear depth trend above {cm:.0f} cm "
                              f"(fitted SD {depth_sd * 100:.1f} cm, p={p:.2g})", t, **common)
    if resolution < 1.0:
        return _result(None, f"radius too noisy to resolve {cm:.0f} cm in this clip "
                             f"(depth SE up to {se_hi_r * float(fR / rbar ** 2) * 100:.1f} cm)", t, **common)
    if not math.isfinite(lin_p):
        return _result(None, "linearity of the depth curve not testable (too few frames)", t, **common)
    if lin_p < linearity_alpha:
        return _result(None, f"depth curve departs from a linear trend or the noise is correlated "
                             f"(lack of fit of the linear trend, p={lin_p:.2g}): planarity not verified",
                       t, **common)
    return _result(True, f"no significant linear depth trend above {cm:.0f} cm (fitted SD "
                         f"{depth_sd * 100:.1f} cm, p={p:.2g}; an SD of {detectable * 100:.1f} cm would be "
                         f"found {POWER:.0%} of the time) and no significant departure from a linear "
                         f"trend (quadratic term, residual autocorrelation: p={lin_p:.2g})", t, **common)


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


@dataclass(frozen=True)
class DepthLine:
    """Depth Z(x) = z + slope * x fitted to radii; x = time minus the newest time (<= 0), so z is the
    depth now. h11, h12, h22: information matrix of (z, slope), prior on the slope included."""
    z: float
    slope: float
    ssr: float                # sum of squared radius residuals, px^2
    h11: float
    h12: float
    h22: float

    def radius(self, x, fR):
        return fR / np.maximum(self.z + self.slope * x, 1e-3)

    def radius_mean_var(self, x, fR) -> float:
        """Variance of the mean predicted radius over the times x, from the uncertainty of the line."""
        J = -self.radius(x, fR) ** 2 / fR
        j1, j2 = float(np.mean(J)), float(np.mean(J * x))
        return (j1 * j1 * self.h22 - 2 * j1 * j2 * self.h12 + j2 * j2 * self.h11) / self._det()

    def _det(self) -> float:
        return max(self.h11 * self.h22 - self.h12 ** 2, 1e-300)


def fit_depth_line(x, r, fR: float, noise_px: float, near_m: float, far_m: float) -> DepthLine:
    """Least-squares depth line through radii r (px) at times x (s, newest = 0): Gauss-Newton on
    r = fR / (z + slope x) with the prior slope ~ N(0, VZ_SD_MPS). The iterates keep every depth within
    [near_m / 2, 2 far_m]: outside, the ball is not in the room."""
    s2 = noise_px ** 2
    lo, hi = near_m / 2, 2 * far_m
    z, slope = float(np.clip(fR / np.mean(r), lo, hi)), 0.0
    for it in range(12):
        Z = np.clip(z + slope * x, lo, hi)
        fit = fR / Z
        J = -fit / Z
        Jx = J * x
        e = r - fit
        h11, h12, h22 = float(J @ J) / s2, float(J @ Jx) / s2, float(Jx @ Jx) / s2 + 1 / VZ_SD_MPS ** 2
        det = h11 * h22 - h12 ** 2
        g1, g2 = float(J @ e) / s2, float(Jx @ e) / s2 - slope / VZ_SD_MPS ** 2
        dz, ds = (h22 * g1 - h12 * g2) / det, (h11 * g2 - h12 * g1) / det
        z, slope = float(np.clip(z + dz, lo, hi)), slope + ds
        if abs(dz) < 1e-5 and abs(ds) < 1e-4:
            break
    e = r - fR / np.clip(z + slope * x, lo, hi)
    return DepthLine(z, slope, float(e @ e), h11, h12, h22)


def _between(line: DepthLine, span_s: float, lo: float, hi: float) -> tuple[float, float, float]:
    """The line's Gaussian posterior cut to lines whose depth is in [lo, hi] at the newest and the
    oldest frame (hence in between): (mean depth now, mean slope, probability kept)."""
    sd = math.sqrt(line.h22 / line._det())
    a, b = max(lo, line.z - 8 * sd), min(hi, line.z + 8 * sd)
    if not b > a:
        return min(max(line.z, lo), hi), 0.0, 0.0
    z = 0.5 * (a + b) + 0.5 * (b - a) * _GL_X                     # Gauss-Legendre over the depth now
    slope = line.slope - line.h12 / line.h22 * (z - line.z)       # mean of the slope given that depth
    p = 0.5 * (b - a) * _GL_W * np.exp(-0.5 * ((z - line.z) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
    p_slope = p * slope
    if span_s > 0:                                                # cut the depth at the oldest frame
        old, old_sd = z - slope * span_s, span_s / math.sqrt(line.h22)
        u, v = (lo - old) / old_sd, (hi - old) / old_sd
        keep = special.ndtr(v) - special.ndtr(u)
        tail = (np.exp(-0.5 * u ** 2) - np.exp(-0.5 * v ** 2)) / math.sqrt(2 * math.pi)
        p_slope = p * (slope * keep - tail / math.sqrt(line.h22))
        p = p * keep
    mass = float(p.sum())
    if not mass > 1e-300:
        return min(max(line.z, lo), hi), 0.0, 0.0
    return float(p @ z) / mass, float(p_slope.sum()) / mass, mass


@dataclass(frozen=True)
class DepthPosterior:
    z: float                  # mean depth of the ball now (m from the camera, along the optical axis)
    slope: float              # mean dZ/dt (m/s; negative = toward the camera)
    p_wall: float             # probability that the ball is on the wall
    noise_px: float           # radius noise used


def depth_posterior(x, r, fR: float, wall_m: float, *, p_wall=P_WALL) -> DepthPosterior:
    """Depth of the ball now from its radii r (px) at times x (s, newest = 0, increasing): average of
    "on the wall" (depth wall_m, unknown constant radius factor) and "off the wall" (depth linear in
    time) weighted by their evidence; see the module docstring."""
    near = NEAR_FRAC * wall_m
    n = len(r)
    noise = RADIUS_SD_PX
    line = fit_depth_line(x, r, fR, noise, near, wall_m)
    if n > 2:
        noise = math.sqrt((NOISE_DOF * RADIUS_SD_PX ** 2 + line.ssr) / (NOISE_DOF + n - 2))
        line = fit_depth_line(x, r, fR, noise, near, wall_m)
    s2 = noise ** 2
    z, slope, kept = _between(line, float(-x[0]), near, wall_m)

    r_wall = fR / wall_m                                   # on the wall: r = r_wall (1 + bias) + noise
    e = r - r_wall
    q = (r_wall * RADIUS_BIAS_SD) ** 2
    log_wall = (-0.5 * (float(e @ e) - float(e.sum()) ** 2 * q / (s2 + n * q)) / s2
                - 0.5 * math.log(1 + n * q / s2))
    if not kept > 0:
        return DepthPosterior(wall_m, 0.0, 1.0, noise)     # no line keeps the ball in front of the wall
    log_line = (-0.5 * line.ssr / s2 - 0.5 * (line.slope / VZ_SD_MPS) ** 2
                + math.log(math.sqrt(2 * math.pi) * kept / (VZ_SD_MPS * (wall_m - near)))
                - 0.5 * math.log(line._det()))
    p = float(special.expit(log_wall - log_line + math.log(p_wall / (1 - p_wall))))
    return DepthPosterior(p * wall_m + (1 - p) * z, (1 - p) * slope, p, noise)


class OffPlaneEstimator:
    """Live 3D position of the ball from its image centre and radius (one push per camera frame), and
    the planarity answer for the last PLANAR_S seconds of it. `reason` says why the last push returned None
    ("" if it did not); `p_wall` is the probability, at the last shown position, that the ball is on
    the wall. Memory and time per push do not grow with the session."""

    def __init__(self, cam):
        self.cam = cam              # has f_px, cx, cy, pos (camera centre, world m; looks along -z)
        self._runs = deque()        # what `planarity()` speaks about: runs without a gap of (t, radius,
                                    # seconds the ball was seen until then)
        self._clear()

    def _clear(self):
        """New track: nothing known about the ball."""
        self.reason, self.p_wall = "", math.nan
        self._ft, self._fr = [], []       # frames of the current depth line
        self._rejected = []               # latest frames in a row whose radius was off the line
        self._t0 = self._t_last = None    # first and last usable frame of the track
        self._noise = RADIUS_SD_PX
        self._shown = None                # (t, depth) shown last

    def push(self, t: float, centre_px, radius_px: float):
        """-> (x, y, z) metres in the wall frame, or None (see `reason`). radius_px: minor semi-axis of
        the ball's image (see module). Uses this and earlier frames only."""
        t, r = _finite_or_nan(t), _as_radius(radius_px)
        self._remember(t, r)
        return self._lift(t, centre_px, r)

    def _remember(self, t: float, r: float):
        """Keep the clip of `planarity()`. Only a frame that shows the ball changes it."""
        if not (math.isfinite(t) and math.isfinite(r)):
            return
        runs = self._runs
        last = runs[-1][-1][0] if runs else -math.inf
        if t < last - GAP_S or t > last + PLANAR_S:       # the clock jumped back, or long gone: a new clip
            runs.clear()
        elif t <= last:
            return
        seen = runs[-1][-1][2] + min(t - last, GAP_S) if runs else 0.0
        if not runs or t > last + GAP_S:
            runs.append(deque())
        runs[-1].append((t, r, seen))
        while len(runs) > 1 and runs[1][0][2] < seen - PLANAR_S:      # a finished run goes as a whole
            runs.popleft()
        while runs[-1][0][2] < seen - PLANAR_S:                       # the current one frame by frame
            runs[-1].popleft()

    def _none(self, reason: str):
        self.reason = reason
        return None

    def _lift(self, t: float, centre_px, r: float):
        cam, wall = self.cam, float(self.cam.pos[2])
        fR = cam.f_px * BALL_RADIUS_M
        try:
            u, v = (_finite_or_nan(c) for c in centre_px)
        except (TypeError, ValueError):
            u = v = math.nan
        if not math.isfinite(t):
            return self._none("no valid time")
        if self._t_last is not None:
            if abs(t - self._t_last) > GAP_S + 1e-9:
                self._clear()
            elif t <= self._t_last:
                return self._none("time does not increase")
        if not (math.isfinite(u) and math.isfinite(v)):
            return self._none("no valid ball centre")
        if not math.isfinite(r):
            return self._none("no valid radius: depth unknown")
        slack = GLITCH_Z * self._noise
        if r < fR / wall * (1 - 3 * RADIUS_BIAS_SD) - slack:
            return self._none("ball looks smaller than on the wall: partly hidden, or not our ball")
        if r > fR / (NEAR_FRAC * wall) * (1 + 3 * RADIUS_BIAS_SD) + slack:
            return self._none("ball looks too large: closer to the camera than this estimator covers")
        if self._t0 is None:
            self._t0 = t
        self._t_last = t
        if not self._accept(t, r, fR, wall):
            return self._none("radius does not fit the motion of the ball: glitch")

        post = depth_posterior(np.array(self._ft) - t, np.array(self._fr), fR, wall)
        self._noise = post.noise_px
        z = post.z
        if self._shown is not None and t - self._t0 >= SETTLE_S - 1e-9:
            dt = t - self._shown[0]
            carried = self._shown[1] + post.slope * dt
            z = carried + (1 - math.exp(-dt / SETTLE_S)) * (post.z - carried)
            z = min(max(z, NEAR_FRAC * wall), wall)
        self._shown = (t, z)
        p = (float(cam.pos[0] + (u - cam.cx) * z / cam.f_px),
             float(cam.pos[1] - (v - cam.cy) * z / cam.f_px), float(wall - z))
        if not all(math.isfinite(c) for c in p):
            return self._none("position outside the numeric range")
        self.reason, self.p_wall = "", post.p_wall
        return p

    def _accept(self, t: float, r: float, fR: float, wall: float) -> bool:
        """Add the frame to the current line, or start a new line when the newest frames do not
        continue the old one. False: the frame is held back as a glitch."""
        keep = next((i for i, ti in enumerate(self._ft) if ti >= t - WINDOW_S), len(self._ft))
        ft, fr = self._ft[keep:] + [t], self._fr[keep:] + [r]
        if len(ft) > 1 and self._off_line(ft, fr, 1, GLITCH_Z, fR, wall):
            self._rejected.append((t, r))
            if len(self._rejected) < MAX_REJECTS:
                return False
            ft, fr = (list(c) for c in zip(*self._rejected))       # not a glitch: the ball is elsewhere
        else:
            for m in BREAK_FRAMES:
                if len(ft) >= 2 * m and self._off_line(ft, fr, m, BREAK_Z, fR, wall):
                    ft, fr = ft[-m:], fr[-m:]
                    break
        self._rejected = []
        self._ft, self._fr = ft, fr
        return True

    def _off_line(self, ft, fr, m: int, limit: float, fR: float, wall: float) -> bool:
        """Is the mean of the newest m radii more than `limit` standard errors off the line of the
        frames before them?"""
        x, r = np.array(ft) - ft[-1 - m], np.array(fr)
        line = fit_depth_line(x[:-m], r[:-m], fR, self._noise, NEAR_FRAC * wall, wall)
        off = float(np.mean(r[-m:] - line.radius(x[-m:], fR)))
        return off * off > limit ** 2 * (self._noise ** 2 / m + line.radius_mean_var(x[-m:], fR))

    def planarity(self) -> PlanarityTest:
        """Planarity decision on the last PLANAR_S seconds in which the ball was seen (at the end of a
        shorter clip: all of it); see the module docstring."""
        t, r, _ = zip(*(frame for run in self._runs for frame in run)) if self._runs else ((),) * 3
        return planarity_test(t, r, self.cam.f_px, self.cam.pos[2])

    def planar(self) -> bool | None:
        """Did the ball move in a plane parallel to the wall (2D graphs valid) in the clip?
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
