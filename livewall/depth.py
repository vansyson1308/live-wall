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

  * Model. The apparent radius is fitted over the clip with a polynomial of degree
    DEPTH_MODEL_DEGREE in time (least squares in pixels, where the detector noise is homoscedastic).
    Degree 1: in free flight nothing pushes the ball along a horizontal optical axis, so the depth,
    and to first order the radius, moves linearly in time. The radius noise is not assumed: it is the
    residual SD s of the fit (nu = n - degree - 1 degrees of freedom).
  * Bound in pixels. Near the bound the depth varies by ~1% of the distance, so Z = fR/r is affine in
    r to that precision: SD_Z = bound  <=>  SD_r = B_r = bound * rbar^2 / (f R).
  * Test. With orthonormal trend coefficients c_1..c_K (QR of the time basis), the fitted radius
    curve has SSV = sum c_k^2 = n * SD(r_fit)^2, and SSV / sigma^2 is non-central chi-square with K
    dof and non-centrality n * SD_r^2 / sigma^2. H0: SD <= bound. F = (SSV / K) / s^2 is referred to
    the non-central F(K, nu, lambda0 = n B_r^2 / s^2) of the boundary; p < PLANAR_ALPHA rejects H0 ->
    not planar. The false "not planar" rate at exactly the bound is <= PLANAR_ALPHA (the plug-in noise
    makes it conservative; checked in the unit tests) and far smaller for a ball at one distance.
  * Planar needs resolution. Not rejecting H0 is evidence of planarity only if the clip can resolve
    the bound: with the (1 - alpha) upper confidence bound sigma_hi on the radius noise, the standard
    error of one depth-trend component must not exceed the bound (n B_r^2 / sigma_hi^2 >= 1).
    Otherwise -> None (too noisy or too short to tell). A significant non-planar detection stands on
    its own and needs no resolution check.
  * Radius bias. A per-clip multiplicative radius bias (1 + b) (blur, thresholding) scales every
    depth by 1 / (1 + b): the mean distance moves (3.5 cm for 1% at 3.5 m) but the depth SD only
    scales by 1 / (1 + b), i.e. the effective bound becomes bound * (1 + b) (0.3 mm for 1%). The test
    uses depth variation only (the constant term is a nuisance parameter); no correction is made.
  * Invalid input. Frames whose radius is None, NaN, inf or <= 0, or whose time is not finite, are
    left out (no forward fill); fewer than degree + 2 valid frames, or no time span -> None + reason.

Limits: no outlier rejection on the radius (a detector glitch inflates the noise estimate and lowers
power, or adds leverage at the clip ends); radius noise correlated in time, or a bias that changes
with speed (motion blur), breaks the i.i.d. noise model; depth curves that are not linear over the
clip (a pendulum swinging toward the camera over a full period) leave their variation in the
residuals and are under-detected.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

BALL_RADIUS_M = 0.033   # the kit ball; same value the catalogue lists as ball_diameter / 2
PLANAR_SD_M = 0.03      # planar <=> distance from the wall varies less than this (SD), ACCEPTANCE §2c
PLANAR_ALPHA = 0.05     # one-sided level of the "not planar" test and of the noise upper bound
DEPTH_MODEL_DEGREE = 1  # polynomial degree of the radius (depth) trend over a clip; see docstring
ROUNDOFF = 1e-9         # residual radius SD below this fraction of the radius = noise-free (float round-off)


@dataclass(frozen=True)
class PlanarityTest:
    """End-of-clip planarity decision with the numbers behind it (nan where not computed)."""
    planar: bool | None       # True planar, False not planar, None cannot tell (see reason)
    reason: str
    n: int                    # frames with a valid radius
    depth_sd_m: float         # SD over the clip of the fitted depth curve f R / r_fit(t)
    depth_se_m: float         # standard error of one depth-trend component (noise floor of depth_sd_m)
    p_value: float            # P(statistic >= observed | depth SD = bound); < alpha -> not planar
    resolution: float         # bound / upper-confidence depth SE; >= 1 needed to answer "planar"
    radius_noise_px: float    # residual SD of the radius fit
    wall_distance_m: float    # mean distance of the ball from the wall (shifted by any radius bias)


def _result(planar, reason, n, **kw) -> PlanarityTest:
    vals = dict(depth_sd_m=math.nan, depth_se_m=math.nan, p_value=math.nan, resolution=math.nan,
                radius_noise_px=math.nan, wall_distance_m=math.nan)
    vals.update(kw)
    return PlanarityTest(planar, reason, n, **vals)


def planarity_test(t, radius_px, f_px: float, cam_distance_m: float, *, ball_radius_m=BALL_RADIUS_M,
                   bound_m=PLANAR_SD_M, alpha=PLANAR_ALPHA, degree=DEPTH_MODEL_DEGREE) -> PlanarityTest:
    """Does the depth vary by less than bound_m (SD) over the clip? From apparent radii only.

    t: frame times (s); radius_px: apparent radius per frame (None/NaN/inf/<=0 = no radius);
    cam_distance_m: distance of the camera from the wall plane (only for wall_distance_m).
    """
    t = np.asarray([_finite_or_nan(v) for v in np.ravel(np.asarray(t, object))], float)
    r = np.asarray([_as_radius(v) for v in np.ravel(np.asarray(radius_px, object))], float)
    if t.shape != r.shape:
        raise ValueError("t and radius_px must have the same length")
    k = int(degree)
    if k < 1:
        raise ValueError("degree must be >= 1")
    ok = np.isfinite(t) & np.isfinite(r)
    t, r = t[ok], r[ok]
    n = len(r)
    nu = n - k - 1
    if nu < 1:
        return _result(None, f"too few frames with a valid radius: {n}, need >= {k + 2}", n)
    span = float(np.ptp(t))
    if not span > 0:
        return _result(None, "no time span: all valid frames share one timestamp", n)

    fR = f_px * ball_radius_m
    tau = (t - t.mean()) / (span / 2)
    Q, _ = np.linalg.qr(np.vander(tau, k + 1, increasing=True))    # column 0: constant
    c = Q.T @ r
    r_fit = Q @ c
    ssv = float(np.sum(c[1:] ** 2))                                 # n * SD(r_fit)^2
    s2 = float(np.sum((r - r_fit) ** 2)) / nu
    rbar = float(r.mean())
    b_r = bound_m * rbar ** 2 / fR                                  # the bound in radius px
    z_fit = fR / r_fit if np.all(r_fit > 0) else np.full(n, np.nan)
    depth_sd = float(np.std(z_fit))
    common = dict(depth_sd_m=depth_sd, wall_distance_m=float(cam_distance_m - np.mean(z_fit)),
                  radius_noise_px=math.sqrt(s2))
    cm = bound_m * 100

    if not s2 > (ROUNDOFF * rbar) ** 2:     # noise-free radii: the fitted curve is the depth curve
        planar = bool(ssv / n <= b_r ** 2)
        return _result(planar, f"noise-free radii: fitted depth SD {depth_sd * 100:.1f} cm vs {cm:.0f} cm",
                       n, depth_se_m=0.0, p_value=1.0 if planar else 0.0, resolution=math.inf, **common)

    lam0 = n * b_r ** 2 / s2
    p = float(np.clip(stats.ncf.sf((ssv / k) / s2, k, nu, lam0), 0.0, 1.0))
    if not math.isfinite(p):
        return _result(None, "planarity statistic not computable", n, **common)
    s2_hi = nu * s2 / stats.chi2.ppf(alpha, nu)                    # (1 - alpha) upper bound on noise
    resolution = math.sqrt(n * b_r ** 2 / s2_hi)                   # bound / upper depth SE
    common.update(depth_se_m=math.sqrt(s2 / n) * fR / rbar ** 2, p_value=p, resolution=resolution)
    if p < alpha:
        return _result(False, f"depth varies significantly more than {cm:.0f} cm "
                              f"(fitted SD {depth_sd * 100:.1f} cm, p={p:.2g})", n, **common)
    if resolution >= 1.0:
        return _result(True, f"no significant depth variation above {cm:.0f} cm "
                             f"(fitted SD {depth_sd * 100:.1f} cm, p={p:.2g})", n, **common)
    return _result(None, f"radius too noisy to resolve {cm:.0f} cm in this clip "
                         f"(depth SE up to {bound_m / resolution * 100:.1f} cm)", n, **common)


class OffPlaneEstimator:
    def __init__(self, cam):
        self.cam = cam              # has f_px, cx, cy, pos (camera centre, world m; looks along -z)
        self.track = []
        self._t = []                # time and apparent radius of every pushed frame (invalid -> NaN)
        self._r = []

    def push(self, t: float, centre_px, radius_px: float):
        """-> (x, y, z) metres in the wall frame, or None."""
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
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def _as_radius(v) -> float:
    x = _finite_or_nan(v)
    return x if x > 0 else math.nan
