"""Projector bridge (M5). Agent-owned (system side). Gates AC-5.1..5.3, docs/SPEC.md §4.2.

- calibrate(capture): project patterns of your choice through `capture(pattern_uint8_720x1280)`,
  which returns the camera frame (uint8 540x960). Budget: 60 captures. Return H_cam_from_proj (3x3),
  or None when the calibration cannot be defended (`calibrate_report` gives the reason).
- proj_from_world(H_cam_from_proj, cam, xy_m): where to draw in projector pixels so the light lands
  at wall position xy_m; `cam` is the calibrated wall camera (cam.to_img(xy_m) -> camera px).
- Predictor: the overlay is drawn ~60 ms after the camera frame it comes from (motion-to-photon), so
  a ball at 3 m/s is 18 cm ahead of its overlay. push(t, xy_m) per camera frame, predict(t_target)
  -> wall position (metres) or None (`reason` says why).

Calibration (structured light, 24 captures):
1. Full black and full white: per camera pixel the projector's reach (white - black). Pixels the
   projector cannot brighten (outside its footprint, very dark wall) are not used.
2. Gray code in u (6 bits) and v (5 bits) on 32-px stripes, each bit followed by its complement.
   A bit is read from the sign of (pattern - complement), which cancels wall albedo, ambient light,
   vignetting and projector black level; its confidence is |pattern - complement| / (white - black).
   The code gives every camera pixel its projector stripe in u and v: absolute addressing, so corner
   order and orientation are never ambiguous (a mirrored or upside-down projector decodes the same).
3. Stripe edges are drawn as a smooth ramp (Gaussian, sigma 2.5 px) so the camera samples them
   without aliasing, and the complement is the exact mirror image of the pattern about every edge.
   Hence (pattern - complement) crosses zero exactly on the edge whatever the gamma, blur and gain;
   the crossing is located with sub-pixel precision along camera rows (u edges) and columns (v edges).
4. Every crossing whose two sides decode to adjacent stripes k-1 | k is a camera point on the image of
   the projector line u = 32k - 0.5 (or v = ...). Points are cleaned per line (robust straight-line
   fit: a plane homography maps lines to lines), then H_proj_from_cam is fitted to all points (DLT,
   then robust least squares on the projector-pixel residual) and inverted.
The fit is refused (None + reason) with too few lines in either direction or a large residual.

Predictor (where the ball will be when the light lands):
1. Motion types. Between two kinks (a throw, a catch, a bounce, a landing) the path of the ball is a
   local constant-acceleration motion whose acceleration drifts slowly. What is known beforehand is
   the acceleration, and it depends on what the ball is doing (MOTIONS): at rest, held still or
   rolling (about 0), in free flight (about g, down), swinging or rolling down a ramp (unknown, up to
   about 1 g), carried or swinging fast (unknown and changing quickly). Free flight is never assumed:
   each type is one hypothesis and the samples decide. Knowing the acceleration is what makes a short
   window enough: 7 samples of 3 mm noise tell free flight from rolling (the parabola's sag over 0.1 s
   is 12 mm), but a free quadratic through them is wrong by 3.3 cm (p95) 60 ms later.
2. Kinks. The window must not reach across a kink. Every sample may be the first one after a kink
   (KINK_RATE_HZ), so there is one fit per (kink time, motion type): a bank of Kalman filters, each
   started at its own kink, weighted by how well it predicted every sample since then (Bayesian online
   change-point detection, Adams & MacKay 2007, with the filters as segment models). The
   window length is therefore a result, not a setting. After a kink the velocity is learnt afresh.
3. False positions. A sample is wrong with probability FALSE_RATE and then lies anywhere on the wall:
   a fit that cannot explain a sample skips it instead of bending to it, and pays for that in weight.
   A track that jumps to another place and stays there is taken over by a new fit at its 2nd sample
   and shown again from the 3rd.
4. Noise. The position noise is measured online (kinematics.robust_sigma on 4-sample extrapolation
   residuals), blended with a prior guess of NOISE_PRIOR_M worth NOISE_PRIOR_N residuals.
   A position may be off by more than that, in the same way for several samples: our own light on the ball pulls
   its measured centre by up to 7 mm. With 1 mm of noise that looks like a new motion, whose velocity from 2-3
   samples is wrong by centimetres after 60 ms. For such a sample the caller gives `doubt_m`: that much more SD
   in the question whether the fit explains it, and only there. The fit itself follows it as before.
5. Answer. The weighted mean of the fits at t_target, or None (`reason`):
   - no position yet, or t_target not finite or before the newest sample;
   - the newest sample a fit explains is more than `max_horizon_s` before t_target (60 ms of
     motion-to-photon plus a tracking gap of 50 ms, the gap after which LiveKinematics restarts too);
   - the fits that are precise enough to show (SD <= `max_sd_m` per axis at t_target) hold less than
     half of the belief. Either the velocity is not known yet (just after a start or a kink), or the
     motion changes too fast for this noise and this horizon, however long it has been followed. The
     reason gives the SD and how long the motion has been followed, which tells the two apart;
   - those fits disagree by more than that SD. MAX_SD_M = 5 cm / 2.45: the p95 radius of a 2-D
     Gaussian with that SD is the 5 cm of AC-5.3.
   A sample with a non-finite or missing position (a frame without a ball), or a time not after the
   previous one, is ignored; a gap of more than `max_gap_s`, or the clock jumping back by as much,
   starts afresh (only the noise estimate, a property of the camera, is kept).
Limits. A kink in the 60 ms between the last camera frame and the light cannot be seen coming: the
overlay overshoots a landing or a bounce for those frames and until the first sample that shows it,
then it is missing for 1-3 frames while the new velocity is learnt. `sd_m` covers noise and motion
types, not a kink still to come, and is about 1.5 times too small for a ball waved by hand (up to 2.5
Hz), 2.2 times at its fastest (2-4 m/s). On vigorous motion (a 1 m swing from 60 deg, a waving hand)
the noise and the horizon limit what can be shown: with 3 mm noise nearly nothing once t_target is 80 ms
ahead of the newest sample, with 1.5 mm nearly nothing at 100 ms.
Wall coordinates are assumed to have Y up (geometry.WallCamera); with another axis free flight is
simply a swing (no wrong pull, less precise). The acceleration of free flight in wall metres may differ
from 9.81 m/s^2 (drag on a foam ball, a ball nearer the camera than the wall): 1 m/s^2 SD is allowed.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from livewall.geometry import apply_h
from livewall.kinematics import MIN_STEP_S, extrapolation_residual, robust_sigma

PROJ_W, PROJ_H = 1280, 720

STRIPE_PX = 32            # Gray-code stripe width (projector px); edges at u = 32k - 0.5
EDGE_SIGMA_PX = 2.5       # edge smoothing in projector px (camera samples ~1.6 projector px apart)
MIN_RANGE = 12.0          # white - black (grey levels) for a camera pixel to be used
MIN_CONF = 0.25           # |pattern - complement| / (white - black) to trust a decoded bit
SIDE_PX = 3               # both sides of an edge must decode cleanly this far (camera px) from it
MIN_LINE_POINTS = 20      # edge points needed to keep a projector line
MIN_LINES = 3             # lines needed in each direction
MAX_RMS_PROJ_PX = 1.0     # robust RMS of the edge points (projector px) above which we refuse

# ---------- Predictor (module docstring, "Predictor") ----------
MOTION_TO_PHOTON_S = 0.060   # design target, camera frame -> light on the wall (SPEC §4.2, AC-6.2)
MAX_GAP_S = 0.050            # samples further apart than this do not belong to one motion
MAX_SD_M = 0.05 / 2.45       # largest SD per axis worth showing: p95 radius 5 cm (AC-5.3)
# Motion types: mean acceleration (x, y; m/s^2), its SD per axis, and how much it changes in
# JERK_TIME_S (as a jerk, m/s^3; white-jerk process noise q = jerk^2 x JERK_TIME_S). Magnitudes:
# rolling resistance and drag are under 1 m/s^2; a 1-1.5 m pendulum from 35 deg reaches 6 m/s^2 and
# its jerk about 11 m/s^3 (kinematics.CURVATURE_REF_F3); a 90 deg swing reaches 2 g, and a 0.5 m, 60
# deg pendulum or a waving hand 40-60 m/s^3.
MOTIONS = (("rest or roll", (0.0, 0.0), 1.0, 3.0),
           ("free flight", (0.0, -9.81), 1.0, 3.0),
           ("swing or ramp", (0.0, 0.0), 8.0, 11.0),
           ("carried or fast swing", (0.0, 0.0), 15.0, 55.0))
JERK_TIME_S = 0.1
KINK_RATE_HZ = 1.0           # kinks per second; a throw-and-bounce lesson has about one
KINK_SPEED_MPS = 3.0         # SD per axis of the velocity after a kink (throws reach about 6 m/s)
FALSE_RATE = 0.01            # share of false positions from the tracker
WALL_AREA_M2 = 9.0           # ... which fall anywhere on a 4 m x 2.25 m wall
MAX_COORD_M = 1e3            # a coordinate beyond this is not a wall position
NOISE_PRIOR_M = 0.002        # noise SD before it is measured (wall camera 1-2 mm, webcam about 3 mm)
NOISE_PRIOR_N = 16           # its worth in residuals (overlapping ones: about 7 independent)
NOISE_HISTORY = 300          # residuals kept for the noise estimate (150 samples x 2 axes)
MAX_KINK_TIMES = 10          # kink times kept in the bank (the least likely one is dropped)


@dataclass
class Calibration:
    H_cam_from_proj: np.ndarray | None      # None = refused
    reason: str = ""
    captures: int = 0
    n_lines_u: int = 0
    n_lines_v: int = 0
    n_points: int = 0
    rms_proj_px: float = float("nan")       # robust RMS residual of the edge points (projector px)


# ---------- patterns ----------
def _gray(n):
    return n ^ (n >> 1)


def _gray_to_binary(g):
    b = np.array(g, dtype=np.int64, copy=True)
    s = 1
    while s < 32:
        b ^= b >> s
        s <<= 1
    return b


def n_bits(n_px: int, stripe: int = STRIPE_PX) -> int:
    """Gray-code bits needed to address every stripe of an axis n_px long."""
    n_stripes = -(-n_px // stripe)
    return max(1, int(np.ceil(np.log2(n_stripes))))


def stripe_profile(n_px: int, bit: int, stripe: int = STRIPE_PX, sigma: float = EDGE_SIGMA_PX) -> np.ndarray:
    """uint8 profile along one projector axis for Gray-code bit `bit`, with smooth edges.

    Each pixel's value depends only on its distance d to the nearest edge (edges sit on half-integer
    coordinates) and on its side: round(255 * Phi(d / sigma)) on the bright side, 255 minus that on
    the dark side. So 255 - profile is the exact mirror image of the profile about every edge.
    """
    idx = np.arange(n_px)
    b = (_gray(idx // stripe) >> bit) & 1
    edges = np.nonzero(b[:-1] != b[1:])[0] + 0.5
    if edges.size == 0:
        return np.where(b == 1, 255, 0).astype(np.uint8)
    d = np.min(np.abs(idx[:, None] - edges[None, :]), axis=1)
    q = np.floor(255.0 * ndtr(d / sigma) + 0.5)
    return np.where(b == 1, q, 255.0 - q).astype(np.uint8)


def patterns(proj_size=(PROJ_W, PROJ_H)):
    """The capture sequence [(name, uint8 HxW)]: black, white, then (bit, complement) pairs."""
    W, H = proj_size
    seq = [("black", np.zeros((H, W), np.uint8)), ("white", np.full((H, W), 255, np.uint8))]
    for j in range(n_bits(W)):
        p = np.broadcast_to(stripe_profile(W, j)[None, :], (H, W))
        seq += [(f"u{j}", np.ascontiguousarray(p)), (f"u{j}~", np.ascontiguousarray(255 - p))]
    for j in range(n_bits(H)):
        p = np.broadcast_to(stripe_profile(H, j)[:, None], (H, W))
        seq += [(f"v{j}", np.ascontiguousarray(p)), (f"v{j}~", np.ascontiguousarray(255 - p))]
    return seq


# ---------- decoding ----------
def decode_axis(diffs, rng):
    """Stripe index per camera pixel from the (pattern - complement) images of one axis.
    Returns (stripe int64 HxW, confident bool HxW)."""
    g = np.zeros(rng.shape, np.int64)
    conf = np.full(rng.shape, np.inf, np.float32)
    scale = np.maximum(rng, 1.0)
    for j, D in enumerate(diffs):
        g |= (D > 0).astype(np.int64) << j
        conf = np.minimum(conf, np.abs(D) / scale)
    return _gray_to_binary(g), (rng > MIN_RANGE) & (conf > MIN_CONF)


def edge_points(diffs, stripe, ok, valid, n_stripes, side=SIDE_PX):
    """Sub-pixel zero crossings of (pattern - complement) along image rows.

    A crossing between columns x and x+1 of bit j is kept when the stripes read `side` px to its
    left and right are k-1 and k (either order), bit j is the one that flips between them, and it
    is the only crossing of bit j in that window. Returns (x, y, k) float arrays."""
    xs_all, ys_all, ks_all = [], [], []
    h, w = stripe.shape
    for j, D in enumerate(diffs):
        s = D > 0
        tr = s[:, :-1] != s[:, 1:]                                # crossing between x and x+1
        cs = np.concatenate([np.zeros((h, 1), np.int32), np.cumsum(tr, axis=1, dtype=np.int32)], axis=1)
        ys, xs = np.nonzero(tr)
        m = (xs - side >= 0) & (xs + 1 + side < w)
        ys, xs = ys[m], xs[m]
        xl, xr = xs - side, xs + 1 + side
        L, R = stripe[ys, xl], stripe[ys, xr]
        k = np.maximum(L, R)
        good = (ok[ys, xl] & ok[ys, xr] & valid[ys, xs] & valid[ys, xs + 1]
                & (np.abs(L - R) == 1) & (k < n_stripes)
                & ((_gray(k) ^ _gray(np.maximum(k - 1, 0))) == (1 << j))
                & (cs[ys, xr] - cs[ys, xl] == 1))                 # one crossing of bit j in the window
        ys, xs, k = ys[good], xs[good], k[good]
        d0, d1 = D[ys, xs].astype(float), D[ys, xs + 1].astype(float)
        xs_all.append(xs + d0 / (d0 - d1))
        ys_all.append(ys.astype(float))
        ks_all.append(k.astype(float))
    if not xs_all:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    return np.concatenate(xs_all), np.concatenate(ys_all), np.concatenate(ks_all)


def clean_line(pts, n_iter=3, k_sigma=3.0, floor_px=0.05):
    """Robust straight-line fit (total least squares, MAD rejection). Returns the inlier mask."""
    keep = np.ones(len(pts), bool)
    for _ in range(n_iter):
        if keep.sum() < 2:
            return keep
        q = pts[keep]
        c = q.mean(axis=0)
        n = np.linalg.svd(q - c, full_matrices=False)[2][-1]       # line normal
        r = np.abs((pts - c) @ n)
        sig = 1.4826 * np.median(r[keep])
        new = r <= max(k_sigma * sig, floor_px)
        if np.array_equal(new, keep):
            break
        keep = new
    return keep


def _norm_t(p):
    c = p.mean(axis=0)
    s = np.sqrt(2) / max(np.mean(np.linalg.norm(p - c, axis=1)), 1e-12)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def fit_proj_from_cam(cam_pts, target, axis):
    """H_proj_from_cam from camera points known to lie on projector lines u = target (axis 0) or
    v = target (axis 1). DLT on normalised coordinates, then robust least squares on the
    projector-pixel residual. Returns (H, residuals in projector px)."""
    cam_pts = np.asarray(cam_pts, float)
    target = np.asarray(target, float)
    axis = np.asarray(axis, int)
    Tc = _norm_t(cam_pts)
    c = np.c_[cam_pts, np.ones(len(cam_pts))] @ Tc.T
    mu = np.array([target[axis == a].mean() if np.any(axis == a) else 0.0 for a in (0, 1)])
    sp = 1.0 / max(np.std(target - mu[axis]), 1e-12)
    Tp = np.array([[sp, 0, -sp * mu[0]], [0, sp, -sp * mu[1]], [0, 0, 1.0]])
    t = (target - mu[axis]) * sp
    A = np.zeros((len(c), 9))
    A[axis == 0, 0:3] = c[axis == 0]
    A[axis == 1, 3:6] = c[axis == 1]
    A[:, 6:9] = -t[:, None] * c
    G = np.linalg.svd(A, full_matrices=False)[2][-1].reshape(3, 3)
    G = G / G[2, 2]

    def resid(p):
        q = c @ np.r_[p, 1.0].reshape(3, 3).T
        return (np.where(axis == 0, q[:, 0], q[:, 1]) / q[:, 2] - t) / sp

    sol = least_squares(resid, G.ravel()[:8], loss="soft_l1", f_scale=0.2, x_scale="jac")
    H = np.linalg.inv(Tp) @ np.r_[sol.x, 1.0].reshape(3, 3) @ Tc
    return H / H[2, 2], resid(sol.x)


# ---------- public API ----------
def calibrate_report(capture, proj_size=(PROJ_W, PROJ_H), cam_size=(960, 540)) -> Calibration:
    """Run the structured-light calibration (module docstring). A failed calibration does not
    raise: it returns Calibration(None, reason). cam_size is informative; frames set the size."""
    frames = {}
    for name, pat in patterns(proj_size):
        try:
            img = np.asarray(capture(pat))
        except RuntimeError as e:                                   # e.g. capture budget exhausted
            return Calibration(None, f"capture failed at '{name}': {e}", captures=len(frames))
        if img.ndim == 3:
            img = img.astype(np.float32).mean(axis=2)
        frames[name] = img.astype(np.float32)
    n = len(frames)
    shapes = {f.shape for f in frames.values()}
    if len(shapes) != 1:
        return Calibration(None, f"camera frames change size: {sorted(shapes)}", captures=n)
    W, H = proj_size
    rng = frames["white"] - frames["black"]
    valid = rng > MIN_RANGE
    if valid.sum() < 1000:
        return Calibration(None, "projector light not seen by the camera (white - black too small)", captures=n)

    pts, tgt, ax = [], [], []
    n_lines = [0, 0]
    for a, (n_px, name) in enumerate(((W, "u"), (H, "v"))):
        diffs = [frames[f"{name}{j}"] - frames[f"{name}{j}~"] for j in range(n_bits(n_px))]
        stripe, ok = decode_axis(diffs, rng)
        n_stripes = -(-n_px // STRIPE_PX)
        if a == 0:                                                  # u edges: scan rows
            x, y, k = edge_points(diffs, stripe, ok, valid, n_stripes)
        else:                                                       # v edges: scan columns
            y, x, k = edge_points([d.T for d in diffs], stripe.T, ok.T, valid.T, n_stripes)
        for kk in np.unique(k):
            sel = k == kk
            p = np.c_[x[sel], y[sel]]
            if len(p) < MIN_LINE_POINTS:
                continue
            keep = clean_line(p)
            if keep.sum() < MIN_LINE_POINTS:
                continue
            pts.append(p[keep])
            tgt.append(np.full(keep.sum(), STRIPE_PX * kk - 0.5))
            ax.append(np.full(keep.sum(), a))
            n_lines[a] += 1
    if min(n_lines) < MIN_LINES:
        return Calibration(None, f"too few projector lines seen (u {n_lines[0]}, v {n_lines[1]})",
                           captures=n, n_lines_u=n_lines[0], n_lines_v=n_lines[1])
    pts, tgt, ax = np.concatenate(pts), np.concatenate(tgt), np.concatenate(ax).astype(int)
    try:
        G, res = fit_proj_from_cam(pts, tgt, ax)
    except (ValueError, np.linalg.LinAlgError) as e:                # degenerate point set
        return Calibration(None, f"homography fit failed: {e}", captures=n,
                           n_lines_u=n_lines[0], n_lines_v=n_lines[1], n_points=len(pts))
    rms =float(np.sqrt(np.mean(np.minimum(np.abs(res), 3 * MAX_RMS_PROJ_PX) ** 2)))
    out = dict(captures=n, n_lines_u=n_lines[0], n_lines_v=n_lines[1], n_points=len(pts), rms_proj_px=rms)
    if not np.all(np.isfinite(G)) or abs(np.linalg.det(G)) < 1e-12:
        return Calibration(None, "degenerate homography", **out)
    if rms > MAX_RMS_PROJ_PX:
        return Calibration(None, f"edge points do not fit one homography (rms {rms:.2f} projector px)", **out)
    Hcp = np.linalg.inv(G)
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    wz = np.c_[corners, np.ones(4)] @ Hcp.T                          # w is linear in (u, v)
    if not (np.all(wz[:, 2] > 0) or np.all(wz[:, 2] < 0)):
        return Calibration(None, "homography folds the projector image (line at infinity inside)", **out)
    return Calibration(Hcp / Hcp[2, 2], "", **out)


def calibrate(capture, proj_size=(PROJ_W, PROJ_H), cam_size=(960, 540)) -> np.ndarray | None:
    """H_cam_from_proj (3x3) or None if the calibration was refused (see calibrate_report)."""
    return calibrate_report(capture, proj_size, cam_size).H_cam_from_proj


def proj_from_world(H_cam_from_proj, cam, xy_m) -> np.ndarray | None:
    """Projector pixels that light the wall points xy_m: world -> camera (calibrated wall camera)
    -> projector (inverse of the estimated H_cam_from_proj). None if there is no valid H."""
    if H_cam_from_proj is None:
        return None
    H = np.asarray(H_cam_from_proj, float)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-12:
        return None
    cam_px = cam.to_img(np.atleast_2d(np.asarray(xy_m, float)))
    return apply_h(np.linalg.inv(H), cam_px)


class Predictor:
    """Position of the ball at a near-future time from its past wall positions (module docstring).

    push(t, xy_m, doubt_m): one camera frame's position in wall metres, or None when there is none.
    predict(t_target) -> np.ndarray (2,) or None; `reason` says why it is None (None after a value),
    `sd_m` is the SD per axis of the last value (None without one), `beliefs()` the weight of each
    motion type.

    The defaults are for 60 fps. `max_gap_s` must exceed the frame interval: at 50 ms nothing is ever
    shown below 20 fps (every sample restarts the fit), and at 30 fps one missed frame restarts it and
    blanks the next two. For a camera at `fps`, pass max_gap_s = max(0.05, 2.5 / fps), as app.py does for
    LiveKinematics, and with it max_horizon_s = motion-to-photon + max_gap_s."""

    def __init__(self, max_horizon_s: float = MOTION_TO_PHOTON_S + MAX_GAP_S,
                 max_gap_s: float = MAX_GAP_S, max_sd_m: float = MAX_SD_M):
        self.max_horizon_s, self.max_gap_s, self.max_sd_m = max_horizon_s, max_gap_s, max_sd_m
        self._acc0 = np.array([m[1] for m in MOTIONS], float)                    # (M, 2)
        self._acc_var = np.array([m[2] for m in MOTIONS], float) ** 2
        self._q = np.array([m[3] for m in MOTIONS], float) ** 2 * JERK_TIME_S    # (M,)
        self.reset()

    def reset(self):
        """Forget everything, the measured noise included."""
        self._res: deque = deque(maxlen=NOISE_HISTORY)
        self._restart()

    def _restart(self):
        self._t: deque = deque(maxlen=4)
        self._xy: deque = deque(maxlen=4)
        # The bank, one row per kink time (oldest first), one column per motion type: weight, state
        # (position, velocity, acceleration; at the newest sample) x (x, y), its covariance (the same
        # for both axes), and the time of the newest sample the fit explains. `_kink_t`: the kink times.
        self._w = self._state = self._cov = self._seen = self._kink_t = None
        self.sd_m = None
        self.reason: str | None = "no position yet"

    def noise_sd(self) -> float:
        """Position noise SD (m): measured, blended with the prior guess."""
        s = robust_sigma(self._res)
        if s is None:
            return NOISE_PRIOR_M
        n = len(self._res)
        return math.sqrt((NOISE_PRIOR_N * NOISE_PRIOR_M ** 2 + n * s * s) / (NOISE_PRIOR_N + n))

    def beliefs(self) -> dict[str, float]:
        """Weight of each motion type (sums to 1; empty before the first position)."""
        if self._w is None:
            return {}
        return {m[0]: float(w) for m, w in zip(MOTIONS, self._w.sum(0))}

    def push(self, t: float, xy_m, doubt_m: float = 0.0) -> None:
        """One camera frame: its time (s) and the MEASURED wall position (m), or None. Do not push positions
        the tracker made up while it coasts (`Detection.predicted`): they would count as evidence that the
        motion went on, and hide a gap. Invalid values are ignored. doubt_m: how much more than the usual noise
        this position may be off (SD per axis): a change of motion then needs more evidence."""
        try:
            t, p = float(t), np.array(xy_m, float).ravel()           # a copy: the caller may reuse its array
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(t) or p.shape != (2,) or not np.all(np.abs(p) < MAX_COORD_M):  # NaN too
            return
        if self._t:
            step = t - self._t[-1]
            if abs(step) > self.max_gap_s:                       # a gap, or the clock jumped back
                self._restart()
            elif step < MIN_STEP_S:                              # repeated or late: ignored
                return
        self._t.append(t)
        self._xy.append(p)
        if len(self._t) == 4:
            r = extrapolation_residual(list(self._t), list(self._xy))
            self._res.extend(r[np.isfinite(r)])
        if self._w is None:
            self._w = np.full((1, len(MOTIONS)), 1.0 / len(MOTIONS))
            self._state, self._cov, self._seen = self._new_fits(t, p, self.noise_sd() ** 2)
            self._kink_t = np.array([t])
        else:
            self._update(t, p, self._xy[-2], step, self.noise_sd() ** 2, doubt_m ** 2)

    def _new_fits(self, t, p, var):
        """One row of fits that start at this sample: position measured, the rest from the priors."""
        M = len(MOTIONS)
        state, cov = np.zeros((1, M, 3, 2)), np.zeros((1, M, 3, 3))
        state[0, :, 0], state[0, :, 2] = p, self._acc0
        cov[0, :, 0, 0], cov[0, :, 1, 1], cov[0, :, 2, 2] = var, KINK_SPEED_MPS ** 2, self._acc_var
        return state, cov, np.full((1, M), t)

    def _update(self, t, p, p_prev, dt, var, doubt=0.0):
        F = np.array([[1.0, dt, dt * dt / 2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        Q = np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6], [dt ** 4 / 8, dt ** 3 / 3, dt * dt / 2],
                      [dt ** 3 / 6, dt * dt / 2, dt]])
        x = F @ self._state
        P = F @ self._cov @ F.T + self._q[:, None, None] * Q
        # Is the sample explained by the fit (Gaussian, both axes) or false (anywhere on the wall)?
        S = P[..., 0, 0] + var
        e = p - x[..., 0, :]
        d2 = (e * e).sum(-1) / (S + doubt)
        hit = (1.0 - FALSE_RATE) * np.exp(-0.5 * d2) / (2 * math.pi * (S + doubt))
        false = FALSE_RATE / WALL_AREA_M2
        ok = hit > false
        gain = np.where(ok[..., None], P[..., :, 0] / S[..., None], 0.0)
        x = x + gain[..., :, None] * e[..., None, :]
        P = P - gain[..., :, None] * P[..., 0:1, :]
        # Bayes: carry on, or a kink since the previous sample (the position is continuous then, up to
        # KINK_SPEED_MPS x dt, unless the track itself jumped).
        kink = -math.expm1(-KINK_RATE_HZ * dt)
        s0 = (KINK_SPEED_MPS * dt) ** 2 + 2 * var
        jump = p - p_prev
        near = (1.0 - FALSE_RATE) * math.exp(-0.5 * float(jump @ jump) / s0) / (2 * math.pi * s0)
        w = np.vstack([self._w * (1.0 - kink) * (hit + false),
                       np.full((1, len(MOTIONS)), kink * (near + false) / len(MOTIONS))])
        nx, nP, seen = self._new_fits(t, p, var)
        x, P = np.concatenate([x, nx]), np.concatenate([P, nP])
        seen = np.concatenate([np.where(ok, t, self._seen), seen])
        kink_t = np.append(self._kink_t, t)
        if len(w) > MAX_KINK_TIMES:                              # keep the 3 newest: not judged yet
            keep = np.arange(len(w)) != int(np.argmin(w[:-3].sum(1)))
            w, x, P, seen, kink_t = w[keep], x[keep], P[keep], seen[keep], kink_t[keep]
        self._w, self._state, self._cov, self._seen, self._kink_t = w / w.sum(), x, P, seen, kink_t

    def predict(self, t_target: float) -> np.ndarray | None:
        self.sd_m = None
        if self._w is None:
            self.reason = "no position yet"
            return None
        try:
            t_target = float(t_target)
        except (TypeError, ValueError, OverflowError):
            t_target = math.nan
        h = t_target - self._t[-1]
        if not -MIN_STEP_S <= h < math.inf:                      # NaN too
            self.reason = "target time is not a finite time, or is before the newest position"
            return None
        fresh = t_target - self._seen <= self.max_horizon_s + MIN_STEP_S
        if not (self._w * fresh).sum() >= 0.5:
            self.reason = f"no usable position in the {self.max_horizon_s * 1e3:.0f} ms before the target time"
            return None
        f = np.array([1.0, h, h * h / 2])
        pos = f @ self._state                                    # (K, M, 2)
        var = (self._cov @ f) @ f + self._q * abs(h) ** 5 / 20
        precise = var <= self.max_sd_m ** 2
        w = self._w * (fresh & precise)
        shown = float(w.sum())
        if shown < 0.5:
            k, m = np.unravel_index(np.argmax(self._w * (fresh & ~precise)), var.shape)   # the likeliest other
            self.reason = (f"not precise enough: SD {math.sqrt(var[k, m]) * 100:.1f} cm per axis "
                           f"{h * 1e3:.0f} ms ahead, "
                           f"{(self._t[-1] - self._kink_t[k]) * 1e3:.0f} ms after the motion started or changed "
                           f"(shown up to {self.max_sd_m * 100:.1f} cm)")
            return None
        w = w / shown
        mean = (w[..., None] * pos).sum((0, 1))
        sd = math.sqrt((w * (var + ((pos - mean) ** 2).sum(-1) / 2)).sum())
        if sd > self.max_sd_m:
            self.reason = (f"motion types disagree: SD {sd * 100:.1f} cm per axis {h * 1e3:.0f} ms ahead "
                           f"(shown up to {self.max_sd_m * 100:.1f} cm)")
            return None
        self.sd_m = sd
        self.reason = None
        return mean
