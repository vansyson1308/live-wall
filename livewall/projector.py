"""Projector bridge (M5). Agent-owned (system side). Gates AC-5.1..5.3, docs/SPEC.md §4.2.

- calibrate(capture): project patterns of your choice through `capture(pattern_uint8_720x1280)`,
  which returns the camera frame (uint8 540x960). Budget: 60 captures. Return H_cam_from_proj (3x3),
  or None when the calibration cannot be defended (`calibrate_report` gives the reason).
- proj_from_world(H_cam_from_proj, cam, xy_m): where to draw in projector pixels so the light lands
  at wall position xy_m; `cam` is the calibrated wall camera (cam.to_img(xy_m) -> camera px).
- Predictor: the overlay is drawn ~60 ms after the camera frame it comes from (motion-to-photon), so
  a ball at 3 m/s is 18 cm ahead of its overlay. push(t, xy_m) per camera frame, predict(t_target).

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

Baseline Predictor: returns the last observation (no prediction).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from livewall.geometry import apply_h

PROJ_W, PROJ_H = 1280, 720

STRIPE_PX = 32            # Gray-code stripe width (projector px); edges at u = 32k - 0.5
EDGE_SIGMA_PX = 2.5       # edge smoothing in projector px (camera samples ~1.6 projector px apart)
MIN_RANGE = 12.0          # white - black (grey levels) for a camera pixel to be used
MIN_CONF = 0.25           # |pattern - complement| / (white - black) to trust a decoded bit
SIDE_PX = 3               # both sides of an edge must decode cleanly this far (camera px) from it
MIN_LINE_POINTS = 20      # edge points needed to keep a projector line
MIN_LINES = 3             # lines needed in each direction
MAX_RMS_PROJ_PX = 1.0     # robust RMS of the edge points (projector px) above which we refuse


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
    def __init__(self):
        self.last = None

    def push(self, t: float, xy_m):
        self.last = np.asarray(xy_m, float)

    def predict(self, t_target: float):
        return self.last
