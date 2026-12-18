"""Walk-the-graph: a student's floor position from pose keypoints via a floor homography.

Same idea as the athletics repo's ground-contact homography (D-045 there): feet touch the
floor, so floor-contact keypoints mapped through a floor-plane homography give metric position
without depth estimation. Calibration = 4+ tape marks at known floor coordinates.

What is mapped (docs/SPEC.md §5.2, D-011): the body position is the midpoint of the two HEELS'
floor contacts (Halpe26 24 = left heel, 25 = right heel). Ankles sit 6-11 cm above the floor, so a
floor homography maps them to the wrong place (further from the camera, by an amount that grows with
depth); they are never used as floor points by `WalkEstimator`.

`WalkEstimator` per frame:
1. Map every confident floor-contact keypoint (heel, big toe, small toe of each foot) to the floor and
   propagate the pose model's pixel noise through the homography Jacobian (the camera looks along the
   walking axis, so one pixel is worth several centimetres in depth and the covariance says so).
2. Left/right identity: the pose model sometimes swaps the whole left/right foot group. Physical feet
   are tracked by nearest neighbour on the floor (feet stand ~20 cm apart laterally), so per-foot state
   follows the foot, not the label. The heel midpoint itself is invariant to a swap.
3. Per foot, a heel estimate = the heel itself, plus each toe moved by that foot's learned heel-toe
   offset (rolling median of heel - toe on the floor; the foot is rigid on the floor). A toe therefore
   stands in for a low-confidence heel of the same foot, and when both are confident the fusion
   (inverse-covariance weighting) lowers the noise. Until a foot has learned its own offset it borrows
   the other foot's (students face the wall, both feet point the same way).
4. Body measurement = midpoint of the two heel estimates. With one foot missing entirely, the remaining
   heel is used with its covariance inflated by half a step (the midpoint is within half a step of
   either heel), so the filter barely moves on it; with no floor contact at all there is no measurement.
5. A causal constant-velocity Kalman filter on the floor position (white-noise acceleration sized to a
   walker's acceleration, ~2.4 m/s^2 peak for a 1.2 m/s reversal over 0.8 s, D-011) gives the shown
   position and velocity. Velocity is shown only once its posterior SD is small enough to defend.
   No floor contact for longer than `max_coast_s`, or a time gap longer than `max_gap_s`, resets the
   filter and returns (None, None): nothing is forward-filled across a gap.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from livewall.geometry import apply_h, estimate_homography

# Halpe26 indices (rtmlib body models)
L_ANKLE, R_ANKLE = 15, 16
L_BIGTOE, R_BIGTOE, L_SMALLTOE, R_SMALLTOE, L_HEEL, R_HEEL = 20, 21, 22, 23, 24, 25
# Floor-contact keypoints per labelled foot, heel first: kind 0 = heel, 1 = big toe, 2 = small toe.
FOOT_GROUPS = ((L_HEEL, L_BIGTOE, L_SMALLTOE), (R_HEEL, R_BIGTOE, R_SMALLTOE))


@dataclass
class FloorMapper:
    H_floor_from_img: np.ndarray

    @classmethod
    def from_marks(cls, img_pts: np.ndarray, floor_pts_m: np.ndarray) -> "FloorMapper":
        return cls(estimate_homography(img_pts, floor_pts_m))

    def to_floor(self, img_pts: np.ndarray) -> np.ndarray:
        """(N, 2) image points (px) -> (N, 2) floor points (m). Exact only for points ON the floor."""
        return apply_h(self.H_floor_from_img, img_pts)

    def jacobian(self, img_pt) -> np.ndarray:
        """2x2 derivative d(floor m)/d(image px) of the homography at one image point."""
        H = self.H_floor_from_img
        q = H @ np.array([img_pt[0], img_pt[1], 1.0], float)
        w2 = q[2] * q[2]
        return np.array([[(H[0, 0] * q[2] - H[2, 0] * q[0]) / w2, (H[0, 1] * q[2] - H[2, 1] * q[0]) / w2],
                         [(H[1, 0] * q[2] - H[2, 0] * q[1]) / w2, (H[1, 1] * q[2] - H[2, 1] * q[1]) / w2]])

    def floor_cov(self, img_pt, sigma_px: float) -> np.ndarray:
        """Floor covariance (m^2) of an image point with isotropic pixel noise `sigma_px`."""
        J = self.jacobian(img_pt)
        return (sigma_px ** 2) * (J @ J.T)

    def feet_position(self, keypoints: np.ndarray, scores: np.ndarray | None = None,
                      min_score: float = 0.3) -> np.ndarray | None:
        """Floor position (metres) of the midpoint of the visible ankles; None if neither ankle
        is reliable. Uses the mean of the mapped ankles (mapping before averaging is exact
        under perspective; averaging pixels first is not). Only exact for keypoints on the floor:
        `WalkEstimator` uses the heels and toes instead (ankles are above the floor)."""
        idx = [i for i in (L_ANKLE, R_ANKLE) if scores is None or scores[i] >= min_score]
        if not idx:
            return None
        return apply_h(self.H_floor_from_img, keypoints[idx]).mean(0)


def fuse(estimates) -> tuple[np.ndarray, np.ndarray] | None:
    """Inverse-covariance weighted mean of independent 2D estimates [(mean, cov), ...] -> (mean, cov),
    or None if the list is empty."""
    if not estimates:
        return None
    info = np.zeros((2, 2))
    vec = np.zeros(2)
    for m, C in estimates:
        Ci = np.linalg.inv(C)
        info += Ci
        vec += Ci @ m
    cov = np.linalg.inv(info)
    return cov @ vec, cov


class _Foot:
    """Per physical foot: last seen floor position of each keypoint kind and the learned
    heel - toe offsets (kind 1 = big toe, kind 2 = small toe)."""

    def __init__(self, window: int):
        self.last: dict[int, np.ndarray] = {}
        self.offsets = {1: deque(maxlen=window), 2: deque(maxlen=window)}

    def offset(self, kind: int, min_n: int):
        """(median offset, its covariance) from at least `min_n` observations, else None."""
        d = self.offsets[kind]
        if len(d) < min_n:
            return None
        a = np.array(d)
        med = np.median(a, 0)
        mad_sd = 1.4826 * np.median(np.abs(a - med), 0)
        var = np.maximum(mad_sd, 1e-3) ** 2 * (np.pi / 2) / len(a)   # variance of a sample median
        return med, np.diag(var)


class WalkEstimator:
    """Live walk-the-graph estimate, called once per pose frame by the bench and the app.
    push(t, keypoints[26,2], scores[26]) -> (position_m [x, y] | None, velocity_mps [vx, vy] | None).
    Heel-midpoint measurement + constant-velocity Kalman filter (module docstring).

    Parameters: `sigma_px` pose-model pixel noise; `min_score` keypoint confidence threshold;
    `accel_sd_mps2` white-noise acceleration of the walker model; `half_step_m` bound on the distance
    from one heel to the heel midpoint (used when one foot is missing); `max_vel_sd_mps` velocity is
    shown only when its posterior SD is below this; `max_coast_s` / `max_gap_s` reset limits."""

    def __init__(self, mapper: FloorMapper, sigma_px: float = 2.0, min_score: float = 0.3,
                 accel_sd_mps2: float = 2.0, half_step_m: float = 0.35, max_vel_sd_mps: float = 0.3,
                 max_coast_s: float = 0.15, max_gap_s: float = 0.25, offset_window: int = 60,
                 offset_min_n: int = 5, gate_chi2: float = 30.0, max_rejects: int = 3):
        self.mapper = mapper
        self.sigma_px, self.min_score = sigma_px, min_score
        self.accel_sd, self.half_step_m = accel_sd_mps2, half_step_m
        self.max_vel_sd, self.max_coast_s, self.max_gap_s = max_vel_sd_mps, max_coast_s, max_gap_s
        self.offset_window, self.offset_min_n = offset_window, offset_min_n
        self.gate_chi2, self.max_rejects = gate_chi2, max_rejects
        self.feet = [_Foot(offset_window), _Foot(offset_window)]
        self.reason: str | None = None     # why the last push returned None (or coasted)
        self._reset_filter()
        self.t_prev: float | None = None

    # ---------- filter state ----------
    def _reset_filter(self):
        self.x: np.ndarray | None = None   # [X, Y, VX, VY]
        self.P: np.ndarray | None = None
        self.t_x: float | None = None      # time of the state
        self.t_meas: float | None = None   # time of the last accepted measurement
        self.n_reject = 0

    # ---------- per-frame measurement ----------
    def _groups(self, keypoints, scores):
        """Per labelled foot: {kind: (floor point, floor covariance)} of the confident contacts."""
        out = []
        for idx in FOOT_GROUPS:
            g = {}
            for kind, j in enumerate(idx):
                if scores is not None and scores[j] < self.min_score:
                    continue
                pt = np.asarray(keypoints[j], float)
                if not np.all(np.isfinite(pt)):
                    continue
                g[kind] = (self.mapper.to_floor(pt)[0], self.mapper.floor_cov(pt, self.sigma_px))
            out.append(g)
        return out

    def _assign(self, groups):
        """Labelled groups -> physical feet. Returns [group for foot 0, group for foot 1]."""
        def cost(g, foot):
            d = [np.sum((g[k][0] - foot.last[k]) ** 2) for k in g if k in foot.last]
            return float(np.mean(d)) if d else None

        c = [[cost(g, f) for f in self.feet] for g in groups]
        if groups[0] and groups[1]:
            same = [c[0][0], c[1][1]]
            swap = [c[0][1], c[1][0]]
            if None not in same and None not in swap and sum(swap) < sum(same):
                return [groups[1], groups[0]]
            return list(groups)
        g = 0 if groups[0] else 1           # at most one labelled foot has contacts
        if not groups[g]:
            return [{}, {}]
        c0, c1 = c[g]
        if c0 is not None and c1 is not None and ((g == 0 and c1 < c0) or (g == 1 and c0 < c1)):
            return [groups[1], groups[0]]
        return list(groups)

    def _offset(self, f: int, kind: int, frame_offsets):
        own = self.feet[f].offset(kind, self.offset_min_n)
        if own is not None:
            return own
        other = self.feet[1 - f].offset(kind, self.offset_min_n)
        if other is not None:
            return other
        return frame_offsets[1 - f].get(kind)

    def _heels(self, feet_groups):
        """Per physical foot: (heel estimate, covariance) or None; then learn offsets and positions."""
        frame_offsets = []
        for g in feet_groups:   # same-frame heel - toe offsets, a fallback before anything is learned
            fo = {}
            if 0 in g:
                for k in (1, 2):
                    if k in g:
                        fo[k] = (g[0][0] - g[k][0], g[0][1] + g[k][1])
            frame_offsets.append(fo)
        heels = []
        for f, g in enumerate(feet_groups):
            est = [g[0]] if 0 in g else []
            for k in (1, 2):
                if k in g:
                    off = self._offset(f, k, frame_offsets)
                    if off is not None:
                        est.append((g[k][0] + off[0], g[k][1] + off[1]))
            heels.append(fuse(est))
        for f, g in enumerate(feet_groups):   # learn after use: an estimate never sees its own frame
            for k, (p, _) in g.items():
                self.feet[f].last[k] = p
            for k, o in frame_offsets[f].items():
                self.feet[f].offsets[k].append(o[0])
        return heels

    def measure(self, keypoints, scores=None):
        """Heel-midpoint measurement of one frame: (z [x, y], R 2x2) or None (no floor contact)."""
        heels = self._heels(self._assign(self._groups(keypoints, scores)))
        a, b = heels
        if a is not None and b is not None:
            return (a[0] + b[0]) / 2, (a[1] + b[1]) / 4
        one = a if a is not None else b
        if one is None:
            return None
        return one[0], one[1] + np.eye(2) * self.half_step_m ** 2

    # ---------- Kalman filter ----------
    def _predict(self, t):
        dt = t - self.t_x
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.accel_sd ** 2
        Q1 = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = Q1
        Q[np.ix_([1, 3], [1, 3])] = Q1
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t_x = t

    def _init(self, t, z, R):
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.zeros((4, 4))
        self.P[:2, :2] = R
        self.P[2, 2] = self.P[3, 3] = 1.5 ** 2     # walking speed unknown at the first frame
        self.t_x = self.t_meas = t
        self.n_reject = 0

    def _update(self, t, z, R):
        """Kalman update with a chi-square gate (2 dof): an implausible jump is skipped (the filter
        coasts); `max_rejects` in a row means the filter, not the data, is wrong, so it restarts."""
        S = self.P[:2, :2] + R
        innov = z - self.x[:2]
        if float(innov @ np.linalg.solve(S, innov)) > self.gate_chi2:
            self.n_reject += 1
            if self.n_reject >= self.max_rejects:
                self._init(t, z, R)
            return
        K = self.P[:, :2] @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.P = (np.eye(4) - K @ np.eye(2, 4)) @ self.P
        self.P = (self.P + self.P.T) / 2
        self.t_meas, self.n_reject = t, 0

    def push(self, t, keypoints, scores=None):
        t = float(t)
        if self.t_prev is not None and t - self.t_prev > self.max_gap_s:
            self._reset_filter()                       # frames stopped: never bridge the gap
        self.t_prev = t
        m = self.measure(keypoints, scores)
        if self.x is None:
            if m is None:
                self.reason = "no confident heel/toe keypoint"
                return None, None
            self._init(t, *m)
            self.reason = None
        else:
            self._predict(t)
            if m is not None:
                self._update(t, *m)
            if t - self.t_meas > self.max_coast_s:
                self._reset_filter()
                self.reason = "no floor contact for longer than max_coast_s"
                return None, None
            self.reason = None if self.t_meas == t else "coasting"
        pos = self.x[:2].copy()
        vel_sd = float(np.sqrt(max(self.P[2, 2], self.P[3, 3])))
        vel = self.x[2:].copy() if vel_sd <= self.max_vel_sd else None
        return pos, vel
