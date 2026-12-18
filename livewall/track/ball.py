"""Ball tracker with priors: what a ball can look like, and what it cannot.

The colour-only baseline (`base.BaselineColorTracker`) initialises on the LARGEST ball-coloured blob.
In a classroom that is usually not the ball: an orange poster, a hand under a warm white balance,
our own projection. This tracker scores every ball-coloured candidate with priors the system
legitimately has, and initialises / re-acquires only on candidates that pass them:

- **size**: the ball's apparent radius `ball_radius_px` (from the wall calibration and the kit
  ball's diameter, if known) or, when None, learned at the first lock from a round candidate.
  The estimate keeps adapting (clamped) from clean, round measurements.
- **shape**: a ball is a disc when it is slow, and a motion-blur capsule (width ~ the ball diameter)
  when it is fast. A static blob cannot be elongated (blur needs motion): an elongated candidate
  must have moved consistently with its streak since the previous frame. Round candidates must
  fill their enclosing circle (rejects square/rectangular patches).
- **colour**: a per-clip colour model learned from the locked ball (its median saturation). Before
  the lock a prior asks for a clearly saturated orange (skin, even under a warm cast, is less
  saturated than a ball); after the lock the acquisition threshold follows the learned ball.
- **motion / background**: ball-coloured structures that fail the priors (posters, merged blobs)
  get a local, gain-normalised background model. When the ball crosses one, it is measured from
  the pixels that differ from that background (it is never inferred from the motion model).

A constant-acceleration Kalman filter (image pixels) gates the association. A blob narrower than
the ball (cut by an occluder) updates it with a noise of half the missing width, so a partial view
does not drag the velocity. It coasts only while the predicted position is still precise (its
standard deviation below `coast_sigma_r` ball radii, `coast_sigma_masked_r` while the prediction
lies under our own projection, for at most `max_coast` frames): a wrong coast is scored as a false
lock (D-010). Coasted detections are flagged `predicted=True` so the wall does not derive a
velocity from them.

System code: sees only camera images, timestamps and the projector mask (never the referee).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from livewall.track.base import Detection

_K3 = np.ones((3, 3), np.uint8)


@dataclass
class Candidate:
    """One ball-coloured connected component, measured in image pixels."""
    centre: np.ndarray            # (2,) centroid x, y
    area: float                   # pixels
    width: float                  # 4*sqrt(minor variance): the diameter of a disc or of a streak
    length: float                 # 4*sqrt(major variance)
    axis: np.ndarray              # (2,) unit vector of the major axis
    sat: float                    # median HSV saturation of its pixels
    disc_fill: float              # area / area of the minimum enclosing circle (disc ~0.85, square ~0.64)
    bbox: tuple                   # x, y, w, h
    sub: bool = False             # measured inside a static ball-coloured structure (background difference)
    colour: np.ndarray | None = None   # distractors only: median gain-normalised BGR of their pixels
    spread: float = 0.0                # distractors only: median sum|BGR - colour| over their pixels

    @property
    def elong(self) -> float:
        return self.length / max(self.width, 1e-6)


def measure_component(comp: np.ndarray, x0: int, y0: int, sat_roi: np.ndarray, sub=False) -> Candidate | None:
    """Features of one binary component given as a uint8 ROI mask (1 = pixel), offset (x0, y0)."""
    m = cv2.moments(comp, binaryImage=True)
    a = m["m00"]
    if a < 3:
        return None
    cx, cy = m["m10"] / a, m["m01"] / a
    mu20, mu02, mu11 = m["mu20"] / a, m["mu02"] / a, m["mu11"] / a
    tr, det = mu20 + mu02, mu20 * mu02 - mu11 * mu11
    disc = np.sqrt(max(tr * tr / 4 - det, 0.0))
    lmax, lmin = tr / 2 + disc, max(tr / 2 - disc, 0.0)
    if abs(mu11) > 1e-9 or abs(mu20 - lmax) > 1e-9:
        ax = np.array([mu11, lmax - mu20]) if abs(mu11) > 1e-9 else np.array([1.0, 0.0])
    else:
        ax = np.array([1.0, 0.0])
    ax = ax / max(np.linalg.norm(ax), 1e-9)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts = np.vstack(cnts) if cnts else None
    if pts is not None and len(pts) >= 3:
        _, rad = cv2.minEnclosingCircle(pts)
        rad += 0.5   # pixel centres -> pixel extent
        fill = float(a / (np.pi * rad * rad))
    else:
        fill = 1.0
    s = sat_roi[comp > 0]
    sat = float(np.median(s)) if s.size else 0.0
    h, w = comp.shape
    return Candidate(np.array([cx + x0, cy + y0]), float(a), 4 * np.sqrt(lmin), 4 * np.sqrt(lmax), ax,
                     sat, fill, (x0, y0, w, h), sub)


class KalmanCA:
    """Constant-acceleration Kalman filter in image pixels, state [x, y, vx, vy, ax, ay].

    Process noise is white jerk with power spectral density `jerk_psd` (px^2/s^5), the discretised
    continuous model, so the filter trusts a constant acceleration (gravity, a smooth swing) and
    predicts well over short gaps. An innovation far outside its covariance (impact, release, a
    throw) inflates the covariance for that update so the filter re-converges instead of lagging.
    """

    def __init__(self, jerk_psd=3e6, r=1.0, v0=1500.0, a0=3000.0, nis_manoeuvre=16.0):
        self.jerk_psd, self.r, self.v0, self.a0 = jerk_psd, r, v0, a0
        self.nis_manoeuvre = nis_manoeuvre
        self.x = None
        self.P = None
        self.t = None
        self.H = np.zeros((2, 6))
        self.H[0, 0] = self.H[1, 1] = 1.0

    def _FQ(self, dt):
        F3 = np.array([[1, dt, dt * dt / 2], [0, 1, dt], [0, 0, 1]])
        Q3 = self.jerk_psd * np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6],
                                       [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                                       [dt ** 3 / 6, dt ** 2 / 2, dt]])
        I2 = np.eye(2)
        return np.kron(F3, I2), np.kron(Q3, I2)

    def predict(self, t):
        """(x, P) predicted at time t, or None before the first measurement."""
        if self.x is None:
            return None
        F, Q = self._FQ(max(t - self.t, 1e-4))
        return F @ self.x, F @ self.P @ F.T + Q

    def update(self, t, z, r=None) -> float:
        """Measurement z (px) at t; returns the normalised innovation squared (0 for the first)."""
        z = np.asarray(z, float)
        rr = self.r if r is None else r
        if self.x is None:
            self.x = np.array([z[0], z[1], 0, 0, 0, 0], float)
            self.P = np.diag([rr, rr, self.v0 ** 2, self.v0 ** 2, self.a0 ** 2, self.a0 ** 2]).astype(float)
            self.t = t
            return 0.0
        x, P = self.predict(t)
        R = np.eye(2) * rr
        nu = z - x[:2]
        S = P[:2, :2] + R
        nis = float(nu @ np.linalg.solve(S, nu))
        if nis > self.nis_manoeuvre:
            # manoeuvre (impact, release, a hand): the motion model no longer holds, so the velocity
            # and acceleration are re-learnt from the new measurements instead of being trusted
            dt = max(t - self.t, 1e-4)
            sv = float(np.linalg.norm(nu)) / dt
            x = x.copy()
            x[2:4] = (z - self.x[:2]) / dt     # finite difference from the last estimate
            x[4:6] = 0.0
            P = P.copy()
            P[2:, :] = 0.0
            P[:, 2:] = 0.0
            P[0, 0] += float(nu @ nu) / 2
            P[1, 1] += float(nu @ nu) / 2
            P[2, 2] = P[3, 3] = sv * sv + self.v0 ** 2 / 100
            P[4, 4] = P[5, 5] = self.a0 ** 2
            S = P[:2, :2] + R
        K = P @ self.H.T @ np.linalg.inv(S)
        self.x = x + K @ nu
        self.P = (np.eye(6) - K @ self.H) @ P
        self.P = (self.P + self.P.T) / 2
        self.t = t
        return nis

    def coast(self, t):
        pr = self.predict(t)
        if pr is not None:
            self.x, self.P = pr
            self.t = t

    def pos_sigma(self, P=None) -> float:
        P = self.P if P is None else P
        return float(np.sqrt(max(np.linalg.eigvalsh(P[:2, :2]).max(), 0.0)))


class _LocalBackground:
    """Gain-normalised background image, kept only where it is needed: around ball-coloured
    structures that are not the ball. Lets the tracker measure the ball where it crosses one."""

    def __init__(self, alpha_bg=0.2, alpha_fg=0.03, tau_min=24.0):
        self.alpha_bg, self.alpha_fg, self.tau_min = alpha_bg, alpha_fg, tau_min
        self.B = None          # float32 HxWx3, image / gain
        self.valid = None      # uint8 HxW
        self.ref = None        # sparse grey grid for the gain estimate
        self.noise = None      # running median of |I/g - B| (sum over channels) on background pixels

    def gain(self, image: np.ndarray) -> float:
        grid = image[4::16, 4::16].astype(np.float32).mean(2)
        if self.ref is None:
            self.ref = grid
            return 1.0
        ok = self.ref > 20
        g = float(np.median(grid[ok] / self.ref[ok])) if ok.any() else 1.0
        g = g if np.isfinite(g) and g > 0.2 else 1.0
        self.ref += 0.05 * (grid / g - self.ref)
        return g

    def _alloc(self, shape):
        if self.B is None or self.B.shape[:2] != shape[:2]:
            self.B = np.zeros(shape, np.float32)
            self.valid = np.zeros(shape[:2], np.uint8)

    def tau(self) -> float:
        return max(self.tau_min, 4.0 * self.noise) if self.noise is not None else 3 * self.tau_min

    def update(self, image, g, roi, exclude):
        """Blend the frame into B inside roi=(x0, y0, x1, y1), except inside the boxes of `exclude`."""
        self._alloc(image.shape)
        x0, y0, x1, y1 = roi
        if x1 <= x0 or y1 <= y0:
            return
        cur = image[y0:y1, x0:x1].astype(np.float32) / g
        B = self.B[y0:y1, x0:x1]
        v = self.valid[y0:y1, x0:x1]
        keep = np.ones(v.shape, bool)
        for (ex0, ey0, ex1, ey1) in exclude:
            a0, b0 = max(ex0 - x0, 0), max(ey0 - y0, 0)
            a1, b1 = min(ex1 - x0, x1 - x0), min(ey1 - y0, y1 - y0)
            if a1 > a0 and b1 > b0:
                keep[b0:b1, a0:a1] = False
        diff = np.abs(cur - B).sum(2)
        old = (v > 0) & keep
        if old.any():
            d = diff[old]
            med = float(np.median(d))
            self.noise = med if self.noise is None else 0.9 * self.noise + 0.1 * med
        fg = diff > self.tau()
        alpha = np.where(fg, self.alpha_fg, self.alpha_bg).astype(np.float32)[..., None]
        newB = np.where(old[..., None], B + alpha * (cur - B), B)
        fresh = (v == 0) & keep
        newB[fresh] = cur[fresh]
        self.B[y0:y1, x0:x1] = newB
        v[fresh] = 1

    def foreground(self, image, g, roi, fill_colour, fill_spread) -> np.ndarray:
        """uint8 mask in roi: 1 where the frame differs from what the structure looks like without the
        ball. Where no clean view was learnt yet (first frames, where the ball sat), the structure's own
        median colour stands in for it (a spatial prediction, compared with the structure's spread)."""
        self._alloc(image.shape)
        x0, y0, x1, y1 = roi
        cur = image[y0:y1, x0:x1].astype(np.float32) / g
        valid = self.valid[y0:y1, x0:x1] > 0
        diff_t = np.abs(cur - self.B[y0:y1, x0:x1]).sum(2)
        diff_s = np.abs(cur - np.asarray(fill_colour, np.float32)).sum(2)
        tau_s = max(self.tau_min, 4.0 * fill_spread)
        return np.where(valid, diff_t > self.tau(), diff_s > tau_s).astype(np.uint8)

    def is_ghost(self, image, g, x, y, comp, colour, spread) -> bool:
        """A difference blob left where the ball used to be (it was partly learnt into the
        background): there the frame looks like the structure again, within the structure's own
        spread, while the learnt background does not. The ball itself does not look like the
        structure (else it would not differ from the background there)."""
        h, w = comp.shape
        on = comp > 0
        valid = (self.valid[y:y + h, x:x + w] > 0) & on
        if valid.sum() < 0.5 * on.sum():
            return False            # mostly measured against the structure's colour: no learnt view
        col = np.asarray(colour, np.float32)
        d_cur = float(np.median(np.abs(image[y:y + h, x:x + w][valid].astype(np.float32) / g - col).sum(1)))
        d_bg = float(np.median(np.abs(self.B[y:y + h, x:x + w][valid] - col).sum(1)))
        return d_cur <= max(self.tau_min, 4.0 * spread) and d_cur < d_bg


class BallTracker:
    """Colour candidates + size/shape/colour/motion priors + background difference + Kalman gating.

    ball_radius_px: expected apparent radius of the ball (None = learn it at the first lock).
    """

    name = "ball"

    def __init__(self, ball_radius_px: float | None = None, hsv_lo=(0, 120, 60), hsv_hi=(25, 255, 255),
                 sat_prior=145.0, sat_learned_frac=0.8, min_area=10, max_coast=6, coast_sigma_r=0.8,
                 coast_sigma_masked_r=2.0, max_keep=24, use_proj_mask=True, radius_range=(2.5, 40.0), max_speed_d=150.0):
        self.prior_r = None if ball_radius_px is None else float(ball_radius_px)
        self.lo, self.hi = np.array(hsv_lo, np.uint8), np.array(hsv_hi, np.uint8)
        self.sat_prior, self.sat_learned_frac = float(sat_prior), float(sat_learned_frac)
        self.min_area, self.max_coast, self.coast_sigma_r = min_area, max_coast, coast_sigma_r
        self.coast_sigma_masked_r = coast_sigma_masked_r
        self.max_keep, self.use_proj_mask = max_keep, use_proj_mask
        self.radius_range = radius_range
        self.max_speed_d = max_speed_d     # ball diameters per second (150 D/s ~ 10 m/s for a 6.6 cm ball)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.kf = KalmanCA()
        self.misses = 0
        self.locked = False
        self.r = self.prior_r          # current radius estimate (px), None until known
        self.sat_ball = None           # learned median saturation of the (round) ball
        self.prev_cands: list[Candidate] = []
        self.last = None               # last accepted measurement (Candidate)
        self.bg = _LocalBackground()
        self._proj = None

    # ------------------------------------------------------------------ priors
    def _diam(self):
        return 2.0 * self.r if self.r is not None else None

    def _sat_acquire(self):
        if self.sat_ball is None:
            return self.sat_prior
        return min(self.sat_prior, self.sat_learned_frac * self.sat_ball)

    def _size_ok(self, c: Candidate, lo=0.6, hi=1.4) -> bool:
        D = self._diam()
        if D is None:
            r0, r1 = self.radius_range
            return 2 * r0 <= c.width <= 2 * r1
        return lo * D <= c.width <= hi * D

    def _moved_like_streak(self, c: Candidate) -> bool:
        """An elongated blob is a ball only if it moved along its streak since the last frame."""
        streak = c.length - c.width
        for p in self.prev_cands:
            d = c.centre - p.centre
            n = float(np.linalg.norm(d))
            if 0.3 * streak <= n <= 3.0 * streak + c.width and abs(d @ c.axis) >= 0.8 * n \
                    and 0.6 * c.width <= p.width <= 1.6 * c.width:
                return True
        return False

    def is_ball_like(self, c: Candidate) -> bool:
        """Strict priors, used to (re-)acquire without a track."""
        if c.sat < self._sat_acquire() or c.sub and c.area < 0.3 * np.pi * (c.width / 2) ** 2:
            return False
        if not self._size_ok(c):
            return False
        if c.elong <= 1.4:
            return c.disc_fill >= 0.68 and c.area >= 0.45 * np.pi * (c.width / 2) ** 2
        if c.elong > 8:
            return False
        return self._moved_like_streak(c)

    def _plausible_when_tracking(self, c: Candidate, max_streak: float) -> bool:
        """Relaxed priors for a gated candidate (partial occlusion, blur, vignette). A streak cannot be
        longer than the distance the ball travels in one frame period (exposure <= frame period)."""
        D = self._diam()
        if D is None:
            return True
        # a sliver is acceptable only where our own projection explains the missing part
        min_w = 0.15 * D if self._touches_proj(c) else 0.3 * D
        if c.sub:
            # a background-difference blob also holds the ball's soft edge and the one-pixel ring added
            # by the closing, so it is measured against a slightly larger disc
            D = D + 2.0
        if c.width > 1.6 * D or c.width < min_w:
            return False
        if c.length - c.width > max_streak + 0.5 * D:
            return False
        max_area = np.pi * (D / 2) ** 2 * 1.6 + D * max(c.length - c.width, 0.0) * 1.3
        return c.area <= max_area

    def _touches_proj(self, c: Candidate) -> bool:
        pm = self._proj
        if pm is None:
            return False
        x, y, w, h = c.bbox
        x0, y0 = max(x - 2, 0), max(y - 2, 0)
        return bool((pm[y0:y + h + 2, x0:x + w + 2] > 0).any())

    def _is_distractor(self, c: Candidate) -> bool:
        """Ball-coloured structure that can never be the ball as a whole (poster, merged blob)."""
        D = self._diam()
        if D is None:   # size unknown yet: anything that is not a disc is not acquirable as a whole
            return (c.width > 2 * self.radius_range[1] or c.area > np.pi * self.radius_range[1] ** 2
                    or c.elong > 1.4 or c.disc_fill < 0.68)
        return c.width > 1.6 * D or c.area > np.pi * (D / 2) ** 2 * 3 + D * max(c.length - c.width, 0)

    # ------------------------------------------------------------------ detection
    def _candidates(self, image, proj_mask, g):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, self.lo, self.hi)
        if self.use_proj_mask and proj_mask is not None:
            m[proj_mask > 0] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _K3)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        sat = hsv[..., 1]
        cands, big = [], []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < self.min_area:
                continue
            comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
            c = measure_component(comp, x, y, sat[y:y + h, x:x + w])
            if c is None:
                continue
            if self._is_distractor(c):
                px = image[y:y + h, x:x + w][comp > 0][::4].astype(np.float32) / g
                c.colour = np.median(px, 0)
                c.spread = float(np.median(np.abs(px - c.colour).sum(1)))
                big.append(c)
            else:
                cands.append(c)
        return hsv, m, cands, big

    def _sub_candidates(self, image, hsv, cmask, g, roi, struct: Candidate):
        """Ball candidates inside a static ball-coloured structure: saturated pixels that differ from
        the background there."""
        x0, y0, x1, y1 = roi
        if x1 - x0 < 3 or y1 - y0 < 3:
            return []
        fg = self.bg.foreground(image, g, roi, struct.colour, struct.spread)
        core = (hsv[y0:y1, x0:x1, 1] >= self._sat_acquire() * 0.9).astype(np.uint8)
        e = fg & core & (cmask[y0:y1, x0:x1] > 0)
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, _K3)
        e = cv2.morphologyEx(e, cv2.MORPH_OPEN, _K3)
        n, lab, st, _ = cv2.connectedComponentsWithStats(e, connectivity=8)
        out = []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < self.min_area:
                continue
            comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
            c = measure_component(comp, x0 + x, y0 + y, hsv[y0 + y:y0 + y + h, x0 + x:x0 + x + w, 1], sub=True)
            if c is not None and not self._is_distractor(c) \
                    and not self.bg.is_ghost(image, g, x0 + x, y0 + y, comp, struct.colour, struct.spread):
                out.append(c)
        return out

    @staticmethod
    def _box(c, pad, shape):
        x, y, w, h = c.bbox
        return (max(0, int(x - pad)), max(0, int(y - pad)),
                min(shape[1], int(x + w + pad)), min(shape[0], int(y + h + pad)))

    def _ball_zone(self, centre, half, shape):
        x, y = centre
        return (max(0, int(x - half)), max(0, int(y - half)), min(shape[1], int(x + half + 1)),
                min(shape[0], int(y + half + 1)))

    # ------------------------------------------------------------------ main loop
    def update(self, image, t, proj_mask=None):
        self._proj = proj_mask if self.use_proj_mask else None
        g = self.bg.gain(image)
        hsv, cmask, cands, big = self._candidates(image, proj_mask, g)
        shape = image.shape
        pred = self.kf.predict(t) if self.locked else None
        D = self._diam() or 2 * self.radius_range[0]

        chosen = None
        if pred is not None:
            chosen = self._associate(image, hsv, cmask, g, pred, t - self.kf.t, cands, big, D)
        if chosen is None and (pred is None or self.misses >= self.max_coast):
            chosen = self._acquire(image, hsv, cmask, g, cands, big)
            if chosen is not None and pred is not None:
                self.locked = False          # a fresh lock elsewhere: the old track is gone

        # learn the background of static ball-coloured structures, never where the ball is or may be
        exclude = []
        if chosen is not None:
            exclude.append(self._box(chosen, D / 2 + 4, shape))
        if pred is not None:
            exclude.append(self._ball_zone(pred[0][:2], D + 4, shape))
        for b in big:
            self.bg.update(image, g, self._box(b, D + 4, shape), exclude)

        self.prev_cands = [c for c in cands if self._size_ok(c, 0.5, 1.6)]
        if chosen is not None:
            self._accept(t, chosen)
            return Detection(chosen.centre.copy(), conf=1.0)
        return self._coast(t, proj_mask)

    def _associate(self, image, hsv, cmask, g, pred, dt, cands, big, D):
        """Best plausible candidate inside the gate around the prediction.

        Sources: the colour components, the saturated core of a merged blob, and the background
        difference inside static ball-coloured structures. A candidate less saturated than the learnt
        ball (skin, or the ball blurred over the wall) is admitted only where the ball is predicted
        or when it is a streak along the motion; among the admitted ones the nearest wins."""
        x, P = pred
        p = x[:2]
        v = x[2:4]
        speed_px = float(np.linalg.norm(v)) * dt
        sv = float(np.sqrt(max(np.linalg.eigvalsh(P[2:4, 2:4]).max(), 0.0))) * dt
        sig = self.kf.pos_sigma(P)
        # a ball can be thrown from rest (up to `max_speed_d` diameters per second), stop dead or bounce
        # (up to twice its per-frame travel) within one frame
        gate = float(min(max(4.0 * sig, D * (1.0 + self.max_speed_d * dt), 2.0 * speed_px + D), 12 * D))
        near_pred = max(4.0 * sig, 0.5 * D)
        max_streak = 1.2 * (speed_px + 2 * sv)

        def ok(c):
            d = float(np.linalg.norm(c.centre - p))
            if d > gate or not self._plausible_when_tracking(c, max_streak) or not self._aligned(c, v, speed_px, D):
                return False
            if self.sat_ball is not None and c.sat < 0.8 * self.sat_ball and d > near_pred \
                    and speed_px >= 0.3 * D:
                # a moving ball that shows up desaturated away from its prediction: only blur along the
                # motion explains that (a ball at rest may be thrown: then any direction is possible)
                return c.length - c.width >= 0.3 * D \
                    and abs(float(c.axis @ (v / max(np.linalg.norm(v), 1e-9)))) >= 0.85
            return True

        near = []
        for c in cands:
            if np.linalg.norm(c.centre - p) > gate:
                continue
            if self._suspicious(c, v, speed_px, D):
                r = self._refine(c, hsv, cmask, p, D)
                if r is not None and ok(r):
                    near.append(r)
                    continue
            if ok(c):
                near.append(c)
        touching = [b for b in big if b.bbox[0] - gate <= p[0] <= b.bbox[0] + b.bbox[2] + gate
                    and b.bbox[1] - gate <= p[1] <= b.bbox[1] + b.bbox[3] + gate]
        roi = (max(0, int(p[0] - gate)), max(0, int(p[1] - gate)),
               min(image.shape[1], int(p[0] + gate + 1)), min(image.shape[0], int(p[1] + gate + 1)))
        for b in touching:
            r = self._refine(b, hsv, cmask, p, D)     # the ball merged with a less saturated blob
            if r is not None and ok(r):
                near.append(r)
            near += [c for c in self._sub_candidates(image, hsv, cmask, g, roi, b) if ok(c)]
        if not near:
            return None
        return min(near, key=lambda c: np.linalg.norm(c.centre - p))

    @staticmethod
    def _aligned(c: Candidate, v, speed_px, D) -> bool:
        """Motion blur stretches the ball along its motion: a clearly elongated blob must be aligned
        with the predicted velocity (a hand or a poster edge usually is not)."""
        if c.length - c.width <= 0.6 * D or speed_px < 0.3 * D:
            return True     # round enough, or too slow to tell (the streak-length bound applies)
        return abs(float(c.axis @ (v / np.linalg.norm(v)))) >= 0.85

    def _suspicious(self, c: Candidate, v, speed_px, D) -> bool:
        """A candidate that may be the ball merged with something else."""
        expected = np.pi * (D / 2) ** 2 * 1.3 + D * max(c.length - c.width, 0.0)
        return (c.area > expected or c.width > 1.25 * D or not self._aligned(c, v, speed_px, D)
                or (self.sat_ball is not None and c.sat < 0.8 * self.sat_ball))

    def _refine(self, c: Candidate, hsv, cmask, p, D) -> Candidate | None:
        """Keep only the pixels as saturated as the learned ball (splits the ball from a skin blob
        that passed the colour box under a warm white balance). None if nothing ball-sized is left."""
        if self.sat_ball is None:
            return None
        x, y, w, h = c.bbox
        m = ((hsv[y:y + h, x:x + w, 1] >= 0.8 * self.sat_ball) & (cmask[y:y + h, x:x + w] > 0)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _K3)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        best, bd = None, np.inf
        for i in range(1, n):
            bx, by, bw, bh, a = st[i]
            if a < self.min_area:
                continue
            comp = (lab[by:by + bh, bx:bx + bw] == i).astype(np.uint8)
            r = measure_component(comp, x + bx, y + by, hsv[y + by:y + by + bh, x + bx:x + bx + bw, 1])
            if r is None or r.width < 0.3 * D:
                continue
            d = float(np.linalg.norm(r.centre - p))
            if d < bd:
                best, bd = r, d
        return best

    def _acquire(self, image, hsv, cmask, g, cands, big):
        """Best candidate that passes the strict priors (no track needed)."""
        ok = [c for c in cands if self.is_ball_like(c)]
        if not ok:
            for b in big:
                roi = self._box(b, 2, image.shape)
                ok += [c for c in self._sub_candidates(image, hsv, cmask, g, roi, b) if self.is_ball_like(c)]
        if not ok:
            return None
        D = self._diam()

        def score(c):
            s = -abs(c.elong - 1.0) + c.sat / 255.0
            if D is not None:
                s -= abs(c.width / D - 1.0)
            return s
        return max(ok, key=score)

    def _accept(self, t, c: Candidate):
        if not self.locked:
            self.kf = KalmanCA()
            self.locked = True
        clean = c.elong <= 1.25 and not c.sub and c.disc_fill >= 0.68
        if self.r is None:              # first lock in auto mode: the acquired disc sets the scale
            self.r = c.width / 2
        # a partial or background-difference blob has a less certain centre; a blob narrower than the
        # ball (cut by an occluder or our projection) may be off by up to half the missing width
        r_meas = 1.0 if clean or c.elong > 1.25 and not c.sub else 4.0
        if c.width < 0.75 * 2 * self.r:
            r_meas = max(r_meas, ((2 * self.r - c.width) / 2) ** 2)
        self.kf.update(t, c.centre, r=r_meas)
        self.misses = 0
        self.last = c
        if clean:
            r_new = 0.9 * self.r + 0.1 * c.width / 2
            if self.prior_r is not None:
                r_new = float(np.clip(r_new, 0.6 * self.prior_r, 1.6 * self.prior_r))
            self.r = r_new
            self.sat_ball = c.sat if self.sat_ball is None else 0.9 * self.sat_ball + 0.1 * c.sat

    def _coast(self, t, proj_mask=None):
        """No measurement: show the prediction only while it is still precise (D-010). When the
        predicted ball lies under what we projected ourselves, the ball is hidden by our own light,
        not gone, and the prediction is allowed a looser (still bounded) uncertainty."""
        if not self.locked:
            return None
        self.misses += 1
        self.kf.coast(t)
        if self.misses > self.max_keep:
            self.locked = False
            self.last = None
            return None
        r = self.r or self.radius_range[0]
        limit = self.coast_sigma_r * r
        if self.use_proj_mask and proj_mask is not None and self._under_mask(proj_mask, self.kf.x[:2], r) >= 0.5:
            limit = self.coast_sigma_masked_r * r
        if self.misses <= self.max_coast and self.kf.pos_sigma() <= limit:
            return Detection(self.kf.x[:2].copy(), conf=0.0, predicted=True)
        return None

    @staticmethod
    def _under_mask(mask, c, r) -> float:
        """Share of the disc (c, r) covered by the projector mask."""
        x0, y0 = int(max(c[0] - r, 0)), int(max(c[1] - r, 0))
        x1, y1 = int(min(c[0] + r + 1, mask.shape[1])), int(min(c[1] + r + 1, mask.shape[0]))
        if x1 <= x0 or y1 <= y0:
            return 0.0
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disc = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= r * r
        return float((mask[y0:y1, x0:x1][disc] > 0).mean()) if disc.any() else 0.0
