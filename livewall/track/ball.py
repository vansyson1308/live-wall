"""Ball tracker with priors: what a ball can look like, and what it cannot.

The colour-only baseline (`base.BaselineColorTracker`) initialises on the LARGEST ball-coloured blob.
In a classroom that is usually not the ball: an orange poster, a hand under a warm white balance,
our own projection. This tracker scores every ball-coloured candidate with priors the system
legitimately has, and initialises / re-acquires only on candidates that pass them:

- **size**: learned at the first lock, then adapted only from whole, round, saturated, nearly still
  views (a blurred ball is narrower in the colour mask), within `auto_clamp` of the first estimate.
  With `ball_radius_px` (the ball's size on the wall, from the calibration: `wall_radius`) a blob of that size
  is always acceptable, and nothing smaller. A ball in front of the wall looks larger, so a larger disc is
  accepted too, but only if nothing of the size on the wall is in view: the known size decides between
  candidates, it does not rule out the only one.
- **shape**: a ball is a disc when it is slow, and a motion-blur capsule (width ~ the ball diameter)
  when it is fast. A static blob cannot be elongated (blur needs motion): an elongated candidate
  must have moved along its streak since the previous frame -- something was behind it then and is
  gone now, and nothing was where it is (static dashes in a row are not a streak). Round candidates
  must fill their enclosing circle (rejects square/rectangular patches).
- **colour**: a per-clip colour model learned from the locked ball (its median saturation). Before
  the lock a prior asks for a clearly saturated orange (skin, even under a warm cast, is less
  saturated than a ball); after the lock the acquisition threshold follows the learned ball (once
  it was seen whole and still). Paler candidates are taken only by a live track and only where motion
  blur or the prediction explains it.
- **motion / background**: ball-coloured structures that fail the priors (posters, merged blobs)
  get a local, gain-normalised background model. When the ball crosses one, it is measured from
  the pixels that differ from that background (it is never inferred from the motion model); a ghost
  left where the ball rested before it was tracked is told apart (the frame looks like the structure
  again there).
- **outline** (only with `ball_radius_px`): a ball that is partly hidden, or touches something of its
  colour, when it is first seen is no disc, but the free part of its edge is still an arc of the known
  radius (`ball_outline`). Clearly more than half a circle is enough where something visibly covers all of
  the rest (no wall is seen there: a cut-off sticker has nothing over it); where the ball merges with a
  poster, all but a neck must be free (else a corner or a bar would do). Without a track a blob is
  judged so once, when it appears, and not if that place looked the same before.
- **partial views**: the learned ball half hidden by an occluder edge (a convex piece of a disc of
  the learned size and colour that came into view after the ball was last seen, within `cut_keep_s`
  of it) can re-acquire the track; a blob narrower than the ball updates the filter with a noise of
  half the missing width.
- **our own projection** (`proj_mask`, docs/SPEC.md §4.3): the trail we draw lands on the positions
  shown a few frames earlier, i.e. on the ball whenever it is slow. `unproject.ProjectionModel` learns
  from the stream how our light changes the wall; inside the gate around the prediction, mask pixels
  that light explains are read as neutral, pixels it cannot explain and that deviate towards the
  ball's learnt colour are read as ball. A candidate recovered from under our light is believed only
  as the continuation of the track (never acquired), and is not used to learn the ball's size or
  colour. Elsewhere, and until the model and the ball's colour are known, the mask is blanked.

Acquisition, one rule: a track searches its gate with relaxed shape priors (paler candidates only
while it is live, i.e. fewer than `max_coast` misses); whenever its prediction is not shown (see
below) the strict priors may also (re-)acquire -- inside the gate while the track is live, so a
ball unseen for a frame is not swapped for another ball-like object, and anywhere once it is not
(or with no track). A blob that already stood elsewhere when the ball was last measured is another
object: a live track never goes on with it. When the track is dropped (`max_keep` misses) an auto-learnt size and colour
are forgotten, so a wrong first lock (another orange object, or the same ball first seen much
nearer the camera) cannot lock the ball out.

A constant-acceleration Kalman filter (image pixels) gates the association; after a gap its velocity
is re-learnt over the time since the last measurement. A wrong coast is scored as a false lock
(D-010), so the prediction is shown only while it is precise (its standard deviation below
`coast_sigma_r` ball radii, also under our own projection by default), for at most `max_coast`
frames, and only once the track has been seen moving (a diameter from where it was found): a ball
still since it was found is held or resting, and when it vanishes it was covered or thrown, so its
place is not known -- unless our own projection hides it, which hides a resting ball as well. A ball
predicted outside the picture has left it: nothing is shown, and the track ends like any lost one.
Coasted detections are flagged `predicted=True` so the wall does not derive a velocity from them.

System code: sees only camera images, timestamps and the projector mask (never the referee).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import cv2
import numpy as np

from livewall.track.base import Detection
from livewall.track.unproject import ProjectionModel

_K3 = np.ones((3, 3), np.uint8)
_OUTLINE_R = 14.0             # an outline is measured in a picture scaled so that the ball has this radius (px)
_RAYS = 48                    # and in this many directions
_RAY = np.stack([np.cos(np.arange(_RAYS) * 2 * np.pi / _RAYS), np.sin(np.arange(_RAYS) * 2 * np.pi / _RAYS)])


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
    mec_r: float = 0.0            # radius of the minimum enclosing circle (pixel extent)
    solidity: float = 1.0         # contour area / convex hull area (a disc, or a disc cut by a line, ~1)
    cut: bool = False             # acquired as a partly hidden ball (cut disc), not as a whole one
    born: float | None = None     # time since which the same blob (place and size) has been in view
    colour: np.ndarray | None = None   # distractors only: median gain-normalised BGR of their pixels
    spread: float = 0.0                # distractors only: median sum|BGR - colour| over their pixels
    lit: float = 0.0                   # share of its pixels recovered from under our own projection

    def covers(self, xy) -> bool:
        """Is the point `xy` within the blob's length and width?"""
        d = xy - self.centre
        across = d[0] * self.axis[1] - d[1] * self.axis[0]
        return abs(d @ self.axis) <= self.length / 2 and abs(across) <= max(self.width / 2, 2)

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
    if abs(mu11) > 1e-9:
        ax = np.array([mu11, lmax - mu20])
    else:                               # symmetric: the long side is horizontal or vertical
        ax = np.array([1.0, 0.0]) if mu20 >= mu02 else np.array([0.0, 1.0])
    ax = ax / max(np.linalg.norm(ax), 1e-9)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts = np.vstack(cnts) if cnts else None
    rad, solidity = np.sqrt(a / np.pi), 1.0
    if pts is not None and len(pts) >= 3:
        _, rad = cv2.minEnclosingCircle(pts)
        rad += 0.5   # pixel centres -> pixel extent
        fill = float(a / (np.pi * rad * rad))
        big = max(cnts, key=cv2.contourArea)
        hull = cv2.contourArea(cv2.convexHull(big))
        solidity = float(cv2.contourArea(big) / hull) if hull > 0 else 1.0
    else:
        fill = 1.0
    s = sat_roi[comp > 0]
    sat = float(np.median(s)) if s.size else 0.0
    h, w = comp.shape
    return Candidate(np.array([cx + x0, cy + y0]), float(a), 4 * np.sqrt(lmin), 4 * np.sqrt(lmax), ax,
                     sat, fill, (x0, y0, w, h), sub, mec_r=float(rad), solidity=solidity)


def wall_radius(H_img_from_wall, radius_m: float):
    """The radius (px) that a ball of `radius_m` metres on the wall has in the picture, as a function of its place
    (x, y) there. From the wall calibration alone: it is the wall's scale along the direction in which the wall
    does not come nearer (a ball, unlike the wall, is not foreshortened when the camera looks from the side)."""
    H = np.asarray(H_img_from_wall, float)
    n = np.hypot(H[2, 0], H[2, 1])
    level = np.array([H[2, 1], -H[2, 0]]) / n if n > 0 else np.array([1.0, 0.0])
    k = (np.linalg.inv(H)[2] * radius_m * np.linalg.norm(H[:2, :2] @ level)).tolist()     # 1 / depth, times that
    return lambda xy: max(float(abs(k[0] * xy[0] + k[1] * xy[1] + k[2])), 1.0)


def _outline_kernel() -> np.ndarray:
    """High where a ring just inside the ball's edge is ball coloured and a ring just outside it is not."""
    n = int(_OUTLINE_R) + 3
    d = np.hypot(*np.mgrid[-n:n + 1, -n:n + 1])
    inner, outer = (d <= _OUTLINE_R - 1) & (d >= 0.6 * _OUTLINE_R), (d >= _OUTLINE_R + 1) & (d <= n)
    return inner / inner.sum() - outer / outer.sum()


_OUTLINE_KERNEL = _outline_kernel()


def ball_outline(mask: np.ndarray, clear: np.ndarray):
    """The circle of about the radius `_OUTLINE_R` that the edge of `mask` (uint8, 1 = ball coloured) follows
    furthest: (centre, radius, length of its longest unbroken arc in degrees), or None. An edge counts only
    where the pixels beyond it can be judged (`clear`, uint8)."""
    m = mask.astype(np.float32)
    score = cv2.filter2D(m, -1, _OUTLINE_KERNEL, borderType=cv2.BORDER_CONSTANT)
    c, r = np.array(cv2.minMaxLoc(score, mask)[3], float), _OUTLINE_R
    steps, rays = np.arange(0.6 * r, 1.5 * r, 0.25, np.float32), np.arange(_RAYS)
    for tol in (0.25 * r, 0.13 * r, 0.1 * r):                     # fit a circle to the arc, look again from its centre
        x, y = (c[:, None, None] + _RAY[..., None] * steps).astype(np.float32)
        on = cv2.remap(m, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) >= 0.5
        seen = cv2.remap(clear, x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        out = np.minimum((~on).argmax(1), len(steps) - 1)         # first step beyond the edge
        edge = steps[out] - 0.125
        ok = on[:, 0] & (np.abs(edge - r) <= tol)
        for k in range(5):                                        # and nothing ball coloured for one more pixel
            beyond = np.minimum(out + k, len(steps) - 1)
            ok &= ~on[rays, beyond] & seen[rays, beyond]
        run, whole = rays, ok | np.roll(ok, 1) & np.roll(ok, -1)  # noise may break it at a single ray
        if not whole.all():                                       # the longest run of rays, round the clock
            ends = np.flatnonzero(~whole)
            gap = np.diff(np.r_[ends, ends[0] + _RAYS])
            k = int(gap.argmax())
            run = (ends[k] + 1 + np.arange(gap[k] - 1)) % _RAYS
        if len(run) < _RAYS // 4:
            return None
        on_it = run[ok[run]]
        r, *move = np.linalg.lstsq(np.c_[np.ones(len(on_it)), _RAY[:, on_it].T], edge[on_it], rcond=None)[0]
        c = c + np.clip(move, -0.4 * _OUTLINE_R, 0.4 * _OUTLINE_R)
    return c, float(r), 360.0 * len(run) / _RAYS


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
        self.z_last = None      # last measurement and its time (the state also advances when coasting)
        self.t_last = None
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
            self.t = self.t_last = t
            self.z_last = z
            return 0.0
        x, P = self.predict(t)
        R = np.eye(2) * rr
        nu = z - x[:2]
        S = P[:2, :2] + R
        nis = float(nu @ np.linalg.solve(S, nu))
        if nis > self.nis_manoeuvre:
            # manoeuvre (impact, release, a hand): the motion model no longer holds, so the velocity
            # and acceleration are re-learnt from the new measurements instead of being trusted. The
            # finite difference spans the time since the last measurement: after a gap (occlusion,
            # misses) the jump happened over all of it, not over the last frame
            dt = max(t - self.t_last, 1e-4)
            sv = float(np.linalg.norm(nu)) / dt
            x = x.copy()
            x[2:4] = (z - self.z_last) / dt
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
        self.t = self.t_last = t
        self.z_last = z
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
        if self.ref is None or self.ref.shape != grid.shape:     # first frame, or the camera changed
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

    def knows(self, image, g, roi, on) -> bool:
        """Do the pixels `on` (bool mask) of the roi look as they did when this place was learnt?"""
        self._alloc(image.shape)
        x0, y0, x1, y1 = roi
        diff = np.abs(image[y0:y1, x0:x1][on].astype(np.float32) / g - self.B[y0:y1, x0:x1][on]).sum(1)
        return bool(((diff <= self.tau()) & (self.valid[y0:y1, x0:x1][on] > 0)).mean() >= 0.8)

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

    ball_radius_px: the radius of a ball on the wall: a number, or a function of the place (x, y) in the
    picture (`wall_radius`; a camera beside the projector sees the near end of the wall up to 1.6 times larger
    than the middle). None = learn it at the first lock; it is then kept within `auto_clamp` of that first
    estimate and within `radius_range`, and forgotten when the track is dropped, so a wrong first lock cannot
    lock the real ball out.
    """

    name = "ball"

    def __init__(self, ball_radius_px=None, hsv_lo=(0, 120, 60), hsv_hi=(25, 255, 255),
                 sat_prior=145.0, sat_learned_frac=0.8, min_area=10, max_coast=6, coast_sigma_r=0.8,
                 coast_sigma_masked_r=0.8, max_keep=24, use_proj_mask=True, radius_range=(2.5, 40.0),
                 max_speed_d=150.0, auto_clamp=(0.7, 1.4), cut_keep_s=2.0):
        self.wall_r = ball_radius_px if callable(ball_radius_px) else lambda xy: ball_radius_px
        self.r_known = ball_radius_px is not None
        self.lo, self.hi = np.array(hsv_lo, np.uint8), np.array(hsv_hi, np.uint8)
        self.sat_prior, self.sat_learned_frac = float(sat_prior), float(sat_learned_frac)
        self.min_area, self.max_coast, self.coast_sigma_r = min_area, max_coast, coast_sigma_r
        self.coast_sigma_masked_r = coast_sigma_masked_r
        self.max_keep, self.use_proj_mask = max_keep, use_proj_mask
        self.radius_range = radius_range
        self.max_speed_d = max_speed_d     # ball diameters per second (150 D/s ~ 10 m/s for a 6.6 cm ball)
        self.auto_clamp = auto_clamp
        self.cut_keep_s = cut_keep_s       # how long a lost ball's model may recognise it partly hidden
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.kf = KalmanCA()
        self.misses = 0
        self.locked = False
        self.r = None                  # current radius estimate (px) where the track is, None without one
        self.r0 = None                 # radius at the first lock of the current model (anchor of the clamp)
        self.sat_ball = None           # learned median saturation of the (round) ball
        self.sat_clean = False         # learnt from a whole, still view (only then may it lower `sat_prior`)
        self.model_last = None         # (r, sat_ball, sat_clean, t) of the last dropped track: cut discs only
        self.prev_cands: list[Candidate] = []
        self.prev_all: list[Candidate] = []   # every colour blob of the previous frame, structures too
        self.now = None
        self.frame_size = None         # (height, width) the track's pixel coordinates belong to
        self.wait = 0                  # frames left without a lock after a change of picture size
        self.last = None               # last accepted measurement (Candidate)
        self.t_meas = None             # its time
        self.origin = None             # where the current track was first measured
        self.moved = False             # has it been seen moving (away from `origin`)?
        self.bg = _LocalBackground()
        self.pm = ProjectionModel()
        self.ball_bgr = None           # learned gain-normalised colour of the ball seen in clean views
        self._proj = None

    # ------------------------------------------------------------------ priors
    def _diam(self, at=None):
        """Diameter (px) of the ball: of the track, else of a ball on the wall at the point `at`, else None."""
        r = self.r if self.r is not None or at is None else self.wall_r(at)
        return None if r is None else 2.0 * r

    def _sat_acquire(self):
        """Saturation a candidate needs to be acquired: the prior, lowered by a learnt colour only if
        that came from a whole, still view (a pale blurred first view must not admit skin)."""
        if self.sat_ball is None or not self.sat_clean:
            return self.sat_prior
        return min(self.sat_prior, self.sat_learned_frac * self.sat_ball)

    def _size_ok(self, c: Candidate, lo=0.6, hi=1.4) -> bool:
        D, (r0, r1) = self._diam(c.centre), self.radius_range
        if D is None or self.r is None and c.width < 2 * r0:       # too few pixels to tell a ball by
            return 2 * r0 <= c.width <= 2 * r1
        if lo * D <= c.width <= hi * D:
            return True
        if not self.r_known:
            return False
        on_wall = 2.0 * self.wall_r(c.centre)          # the size it has on the wall is always right
        return lo * on_wall <= c.width <= hi * on_wall or self._larger(c) and c.width <= 2 * r1

    def _larger(self, c: Candidate) -> bool:
        """Is `c`, looked at without a track, larger than the ball on the wall? It may be the ball in front of the wall,
        so it is judged as if the size were not known, but anything that has the size on the wall is preferred."""
        return self.r_known and self.r is None and c.width > 1.4 * 2.0 * self.wall_r(c.centre)

    def _moved_like_streak(self, c: Candidate, cands=()) -> bool:
        """An elongated blob is a ball only if it moved along its streak since the last frame: a blob of
        the previous frame lies behind it along its axis, that blob is gone now, and nothing was where
        `c` is (static marks in a row, e.g. dashed tape, are all still in place). With the ball's radius given also:
        both of its ends moved (of a bar that an arm begins to cover one end stays), and neither place is inside
        another blob."""
        streak = c.length - c.width
        same = max(2.0, 0.25 * c.width)
        if any(np.linalg.norm(p.centre - c.centre) < same for p in self.prev_cands):
            return False                                   # it was already there
        for p in self.prev_cands:
            d = c.centre - p.centre
            n = float(np.linalg.norm(d))
            if not (0.3 * streak <= n <= 3.0 * streak + c.width and abs(d @ c.axis) >= 0.8 * n
                    and 0.6 * c.width <= p.width <= 1.6 * c.width):
                continue
            if not self.r_known:
                stays = any(np.linalg.norm(q.centre - p.centre) < same for q in cands)
            else:
                stays = n - abs(c.length - p.length) / 2 < 0.3 * streak \
                    or any(q is not c and q.covers(p.centre) for q in cands) \
                    or any(q is not p and q.covers(c.centre) for q in self.prev_cands)
            if not stays:
                return True
        return False

    def is_ball_like(self, c: Candidate, cands=()) -> bool:
        """Strict priors, used to (re-)acquire without a track."""
        if c.sat < self._sat_acquire() or c.sub and c.area < 0.3 * np.pi * (c.width / 2) ** 2:
            return False
        if not self._size_ok(c):
            return False
        if c.elong <= 1.4:
            return c.disc_fill >= 0.68 and c.area >= 0.45 * np.pi * (c.width / 2) ** 2
        if c.elong > 8 or self.r_known and c.solidity < 0.9:     # a blurred ball is solid, a piece of a letter is not
            return False
        return self._moved_like_streak(c, cands)

    def _kept_model(self):
        """The model of the last dropped track, for `cut_keep_s` after its ball was last seen, else None."""
        m = self.model_last
        return m if m is not None and self.now is not None and self.now - m[3] <= self.cut_keep_s else None

    def is_cut_disc(self, c: Candidate) -> bool:
        """The learnt ball partly hidden by an occluder edge: a convex piece of a disc of the learnt
        size, at least ~a third of it, as saturated as the learnt ball, that came into view after the
        ball was last measured (a sticker or the visible corner of a poster was already there, the same
        shape at the same place, while the ball was seen elsewhere). Needs a learnt model: the current
        track's, or the last dropped track's for `cut_keep_s` after it was last seen. Never where our
        own projection cuts it."""
        if self.sat_ball is not None:
            r, sat, seen = self.r, self.sat_ball, self.t_meas
        elif self._kept_model() is not None:
            r, sat, _, seen = self.model_last
        else:
            return False
        if r is None or sat is None or c.sub or self._touches_proj(c):
            return False
        if c.born is not None and seen is not None and c.born <= seen:
            return False
        D = 2.0 * r
        return (c.sat >= self.sat_learned_frac * sat and 0.8 * D <= c.length <= 1.25 * D
                and 0.35 * D <= c.width <= 0.85 * D and 0.3 <= c.area / (np.pi * r * r) <= 0.8
                and c.mec_r <= 0.6 * D and c.solidity >= 0.9)

    def _date_blobs(self, blobs, t):
        """Carry each blob's `born` time over from the same blob (place and size) of the last frame."""
        for c in blobs:
            same = max(2.0, 0.25 * c.width)
            c.born = next((p.born for p in self.prev_all if np.linalg.norm(p.centre - c.centre) < same
                           and abs(p.area - c.area) <= 0.25 * c.area), t)

    def _stood_beside(self, c: Candidate) -> bool:
        """Was `c` already there, somewhere else, when the ball was last measured? Then it is another
        object. Only a ball that was not seen whole can have a second part there, within one diameter
        (behind a pole, a net)."""
        if self.last is None or self.t_meas is None or c.born is None or c.born > self.t_meas:
            return False
        D = self._diam(c.centre)
        n = float(np.linalg.norm(c.centre - self.last.centre))
        return n > D or n >= 0.5 * D and self.last.area >= 0.7 * np.pi * (D / 2) ** 2

    def _plausible_when_tracking(self, c: Candidate, max_streak: float) -> bool:
        """Relaxed priors for a gated candidate (partial occlusion, blur, vignette). A streak cannot be
        longer than the distance the ball travels in one frame period (exposure <= frame period)."""
        D = self._diam(c.centre)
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

    def _misled(self, cands) -> bool:
        """Does the track follow something larger than the ball on the wall that has never moved, while something as
        large as the ball there, and as saturated, is in view beside it?"""
        if not self.r_known or self.moved or self.r <= 1.4 * self.wall_r(self.last.centre):
            return False
        return any(c.width <= 1.4 * 2.0 * self.wall_r(c.centre) and c.lit < 0.5
                   and c.sat >= self.sat_learned_frac * self.sat_ball and self.is_ball_like(c, cands)
                   and np.linalg.norm(c.centre - self.last.centre) > self.r + c.width / 2 for c in cands)

    def _is_distractor(self, c: Candidate) -> bool:
        """Ball-coloured structure that can never be the ball as a whole (poster, merged blob)."""
        D = self._diam(c.centre)
        if D is None or self._larger(c):   # size unknown yet: what is not a disc is not acquirable as a whole
            return (c.width > 2 * self.radius_range[1] or c.area > np.pi * self.radius_range[1] ** 2
                    or c.elong > 1.4 or c.disc_fill < 0.68)
        return c.width > 1.6 * D or c.area > np.pi * (D / 2) ** 2 * 3 + D * max(c.length - c.width, 0)

    # ------------------------------------------------------------------ detection
    def _candidates(self, image, proj_mask, g, patch=None):
        """Colour components of the camera image. What we projected is blanked, except inside `patch`
        (x0, y0, BGR: the gate around the prediction, with our own light explained away)."""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, self.lo, self.hi)
        if self.use_proj_mask and proj_mask is not None:
            m[proj_mask > 0] = 0
        if patch is not None:
            x0, y0, bgr = patch
            h, w = bgr.shape[:2]
            hp = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            hsv[y0:y0 + h, x0:x0 + w] = hp
            m[y0:y0 + h, x0:x0 + w] = cv2.inRange(hp, self.lo, self.hi)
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
            if patch is not None and proj_mask is not None:
                c.lit = float((proj_mask[y:y + h, x:x + w][comp > 0] > 0).mean())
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

    def _outlined(self, image, hsv, cmask, g, b: Candidate, near=None):
        """The ball in the blob `b`, known by its outline although something hides a part of it or touches it
        (0 or 1 candidates). Only with the ball's radius given: an arc of just any size proves little. Not what
        looked the same before (the round end of a bar, when an arm covers the rest)."""
        at = b.centre if near is None else near[0]
        r = self._diam(at) / 2
        if r < 4.5 or b.area < 1.5 * r * r or b.lit >= 0.5:
            return []
        x0, y0, x1, y1 = self._box(b, r + 4, cmask.shape)
        if near is not None:                         # a live track: only about where it is expected
            zone = self._ball_zone(at, 2.5 * r + 4, cmask.shape)
            x0, y0, x1, y1 = max(x0, zone[0]), max(y0, zone[1]), min(x1, zone[2]), min(y1, zone[3])
            if x1 - x0 < 2 * r or y1 - y0 < 2 * r:
                return []
        part, on = image[y0:y1, x0:x1], cmask[y0:y1, x0:x1] > 0
        size = (round((x1 - x0) * _OUTLINE_R / r), round((y1 - y0) * _OUTLINE_R / r))
        fine = cv2.cvtColor(cv2.resize(part, size, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2HSV)
        mask = cv2.morphologyEx(cv2.inRange(fine, self.lo, self.hi), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        clear = np.ones_like(mask)
        if self._proj is not None:
            clear = np.uint8(cv2.resize(self._proj[y0:y1, x0:x1], size, interpolation=cv2.INTER_NEAREST) == 0)
        found = ball_outline(np.uint8(mask > 0) & clear, clear)
        if found is None or not 0.85 <= found[1] / _OUTLINE_R <= 1.2:
            return []
        centre, r, arc = (found[0] + 0.5) * r / _OUTLINE_R - 0.5 + (x0, y0), found[1] * r / _OUTLINE_R, found[2]
        dy, dx = np.mgrid[y0:y1, x0:x1] - centre[::-1, None, None]
        far = np.hypot(dx, dy)
        disc = on & (far <= r + 1)
        if not disc.any() or self.bg.knows(image, g, (x0, y0, x1, y1), disc):
            return []
        if disc.sum() < 0.9 * b.area:                # it touches something of its colour: all but a neck is free
            if arc < 270:
                return []
        else:                                        # something hides a part: all of that part, no wall is seen there
            to_arc = dx * (b.centre[0] - centre[0]) + dy * (b.centre[1] - centre[1]) > 0
            hidden = (far <= r - 1) & (cv2.dilate(np.uint8(on), _K3) == 0)
            wall = (far >= r + 2) & (far <= r + 4) & ~on & to_arc
            if arc < 205 or hidden.sum() < 3 or wall.sum() < 3:
                return []
            other = np.abs(cv2.blur(part, (3, 3))[hidden] - np.median(part[wall], 0)).sum(1) >= self.bg.tau_min
            if other.mean() < 0.9:
                return []
        c = measure_component(disc.astype(np.uint8), x0, y0, hsv[y0:y1, x0:x1, 1])
        learnt = self.sat_ball if self.sat_ball is not None else (self._kept_model() or (0, 0))[1]
        if c is None or c.sat < max(self._sat_acquire(), self.sat_learned_frac * learnt):    # a warm-lit hand is paler
            return []
        c.centre, c.cut = centre, True
        return [c]

    @staticmethod
    def _box(c, pad, shape):
        x, y, w, h = c.bbox
        return (max(0, int(x - pad)), max(0, int(y - pad)),
                min(shape[1], int(x + w + pad)), min(shape[0], int(y + h + pad)))

    @staticmethod
    def _ball_zone(centre, half, shape):
        """Box (x0, y0, x1, y1) of the picture's pixels within `half` of a point. A predicted point may lie
        outside the picture; if nothing of the box is in it, the box is empty (x1 == x0 or y1 == y0), never
        negative: as the end of a slice, a negative number counts from the far side of the picture."""
        (x, y), (h, w) = centre, shape[:2]
        x0, y0 = min(max(int(x - half), 0), w), min(max(int(y - half), 0), h)
        return x0, y0, max(min(int(x + half + 1), w), x0), max(min(int(y + half + 1), h), y0)

    def _explain_projection(self, raw, g, box):
        """How the colour detector should read our own projection inside `box` (the gate around the
        prediction): mask pixels our light over the wall explains become neutral grey, pixels it
        cannot explain and that deviate towards the ball's colour take the ball's learnt colour, an
        outer band measured to receive no light stays as captured. Returns (x0, y0, patch BGR), or
        None (the mask stays blanked) until the projection model and the ball's colour are known, and
        when no part of the gate is in the picture (the ball is predicted outside it)."""
        pm = self._proj
        x0, y0, x1, y1 = box
        if pm is None or not self._sees_under_projection() or x1 <= x0 or y1 <= y0:
            return None
        res = self.pm.ball_residual(raw, g, pm, self.ball_bgr, box, fill_sigma=max(self._diam() or 8.0, 4.0) / 2,
                                    looks_like_ball=self._looks_like_ball)
        if res is None:
            return None
        ball, plain = res
        patch = raw[y0:y1, x0:x1].copy()
        patch[(pm[y0:y1, x0:x1] > 0) & (plain == 0)] = 128
        patch[ball > 0] = np.clip(self.ball_bgr * g, 0, 255).astype(np.uint8)
        return x0, y0, patch

    def _looks_like_ball(self, bgr: np.ndarray) -> np.ndarray:
        """Colour test of the detector itself, for a list of BGR pixels: inside the ball's colour box
        and about as saturated as the learnt ball."""
        hsv = cv2.cvtColor(bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        box = np.all((hsv >= self.lo) & (hsv <= self.hi), axis=1)
        return box & (hsv[:, 1] >= 0.8 * (self.sat_ball if self.sat_ball is not None else self.sat_prior))

    def _sees_under_projection(self) -> bool:
        return self.pm.ready and self.ball_bgr is not None

    def _learn_colour(self, raw, g, c: Candidate):
        """Median colour of a clean, round, unprojected view of the ball (its central disc)."""
        r = 0.6 * (self.r or c.width / 2)
        x, y = c.centre
        x0, y0, x1, y1 = self._ball_zone(c.centre, r, raw.shape)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disc = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
        if disc.sum() < 3:
            return
        col = np.median(raw[y0:y1, x0:x1][disc].astype(np.float32), 0) / g
        self.ball_bgr = col if self.ball_bgr is None else 0.9 * self.ball_bgr + 0.1 * col

    # ------------------------------------------------------------------ main loop
    def update(self, image, t, proj_mask=None):
        if not np.isfinite(t):           # no time, no motion model: the frame is ignored
            warnings.warn(f"frame time {t}: the frame is ignored", stacklevel=2)
            return None
        if self.frame_size is not None and self.frame_size != image.shape[:2]:
            # Another picture size: nothing learnt in pixels holds any more. After a live track the next lock
            # waits as long as after a lost one, so that it is not taken for the same track going on.
            wait = max(self.max_coast - self.misses, 0) if self.locked else self.wait
            self.reset()
            self.wait = wait
        self.frame_size = image.shape[:2]
        if self.wait > 0:
            self.wait -= 1
            return None
        if self.use_proj_mask and proj_mask is not None and proj_mask.shape[:2] != self.frame_size:
            # what we projected is not known: any ball seen may be the one we drew
            warnings.warn(f"projector mask {proj_mask.shape[:2]} does not fit the picture {self.frame_size}: "
                          "nothing is measured", stacklevel=2)
            return self._coast(t)
        self.now = t
        self._proj = proj_mask if self.use_proj_mask else None
        raw = image
        g = self.bg.gain(raw)
        shape = image.shape
        pred = self.kf.predict(t) if self.locked else None
        D = self._diam() or 2 * self.radius_range[0]
        patch = None
        if pred is not None and self._proj is not None:
            # under our own light the ball is looked for only where the track says it may be
            box = self._ball_zone(pred[0][:2], self._gate(pred, t - self.kf.t, D, t) + D, shape)
            patch = self._explain_projection(raw, g, box)
            if patch is not None:
                x0, y0, bgr = patch
                image = raw.copy()
                image[y0:y0 + bgr.shape[0], x0:x0 + bgr.shape[1]] = bgr
        hsv, cmask, cands, big = self._candidates(image, proj_mask, g, patch)
        self._date_blobs(cands + big, t)
        if pred is not None and self._misled(cands):
            self._forget()
            self.locked, pred = False, None

        # One rule for acquiring and re-acquiring. A track looks in its gate with relaxed shape priors
        # (partial views, blur, structures), always with the learnt colour. Whenever no prediction is
        # shown, the strict priors may also (re-)acquire: inside the gate while the track is live (the
        # same ball, unseen for a frame or two, must not be swapped for another ball-like object), and
        # anywhere once it is not (`max_coast` misses); a lock elsewhere restarts the filter.
        chosen, speed_px = None, 0.0
        if pred is not None:
            dt = t - self.kf.t
            speed_px = float(np.linalg.norm(pred[0][2:4])) * dt
            chosen = self._associate(image, hsv, cmask, g, pred, dt, cands, big, D, t)
        if chosen is None and (pred is None or not self._coast_shown(pred, proj_mask)):
            live = pred is not None and self.misses < self.max_coast
            near = (pred[0][:2], self._gate(pred, t - self.kf.t, D, t)) if live else None
            chosen = self._acquire(image, hsv, cmask, g, cands, big, near)
            if chosen is not None and pred is not None and not live:
                self.locked = False          # a fresh lock elsewhere: the old track is gone
                speed_px = 0.0

        # learn the background of static ball-coloured structures, never where the ball is or may be
        exclude = []
        if chosen is not None:
            exclude.append(self._box(chosen, D / 2 + 4, shape))
        if pred is not None:
            exclude.append(self._ball_zone(pred[0][:2], D + 4, shape))
        bars = [c for c in cands if self.r_known and c.elong > 1.4 and c.born < t]        # a ball's streak does not stay
        for b in big + bars:
            self.bg.update(image, g, self._box(b, (self._diam(b.centre) or D) + 4, shape), exclude)
        if self._proj is not None:
            self.pm.observe(raw, g, self._proj, exclude)

        self.prev_cands = [c for c in cands if self._size_ok(c, 0.5, 1.6)]
        self.prev_all = cands + big
        if chosen is not None:
            if chosen.lit == 0 and not chosen.sub and not chosen.cut and chosen.elong <= 1.25 \
                    and chosen.disc_fill >= 0.68:
                self._learn_colour(raw, g, chosen)
            self._accept(t, chosen, speed_px)
            return Detection(chosen.centre.copy(), conf=1.0)
        return self._coast(t, proj_mask)

    def _associate(self, image, hsv, cmask, g, pred, dt, cands, big, D, t=None):
        """Best plausible candidate inside the gate around the prediction.

        Sources: the colour components, the saturated core of a merged blob, and the background
        difference inside static ball-coloured structures. A candidate less saturated than the learnt
        ball (skin, or the ball blurred over the wall) is admitted only while the track is live (fewer
        than `max_coast` misses), and only as a throw from rest, a streak along the motion, or within
        one diameter of the prediction; among the admitted ones the nearest wins, one seen in the open
        before one recovered from under our own light."""
        x, P = pred
        p = x[:2]
        v = x[2:4]
        speed_px = float(np.linalg.norm(v)) * dt
        sv = float(np.sqrt(max(np.linalg.eigvalsh(P[2:4, 2:4]).max(), 0.0))) * dt
        sig = self.kf.pos_sigma(P)
        gate = self._gate(pred, dt, D, t)
        near_pred = min(max(4.0 * sig, 0.5 * D), D)
        max_streak = 1.2 * (speed_px + 2 * sv)
        live = self.misses < self.max_coast

        def ok(c):
            d = float(np.linalg.norm(c.centre - p))
            if d > gate or self._stood_beside(c) or not self._plausible_when_tracking(c, max_streak) \
                    or not self._aligned(c, v, speed_px, D):
                return False
            if self.sat_ball is not None and c.sat < self.sat_learned_frac * self.sat_ball:
                # desaturated (skin, or the ball blurred over the wall): only for a live track, and only
                # where blur explains it -- thrown from rest (any direction), a streak along the motion,
                # or right where the ball is predicted
                if not live:
                    return False
                if speed_px < 0.3 * D:
                    return True
                if c.length - c.width >= 0.3 * D and abs(float(c.axis @ (v / max(np.linalg.norm(v), 1e-9)))) >= 0.85:
                    return True
                return d <= near_pred
            return True

        near = []
        for c in cands:
            if np.linalg.norm(c.centre - p) > gate:
                continue
            if self._suspicious(c, v, speed_px, D):
                r = self._refine(c, hsv, cmask, p, D)
                if r is not None and ok(r):
                    r.lit = c.lit
                    near.append(r)
                    continue
            if ok(c):
                near.append(c)
        touching = [b for b in big if b.bbox[0] - gate <= p[0] <= b.bbox[0] + b.bbox[2] + gate
                    and b.bbox[1] - gate <= p[1] <= b.bbox[1] + b.bbox[3] + gate]
        roi = self._ball_zone(p, gate, image.shape)
        for b in touching:
            whole = [c for c in self._outlined(image, hsv, cmask, g, b, (p, gate)) if ok(c)] if self.r_known else []
            if whole:                                 # the ball itself, not the part of it that differs from `b`
                near += whole
                continue
            r = self._refine(b, hsv, cmask, p, D)     # the ball merged with a less saturated blob
            if r is not None and ok(r):
                r.lit = b.lit
                near.append(r)
            for c in self._sub_candidates(image, hsv, cmask, g, roi, b):
                if ok(c):
                    c.lit = b.lit
                    near.append(c)
        if not near:
            return None
        # what is recovered from under our own light is weaker evidence than the ball seen in the open
        # (a ball thrown from rest leaves our trail behind, where a fit error may still be claimed)
        seen = [c for c in near if c.lit < 0.5]
        return min(seen or near, key=lambda c: np.linalg.norm(c.centre - p))

    def _gate(self, pred, dt, D, t=None) -> float:
        """Search radius around the prediction: its uncertainty; a ball at rest can be thrown (up to
        `max_speed_d` diameters per second since it was last seen), and a moving one can stop dead or
        bounce (up to twice its per-frame travel). At most 12 diameters."""
        x, P = pred
        speed_px = float(np.linalg.norm(x[2:4])) * dt
        sig = self.kf.pos_sigma(P)
        since = dt if t is None or self.t_meas is None else max(t - self.t_meas, dt)
        throw = D * (1.0 + self.max_speed_d * (since if speed_px < 0.3 * D else dt))
        return float(min(max(4.0 * sig, throw, 2.0 * speed_px + D), 12 * D))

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
        if best is not None and best.area >= 0.75 * c.area:
            best.born = c.born               # still the same blob, not the ball split from a larger one
        return best

    def _acquire(self, image, hsv, cmask, g, cands, big, near=None):
        """Best candidate that passes the strict priors (no track needed); else the learnt ball partly
        hidden by an occluder (cut disc). `near` = (centre, radius) limits the search to a live track's
        gate, where the nearest candidate wins. A candidate recovered from under our own light needs a
        track to be believed."""
        def inside(c):
            return near is None or np.linalg.norm(c.centre - near[0]) <= near[1] and not self._stood_beside(c)

        def close(c):
            return 0.0 if near is None else -float(np.linalg.norm(c.centre - near[0]))

        found = [c for c in cands if inside(c) and self.is_ball_like(c, cands) and c.lit < 0.5]
        ok = [c for c in found if not self._larger(c)]
        if not ok and self.r_known:
            new = [b for b in cands + big if b.born == self.now]       # what stays gets no second chance
            ok = [c for b in new for c in self._outlined(image, hsv, cmask, g, b, near) if inside(c)]
        if not ok:
            for b in big:
                roi = self._box(b, 2, image.shape)
                found += [c for c in self._sub_candidates(image, hsv, cmask, g, roi, b)
                          if inside(c) and self.is_ball_like(c, cands)]
            ok = [c for c in found if not self._larger(c)] or found    # a larger one only if there is no other
        if not ok:
            cut = [c for c in cands + big if inside(c) and self.is_cut_disc(c)]
            if not cut:
                return None
            best = max(cut, key=lambda c: (close(c), c.area))
            best.cut = True
            return best
        if near is not None:
            return max(ok, key=close)

        def score(c):
            D = self._diam(c.centre)
            s = -abs(c.elong - 1.0) + c.sat / 255.0
            if D is not None:
                s -= abs(c.width / D - 1.0)
            return s
        return max(ok, key=score)

    def _accept(self, t, c: Candidate, speed_px: float = 0.0):
        if not self.locked:
            self.kf = KalmanCA()
            self.locked = True
            self.origin, self.moved = c.centre.copy(), False
        if c.cut and self.sat_ball is None and self._kept_model() is not None:
            # the partly hidden ball of the last track: same ball, same model (one known by its outline has the
            # size of a ball on the wall, not the one the last ball had elsewhere or nearer)
            if self.is_cut_disc(c):
                self.r = self.r0 = self.model_last[0]
            self.sat_ball, self.sat_clean = self.model_last[1], self.model_last[2]
        on_wall = self.wall_r(c.centre)
        if self.r is None:              # first lock: the acquired blob sets the scale (no ball looks smaller than
            self.r = self.r0 = float(max(np.clip(c.width / 2, *self.radius_range), on_wall or 0.0))    # on the wall)
        elif self.r_known and self.last is not None:    # the picture's scale changes from place to place
            self.r *= on_wall / self.wall_r(self.last.centre)
        first_colour = self.sat_ball is None
        if first_colour:                # the first view sets the colour model; clean views refine it
            self.sat_ball = c.sat
        # the model (size, colour) learns only from whole, round, saturated, nearly still views seen in
        # the open: a motion-blurred ball is narrower and paler in the colour mask than the ball itself
        D = 2.0 * self.r
        clean = (c.elong <= 1.25 and not c.sub and not c.cut and c.disc_fill >= 0.68 and speed_px < 0.25 * D
                 and 0.75 <= c.width / D <= 1.33
                 and (self.sat_ball is None or c.sat >= self.sat_learned_frac * self.sat_ball)
                 and c.lit == 0)
        # a partial or background-difference blob has a less certain centre; a blob narrower than the
        # ball (cut by an occluder or our projection) may be off by up to half the missing width
        r_meas = 1.0 if clean or c.elong > 1.25 and not c.sub and c.lit == 0 else 4.0
        if c.width < 0.75 * 2 * self.r:
            r_meas = max(r_meas, ((2 * self.r - c.width) / 2) ** 2)
        self.kf.update(t, c.centre, r=r_meas)
        self.t_meas = t
        self.misses = 0
        self.last = c
        if not self.moved and np.linalg.norm(c.centre - self.origin) >= 2 * self.r:
            self.moved = True       # a diameter from where it was found: its motion is measured
        if clean and not self.sat_clean:   # the first whole, still view replaces a blurred first guess
            self.sat_ball, self.sat_clean, first_colour = c.sat, True, True
        if clean:
            r_new = 0.9 * self.r + 0.1 * c.width / 2
            if self.r_known:
                r_new = float(np.clip(r_new, 0.6 * on_wall, self.radius_range[1]))
            else:
                r_new = float(np.clip(r_new, self.auto_clamp[0] * self.r0, self.auto_clamp[1] * self.r0))
                r_new = float(np.clip(r_new, *self.radius_range))
            self.r = r_new
            if not first_colour:
                self.sat_ball = 0.9 * self.sat_ball + 0.1 * c.sat

    def _forget(self):
        """The track is dropped: its size and colour model stop gating acquisition (a wrong first lock,
        or the same ball first seen much nearer, must not lock the ball out). The model is kept aside
        only to recognise the same ball partly hidden (cut disc)."""
        if self.sat_ball is not None and self.r is not None:
            self.model_last = (self.r, self.sat_ball, self.sat_clean, self.t_meas)
        self.r = self.r0 = None
        self.sat_ball, self.sat_clean = None, False
        self.ball_bgr = None            # the colour looked for under our own light goes with it

    def _coast(self, t, proj_mask=None):
        """No measurement: show the prediction only while it is still precise (D-010): its SD must stay
        below `coast_sigma_r` radii (`coast_sigma_masked_r` under our own projection; by default the
        same, since everything shown is scored), for at most `max_coast` frames, and only for a track
        seen moving: a ball still since it was found that then vanishes was covered or thrown, unless
        our own projection hides it."""
        if not self.locked:
            return None
        self.misses += 1
        self.kf.coast(t)
        if self.misses > self.max_keep:
            self.locked = False
            self.last = None
            self._forget()
            return None
        # A ball outside the picture cannot be seen there: its coast runs on, so that nothing else is taken for
        # the same live track any sooner, but it is not shown.
        if self._shown(self.kf.x, self.kf.P, self.misses, proj_mask) and self._in_picture(self.kf.x[:2]):
            return Detection(self.kf.x[:2].copy(), conf=0.0, predicted=True)
        return None

    def _masked(self, xy, proj_mask) -> bool:
        """Is the predicted ball under our own projection (we know why it is not seen)?"""
        r = (self._diam(xy) or 2 * self.radius_range[0]) / 2
        return bool(self.use_proj_mask and proj_mask is not None and self._under_mask(proj_mask, xy, r) >= 0.5)

    def _coast_limit(self, xy, proj_mask) -> float:
        """Largest position SD (px) at which a prediction is still shown."""
        r = (self._diam(xy) or 2 * self.radius_range[0]) / 2
        return (self.coast_sigma_masked_r if self._masked(xy, proj_mask) else self.coast_sigma_r) * r

    def _shown(self, x, P, misses, proj_mask) -> bool:
        """Is a coast of `misses` frames with state (x, P) shown? For at most `max_coast` frames, while
        the prediction is precise, and -- unless it is hidden by our own projection -- only for a track
        seen moving."""
        return ((self.moved or self._masked(x[:2], proj_mask)) and misses <= self.max_coast
                and self.kf.pos_sigma(P) <= self._coast_limit(x[:2], proj_mask))

    def _in_picture(self, xy) -> bool:
        """Is a point (px) in the picture? Pixel centres are whole numbers, so its edges are at -0.5."""
        h, w = self.frame_size
        return -0.5 <= xy[0] < w - 0.5 and -0.5 <= xy[1] < h - 0.5

    def _coast_shown(self, pred, proj_mask) -> bool:
        """Would this frame show the coasted prediction (if nothing is measured)?"""
        return self._shown(pred[0], pred[1], self.misses + 1, proj_mask)

    @staticmethod
    def _under_mask(mask, c, r) -> float:
        """Share of the disc (c, r) covered by the projector mask."""
        x0, y0, x1, y1 = BallTracker._ball_zone(c, r, mask.shape)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disc = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= r * r
        return float((mask[y0:y1, x0:x1][disc] > 0).mean()) if disc.any() else 0.0
