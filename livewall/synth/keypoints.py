"""Synthetic Halpe26 pose keypoints for the walk-the-graph path. PROTECTED (AGENTS.md).

Exact 3D foot geometry projected through a pinhole camera, with the error modes pose models have:
pixel noise, low-confidence frames, left/right swaps. Feet follow a planted-stance gait (one foot
fixed on the floor while the other swings at 2x body speed), so the body position is the mean of
the feet, the ankles sit at a per-walker height above the floor (6–11 cm), and heels/toes touch the
floor. The pose model itself is benchmarked on real recordings in M6 (docs/SPEC.md §5.2).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from livewall.synth.scenes import Walker

# Halpe26 indices
L_ANKLE, R_ANKLE = 15, 16
L_BIGTOE, R_BIGTOE, L_SMALLTOE, R_SMALLTOE, L_HEEL, R_HEEL = 20, 21, 22, 23, 24, 25
N_KP = 26


@dataclass(frozen=True)
class PinholeCamera:
    f_px: float = 900.0
    cx: float = 640.0
    cy: float = 360.0
    height_m: float = 1.2     # camera height above floor
    pitch_deg: float = 12.0   # looking down
    standoff_m: float = 5.0   # camera sits this far along +X from the floor origin, facing -X

    def project(self, P: np.ndarray) -> np.ndarray:
        """P: (N,3) floor-frame points (X along the walk axis, Y lateral, Z up)."""
        P = np.asarray(P, float)
        d = np.stack([self.standoff_m - P[:, 0], P[:, 1], P[:, 2] - self.height_m], 1)
        p = np.radians(self.pitch_deg)
        fwd = d[:, 0] * np.cos(p) - d[:, 2] * np.sin(p)
        down = -(d[:, 0] * np.sin(p) + d[:, 2] * np.cos(p))
        right = d[:, 1]
        return np.stack([self.cx + self.f_px * right / fwd, self.cy + self.f_px * down / fwd], 1)


def floor_marks(cam: PinholeCamera):
    pts = np.array([[0.0, -1.0], [0.0, 1.0], [3.5, 1.0], [3.5, -1.0]])
    img = cam.project(np.hstack([pts, np.zeros((4, 1))]))
    return img, pts


def _feet_x(walker: Walker, t: np.ndarray, f_step=1.8):
    """Planted-stance gait: feet alternate swing (2x body speed) / stance (still). Exact mean = body."""
    dt = t[1] - t[0]
    body = walker.pos(t)[:, 0]
    v = np.gradient(body, dt)
    phase = (np.floor(t * 2 * f_step).astype(int) % 2)  # which foot swings
    xl = np.empty_like(t)
    xr = np.empty_like(t)
    xl[0] = xr[0] = body[0]
    for i in range(1, len(t)):
        step = 2 * v[i - 1] * dt
        xl[i] = xl[i - 1] + (step if phase[i - 1] == 0 else 0.0)
        xr[i] = xr[i - 1] + (step if phase[i - 1] == 1 else 0.0)
    corr = body - (xl + xr) / 2            # remove numerical drift; keeps mean exact
    return xl + corr, xr + corr, v


def walker_keypoints(walker: Walker, cam: PinholeCamera, fps=30.0, noise_px=2.0,
                     lowconf_p=0.03, swap_p=0.02, seed=0):
    """Yields (t, keypoints[26,2], scores[26], gt_body_x_m)."""
    rng = np.random.default_rng(seed)
    ankle_h = rng.uniform(0.06, 0.11)
    n = int(walker.duration * fps)
    t = np.arange(n) / fps
    xl, xr, v = _feet_x(walker, t)
    body = walker.pos(t)[:, 0]
    facing = -1.0   # students face the wall to watch their graph (walking away = backwards); SPEC §5.2
    for i in range(n):
        kp = np.zeros((N_KP, 2))
        sc = np.full(N_KP, 0.9)
        # x = heel floor contact. Ground truth body position = midpoint of the two heels.
        for (x, y, A, H, T1, T2) in ((xl[i], 0.11, L_ANKLE, L_HEEL, L_BIGTOE, L_SMALLTOE),
                                     (xr[i], -0.11, R_ANKLE, R_HEEL, R_BIGTOE, R_SMALLTOE)):
            pts = np.array([[x + 0.06 * facing, y, ankle_h],          # ankle (above the floor)
                            [x, y, 0.0],                              # heel
                            [x + 0.21 * facing, y - 0.02, 0.0],       # big toe
                            [x + 0.18 * facing, y + 0.03, 0.0]])      # small toe
            img = cam.project(pts) + rng.normal(0, noise_px, (4, 2))
            kp[[A, H, T1, T2]] = img
        if rng.random() < swap_p:  # left/right identity swap of the whole foot group
            L = [L_ANKLE, L_HEEL, L_BIGTOE, L_SMALLTOE]
            R = [R_ANKLE, R_HEEL, R_BIGTOE, R_SMALLTOE]
            kp[L + R] = kp[R + L]
        for j in (L_ANKLE, R_ANKLE, L_HEEL, R_HEEL, L_BIGTOE, R_BIGTOE, L_SMALLTOE, R_SMALLTOE):
            if rng.random() < lowconf_p:
                sc[j] = 0.1
        yield t[i], kp, sc, float(body[i])
