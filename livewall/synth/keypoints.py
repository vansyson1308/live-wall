"""Synthetic pose keypoints for the walk-the-graph path.

Rendering realistic people is out of scope for the synthetic benchmark; instead we project
exact 3D ankle positions through a pinhole camera and add the error modes pose models
actually have (pixel noise, low-confidence frames, left/right swaps). This tests the floor
mapping, filtering and graph pipeline exactly; the pose model itself is benchmarked on
real recordings in the hardware phase (docs/SPEC.md §5.2).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from livewall.floor import L_ANKLE, R_ANKLE
from livewall.synth.scenes import Walker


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
        # camera frame: z forward (towards -X world), x right (= -Y world... choose +Y), y down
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


def walker_keypoints(walker: Walker, cam: PinholeCamera, fps=30.0, noise_px=2.0,
                     lowconf_p=0.03, swap_p=0.02, seed=0):
    """Yields (t, keypoints[17,2], scores[17], gt_x_m)."""
    rng = np.random.default_rng(seed)
    n = int(walker.duration * fps)
    for i in range(n):
        t = i / fps
        x = walker.pos(np.array([t]))[0, 0]
        step = 0.12 * np.sin(2 * np.pi * 1.8 * t)  # feet alternate around the body position
        ank = np.array([[x + step, 0.11, 0.08], [x - step, -0.11, 0.08]])
        kp = np.zeros((17, 2))
        sc = np.full(17, 0.9)
        img = cam.project(ank) + rng.normal(0, noise_px, (2, 2))
        if rng.random() < swap_p:
            img = img[::-1]
        kp[L_ANKLE], kp[R_ANKLE] = img
        for j in (L_ANKLE, R_ANKLE):
            if rng.random() < lowconf_p:
                sc[j] = 0.1
        yield t, kp, sc, x
