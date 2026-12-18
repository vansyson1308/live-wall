"""Off-plane 3D position of the ball. Agent-owned (system side). Gates AC-2.16..2.20.

The camera is calibrated (intrinsics + pose relative to the wall, from the projector-camera
calibration in M5). The ball's diameter is known (it is our kit ball: an accidental ruler, MAGE), so
its apparent radius gives metric depth: Z = f * R / r. WildTrack3D (arXiv 2612.12963) predicts the 3D
centre as a projected offset plus a depth correction; the same structure works here with depth from
size instead of a 1.28 B-parameter network (which stays offline, D-004).

Baseline: ignores depth and intersects the viewing ray with the wall plane (z = 0), and always says
the motion is planar. It is right only for O3 (on the wall).
"""
from __future__ import annotations

import numpy as np

BALL_RADIUS_M = 0.033   # the kit ball; same value the catalogue lists as ball_diameter / 2


class OffPlaneEstimator:
    def __init__(self, cam):
        self.cam = cam              # has f_px, cx, cy, pos (camera centre, world m; looks along -z)
        self.track = []

    def push(self, t: float, centre_px, radius_px: float):
        """-> (x, y, z) metres in the wall frame, or None."""
        u, v = centre_px
        d = self.cam.pos[2]                         # depth of the wall plane
        x = self.cam.pos[0] + (u - self.cam.cx) * d / self.cam.f_px
        y = self.cam.pos[1] - (v - self.cam.cy) * d / self.cam.f_px
        p = (x, y, 0.0)
        self.track.append((t, p))
        return p

    def planar(self) -> bool | None:
        """End of clip: does the ball move in a plane parallel to the wall (2D graphs valid)?"""
        return True
