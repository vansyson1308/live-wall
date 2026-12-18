"""Closed-loop projector simulation for S4 (projector feedback).

What the wall shows is built from the *tracker's own past outputs*, delayed by the system latency,
plus a virtual ball on its own trajectory — never from ground truth. So a tracker that reads only
`proj_mask` learns nothing about where the real ball is, and a tracker that drifts paints its own
wrong trail onto the wall, exactly as in a classroom.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from livewall.geometry import WallCamera
from livewall.synth.render import BALL_BGR, BALL_RADIUS_M


class ClosedLoopProjector:
    def __init__(self, cam: WallCamera, seed: int, latency_frames: int = 3, trail_len: int = 18,
                 strength: float = 0.85, colour=BALL_BGR):
        self.cam = cam
        self.lat = latency_frames
        self.hist: dict[int, np.ndarray | None] = {}
        self.trail_len = trail_len
        self.strength = strength
        self.colour = np.asarray(colour, np.float32)
        r = np.random.default_rng(50_000 + seed)
        # virtual ball: bounces around the wall, independent of the real ball
        self.vb_p0 = np.array([r.uniform(0.5, cam.width_m - 0.5), r.uniform(0.5, cam.height_m - 0.5)])
        self.vb_v = r.uniform(0.8, 2.0, 2) * r.choice([-1, 1], 2)
        self.r_px = BALL_RADIUS_M * cam.px_per_m()

    def record(self, i: int, xy_m):
        """Call after the tracker processed frame i with the position the wall will display."""
        self.hist[i] = None if xy_m is None else np.asarray(xy_m, float)

    def _virtual_ball(self, t):
        W, H = self.cam.width_m - 0.2, self.cam.height_m - 0.2
        p = self.vb_p0 + self.vb_v * t - 0.1
        p = np.abs(np.mod(p, 2 * np.array([W, H])) - np.array([W, H]))  # triangle-wave bounce
        return p + 0.1

    def __call__(self, i: int, t: float):
        shape = (self.cam.height_px, self.cam.width_px)
        layer = np.zeros(shape, np.uint8)
        last = i - self.lat
        pts = [self.hist.get(k) for k in range(last - self.trail_len, last + 1)]
        pts = [p for p in pts if p is not None]
        if pts:
            for p in self.cam.to_img(np.array(pts)):
                cv2.circle(layer, (int(p[0]), int(p[1])), max(2, int(self.r_px * 0.6)), 255, -1, cv2.LINE_AA)
        vb = self.cam.to_img(self._virtual_ball(t)[None])[0]
        cv2.circle(layer, (int(vb[0]), int(vb[1])), int(self.r_px), 255, -1, cv2.LINE_AA)
        return layer.astype(np.float32) / 255.0 * self.strength, self.colour
