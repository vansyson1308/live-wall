"""Tracker interface + the baseline ball tracker.

Any tracker (baseline colour tracker, a learned detector, WildTrack3D as an offline
reference) implements `Tracker.update(image, t, proj_mask) -> Detection | None`, so the
bench (livewall/bench.py) can compare them on identical clips and place each one on the
latency-vs-error Pareto front (docs/SPEC.md §6).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np


@dataclass
class Detection:
    px: np.ndarray          # (2,) centre in image pixels
    conf: float
    predicted: bool = False  # True = coasting on the motion model, no measurement this frame


class Tracker(Protocol):
    name: str

    def reset(self) -> None: ...

    def update(self, image: np.ndarray, t: float, proj_mask: np.ndarray | None = None) -> Detection | None: ...


class _CAKalman:
    """Constant-acceleration Kalman filter in image pixels (gating + prediction only)."""

    def __init__(self, q=4000.0, r=1.0):
        self.x = None
        self.P = None
        self.q, self.r = q, r
        self.t = None

    def _F(self, dt):
        F = np.eye(6)
        for i in range(2):
            F[i, 2 + i] = dt
            F[i, 4 + i] = 0.5 * dt * dt
            F[2 + i, 4 + i] = dt
        return F

    def predict(self, t):
        if self.x is None:
            return None
        dt = max(t - self.t, 1e-4)
        F = self._F(dt)
        Q = np.eye(6) * self.q * dt
        return F @ self.x, F @ self.P @ F.T + Q

    def update(self, t, z):
        if self.x is None:
            self.x = np.array([z[0], z[1], 0, 0, 0, 0], float)
            self.P = np.diag([4, 4, 1e5, 1e5, 1e6, 1e6]).astype(float)
            self.t = t
            return
        x, P = self.predict(t)
        Hm = np.zeros((2, 6))
        Hm[0, 0] = Hm[1, 1] = 1
        S = Hm @ P @ Hm.T + np.eye(2) * self.r
        K = P @ Hm.T @ np.linalg.inv(S)
        self.x = x + K @ (np.asarray(z) - Hm @ x)
        self.P = (np.eye(6) - K @ Hm) @ P
        self.t = t

    def coast(self, t):
        pr = self.predict(t)
        if pr is not None:
            self.x, self.P = pr
            self.t = t


class BaselineColorTracker:
    """HSV threshold + connected components + Kalman gating.

    Deliberately simple: it exists so the harness produces real numbers on day one and gives
    the coding agent a floor to beat. `use_proj_mask` = render-aware masking: the system knows
    what it projected, so it ignores those pixels (docs/SPEC.md §4.3).
    """

    name = "baseline_color"

    def __init__(self, hsv_lo=(0, 120, 120), hsv_hi=(22, 255, 255), min_area=12,
                 gate_px=60.0, max_coast=6, use_proj_mask=True):
        self.lo, self.hi = np.array(hsv_lo, np.uint8), np.array(hsv_hi, np.uint8)
        self.min_area, self.gate_px, self.max_coast = min_area, gate_px, max_coast
        self.use_proj_mask = use_proj_mask
        self.kernel = np.ones((3, 3), np.uint8)
        self.reset()

    def reset(self):
        self.kf = _CAKalman()
        self.misses = 0

    def update(self, image, t, proj_mask=None):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, self.lo, self.hi)
        if self.use_proj_mask and proj_mask is not None:
            m[proj_mask > 0] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.kernel)
        n, _, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        cands = [(cents[i], stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)
                 if stats[i, cv2.CC_STAT_AREA] >= self.min_area]

        pred = self.kf.predict(t)
        chosen = None
        if cands:
            if pred is None:
                chosen = max(cands, key=lambda c: c[1])
            else:
                p = pred[0][:2]
                gate = self.gate_px * (1 + self.misses)
                d = [np.linalg.norm(c[0] - p) for c in cands]
                j = int(np.argmin(d))
                if d[j] <= gate:
                    chosen = cands[j]
        if chosen is not None:
            self.kf.update(t, chosen[0])
            self.misses = 0
            return Detection(np.asarray(chosen[0], float), conf=min(1.0, chosen[1] / 200.0))
        self.misses += 1
        if pred is not None and self.misses <= self.max_coast:
            self.kf.coast(t)
            return Detection(self.kf.x[:2].copy(), conf=0.0, predicted=True)
        if self.misses > self.max_coast:
            self.reset()
        return None
