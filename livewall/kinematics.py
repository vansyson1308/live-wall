"""System-side kinematics: what the wall computes live from the tracked positions.

NOT protected — improving the live estimator is part of the work (backlog). Scoring lives in
livewall/metrics/kinematics.py and only sees what this code displays.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy.signal import savgol_filter


def velocity(t: np.ndarray, xy: np.ndarray, window: int = 9, poly: int = 2, max_gap: float = 1.6) -> np.ndarray:
    """Offline Savitzky–Golay derivative, separately on each run of samples without gaps (a gap =
    spacing > max_gap x median spacing). Runs shorter than the window get NaN."""
    t = np.asarray(t, float)
    xy = np.asarray(xy, float)
    out = np.full_like(xy, np.nan)
    if len(t) < poly + 2:
        return out
    dt = float(np.median(np.diff(t)))
    cuts = np.where(np.diff(t) > max_gap * dt)[0] + 1
    for seg in np.split(np.arange(len(t)), cuts):
        w = min(window, len(seg) - (1 - len(seg) % 2))
        if w >= poly + 2 and w >= 5:
            out[seg] = savgol_filter(xy[seg], w, poly, deriv=1, delta=dt, axis=0)
    return out


class LiveKinematics:
    """Causal velocity for display: local quadratic fit over the last `window` samples,
    evaluated at the newest sample. Resets after a gap. Returns None until enough samples."""

    def __init__(self, window: int = 9, max_gap_s: float = 0.05):
        self.window, self.max_gap_s = window, max_gap_s
        self.t: deque = deque(maxlen=window)
        self.xy: deque = deque(maxlen=window)

    def reset(self):
        self.t.clear()
        self.xy.clear()

    def push(self, t: float, xy_m) -> np.ndarray | None:
        if self.t and t - self.t[-1] > self.max_gap_s:
            self.reset()
        self.t.append(float(t))
        self.xy.append(np.asarray(xy_m, float))
        if len(self.t) < max(5, self.window):
            return None
        tt = np.array(self.t) - self.t[-1]
        P = np.array(self.xy)
        c = np.polyfit(tt, P, 2)          # (3, 2): coefficients per axis
        return c[1]                        # derivative at tt = 0
