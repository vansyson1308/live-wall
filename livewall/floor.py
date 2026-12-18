"""Walk-the-graph: a student's floor position from pose keypoints via a floor homography.

Same idea as the athletics repo's ground-contact homography (D-045 there): feet touch the
floor, so ankle keypoints mapped through a floor-plane homography give metric position
without depth estimation. Calibration = 4+ tape marks at known floor coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from livewall.geometry import apply_h, estimate_homography
from livewall.kinematics import LiveKinematics

# Halpe26 ankle indices (rtmlib body models); heels/toes are 20-25 (synth/keypoints.py)
L_ANKLE, R_ANKLE = 15, 16


@dataclass
class FloorMapper:
    H_floor_from_img: np.ndarray

    @classmethod
    def from_marks(cls, img_pts: np.ndarray, floor_pts_m: np.ndarray) -> "FloorMapper":
        return cls(estimate_homography(img_pts, floor_pts_m))

    def feet_position(self, keypoints: np.ndarray, scores: np.ndarray | None = None,
                      min_score: float = 0.3) -> np.ndarray | None:
        """Floor position (metres) of the midpoint of the visible ankles; None if neither ankle
        is reliable. Uses the mean of the mapped ankles (mapping before averaging is exact
        under perspective; averaging pixels first is not)."""
        idx = [i for i in (L_ANKLE, R_ANKLE) if scores is None or scores[i] >= min_score]
        if not idx:
            return None
        return apply_h(self.H_floor_from_img, keypoints[idx]).mean(0)


class WalkEstimator:
    """Live walk-the-graph estimate, called once per pose frame by the bench and the app.
    push(t, keypoints[26,2], scores[26]) -> (position_m [x, y] | None, velocity_mps [vx, vy] | None).
    Baseline: ankle midpoint + causal quadratic velocity. Agent-owned: improve freely."""

    def __init__(self, mapper: FloorMapper):
        self.mapper = mapper
        self.kin = LiveKinematics(max_gap_s=0.1)

    def push(self, t, keypoints, scores=None):
        p = self.mapper.feet_position(keypoints, scores)
        if p is None:
            return None, None
        return p, self.kin.push(t, p)
