"""Walk-the-graph: a student's floor position from pose keypoints via a floor homography.

Same idea as the athletics repo's ground-contact homography (D-045 there): feet touch the
floor, so ankle keypoints mapped through a floor-plane homography give metric position
without depth estimation. Calibration = 4+ tape marks at known floor coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from livewall.geometry import apply_h, estimate_homography

# Halpe26 / COCO-17 ankle indices (rtmlib body models)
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
