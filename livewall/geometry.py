"""Plane geometry shared by the synthetic renderer, the tracker and the projector bridge.

Conventions (see docs/SPEC.md §2):
- World = the wall plane, metres. X to the right, Y up, origin at the bottom-left of the active area.
- Image = pixels, x to the right, y down.
- All mappings between the two are plane homographies (3x3, image <- world).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply homography H to an (N, 2) array of points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    ph = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return ph[:, :2] / ph[:, 2:3]


@dataclass(frozen=True)
class WallCamera:
    """A camera looking at a planar wall area of `width_m` x `height_m` metres."""

    width_px: int
    height_px: int
    width_m: float
    height_m: float
    H_img_from_world: np.ndarray  # 3x3

    @property
    def H_world_from_img(self) -> np.ndarray:
        return np.linalg.inv(self.H_img_from_world)

    def to_img(self, xy_m: np.ndarray) -> np.ndarray:
        return apply_h(self.H_img_from_world, xy_m)

    def to_world(self, uv_px: np.ndarray) -> np.ndarray:
        return apply_h(self.H_world_from_img, uv_px)

    def px_per_m(self, xy_m=None) -> float:
        """Local scale (pixels per metre) at a world point (default: centre of the area)."""
        if xy_m is None:
            xy_m = (self.width_m / 2, self.height_m / 2)
        p = np.array([xy_m, (xy_m[0] + 0.01, xy_m[1]), (xy_m[0], xy_m[1] + 0.01)])
        q = self.to_img(p)
        return float((np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[0])) / 2 / 0.01)


def make_wall_camera(width_px=960, height_px=540, width_m=4.0, height_m=2.25,
                     perspective=0.06, margin_px=24) -> WallCamera:
    """Camera with a mild keystone (perspective>0 shrinks the top edge), so metric
    conversion is actually exercised instead of being a plain scale."""
    W, Hh = width_m, height_m
    world = np.array([[0, 0], [W, 0], [W, Hh], [0, Hh]], dtype=np.float32)
    k = perspective * width_px
    img = np.array([
        [margin_px, height_px - margin_px],               # bottom-left
        [width_px - margin_px, height_px - margin_px],    # bottom-right
        [width_px - margin_px - k, margin_px],            # top-right
        [margin_px + k, margin_px],                       # top-left
    ], dtype=np.float32)
    H = cv2.getPerspectiveTransform(world, img).astype(np.float64)
    return WallCamera(width_px, height_px, width_m, height_m, H)


def estimate_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """dst <- src homography from >= 4 correspondences (DLT + RANSAC-free least squares)."""
    H, _ = cv2.findHomography(np.asarray(src, np.float64), np.asarray(dst, np.float64), 0)
    if H is None:
        raise ValueError("homography estimation failed")
    return H


def reprojection_error_px(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    return np.linalg.norm(apply_h(H, src) - np.asarray(dst, np.float64), axis=1)
