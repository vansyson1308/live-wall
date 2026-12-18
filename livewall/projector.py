"""Projector bridge (M5). Agent-owned (system side). Gates AC-5.1..5.3, docs/SPEC.md §4.2.

- calibrate(capture): project patterns of your choice through `capture(pattern_uint8_720x1280)`,
  which returns the camera frame (uint8 540x960). Budget: 60 captures. Return H_cam_from_proj (3x3).
- proj_from_world(H_cam_from_proj, cam, xy_m): where to draw in projector pixels so the light lands
  at wall position xy_m; `cam` is the calibrated wall camera (cam.to_img(xy_m) -> camera px).
- Predictor: the overlay is drawn ~60 ms after the camera frame it comes from (motion-to-photon), so
  a ball at 3 m/s is 18 cm ahead of its overlay. push(t, xy_m) per camera frame, predict(t_target).

Baselines: calibrate assumes the projector fills the camera image exactly; Predictor returns the
last observation (no prediction).
"""
from __future__ import annotations

import numpy as np

from livewall.geometry import apply_h

PROJ_W, PROJ_H = 1280, 720


def calibrate(capture, proj_size=(PROJ_W, PROJ_H), cam_size=(960, 540)) -> np.ndarray | None:
    sx, sy = cam_size[0] / proj_size[0], cam_size[1] / proj_size[1]
    return np.diag([sx, sy, 1.0])


def proj_from_world(H_cam_from_proj, cam, xy_m) -> np.ndarray:
    cam_px = cam.to_img(np.atleast_2d(np.asarray(xy_m, float)))
    return apply_h(np.linalg.inv(H_cam_from_proj), cam_px)


class Predictor:
    def __init__(self):
        self.last = None

    def push(self, t: float, xy_m):
        self.last = np.asarray(xy_m, float)

    def predict(self, t_target: float):
        return self.last
