"""Simulated projector + camera on one wall (M5). PROTECTED.

A projector (1280x720) throws light on the wall through an unknown keystoned homography; the
calibrated wall camera (geometry.make_wall_camera, 960x540) films the wall. The system calibrates by
projecting patterns of its choice and reading back camera frames through `capture()`. It never sees
the true homography.

Camera response: wall albedo texture (posters, stains), ambient light, projector black level,
gamma, defocus blur, sensor noise, vignette. Deterministic per seed and per capture index.
"""
from __future__ import annotations

import zlib

import cv2
import numpy as np

from livewall.geometry import make_wall_camera

PROJ_W, PROJ_H = 1280, 720
MAX_CAPTURES = 60
MOTION_TO_PHOTON_S = 0.060     # capture -> photons on the wall (AC-6.2 target), used by the lag test


class ProjectorCameraSim:
    def __init__(self, seed: int = 0):
        self.seed = seed
        rng = np.random.default_rng([zlib.crc32(b"projcam"), int(seed)])
        self.cam = make_wall_camera()
        # projector footprint on the wall (metres), keystoned and slightly rotated
        base = np.array([[0.25, 2.10], [3.75, 2.10], [3.75, 0.15], [0.25, 0.15]])
        base += rng.uniform(-0.12, 0.12, (4, 2))
        src = np.float32([[0, 0], [PROJ_W, 0], [PROJ_W, PROJ_H], [0, PROJ_H]])
        self.H_world_from_proj = cv2.getPerspectiveTransform(src, base.astype(np.float32)).astype(float)
        self.H_cam_from_proj = self.cam.H_img_from_world @ self.H_world_from_proj
        self.H_cam_from_proj /= self.H_cam_from_proj[2, 2]
        self.captures = 0
        h, w = self.cam.height_px, self.cam.width_px
        albedo = np.full((h, w), 0.82, np.float32)
        for _ in range(int(rng.integers(2, 5))):               # posters / stains
            x, y = int(rng.integers(0, w - 120)), int(rng.integers(0, h - 90))
            albedo[y:y + int(rng.integers(40, 120)), x:x + int(rng.integers(60, 180))] = rng.uniform(0.35, 0.95)
        self.albedo = cv2.GaussianBlur(albedo, (0, 0), 2.0)
        yy, xx = np.mgrid[0:h, 0:w]
        rr = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
        self.vignette = (1 - 0.25 * rr).astype(np.float32)
        self.ambient = float(rng.uniform(25, 70))
        self.black = float(rng.uniform(8, 20))
        self.gain = float(rng.uniform(150, 210))
        self.gamma = float(rng.uniform(1.8, 2.4))
        self.blur = float(rng.uniform(0.7, 1.4))

    def capture(self, pattern: np.ndarray) -> np.ndarray:
        """pattern: uint8 (720,1280) or (720,1280,3) projector image. Returns uint8 (540,960) grey."""
        if self.captures >= MAX_CAPTURES:
            raise RuntimeError(f"capture budget exhausted ({MAX_CAPTURES})")
        k = self.captures
        self.captures += 1
        p = pattern if pattern.ndim == 2 else cv2.cvtColor(pattern, cv2.COLOR_BGR2GRAY)
        if p.shape != (PROJ_H, PROJ_W):
            raise ValueError(f"pattern must be {PROJ_H}x{PROJ_W}")
        lin = (p.astype(np.float32) / 255.0) ** self.gamma
        h, w = self.cam.height_px, self.cam.width_px
        light = cv2.warpPerspective(lin, self.H_cam_from_proj, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
        img = self.albedo * (self.ambient + self.black + self.gain * light) * self.vignette
        img = cv2.GaussianBlur(img, (0, 0), self.blur)
        rng = np.random.default_rng([zlib.crc32(b"projcam-noise"), int(self.seed), k])
        img = img + rng.normal(0, 2.5, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)

    def world_from_proj(self, uv):
        uv = np.atleast_2d(np.asarray(uv, float))
        p = np.c_[uv, np.ones(len(uv))] @ self.H_world_from_proj.T
        return p[:, :2] / p[:, 2:]

    def cam_from_proj(self, uv):
        uv = np.atleast_2d(np.asarray(uv, float))
        p = np.c_[uv, np.ones(len(uv))] @ self.H_cam_from_proj.T
        return p[:, :2] / p[:, 2:]


def flight_paths(seed: int, n: int = 6, speed=3.0, fps=60.0):
    """Wall-plane paths at ~3 m/s for the attached-overlay lag test: free flights and straight rolls.
    Returns list of (t, xy_true, truth_fn); no impacts (prediction cannot see a bounce coming)."""
    rng = np.random.default_rng([zlib.crc32(b"lagpaths"), int(seed)])
    out = []
    for k in range(n):
        ang = np.radians(rng.uniform(25, 65)) if k % 2 == 0 else np.radians(rng.uniform(-10, 10))
        v0 = np.array([np.cos(ang), np.sin(ang)]) * speed
        g = 9.81 if k % 2 == 0 else 0.0
        T = min(0.7, 2 * v0[1] / g * 0.95) if g else 0.7
        t = np.arange(int(T * fps)) / fps
        p0 = np.array([rng.uniform(0.4, 1.0), rng.uniform(0.4, 0.9)])
        def fn(tt, p0=p0, v0=v0, g=g):
            tt = np.asarray(tt, float)
            xy = p0 + v0 * np.atleast_1d(tt)[:, None]
            xy[:, 1] -= 0.5 * g * np.atleast_1d(tt) ** 2
            return xy
        out.append((t, fn(t), fn))
    return out
