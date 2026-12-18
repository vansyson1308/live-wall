"""Synthetic off-plane ball flights (WildTrack3D-inspired, arXiv 2612.12963). PROTECTED.

The 2D wall pipeline assumes the ball moves IN the wall plane. Real throws do not: a pendulum swings
30 cm in front of the wall, a ball is tossed toward the class. A plane-only system then reports a
wrong g (a pendulum 0.3 m in front of a wall 3.5 m from the camera reads ~9% short) without knowing.

WildTrack3D lifts a tracked object to 3D with a metric-depth network and predicts the centre as a
projected offset plus a correction on the median depth inside the mask. Our live analogue costs
nothing: the ball is an accidental ruler (MAGE) with a known diameter, so its apparent radius gives
metric depth, Z = f * R / r. These clips are detector-level (centre + apparent radius per frame with
realistic noise); the image-level detector is tested by S1-S5.

World frame: wall plane z = 0, x right, y up (m); z > 0 is in front of the wall, toward the camera.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

from livewall.synth.render import BALL_RADIUS_M

G = 9.81
PLANAR_Z_SD_M = 0.03     # a clip is "planar" if the ball's distance from the wall varies less than this (SD)
OFFPLANE_SUITES = ("O1_planar_offset", "O2_toward_camera", "O3_on_wall")


@dataclass(frozen=True)
class OffPlaneCamera:
    """Calibrated camera (what the system knows): pinhole looking straight at the wall."""
    f_px: float = 800.0
    cx: float = 480.0
    cy: float = 270.0
    pos: tuple = (2.0, 1.2, 3.5)     # camera centre in world metres

    def project(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        d = self.pos[2] - P[:, 2]                    # depth along the optical axis (camera looks along -z)
        u = self.cx + self.f_px * (P[:, 0] - self.pos[0]) / d
        v = self.cy - self.f_px * (P[:, 1] - self.pos[1]) / d
        return np.stack([u, v], 1), d


@dataclass
class OffPlaneClip:
    clip_id: str
    t: np.ndarray            # (N,) s
    centre_px: np.ndarray    # (N,2) detector output (noisy)
    radius_px: np.ndarray    # (N,) detector output (noisy)
    gt_xyz: np.ndarray       # (N,3)
    planar: bool             # truth for the plane-validity flag
    fps: float


def _flight(rng, kind):
    """Returns (p0, v0, duration, constant_z, pendulum params or None)."""
    if kind == "pendulum":
        return dict(kind=kind, L=float(rng.uniform(0.6, 1.2)), th0=float(np.radians(rng.uniform(15, 30))),
                    pivot=(float(rng.uniform(1.4, 2.6)), 2.1), z=float(rng.uniform(0.15, 0.6)))
    x0 = float(rng.uniform(0.6, 1.4))
    y0 = float(rng.uniform(0.9, 1.5))
    vx = float(rng.uniform(1.5, 3.0))
    vy = float(rng.uniform(1.5, 3.0))
    if kind == "toward":
        z0, vz = float(rng.uniform(0.0, 0.4)), float(rng.uniform(0.6, 1.6))
    elif kind == "offset":
        z0, vz = float(rng.uniform(0.2, 0.8)), 0.0
    else:   # on the wall plane
        z0, vz = 0.0, 0.0
    return dict(kind=kind, p0=(x0, y0, z0), v0=(vx, vy, vz))


def _positions(fl, t):
    if fl["kind"] == "pendulum":
        w = np.sqrt(G / fl["L"])
        th = fl["th0"] * np.cos(w * t)            # small-angle reference is enough for a test path
        x = fl["pivot"][0] + fl["L"] * np.sin(th)
        y = fl["pivot"][1] - fl["L"] * np.cos(th)
        return np.stack([x, y, np.full_like(t, fl["z"])], 1)
    p0, v0 = np.array(fl["p0"]), np.array(fl["v0"])
    P = p0[None] + v0[None] * t[:, None]
    P[:, 1] -= 0.5 * G * t ** 2
    return P


def make_clip(suite, seed, k, cam=OffPlaneCamera(), fps=60.0, centre_sd_px=0.3, radius_sd_px=0.2):
    rng = np.random.default_rng([zlib.crc32(suite.encode()), int(seed), int(k)])
    kind = {"O1_planar_offset": ["offset", "pendulum"][k % 2],
            "O2_toward_camera": "toward",
            "O3_on_wall": "wall"}[suite]
    fl = _flight(rng, kind)
    dur = 1.6 if kind == "pendulum" else 0.55
    t = np.arange(int(dur * fps)) / fps
    P = _positions(fl, t)
    uv, d = cam.project(P)
    r = cam.f_px * BALL_RADIUS_M / d
    blur_bias = 1 + 0.01 * rng.uniform(-1, 1)          # per-clip radius bias from blur/thresholding
    centre = uv + rng.normal(0, centre_sd_px, uv.shape)
    radius = r * blur_bias + rng.normal(0, radius_sd_px, r.shape)
    planar = bool(np.std(P[:, 2]) < PLANAR_Z_SD_M)
    return OffPlaneClip(f"{suite}/{kind}/s{seed}k{k}", t, centre, radius, P, planar, fps), fl


def iter_offplane(suite, seeds=(0, 1), per_seed=6):
    for s in seeds:
        for k in range(per_seed):
            yield make_clip(suite, s, k)
