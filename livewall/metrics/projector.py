"""Projector bridge metrics. PROTECTED. Definitions: docs/ACCEPTANCE.md §5."""
from __future__ import annotations

import numpy as np

from livewall.synth.projcam import PROJ_H, PROJ_W


def _h(H, p):
    p = np.c_[p, np.ones(len(p))] @ np.asarray(H, float).T
    return p[:, :2] / p[:, 2:]


def reproj_mean_px(sim, H_est) -> float:
    """Mean camera-px distance between estimated and true projector->camera mapping, 20x12 grid."""
    if H_est is None or not np.all(np.isfinite(H_est)):
        return float("nan")
    u, v = np.meshgrid(np.linspace(40, PROJ_W - 40, 20), np.linspace(40, PROJ_H - 40, 12))
    g = np.c_[u.ravel(), v.ravel()]
    return float(np.mean(np.linalg.norm(_h(H_est, g) - sim.cam_from_proj(g), axis=1)))


def static_registration_cm(sim, world_pts, uv_drawn) -> float:
    """Mean distance on the wall between where the system wanted light and where it landed."""
    uv = np.asarray(uv_drawn, float)
    if uv.shape != np.shape(world_pts) or not np.all(np.isfinite(uv)):
        return float("nan")
    return float(np.mean(np.linalg.norm(sim.world_from_proj(uv) - world_pts, axis=1)) * 100)


def lag_p95_cm(errors_m) -> float:
    e = np.asarray(errors_m, float)
    e = np.where(np.isfinite(e), e, 1.0)          # nothing predicted = 1 m
    return float(np.percentile(e, 95) * 100) if e.size else float("nan")
