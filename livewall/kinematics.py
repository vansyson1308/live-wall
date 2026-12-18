"""Kinematics from a tracked trajectory (metres, seconds) and checks against scene physics.

What the class sees (graphs of x(t), v(t), the recovered g) must be right, not just the dot.
These functions are used both live (velocity for the overlay) and by the bench.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from livewall.synth.scenes import FreeFall, InclineRoll, Pendulum, Projectile, Scene


def velocity(t: np.ndarray, xy: np.ndarray, window: int = 9, poly: int = 2, max_gap: float = 1.6) -> np.ndarray:
    """Savitzky-Golay derivative, computed separately on each run of samples without gaps
    (a gap = spacing > max_gap x the median spacing, e.g. an occlusion). Runs shorter than the
    window get NaN: no number is better than a wrong number on the wall."""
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


def _fit_quadratic_acc(t, y):
    c = np.polyfit(t, y, 2)
    return 2 * c[0]


def recovered_physics(scene: Scene, t: np.ndarray, xy: np.ndarray) -> dict:
    """Estimate the scene's key physical constant from the track. Returns {} if not applicable
    or too few samples (the bench then records the miss)."""
    ph = scene.physics()
    out = {}
    if isinstance(scene, (FreeFall, Projectile)):
        t_rel = ph["release_t"]
        if isinstance(scene, FreeFall):
            t_end = ph["land_t"]
        else:
            t_end = scene.t_land()
        m = (t > t_rel + 0.03) & (t < t_end - 0.03)
        if m.sum() >= 8:
            out["g"] = -_fit_quadratic_acc(t[m], xy[m, 1])
    elif isinstance(scene, InclineRoll):
        th = np.radians(scene.angle_deg)
        s = (xy[:, 0] - scene.x0) * np.cos(th) + (scene.y0 - xy[:, 1]) * np.sin(th)
        gt_y = scene.pos(t)[:, 1]
        m = (t > ph["release_t"] + 0.03) & (gt_y > 0.13)
        if m.sum() >= 8:
            out["a_along"] = _fit_quadratic_acc(t[m], s[m])
    elif isinstance(scene, Pendulum):
        x = xy[:, 0] - scene.px
        zc = np.where(np.diff(np.sign(x)) != 0)[0]
        if len(zc) >= 3:
            tz = t[zc] - x[zc] * (t[zc + 1] - t[zc]) / (x[zc + 1] - x[zc])
            out["half_period"] = float(np.mean(np.diff(tz)))
    return out


def physics_errors(scene: Scene, t, xy) -> dict:
    """Relative errors of recovered constants vs ground truth (same estimator on GT track,
    so estimator bias cancels and only tracking error is measured)."""
    est = recovered_physics(scene, t, xy)
    ref = recovered_physics(scene, t, scene.pos(t))
    return {k: abs(est[k] - ref[k]) / abs(ref[k]) for k in ref if k in est} | \
           {f"missing_{k}": 1.0 for k in ref if k not in est}


def speed_rel_rmse(scene: Scene, t, xy, min_speed=0.3, window=9) -> float:
    """Relative RMSE of the displayed speed. Frames whose SG window straddles a GT motion
    discontinuity (release, impact) are excluded: there the true speed jumps and any finite
    window is wrong by construction (the overlay shows those frames as 'settling')."""
    t = np.asarray(t, float)
    v = velocity(t, xy, window=window)
    h = 1e-3
    v_gt = (scene.pos(t + h) - scene.pos(t - h)) / (2 * h)
    s_gt = np.linalg.norm(v_gt, axis=1)
    half = (window // 2 + 1) / 60.0
    smooth = np.ones(len(t), bool)
    for k in np.linspace(-half, half, 7):
        vk = (scene.pos(t + k + h) - scene.pos(t + k - h)) / (2 * h)
        smooth &= np.linalg.norm(vk, axis=1) > min_speed
    m = (s_gt > min_speed) & smooth & np.all(np.isfinite(v), axis=1)
    if m.sum() < 5:
        return float("nan")
    err = np.linalg.norm(v[m] - v_gt[m], axis=1)
    return float(np.sqrt(np.mean(err ** 2)) / np.mean(s_gt[m]))
