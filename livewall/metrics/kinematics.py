"""Kinematics scoring. PROTECTED (AGENTS.md).

Scores what the class reads off the wall: the speed actually displayed each frame, and the
physical constant recovered from the shown track. The physics estimator lives here (not in the
system code) so it cannot be changed to agree with itself.
"""
from __future__ import annotations

import numpy as np

from livewall.metrics.tracking import FrameRecord
from livewall.synth.scenes import FreeFall, InclineRoll, Pendulum, Projectile, Scene

INF = float("inf")


def _fit_acc(t, y):
    return 2 * np.polyfit(t, y, 2)[0]


def _window(scene: Scene, t: np.ndarray):
    """Time mask where the constant is estimated (same rule for estimate and reference)."""
    ph = scene.physics()
    if isinstance(scene, FreeFall):
        return (t > ph["release_t"] + 0.03) & (t < ph["land_t"] - 0.03)
    if isinstance(scene, Projectile):
        return (t > ph["release_t"] + 0.03) & (t < scene.t_land() - 0.03)
    if isinstance(scene, InclineRoll):
        return (t > ph["release_t"] + 0.03) & (scene.pos(t)[:, 1] > 0.13)
    return np.ones(len(t), bool)


def _estimate(scene: Scene, t, xy) -> dict:
    m = _window(scene, t)
    if isinstance(scene, (FreeFall, Projectile)):
        return {"g": -_fit_acc(t[m], xy[m, 1])} if m.sum() >= 8 else {}
    if isinstance(scene, InclineRoll):
        th = np.radians(scene.angle_deg)
        s = (xy[:, 0] - scene.x0) * np.cos(th) + (scene.y0 - xy[:, 1]) * np.sin(th)
        return {"a_along": _fit_acc(t[m], s[m])} if m.sum() >= 8 else {}
    if isinstance(scene, Pendulum):
        x = xy[:, 0] - scene.px
        zc = np.where(np.diff(np.sign(x)) != 0)[0]
        zc = zc[zc < len(x) - 2]        # a crossing in the last interval is noise-fragile (Q-13, D-020)
        if len(zc) >= 3:
            tz = t[zc] - x[zc] * (t[zc + 1] - t[zc]) / (x[zc + 1] - x[zc])
            return {"half_period": float(np.mean(np.diff(tz)))}
    return {}


def physics_errors(scene: Scene, recs: list[FrameRecord], fps=60.0) -> dict:
    """Relative error of the constant recovered from the SHOWN positions vs the same estimator on
    the dense ground truth. If the shown track cannot produce an estimate, the gated key gets inf
    (a lesson that cannot report g has failed, not been skipped)."""
    t_all = np.arange(0, scene.duration, 1 / fps)
    ref = _estimate(scene, t_all, scene.pos(t_all))
    pts = [(r.t, r.shown_m) for r in recs if r.shown_m is not None]
    if pts:
        t = np.array([p[0] for p in pts])
        xy = np.array([p[1] for p in pts])
        est = _estimate(scene, t, xy)
    else:
        est = {}
    return {k: (abs(est[k] - ref[k]) / abs(ref[k]) if k in est else INF) for k in ref}


def _smooth_window(scene: Scene, t: float, settle_s: float, after_s: float, min_speed: float) -> bool:
    """True when the true motion is smooth over [t - settle_s, t + after_s]: speed above min_speed
    and no velocity discontinuity (release, landing, bounce, floor contact). Sampled every 2 ms with
    one-sided differences, so a frame within a few ms of an impact is never scored (Q-10, D-020)."""
    ts = np.arange(t - settle_s, t + after_s + 1e-9, 0.002)
    p = scene.pos(ts)
    v = np.diff(p, axis=0) / 0.002
    if np.any(np.linalg.norm(v, axis=1) <= min_speed):
        return False
    dv = np.linalg.norm(np.diff(v, axis=0), axis=1)        # m/s per 2 ms; gravity alone is 0.02
    return bool(np.all(dv < 0.15))


def displayed_speed_rel_rmse(scene: Scene, recs: list[FrameRecord], settle_s=0.15, min_speed=0.3,
                             after_s=0.008) -> float:
    """RMSE of the displayed velocity vector / mean true speed, over frames where the true motion
    has been smooth for the last `settle_s` and stays smooth for `after_s` after the frame (a causal
    display cannot know about a release or an impact before it happens, but must settle within
    150 ms). A frame with no velocity shown scores an error equal to the true speed."""
    h = 1e-3
    errs, speeds = [], []
    for r in recs:
        t = r.t
        if not _smooth_window(scene, t, settle_s, after_s, min_speed):
            continue
        v_gt = (scene.pos(np.array([t + h])) - scene.pos(np.array([t - h])))[0] / (2 * h)
        s = float(np.linalg.norm(v_gt))
        if r.shown_v is None or not np.all(np.isfinite(r.shown_v)):
            errs.append(s)
        else:
            errs.append(float(np.linalg.norm(np.asarray(r.shown_v) - v_gt)))
        speeds.append(s)
    if len(errs) < 5:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(errs))) / np.mean(speeds))
