"""Off-plane (3D) metrics. PROTECTED. Definitions: docs/ACCEPTANCE.md §2c."""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

G = 9.81
WARMUP_S = 0.1


def _g_from_track(t, P):
    m = np.all(np.isfinite(P), 1)
    if m.sum() < 10:
        return float("nan")
    a = np.polyfit(t[m], P[m, 1], 2)[0]
    return -2 * a


def _speed_scale(t, P, Q):
    """In-wall-plane speed (what the wall draws: x, y at true scale), after the warm-up:
    median |v_xy| of the shown track / median |v_xy| of the truth (same SG differentiator)."""
    P, Q = P[:, :2], Q[:, :2]
    m = np.all(np.isfinite(P), 1) & (t >= WARMUP_S)
    if m.sum() < 15:
        return float("nan")
    dt = t[1] - t[0]
    vs = np.linalg.norm(savgol_filter(P[m], 11, 2, deriv=1, delta=dt, axis=0), axis=1)
    vt = np.linalg.norm(savgol_filter(Q[m], 11, 2, deriv=1, delta=dt, axis=0), axis=1)
    return float(np.median(vs) / np.median(vt))


def clip_metrics(clip, fl, shown, planar_flag) -> dict:
    """shown: (N,3) array, NaN rows = nothing shown. A missing estimate scores inf / 1 m."""
    P, Q, t = np.asarray(shown, float), clip.gt_xyz, clip.t
    w = t >= WARMUP_S
    err = np.linalg.norm(P[w] - Q[w], axis=1)
    err = np.where(np.isfinite(err), err, 1.0)
    out = {"pos3d_sq_m2": float(np.sum(err ** 2)), "n": int(w.sum()),
           "flag_ok": bool(planar_flag is not None and bool(planar_flag) == clip.planar)}
    if fl["kind"] != "pendulum":
        g = _g_from_track(t, P)
        out["g_rel_err"] = float(abs(g / G - 1)) if np.isfinite(g) else float("inf")
    sc = _speed_scale(t, P, Q)
    out["speed_scale_err"] = float(abs(sc - 1)) if np.isfinite(sc) else float("inf")
    return out


def pool_offplane(rows) -> dict:
    sq = sum(r["pos3d_sq_m2"] for r in rows)
    n = sum(r["n"] for r in rows)
    g = [r["g_rel_err"] for r in rows if "g_rel_err" in r]
    return {"pos3d_rmse_cm": float(np.sqrt(sq / n) * 100) if n else float("nan"),
            "g_rel_err": float(max(g)) if g else None,
            "speed_scale_err": float(max(r["speed_scale_err"] for r in rows)),
            "flag_acc": float(np.mean([r["flag_ok"] for r in rows]))}
