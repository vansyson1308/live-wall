"""Tracking accuracy metrics, computed in metres on the wall plane.

Definitions are normative (docs/ACCEPTANCE.md §1). A detection "hits" when it is a real
measurement (not a Kalman coast) within HIT_RADIUS_M of ground truth on a visible frame.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

HIT_RADIUS_M = 0.05


@dataclass
class FrameRecord:
    t: float
    visible: bool
    gt_m: np.ndarray
    det_m: np.ndarray | None      # None = no output
    predicted: bool = False


@dataclass
class TrackingMetrics:
    frames: int
    visible_frames: int
    median_err_cm: float
    p95_err_cm: float
    rmse_cm: float
    availability: float           # hits / visible frames
    false_lock_rate: float        # real detections > HIT_RADIUS_M from the ball / all real detections
    max_loss_run: int             # longest run of visible frames without a hit

    def as_dict(self):
        return asdict(self)


def tracking_metrics(recs: list[FrameRecord]) -> TrackingMetrics:
    errs, hits_flags, wrong, real = [], [], 0, 0
    for r in recs:
        real_det = r.det_m is not None and not r.predicted
        if real_det:
            real += 1
            e = float(np.linalg.norm(r.det_m - r.gt_m))
            if r.visible:
                errs.append(e)
            if e > HIT_RADIUS_M:  # locked onto something that is not the ball
                wrong += 1
        if r.visible:
            hits_flags.append(real_det and float(np.linalg.norm(r.det_m - r.gt_m)) <= HIT_RADIUS_M)

    run = best = 0
    for h in hits_flags:
        run = 0 if h else run + 1
        best = max(best, run)

    vis = len(hits_flags)
    if not errs:
        return TrackingMetrics(len(recs), vis, float("nan"), float("nan"), float("nan"),
                               0.0 if vis else float("nan"), float(wrong / real) if real else 0.0, int(best))
    e = np.array(errs) * 100
    return TrackingMetrics(
        frames=len(recs),
        visible_frames=vis,
        median_err_cm=float(np.nanmedian(e)),
        p95_err_cm=float(np.nanpercentile(e, 95)),
        rmse_cm=float(np.sqrt(np.nanmean(e ** 2))),
        availability=float(np.mean(hits_flags)) if vis else float("nan"),
        false_lock_rate=float(wrong / real) if real else 0.0,
        max_loss_run=int(best),
    )


def pool(ms: list[TrackingMetrics]) -> dict:
    """Suite-level summary: worst case for rates, frame-weighted for errors (conservative)."""
    if not ms:
        return {}
    w = np.array([m.visible_frames for m in ms], float)
    w = w / w.sum() if w.sum() else np.ones(len(ms)) / len(ms)
    return {
        "median_err_cm": float(np.nansum([m.median_err_cm for m in ms] * w)),
        "p95_err_cm": float(np.nanmax([m.p95_err_cm for m in ms])),
        "rmse_cm": float(np.sqrt(np.nansum(np.array([m.rmse_cm for m in ms]) ** 2 * w))),
        "availability": float(np.nanmin([m.availability for m in ms])),
        "false_lock_rate": float(np.nanmax([m.false_lock_rate for m in ms])),
        "max_loss_run": int(max(m.max_loss_run for m in ms)),
    }
