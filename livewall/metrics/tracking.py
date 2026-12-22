"""Tracking accuracy metrics, in metres on the wall plane. PROTECTED (AGENTS.md).

Normative definitions: docs/ACCEPTANCE.md §1. What is scored is what the wall SHOWS on every
visible frame — real measurements and coasting predictions alike. A frame with nothing shown is a
miss with infinite error. The tracker's own `predicted` flag is diagnostic only and never changes
a score, so a tracker cannot hide its bad frames by relabelling them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

HIT_RADIUS_M = 0.05


@dataclass
class FrameRecord:
    t: float
    visible: bool
    gt_m: np.ndarray
    shown_m: np.ndarray | None          # position the wall displays for this frame (None = nothing)
    shown_v: np.ndarray | None = None   # velocity the wall displays (m/s), None = not shown
    real: bool = True                   # diagnostic: tracker said it measured (not coasted)


@dataclass
class TrackingMetrics:
    frames: int
    visible_frames: int
    median_err_cm: float      # over visible frames; misses count as +inf
    p95_err_cm: float         # over visible frames; misses count as +inf
    availability: float       # visible frames shown within HIT_RADIUS_M / visible frames
    false_lock_rate: float    # shown frames > HIT_RADIUS_M from the ball / shown frames
    max_loss_run: int         # longest run of visible frames without a hit
    max_reacquire_frames: int  # after each invisible->visible transition, frames until the first hit
    errors_cm: list = field(default_factory=list, repr=False)  # per visible frame (inf = miss)

    def as_dict(self):
        d = asdict(self)
        d.pop("errors_cm")
        return d


def _err(r: FrameRecord) -> float:
    return float("inf") if r.shown_m is None else float(np.linalg.norm(r.shown_m - r.gt_m))


def tracking_metrics(recs: list[FrameRecord]) -> TrackingMetrics:
    vis_err = [(_err(r) * 100) for r in recs if r.visible]
    shown = [r for r in recs if r.shown_m is not None]
    wrong = sum(1 for r in shown if _err(r) > HIT_RADIUS_M)

    hits = [r.visible and _err(r) <= HIT_RADIUS_M for r in recs]
    run = best = 0
    for r, h in zip(recs, hits):
        if r.visible:
            run = 0 if h else run + 1
            best = max(best, run)

    reacq, waiting, k = 0, False, 0
    for idx, r in enumerate(recs):
        if not r.visible:
            waiting, k = True, 0
            continue
        if waiting:
            if hits[idx]:
                reacq = max(reacq, k)
                waiting = False
            else:
                k += 1
    if waiting:
        reacq = max(reacq, k)

    e = np.array(vis_err, float)
    nvis = len(e)
    return TrackingMetrics(
        frames=len(recs),
        visible_frames=nvis,
        median_err_cm=float(np.median(e)) if nvis else float("nan"),
        p95_err_cm=float(np.percentile(e, 95, method="higher")) if nvis else float("nan"),
        availability=float(np.mean(e <= HIT_RADIUS_M * 100)) if nvis else float("nan"),
        false_lock_rate=float(wrong / len(shown)) if shown else 0.0,
        max_loss_run=int(best),
        max_reacquire_frames=int(reacq),
        errors_cm=vis_err,
    )


def pool(ms: list[TrackingMetrics]) -> dict:
    """Suite-level: medians/percentiles over the concatenated per-frame errors of all clips
    (misses included as inf); rates and runs take the worst clip. A clip with no visible frames
    makes the suite NaN (= MISSING = not passed)."""
    if not ms or any(m.visible_frames == 0 for m in ms):
        nan = float("nan")
        return {"median_err_cm": nan, "p95_err_cm": nan, "availability": nan, "availability_pooled": nan, "false_lock_rate": nan,
                "max_loss_run": nan, "max_reacquire_frames": nan}
    e = np.concatenate([np.asarray(m.errors_cm, float) for m in ms])
    return {
        "median_err_cm": float(np.median(e)),
        "p95_err_cm": float(np.percentile(e, 95, method="higher")),
        "availability": float(min(m.availability for m in ms)),
        "availability_pooled": float(np.mean(e <= HIT_RADIUS_M * 100)),      # share of all visible frames (Q-18)
        "false_lock_rate": float(max(m.false_lock_rate for m in ms)),
        "max_loss_run": int(max(m.max_loss_run for m in ms)),
        "max_reacquire_frames": int(max(m.max_reacquire_frames for m in ms)),
    }
