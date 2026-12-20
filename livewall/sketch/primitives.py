"""Pen strokes -> geometric primitives (lines, circles, other). Agent-owned (system side).

A stroke is classified by fitting, never by learned weights:
  line    end hooks (a sharp turn in the last few pen steps) are cut off, then a total-least-squares
          line is refitted without outlying points;
          kept as a line when nearly all points are inliers and the inliers stay within a band of
          LINE_REL * length + LINE_ABS_PX around the fitted line (hand wobble, pen jitter).
  circle  algebraic (Kasa) circle fit; a closed loop: the points sweep at least CIRCLE_SWEEP of a full
          turn around the centre and the radial residual is small relative to the radius.
  other   everything else (open arcs, scribbles, zig-zags). Anything unexplained makes the sketch refused.
A line drawn as two strokes (pen lifted half-way) is merged back: collinear pieces whose facing ends
touch are refitted as one line (`merge_collinear`). Short collinear strokes separated by gaps of about
their own length are a dashed line and stay separate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LINE_REL = 0.05          # inlier band half-width relative to the segment length (hand wobble)
LINE_ABS_PX = 2.5        # plus pen jitter in px
LINE_MIN_INLIERS = 0.8   # fraction of points that must be inliers of the fitted line
CIRCLE_SWEEP = 0.8       # fraction of a full turn a closed loop must cover
CIRCLE_REL_RMS = 0.12    # radial RMS residual relative to the radius
MERGE_ANGLE_DEG = 10.0   # split pieces differ by at most this (+ jitter over the shorter piece)
MERGE_GAP_PX = 10.0      # split pieces touch: gap along the line <= min(MERGE_GAP_PX, MERGE_GAP_SHORT *
MERGE_GAP_SHORT = 0.25   #   shorter piece); a dashed line (gaps ~ dash length) stays a row of dashes
HOOK_DEG = 45.0          # an end step turning more than this away from the stroke direction is a hook
HOOK_MIN_PTS = 4         # up to max(HOOK_MIN_PTS, HOOK_MAX_FRAC * n) points are cut at each end
HOOK_MAX_FRAC = 0.15     #   (at least half of the points stay) ...
HOOK_MAX_ARC = 0.3       #   ... and never more than this fraction of the ink at each end


@dataclass
class Prim:
    kind: str                         # "line" | "circle" | "other"
    pts: np.ndarray                   # (N, 2) points of the stroke(s) (lines: without end hooks)
    strokes: list = field(default_factory=list)   # indices of the input strokes it explains
    arc_len: float = 0.0              # drawn ink length in px
    # line
    c: np.ndarray | None = None       # a point on the line
    d: np.ndarray | None = None       # unit direction
    p0: np.ndarray | None = None      # segment ends (extreme inlier projections)
    p1: np.ndarray | None = None
    # circle
    center: np.ndarray | None = None
    radius: float = 0.0

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.p1 - self.p0)) if self.kind == "line" else self.arc_len

    @property
    def mid(self) -> np.ndarray:
        if self.kind == "line":
            return 0.5 * (self.p0 + self.p1)
        if self.kind == "circle":
            return self.center
        return self.pts.mean(0)


def arc_length(xy: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) if len(xy) > 1 else 0.0


def fit_line(xy: np.ndarray, iters: int = 4):
    """Robust TLS line. Returns (c, d, inlier_mask, residuals); residuals are signed normal distances."""
    xy = np.asarray(xy, float)
    w = np.ones(len(xy), bool)
    c, d = xy.mean(0), np.array([1.0, 0.0])
    r = np.zeros(len(xy))
    for _ in range(iters):
        c = xy[w].mean(0)
        _, _, vt = np.linalg.svd(xy[w] - c, full_matrices=False)
        d = vt[0] / np.linalg.norm(vt[0])
        n = np.array([-d[1], d[0]])
        r = (xy - c) @ n
        med = np.median(r[w])
        sig = max(1.4826 * np.median(np.abs(r[w] - med)), 0.5)
        w_new = np.abs(r - med) <= 3.0 * sig + 1.0
        if w_new.sum() < 2 or np.array_equal(w_new, w):
            break
        w = w_new
    return c, d, w, r


def fit_circle(xy: np.ndarray):
    """Kasa algebraic circle fit. Returns (center, radius) or (None, 0) when degenerate."""
    xy = np.asarray(xy, float)
    m = xy.mean(0)
    p = xy - m
    A = np.c_[p, np.ones(len(p))]
    b = -(p ** 2).sum(1)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None, 0.0
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx * cx + cy * cy - sol[2]
    if not np.isfinite(r2) or r2 <= 0:
        return None, 0.0
    return np.array([cx, cy]) + m, float(np.sqrt(r2))


def trim_hooks(xy: np.ndarray) -> np.ndarray:
    """Cut end hooks: pen steps at either end that turn sharply away from the stroke's main direction.

    The main direction is the TLS direction of the middle 60% of the ink (by arc length, so the short
    dense steps of a hook do not tilt it). At each end at most max(HOOK_MIN_PTS, HOOK_MAX_FRAC * n)
    points and at most HOOK_MAX_ARC of the ink are cut, and at least half of the points stay. Strokes
    shorter than 8 points are returned unchanged."""
    n = len(xy)
    if n < 8:
        return xy
    step = np.diff(xy, axis=0)
    ln = np.linalg.norm(step, axis=1)
    s = np.r_[0.0, np.cumsum(ln)]
    total = s[-1]
    if total <= 0:
        return xy
    mid = xy[(s >= 0.2 * total) & (s <= 0.8 * total)]
    if len(mid) < 2:
        mid = xy
    _, _, vt = np.linalg.svd(mid - mid.mean(0), full_matrices=False)
    d = vt[0]
    cosang = np.abs(step @ d) / np.maximum(ln, 1e-9)
    turned = (cosang < np.cos(np.radians(HOOK_DEG))) & (ln > 0)
    kmax = max(HOOK_MIN_PTS, int(HOOK_MAX_FRAC * n))
    keep = n - n // 2
    lo, hi = 0, n
    while lo < kmax and hi - lo > keep and turned[lo] and s[lo + 1] <= HOOK_MAX_ARC * total:
        lo += 1
    while n - hi < kmax and hi - lo > keep and turned[hi - 2] and total - s[hi - 2] <= HOOK_MAX_ARC * total:
        hi -= 1
    return xy[lo:hi]


def _as_line(xy: np.ndarray, strokes, arc: float, trim: bool = True) -> Prim | None:
    if trim:
        xy = trim_hooks(xy)
    if len(xy) < 2:
        return None
    c, d, w, r = fit_line(xy)
    t = (xy[w] - c) @ d
    p0, p1 = c + t.min() * d, c + t.max() * d
    L = float(t.max() - t.min())
    if L <= 0:
        return None
    if w.mean() < LINE_MIN_INLIERS:
        return None
    rin = r[w] - np.median(r[w])
    if np.abs(rin).max() > LINE_REL * L + LINE_ABS_PX:
        return None
    return Prim("line", xy, list(strokes), arc, c=c, d=d, p0=p0, p1=p1)


def _as_circle(xy: np.ndarray, strokes, arc: float) -> Prim | None:
    if len(xy) < 8:
        return None
    center, R = fit_circle(xy)
    if center is None or R < 2.0:
        return None
    rad = np.linalg.norm(xy - center, axis=1)
    if np.sqrt(np.mean((rad - R) ** 2)) > CIRCLE_REL_RMS * R + 0.5:
        return None
    ang = np.unwrap(np.arctan2(xy[:, 1] - center[1], xy[:, 0] - center[0]))
    if abs(ang[-1] - ang[0]) < CIRCLE_SWEEP * 2 * np.pi:
        return None
    return Prim("circle", xy, list(strokes), arc, center=center, radius=R)


def classify_stroke(xy: np.ndarray, idx: int) -> Prim:
    xy = np.asarray(xy, float)
    arc = arc_length(xy)
    for f in (_as_line, _as_circle):
        p = f(xy, [idx], arc)
        if p is not None:
            return p
    return Prim("other", xy, [idx], arc)


def _along_gap(a: Prim, b: Prim) -> float:
    """Gap between two collinear-ish segments along a's direction (negative when they overlap)."""
    d = a.d
    ta = sorted((float((a.p0 - a.c) @ d), float((a.p1 - a.c) @ d)))
    tb = sorted((float((b.p0 - a.c) @ d), float((b.p1 - a.c) @ d)))
    return max(tb[0] - ta[1], ta[0] - tb[1])


def _mergeable(a: Prim, b: Prim) -> bool:
    short = min(a.length, b.length)
    # a short piece's direction is uncertain by about the pen jitter over its length
    tol = MERGE_ANGLE_DEG + np.degrees(np.arctan2(2 * LINE_ABS_PX, max(short, 1e-9)))
    if abs(float(a.d @ b.d)) < np.cos(np.radians(tol)):
        return False
    gap = _along_gap(a, b)
    # split pieces touch or overlap a little; two parallel strokes over each other are not a split
    if gap > min(MERGE_GAP_PX, MERGE_GAP_SHORT * short) or -gap > 0.25 * short:
        return False
    n = np.array([-a.d[1], a.d[0]])
    off = max(abs((b.p0 - a.c) @ n), abs((b.p1 - a.c) @ n))
    return off <= LINE_REL * (a.length + b.length) + 2 * LINE_ABS_PX


def merge_collinear(prims: list) -> list:
    """Merge line pieces drawn as separate strokes (a line split by a pen lift)."""
    prims = list(prims)
    changed = True
    while changed:
        changed = False
        lines = [i for i, p in enumerate(prims) if p.kind == "line"]
        cand = sorted((_along_gap(prims[i], prims[j]), i, j)
                      for ii, i in enumerate(lines) for j in lines[ii + 1:] if _mergeable(prims[i], prims[j]))
        for _, i, j in cand:                       # closest pair first; the union must still be a line
            a, b = prims[i], prims[j]
            m = _as_line(np.vstack([a.pts, b.pts]), a.strokes + b.strokes, a.arc_len + b.arc_len, trim=False)
            if m is not None:
                prims = [p for k, p in enumerate(prims) if k not in (i, j)] + [m]
                changed = True
                break
    return prims


def find_primitives(strokes) -> list:
    """Classify every stroke, then merge split lines. Strokes are objects with .xy (N, 2)."""
    prims = [classify_stroke(np.asarray(st.xy, float), i) for i, st in enumerate(strokes)]
    return merge_collinear(prims)
