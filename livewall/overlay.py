"""What the wall shows: trail, velocity vector and a live x(t)/v(t) graph panel.

Rendered in camera pixels for the screen demo. In the projector phase the same primitives are
drawn in projector pixels through H_proj_from_world (docs/SPEC.md §4.2) — the drawing code
takes a `to_px` mapping so it does not care which surface it draws on.

Gaps (AGENTS.md rule 7: nothing is drawn across a gap in the track). The bench uses neither of these,
so its drawing is unchanged: every pushed point is joined to the previous one.
- `gap_s`: trail and graph lines are broken wherever two consecutive pushed samples are more than
  `gap_s` seconds apart.
- `end_run(t)`: call on a frame that shows no position. It removes the velocity arrow (no stale
  vector), starts a new trail/graph run at the next push (no line across the miss), keeps the graph's
  right edge at the current time (the curve scrolls on, its newest value is not shown as "now") and
  drops samples older than `graph_seconds`. The live app (livewall/app.py) uses both.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

TRAIL = (255, 200, 0)
VEL = (0, 220, 0)
PRED = (200, 0, 200)


class Overlay:
    def __init__(self, to_px, graph_seconds=3.0, panel=(20, 20, 300, 140), gap_s=None):
        self.to_px = to_px
        self.trail = deque(maxlen=90)
        self.trail_t = deque(maxlen=90)
        self.gap_s = gap_s
        self._breaks = deque(maxlen=256)  # times of samples that start a new run (after end_run)
        self._new_run = False
        self._miss_t = None               # time of the latest frame without a position (end_run)
        self.series = deque()
        self.graph_seconds = graph_seconds
        self.panel = panel
        self.prediction = None  # (N,2) metres, student's predicted path

    def push(self, t, xy_m, v_m=None):
        if self._new_run:
            self._breaks.append(float(t))
            self._new_run = False
        self._miss_t = None
        self.trail.append(np.asarray(xy_m, float))
        self.trail_t.append(float(t))
        self.series.append((t, float(xy_m[1]), None if v_m is None else float(np.linalg.norm(v_m))))
        while self.series and self.series[0][0] < t - self.graph_seconds:
            self.series.popleft()
        self._v = v_m

    def end_run(self, t: float) -> None:
        """Frame at time t shows no position (see the module docstring). Not used by the bench."""
        t = float(t)
        self._v = None
        self._new_run = True
        self._miss_t = t if self._miss_t is None else max(self._miss_t, t)
        while self.series and self.series[0][0] < t - self.graph_seconds:
            self.series.popleft()
        while self.trail_t and self.trail_t[0] < t - self.graph_seconds:
            self.trail_t.popleft()
            self.trail.popleft()

    def _runs(self, t) -> list[slice]:
        """Runs of points (slices, >= 2 points each) to draw as one polyline each: all points unless
        gap_s or end_run breaks are in use; then split at time gaps > gap_s and at run starts."""
        n = len(t)
        if n < 2 or (self.gap_s is None and not self._breaks):
            edges = [0, n]
        else:
            tt = np.asarray(t, float)
            cut = np.zeros(n - 1, bool)
            if self.gap_s is not None:
                cut |= np.diff(tt) > self.gap_s
            if self._breaks:   # a run start lies in (t[i], t[i+1]] -> no line from i to i+1
                k = np.searchsorted(np.fromiter(self._breaks, float), tt, side="right")
                cut |= k[1:] > k[:-1]
            edges = [0, *(np.flatnonzero(cut) + 1).tolist(), n]
        return [slice(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1]

    def draw(self, img: np.ndarray) -> np.ndarray:
        if self.prediction is not None and len(self.prediction) > 1:
            cv2.polylines(img, [self.to_px(self.prediction).astype(np.int32)], False, PRED, 2, cv2.LINE_AA)
        if len(self.trail) > 1:
            px = self.to_px(np.array(self.trail)).astype(np.int32)
            for r in self._runs(self.trail_t):
                cv2.polylines(img, [px[r]], False, TRAIL, 2, cv2.LINE_AA)
            v = getattr(self, "_v", None)
            if v is not None and np.all(np.isfinite(v)):
                p0 = self.trail[-1]
                a, b = self.to_px(np.array([p0, p0 + 0.15 * np.asarray(v)])).astype(int)
                cv2.arrowedLine(img, tuple(a), tuple(b), VEL, 2, cv2.LINE_AA, tipLength=0.25)
        x0, y0, w, h = self.panel
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (40, 40, 40), -1)
        if len(self.series) > 1:
            s = np.array([(t, y, np.nan if v is None else v) for t, y, v in self.series], float)
            t_now = s[-1, 0] if self._miss_t is None else max(s[-1, 0], self._miss_t)
            tn = (s[:, 0] - t_now + self.graph_seconds) / self.graph_seconds
            for col, lo, hi, colour in ((1, 0, 2.5, TRAIL), (2, 0, 8.0, VEL)):
                ok = np.isfinite(s[:, col])
                if ok.sum() > 1:
                    yy = y0 + h - (np.clip(s[ok, col], lo, hi) - lo) / (hi - lo) * h
                    pts = np.stack([x0 + tn[ok] * w, yy], 1).astype(np.int32)
                    for r in self._runs(s[ok, 0]):
                        cv2.polylines(img, [pts[r]], False, colour, 1, cv2.LINE_AA)
        return img
