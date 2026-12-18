"""What the wall shows: trail, velocity vector and a live x(t)/v(t) graph panel.

Rendered in camera pixels for the screen demo. In the projector phase the same primitives are
drawn in projector pixels through H_proj_from_world (docs/SPEC.md §4.2) — the drawing code
takes a `to_px` mapping so it does not care which surface it draws on.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

TRAIL = (255, 200, 0)
VEL = (0, 220, 0)
PRED = (200, 0, 200)


class Overlay:
    def __init__(self, to_px, graph_seconds=3.0, panel=(20, 20, 300, 140)):
        self.to_px = to_px
        self.trail = deque(maxlen=90)
        self.series = deque()
        self.graph_seconds = graph_seconds
        self.panel = panel
        self.prediction = None  # (N,2) metres, student's predicted path

    def push(self, t, xy_m, v_m=None):
        self.trail.append(np.asarray(xy_m, float))
        self.series.append((t, float(xy_m[1]), None if v_m is None else float(np.linalg.norm(v_m))))
        while self.series and self.series[0][0] < t - self.graph_seconds:
            self.series.popleft()
        self._v = v_m

    def draw(self, img: np.ndarray) -> np.ndarray:
        if self.prediction is not None and len(self.prediction) > 1:
            cv2.polylines(img, [self.to_px(self.prediction).astype(np.int32)], False, PRED, 2, cv2.LINE_AA)
        if len(self.trail) > 1:
            cv2.polylines(img, [self.to_px(np.array(self.trail)).astype(np.int32)], False, TRAIL, 2, cv2.LINE_AA)
            v = getattr(self, "_v", None)
            if v is not None and np.all(np.isfinite(v)):
                p0 = self.trail[-1]
                a, b = self.to_px(np.array([p0, p0 + 0.15 * np.asarray(v)])).astype(int)
                cv2.arrowedLine(img, tuple(a), tuple(b), VEL, 2, cv2.LINE_AA, tipLength=0.25)
        x0, y0, w, h = self.panel
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (40, 40, 40), -1)
        if len(self.series) > 1:
            s = np.array([(t, y, np.nan if v is None else v) for t, y, v in self.series], float)
            tn = (s[:, 0] - s[-1, 0] + self.graph_seconds) / self.graph_seconds
            for col, lo, hi, colour in ((1, 0, 2.5, TRAIL), (2, 0, 8.0, VEL)):
                ok = np.isfinite(s[:, col])
                if ok.sum() > 1:
                    yy = y0 + h - (np.clip(s[ok, col], lo, hi) - lo) / (hi - lo) * h
                    pts = np.stack([x0 + tn[ok] * w, yy], 1).astype(np.int32)
                    cv2.polylines(img, [pts], False, colour, 1, cv2.LINE_AA)
        return img
