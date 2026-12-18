"""Per-stage software latency instrumentation.

Every frame carries a capture timestamp; each pipeline stage stamps when it finishes. The
software latency of a frame = render-submit time - capture-arrival time. Camera exposure,
USB transfer and projector scan-out are NOT visible to software; they are measured
separately, glass-to-glass, in the hardware phase (docs/LATENCY_MEASUREMENT.md).
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np


def now_ns() -> int:
    return time.perf_counter_ns()


class StageTimer:
    def __init__(self):
        self.samples: dict[str, list[int]] = defaultdict(list)
        self._t0 = None
        self._last = None

    def start(self):
        self._t0 = self._last = now_ns()

    def lap(self, stage: str):
        t = now_ns()
        self.samples[stage].append(t - self._last)
        self._last = t

    def stop(self):
        self.samples["total"].append(now_ns() - self._t0)

    def summary_ms(self) -> dict:
        return {k: summarize_ms(v) for k, v in self.samples.items()}


def summarize_ms(ns) -> dict:
    a = np.asarray(ns, float) / 1e6
    if a.size == 0:
        return {}
    return {
        "n": int(a.size),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
        "mean": float(a.mean()),
        "jitter_sd": float(a.std()),
    }
