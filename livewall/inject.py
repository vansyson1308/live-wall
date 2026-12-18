"""Controlled degradation of the displayed signal: the independent variables of the study.

The research question (docs/STUDY_PROTOCOL.md) is how much *added* latency and spatial error
a classroom tolerates. So the system's own latency/error must be small and known
(acceptance gates), and on top of it we inject exact, logged amounts:

- DelayLine: display what was captured `delay_s` ago (exact, independent of frame rate).
- ErrorInjector: offset (misregistration), white jitter, low-frequency drift, dropouts.

Both are deterministic given a seed, so a session can be replayed bit-for-bit.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


class DelayLine:
    def __init__(self, delay_s: float):
        if delay_s < 0:
            raise ValueError("delay must be >= 0")
        self.delay_s = delay_s
        self.buf: deque = deque()
        self.current = None

    def push(self, t_capture: float, value):
        self.buf.append((t_capture, value))

    def read(self, t_now: float):
        """Latest value captured at or before t_now - delay (None until one exists)."""
        cutoff = t_now - self.delay_s + 1e-12
        while self.buf and self.buf[0][0] <= cutoff:
            self.current = self.buf.popleft()
        return None if self.current is None else self.current[1]

    def read_with_t(self, t_now: float):
        self.read(t_now)
        return self.current


@dataclass
class ErrorSpec:
    offset_m: tuple = (0.0, 0.0)   # constant misregistration
    jitter_sd_m: float = 0.0       # white noise per frame
    drift_sd_m: float = 0.0        # slow wander (first-order low-pass of noise)
    drift_tau_s: float = 1.0
    dropout_p: float = 0.0         # per-frame probability to freeze (hold last shown value)


class ErrorInjector:
    def __init__(self, spec: ErrorSpec, seed: int = 0):
        self.s = spec
        self.rng = np.random.default_rng(seed)
        self.drift = np.zeros(2)
        self.last_t = None
        self.last_out = None

    def apply(self, t: float, xy_m) -> np.ndarray:
        xy = np.asarray(xy_m, float)
        if self.last_out is not None and self.rng.random() < self.s.dropout_p:
            return self.last_out
        if self.s.drift_sd_m and self.last_t is not None:
            dt = max(t - self.last_t, 1e-4)
            a = np.exp(-dt / self.s.drift_tau_s)
            # stationary OU process with sd = drift_sd_m
            self.drift = a * self.drift + np.sqrt(1 - a * a) * self.rng.normal(0, self.s.drift_sd_m, 2)
        self.last_t = t
        out = xy + np.asarray(self.s.offset_m) + self.drift
        if self.s.jitter_sd_m:
            out = out + self.rng.normal(0, self.s.jitter_sd_m, 2)
        self.last_out = out
        return out
