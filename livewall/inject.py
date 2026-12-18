"""Controlled degradation of the displayed signal: the independent variables of the study.

The research question (docs/STUDY_PROTOCOL.md) is how much *added* latency and spatial error
a classroom tolerates. So the system's own latency/error must be small and known
(acceptance gates), and on top of it we inject exact, logged amounts:

- DelayLine: display what was captured `delay_s` ago. The camera and the display are not
  synchronised (60 fps vs 59.94 Hz, D-017), so no captured frame is exactly `delay_s` old when the
  display asks; the line shows the captured frame NEAREST to t_now - delay_s and reports the delay
  it actually applied, so a session logs the delay every trial really had, not only the one
  requested. A shown frame is at most half the gap between the two captured frames around the
  target away from it (half a frame period plus timestamp jitter when no frame is dropped, one
  frame period across a single dropped frame) and never more than the gap limit (one nominal
  frame interval + 3 robust SD of the intervals); inside a longer capture gap or a stall the read
  is refused (None + reason) instead of showing a frame whose delay is far from the requested one.
- ErrorInjector: offset (misregistration), white jitter, low-frequency drift, dropouts.

Both are deterministic given a seed, so a session can be replayed bit-for-bit.
"""
from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass

import numpy as np

_EPS_S = 1e-12        # a frame captured exactly at the target counts as "at or before" it
_LIMIT_EPS_S = 1e-9   # float slack on the gap limit (timestamps are sums of float periods)
INTERVAL_WINDOW = 31  # push intervals kept for the nominal frame interval (~0.5 s at 60 fps)
GAP_SDS = 3.0         # jitter allowance of the gap limit, in robust SDs of the push intervals


class DelayLine:
    """Show the captured frame nearest to `t_now - delay_s`, never one captured after `t_now`.

    Contract (D-017, AGENTS.md rule 7):
    - `push(t_capture, value)` stores a captured frame (timestamps in seconds). Late,
      out-of-order frames are inserted in time order, unless they are older than (or as old as)
      the frame already used as the "at or before" anchor or the frame last shown: such a frame
      could never be nearest again, or would move the display back in time, so it is dropped.
    - Nominal frame interval = lower median of the last `INTERVAL_WINDOW` intervals between
      in-order pushes (robust to dropped frames and jitter; the lower median is the conservative
      choice while the window is short). Gap limit = interval + `GAP_SDS` x 1.4826 x MAD of the
      intervals: a single dropped frame (nearest frame at most one interval off) is still shown,
      anything longer is a capture gap.
    - `read(t_now)` returns the value of the frame whose capture time is nearest to
      `t_now - delay_s`, among frames captured at or before `t_now` (causal). Ties go to the older
      frame (delay >= requested). It returns None, with `reason` set:
      * until a frame captured at or before `t_now - delay_s` exists (history shorter than the
        delay: the only candidates would be much younger than requested);
      * when the nearest frame is farther from `t_now - delay_s` than the gap limit (a capture
        gap or a stall: showing it would be a forward-fill or an almost undelayed frame);
      * while the interval is unknown (one frame pushed) and that frame is not at the target.
      `t_now` must not go backwards between reads.
    - After a read that shows a frame, `current = (t_capture, value)` and
      `actual_delay_s = t_now - t_capture` (the delay the viewer really got); after a refused
      read both are None.
    - `shown_stats()` summarises the reads since the last reset (shown frames and refusals): one
      call per trial gives what the study logs for that trial.
    """

    def __init__(self, delay_s: float):
        delay_s = float(delay_s)
        if not math.isfinite(delay_s) or delay_s < 0:
            raise ValueError("delay must be finite and >= 0")
        self.delay_s = delay_s
        self.buf: deque = deque()   # frames captured after the anchor, oldest first
        self._anchor = None         # latest frame at or before the last target
        self._t_last_read = None
        self._t_last_shown = None   # capture time of the last frame shown (survives refusals)
        self._t_max = None          # latest capture time pushed
        self._intervals: deque = deque(maxlen=INTERVAL_WINDOW)
        self._dt = self._dt_sd = None
        self.current = None         # (t_capture, value) shown at the last read
        self.actual_delay_s = None  # t_now - t_capture of the frame shown at the last read
        self.reason = "no frame captured yet"
        self._reset_stats()

    # ---------- capture side ----------
    def push(self, t_capture: float, value):
        t = float(t_capture)
        if not math.isfinite(t):
            raise ValueError("t_capture must be finite")
        if self._anchor is not None and t <= self._anchor[0]:
            return   # older than the anchor: can never be the nearest frame again
        if self._t_last_shown is not None and t <= self._t_last_shown:
            return   # older than what is on screen: showing it would move the display backwards
        if self._t_max is None or t > self._t_max:
            if self._t_max is not None:
                self._intervals.append(t - self._t_max)
                self._update_interval()
            self._t_max = t
            self.buf.append((t, value))
            return
        if any(f[0] == t for f in self.buf):
            return   # same capture time already buffered: keep the first
        i = len(self.buf)
        while i > 0 and self.buf[i - 1][0] > t:
            i -= 1
        self.buf.insert(i, (t, value))

    def _update_interval(self):
        dt = statistics.median_low(self._intervals)
        self._dt = dt
        self._dt_sd = 1.4826 * statistics.median_low([abs(x - dt) for x in self._intervals])

    @property
    def frame_interval_s(self):
        """Nominal frame interval (lower median of recent push intervals), None before 2 frames."""
        return self._dt

    @property
    def gap_limit_s(self):
        """Largest |t_capture - (t_now - delay)| a shown frame may have; None before 2 frames."""
        return None if self._dt is None else self._dt + GAP_SDS * self._dt_sd

    # ---------- display side ----------
    def read(self, t_now: float):
        """Value of the captured frame nearest to t_now - delay (causal), or None + `reason`."""
        r = self.read_with_t(t_now)
        return None if r is None else r[1]

    def read_with_t(self, t_now: float):
        """(t_capture, value) of the frame shown at t_now, or None (see `reason`)."""
        t = float(t_now)
        if not math.isfinite(t):
            raise ValueError("t_now must be finite")
        if self._t_last_read is not None and t < self._t_last_read:
            raise ValueError("t_now went backwards: reads must be in time order")
        self._t_last_read = t
        target = t - self.delay_s
        while self.buf and self.buf[0][0] <= target + _EPS_S:
            self._anchor = self.buf.popleft()
        if self._anchor is None:
            return self._refuse("no frame captured yet" if not self.buf else
                                "no frame captured at or before t_now - delay yet")
        best = self._anchor
        if self.buf:
            nxt = self.buf[0]
            if nxt[0] <= t + _EPS_S and (nxt[0] - target) < (target - best[0]):
                best = nxt   # younger neighbour is nearer; it stays buffered for later reads
        err = abs(best[0] - target)
        limit = self.gap_limit_s
        if limit is None and err > _LIMIT_EPS_S:
            return self._refuse(f"frame interval unknown (one frame captured) and that frame is "
                                f"{err * 1000:.1f} ms from t_now - delay")
        if limit is not None and err > limit + _LIMIT_EPS_S:
            return self._refuse(f"capture gap: nearest frame {err * 1000:.1f} ms from t_now - delay "
                                f"(limit {limit * 1000:.1f} ms = one frame interval + jitter)")
        self.current = best
        self._t_last_shown = best[0]
        self.actual_delay_s = t - best[0]
        self.reason = ""
        self._accumulate(self.actual_delay_s)
        return best

    def _refuse(self, reason: str):
        self.current, self.actual_delay_s = None, None
        self.reason = reason
        self._n_refused += 1
        return None

    # O(1)-memory running statistics of the reads (Welford), reset per trial
    def _reset_stats(self):
        self._n, self._mean, self._m2, self._n_refused = 0, 0.0, 0.0, 0
        self._min = self._max = self._max_abs_err = None

    def _accumulate(self, d: float):
        self._n += 1
        delta = d - self._mean
        self._mean += delta / self._n
        self._m2 += delta * (d - self._mean)
        self._min = d if self._min is None else min(self._min, d)
        self._max = d if self._max is None else max(self._max, d)
        err = abs(d - self.delay_s)
        self._max_abs_err = err if self._max_abs_err is None else max(self._max_abs_err, err)

    def shown_stats(self, reset: bool = True) -> dict:
        """Actual delays (ms) of the frames shown since the last reset (one trial's log entry).

        Keys: requested_ms, n_frames (reads that showed a frame), n_refused (reads refused, see
        `reason` of `read`), mean_ms, sd_ms (population SD, ddof=0), min_ms, max_ms,
        max_abs_err_ms (max |actual - requested|), reason. With no frame shown the numbers are
        None and `reason` says why. Running statistics: memory does not grow with the reads.
        """
        n = self._n
        out = {"requested_ms": self.delay_s * 1000.0, "n_frames": n, "n_refused": self._n_refused}
        if n == 0:
            out |= {"mean_ms": None, "sd_ms": None, "min_ms": None, "max_ms": None,
                    "max_abs_err_ms": None,
                    "reason": "no frame shown" + (f" ({self._n_refused} reads refused)" if self._n_refused else "")}
        else:
            out |= {"mean_ms": self._mean * 1000.0,
                    "sd_ms": math.sqrt(max(self._m2, 0.0) / n) * 1000.0,
                    "min_ms": self._min * 1000.0, "max_ms": self._max * 1000.0,
                    "max_abs_err_ms": self._max_abs_err * 1000.0, "reason": None}
        if reset:
            self._reset_stats()
        return out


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
