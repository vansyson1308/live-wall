"""The same throw under weaker gravity: calculated, never a measurement. Agent-owned (system side).

    fit = fitted(trial, first, stop)     the state of the ball in this part of the log, or NotEnough with the reason
    m = fit.model(t0, 1.6)               from the ball's own place and velocity at t0, a chosen gravity from there on
    m.at(t)                              n x 2, wall metres

The model: the ball flies in the plane of the wall, without air. So x is linear in time and y a parabola. The same kind
of curve is fitted to the measurements of the part that the operator chose. Its place and its velocity at t0 are where
the model begins; its own downward acceleration is not used, not shown and not kept: it is no measurement of g. No
recorded height is scaled.

No model without a flight that such a curve describes. `fitted` refuses what flight.py calls no free flight (also a
ball that comes towards the camera, if it is fast enough) and
- fewer than MIN_ROWS measurements: with less a hit cannot be told from noise,
- a hole longer than HOLE_S: then a dot is missing in the picture, and nothing could be compared there,
- measurements that are off the curve by more than OFF_M (RMS): then the air, or something else, counts too much,
- a velocity that changes suddenly by more than HIT m/s, and by more than HIT_SD times what noise makes of it: a hit.

Where the limits come from, and how good the curve is. Simulated throws of the 66 mm ball, 20 to 60 g, with air drag,
2.5 to 6 m/s, 0.3 to 0.95 s, 2 or 4 mm noise, 30 and 60 pictures per second, 15 cm in front of the wall, camera 4 m
away. 5 % of them are too short (under 0.4 s at 30 per second), 1 % more are refused. A hit that changes the velocity by
0.3, 0.5 or 1 m/s is refused in 70, 99 and 100 %. At the end of the part the curve for half the gravity was off the
simulated ball, which has air drag as a real one has, by 1.2 cm (median) and 2.7 cm (95 %) if the model begins at the
top, and by 5.6 and 14.5 cm if it begins with the throw. That is why it begins at the top unless the operator wants the
other. In whole attempts, from the hand to the floor, there was a curve for 98 % of the throws along the wall, and for
18, 0.5 and 0 % of those with 0.5, 1 and 2 m/s towards the camera or away from it. No limit was tuned to a real log.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from livewall.replay import flight
from livewall.replay.timeline import NotEnough, Trial

WEAKER = ("một nửa Trái Đất", 4.9), ("Sao Hỏa", 3.7), ("Mặt Trăng", 1.6)          # m/s^2, chosen and not measured
MIN_ROWS, HOLE_S, OFF_M, HIT, HIT_SD = 12, 0.1, 0.015, 0.3, 5.0
HOLE, POOR, SUDDEN = "Có đoạn không đo được bóng", "Đường bay không khớp với mô hình", "Bóng đổi vận tốc đột ngột"
VI = HOLE, POOR, SUDDEN


@dataclass(frozen=True)
class Model:
    g: float                                      # chosen, m/s^2 downward
    t0: float                                     # source time where it begins
    xy_m: tuple[float, float]                     # ... with the ball here, wall metres
    v_mps: tuple[float, float]                    # ... and this fast

    def at(self, t) -> np.ndarray:
        s = np.atleast_1d(np.asarray(t, float)) - self.t0
        return np.c_[self.xy_m[0] + self.v_mps[0] * s, self.xy_m[1] + self.v_mps[1] * s - self.g / 2 * s * s]


@dataclass(frozen=True)
class Fit:
    mid_s: float
    x: tuple[float, float]                        # velocity, place at mid_s
    y: tuple[float, float, float]                 # half the acceleration, velocity, place at mid_s
    off_m: float                                  # RMS

    def model(self, t0: float, g: float) -> Model:
        s, (a, b, c) = t0 - self.mid_s, self.y
        return Model(g, t0, (self.x[0] * s + self.x[1], a * s * s + b * s + c), (self.x[0], 2 * a * s + b))


def fitted(trial: Trial, first: int, stop: int) -> Fit:
    f = flight.examine(trial, first, stop)
    if f.why and f.vi != flight.NO_TOP:                       # a model can also begin where the throw does
        raise NotEnough(f.why, f.vi)
    rows = first + np.flatnonzero(~np.isnan(trial.xy[first:stop, 0]))
    t, xy = trial.t[rows], trial.xy[rows]
    if len(rows) < MIN_ROWS:
        raise NotEnough(f"{len(rows)} measurements are too few: at least {MIN_ROWS}", flight.SHORT)
    if (hole := np.diff(t).max()) > HOLE_S:
        raise NotEnough(f"the ball was not measured for {hole:.2f} s in this part, more than {HOLE_S:g}", HOLE)
    mid = float(t.mean())
    s = t - mid
    x, y = np.polyfit(s, xy[:, 0], 1), np.polyfit(s, xy[:, 1], 2)
    off = np.c_[xy[:, 0] - np.polyval(x, s), xy[:, 1] - np.polyval(y, s)]
    off_m = float(np.sqrt((off ** 2).sum() / (2 * len(s) - 5)))
    v, sd, at = _sudden(s, xy)
    if v > HIT and v > HIT_SD * sd:
        raise NotEnough(f"the velocity changes suddenly by {v:.1f} m/s at {t[at]:.2f} s: was the ball touched?", SUDDEN)
    if off_m > OFF_M:
        raise NotEnough(f"the measurements are {1000 * off_m:.0f} mm off the model, more than {1000 * OFF_M:.0f}", POOR)
    return Fit(mid, tuple(x.tolist()), tuple(y.tolist()), off_m)


def _sudden(s, xy) -> tuple[float, float, int]:
    """(change of velocity in m/s, what noise makes of it, at which row): the clearest single one, beside parabolas."""
    q, _ = np.linalg.qr(np.c_[s * s, s, np.ones_like(s)])
    rest, best = xy - q @ (q.T @ xy), (0.0, 1.0, 0)
    for i in range(3, len(s) - 3):
        bend = np.clip(s - s[i], 0, None)
        bend -= q @ (q.T @ bend)
        size = float(bend @ bend)
        v = bend @ rest / size
        sd = float(np.sqrt(((rest - np.outer(bend, v)) ** 2).sum() / (2 * len(s) - 8) / size)) + 1e-9
        if (dv := float(np.linalg.norm(v))) / sd > best[0] / best[1]:
            best = dv, sd, i
    return best
