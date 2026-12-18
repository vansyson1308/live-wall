"""Analytic ground-truth motions on the wall plane (metres, Y up).

Every scene exposes `pos(t) -> (N, 2)` and `duration`. Ground truth is exact (closed form
or a tight-tolerance ODE solve), so tracking and kinematics errors are measured, not guessed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

G = 9.81


@dataclass
class Scene:
    name: str
    duration: float

    def pos(self, t: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def physics(self) -> dict:
        """Physical parameters a kinematics check can recover (e.g. g)."""
        return {}


@dataclass
class FreeFall(Scene):
    x0: float = 2.0
    y0: float = 2.0
    hold: float = 0.3      # ball held still before release
    floor: float = 0.12
    g: float = G

    def pos(self, t):
        t = np.asarray(t, float)
        tf = np.clip(t - self.hold, 0, None)
        y = np.maximum(self.y0 - 0.5 * self.g * tf ** 2, self.floor)
        return np.stack([np.full_like(t, self.x0), y], 1)

    def physics(self):
        return {"g": self.g, "release_t": self.hold,
                "land_t": self.hold + np.sqrt(2 * (self.y0 - self.floor) / self.g)}


@dataclass
class Projectile(Scene):
    x0: float = 0.4
    y0: float = 0.6
    vx: float = 2.6
    vy: float = 4.2
    t0: float = 0.2
    floor: float = 0.12
    g: float = G

    def t_land(self):
        disc = self.vy ** 2 + 2 * self.g * (self.y0 - self.floor)
        return self.t0 + (self.vy + np.sqrt(disc)) / self.g

    def pos(self, t):
        """Flight until the ball reaches the floor line, then it stays at the landing point
        (closed form, so single-sample and vector queries agree exactly)."""
        t = np.asarray(t, float)
        tt = np.clip(np.minimum(t, self.t_land()) - self.t0, 0, None)
        x = self.x0 + self.vx * tt
        y = np.maximum(self.y0 + self.vy * tt - 0.5 * self.g * tt ** 2, self.floor)
        return np.stack([x, y], 1)

    def physics(self):
        return {"g": self.g, "vx": self.vx, "vy": self.vy, "release_t": self.t0}


@dataclass
class Pendulum(Scene):
    px: float = 2.0
    py: float = 2.15
    length: float = 1.3
    theta0_deg: float = 30.0
    damping: float = 0.05   # 1/s
    g: float = G
    _sol: object = field(default=None, repr=False)

    def _solve(self):
        if self._sol is None:
            f = lambda t, s: [s[1], -self.g / self.length * np.sin(s[0]) - self.damping * s[1]]
            self._sol = solve_ivp(f, (0, self.duration + 0.1), [np.radians(self.theta0_deg), 0.0],
                                  dense_output=True, rtol=1e-10, atol=1e-12)
        return self._sol

    def pos(self, t):
        th = self._solve().sol(np.asarray(t, float))[0]
        return np.stack([self.px + self.length * np.sin(th), self.py - self.length * np.cos(th)], 1)

    def physics(self):
        return {"g": self.g, "length": self.length,
                "period_small_angle": 2 * np.pi * np.sqrt(self.length / self.g)}


@dataclass
class InclineRoll(Scene):
    """Solid ball rolling without slipping down a plane: a = 5/7 g sin(angle)."""
    x0: float = 0.5
    y0: float = 1.6
    angle_deg: float = 20.0
    t0: float = 0.3
    g: float = G

    def pos(self, t):
        t = np.asarray(t, float)
        tt = np.clip(t - self.t0, 0, None)
        a = 5 / 7 * self.g * np.sin(np.radians(self.angle_deg))
        s = 0.5 * a * tt ** 2
        th = np.radians(self.angle_deg)
        x = self.x0 + s * np.cos(th)
        y = np.maximum(self.y0 - s * np.sin(th), 0.12)
        return np.stack([x, y], 1)

    def physics(self):
        return {"a_along": 5 / 7 * self.g * np.sin(np.radians(self.angle_deg)), "release_t": self.t0}


@dataclass
class Walker(Scene):
    """Walk-the-graph: a person's floor position x(t) (metres from the wall origin).
    Piecewise: stand, walk away at v1, stop, walk back at v2. Used for the pose path,
    which is tested on keypoints rather than rendered pixels (docs/SPEC.md §5.2)."""
    segments: tuple = ((0.6, 0.0), (1.5, 0.9), (0.8, 0.0), (1.2, -1.2))  # (seconds, velocity m/s)
    x0: float = 0.8

    def __post_init__(self):
        self.duration = float(sum(s for s, _ in self.segments))

    def pos(self, t):
        t = np.asarray(t, float)
        x = np.full_like(t, self.x0)
        start, xs = 0.0, self.x0
        for dur, v in self.segments:
            m = (t >= start) & (t < start + dur)
            x[m] = xs + v * (t[m] - start)
            later = t >= start + dur
            x[later] = xs + v * dur
            xs += v * dur
            start += dur
        return np.stack([x, np.zeros_like(x)], 1)


def default_scenes() -> dict[str, Scene]:
    return {
        "free_fall": FreeFall("free_fall", duration=1.0),
        "projectile": Projectile("projectile", duration=1.2),
        "pendulum": Pendulum("pendulum", duration=3.0),
        "incline": InclineRoll("incline", duration=1.6),
        "fast_throw": Projectile("fast_throw", duration=0.8, x0=0.3, y0=0.5, vx=5.5, vy=3.0, t0=0.1),
    }
