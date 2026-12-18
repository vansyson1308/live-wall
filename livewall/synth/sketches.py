"""Synthetic hand-drawn sketches as pen strokes (M4). PROTECTED.

Input format follows RealitySketch (Suzuki et al., UIST 2020): the teacher draws with a pen or finger
on a tablet/phone, so the system receives strokes (polylines with timestamps), not a photo. Photo
input is future work (D-016).

A sketch is one of a CLOSED library of templates, or something else that must be refused:
  incline      ground line + slope line (+ optional vertical side)    params: angle_deg, length
  ramp_ball    incline + a ball near the top of the slope              params: angle_deg, length
  pendulum     short ceiling line + string + bob at the lower end      params: angle_deg (from vertical), length
  projectile   ground + launcher line + dashed flight arc             params: angle_deg
  wall         ground + vertical wall line + ball on the ground       params: length (wall height)
Unsupported: house, tree, sun, smiley, stick figure, car, star, scribble.

angle_deg is measured against the drawn ground/ceiling line (so page rotation does not change it).
length = the parameter segment's drawn length / CANVAS_W.
Hand-drawn effects: smooth perpendicular wobble, pen jitter, overshoot/undershoot at the ends,
end hooks, a line split into two strokes, random stroke order, page rotation +-8 deg, scale 0.7-1.2.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

CANVAS_W, CANVAS_H = 1000.0, 700.0
TEMPLATES = ("incline", "ramp_ball", "pendulum", "projectile", "wall")
UNSUPPORTED = ("house", "tree", "sun", "smiley", "stick_figure", "car", "star", "scribble")


@dataclass
class Stroke:
    xy: np.ndarray        # (N, 2) canvas px, y down
    t: np.ndarray         # (N,) seconds since the sketch started


@dataclass
class Sketch:
    sketch_id: str
    strokes: list
    template: str | None                       # None = unsupported (must be refused)
    params: dict = field(default_factory=dict)  # angle_deg, length


class _Pen:
    def __init__(self, rng):
        self.rng = rng
        self.strokes = []
        self.clock = 0.0

    def _emit(self, pts):
        n = len(pts)
        speed = self.rng.uniform(300, 900)                       # px/s
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        t = self.clock + seg / speed
        self.clock = float(t[-1]) + self.rng.uniform(0.15, 0.6)
        self.strokes.append(Stroke(pts.astype(float), t))
        return n

    def line(self, a, b, split_p=0.15):
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = np.linalg.norm(b - a)
        if L < 1:
            return
        d = (b - a) / L
        nrm = np.array([-d[1], d[0]])
        o0, o1 = self.rng.uniform(-4, 9, 2)                     # under/overshoot at each end
        s = np.linspace(-o0, L + o1, max(8, int(L / 4)))
        wob = (self.rng.uniform(0, 0.012) * L * np.sin(np.pi * (s / L) * self.rng.uniform(0.6, 1.6) + self.rng.uniform(0, 6))
               + self.rng.normal(0, 0.5, s.size))
        pts = a[None] + s[:, None] * d[None] + wob[:, None] * nrm[None]
        if self.rng.random() < 0.3:                              # end hook
            k = int(self.rng.integers(2, 5))
            hook = pts[-1] + np.outer(np.arange(1, k + 1), nrm * self.rng.choice([-1, 1]) * 2.0 + d * 0.5)
            pts = np.vstack([pts, hook])
        if self.rng.random() < split_p and len(pts) > 20:
            c = int(len(pts) * self.rng.uniform(0.35, 0.65))
            self._emit(pts[:c + 1])
            self._emit(pts[c - 1:])
        else:
            self._emit(pts)

    def circle(self, c, r):
        c = np.asarray(c, float)
        a0 = self.rng.uniform(0, 2 * np.pi)
        sweep = 2 * np.pi * self.rng.uniform(0.95, 1.12)
        th = a0 + np.linspace(0, sweep, max(16, int(2 * np.pi * r / 4)))
        rr = r * (1 + 0.05 * np.sin(2 * th + self.rng.uniform(0, 6))) + self.rng.normal(0, 0.5, th.size)
        self._emit(c[None] + np.stack([np.cos(th), np.sin(th)], 1) * rr[:, None])

    def arc_dashes(self, p0, v, g, n=6):
        """Dashed parabola from p0 with initial direction v (canvas px, y down), as short strokes."""
        T = 2 * -v[1] / g if v[1] < 0 else 1.0
        ts = np.linspace(0.12 * T, 0.95 * T, n)
        for t0 in ts:
            tt = np.linspace(t0, t0 + 0.06 * T, 5)
            pts = np.stack([p0[0] + v[0] * tt, p0[1] + v[1] * tt + 0.5 * g * tt ** 2], 1)
            self._emit(pts + self.rng.normal(0, 0.5, pts.shape))

    def scribble(self, c, size):
        k = int(self.rng.integers(25, 60))
        pts = np.cumsum(self.rng.normal(0, size / 6, (k, 2)), 0)
        self._emit(np.asarray(c, float)[None] + pts - pts.mean(0))


def _rot(theta):
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def _draw(kind, rng):
    """Draw in a local frame (y down, ground at y=0 going +x). Returns pen, params (local)."""
    pen = _Pen(rng)
    P = {}
    if kind in ("incline", "ramp_ball"):
        th = rng.uniform(12, 55)
        L = rng.uniform(260, 460)
        x0 = rng.uniform(-60, 0)
        top = np.array([L * np.cos(np.radians(th)), -L * np.sin(np.radians(th))])
        pen.line((x0 - rng.uniform(20, 120), 0), (top[0] + rng.uniform(40, 160), 0))
        pen.line((0, 0), top)
        if rng.random() < 0.5:
            pen.line(top, (top[0], 0))
        if kind == "ramp_ball":
            r = rng.uniform(14, 28)
            u = np.array([np.cos(np.radians(th)), -np.sin(np.radians(th))])
            c = u * L * rng.uniform(0.75, 0.92) + np.array([u[1], -u[0]]) * (r + 2)
            pen.circle(c, r)
        P = {"angle_deg": th, "length": L}
    elif kind == "pendulum":
        ph = rng.uniform(10, 45) * rng.choice([-1, 1])
        L = rng.uniform(220, 420)
        pen.line((-rng.uniform(60, 120), 0), (rng.uniform(60, 120), 0))
        end = np.array([L * np.sin(np.radians(ph)), L * np.cos(np.radians(ph))])
        pen.line((0, 0), end)
        r = rng.uniform(16, 30)
        pen.circle(end + end / L * r, r)
        P = {"angle_deg": abs(ph), "length": L}
    elif kind == "projectile":
        al = rng.uniform(18, 72)
        L = rng.uniform(70, 150)
        pen.line((-rng.uniform(40, 120), 0), (rng.uniform(450, 650), 0))
        tip = np.array([L * np.cos(np.radians(al)), -L * np.sin(np.radians(al))])
        pen.line((0, 0), tip)
        sp = rng.uniform(1.0, 1.4)
        pen.arc_dashes(tip, (np.cos(np.radians(al)) * 300 * sp, -np.sin(np.radians(al)) * 300 * sp), 600.0,
                       n=int(rng.integers(4, 8)))
        P = {"angle_deg": al}          # launch speed is set in the UI, not drawn
    elif kind == "wall":
        H = rng.uniform(140, 380)
        xw = rng.uniform(250, 450)
        pen.line((-rng.uniform(20, 80), 0), (xw + rng.uniform(80, 200), 0))
        pen.line((xw, 0), (xw, -H))
        r = rng.uniform(14, 28)
        pen.circle((rng.uniform(40, xw - 80), -r - 2), r)
        P = {"length": H}
    elif kind == "house":
        w, h = rng.uniform(180, 300), rng.uniform(140, 240)
        pen.line((-60, 0), (w + 60, 0))
        pen.line((0, 0), (0, -h)); pen.line((w, 0), (w, -h)); pen.line((0, -h), (w, -h))
        apex = (w / 2, -h - rng.uniform(70, 140))
        pen.line((0, -h), apex); pen.line(apex, (w, -h))
    elif kind == "tree":
        h = rng.uniform(150, 260)
        pen.line((-120, 0), (120, 0)); pen.line((0, 0), (0, -h))
        pen.circle((0, -h - 60), rng.uniform(55, 90))
    elif kind == "sun":
        r = rng.uniform(50, 90)
        pen.circle((0, 0), r)
        for a in np.linspace(0, 2 * np.pi, int(rng.integers(6, 11)), endpoint=False):
            u = np.array([np.cos(a), np.sin(a)])
            pen.line(u * (r + 12), u * (r + rng.uniform(50, 90)), split_p=0)
    elif kind == "smiley":
        r = rng.uniform(90, 150)
        pen.circle((0, 0), r)
        pen.circle((-r / 3, -r / 3), r / 10); pen.circle((r / 3, -r / 3), r / 10)
        th = np.linspace(0.2 * np.pi, 0.8 * np.pi, 20)
        pen._emit(np.stack([np.cos(th), np.sin(th)], 1) * r * 0.55)
    elif kind == "stick_figure":
        pen.circle((0, -260), 30)
        pen.line((0, -230), (0, -110)); pen.line((0, -110), (-40, 0)); pen.line((0, -110), (40, 0))
        pen.line((-60, -190), (60, -190))
    elif kind == "car":
        w = rng.uniform(220, 320)
        pen.line((0, -30), (w, -30)); pen.line((0, -90), (w, -90))
        pen.line((0, -30), (0, -90)); pen.line((w, -30), (w, -90))
        pen.circle((w * 0.2, -20), 22); pen.circle((w * 0.8, -20), 22)
        pen.line((-80, 0), (w + 80, 0))
    elif kind == "star":
        R = rng.uniform(90, 150)
        pts = [np.array([np.sin(a), -np.cos(a)]) * R for a in np.arange(5) * 4 * np.pi / 5]
        for i in range(5):
            pen.line(pts[i], pts[(i + 1) % 5], split_p=0)
    elif kind == "scribble":
        for _ in range(int(rng.integers(1, 4))):
            pen.scribble(rng.uniform(-100, 100, 2), rng.uniform(80, 200))
    return pen, P


def make_sketch(seed: int, k: int) -> Sketch:
    rng = np.random.default_rng([zlib.crc32(b"sketch"), int(seed), int(k)])
    kinds = TEMPLATES + UNSUPPORTED
    # 3 supported : 1 unsupported
    kind = TEMPLATES[k % 5] if k % 4 != 3 else UNSUPPORTED[(k // 4) % len(UNSUPPORTED)]
    pen, P = _draw(kind, rng)
    s = rng.uniform(0.7, 1.2)
    R = _rot(np.radians(rng.uniform(-8, 8)))
    allp = np.vstack([st.xy for st in pen.strokes])
    centre = allp.mean(0)
    off = np.array([CANVAS_W / 2, CANVAS_H / 2]) + rng.uniform(-60, 60, 2)
    strokes = [Stroke((st.xy - centre) @ R.T * s + off, st.t) for st in pen.strokes]
    order = rng.permutation(len(strokes))
    strokes = [strokes[i] for i in order]
    params = {}
    if "angle_deg" in P:
        params["angle_deg"] = float(P["angle_deg"])
    if "length" in P:
        params["length"] = float(P["length"] * s / CANVAS_W)
    return Sketch(f"{kind}/s{seed}k{k}", strokes, kind if kind in TEMPLATES else None, params)


def iter_sketches(seeds=range(4), per_seed=120):
    for sd in seeds:
        for k in range(per_seed):
            yield make_sketch(sd, k)
