"""Primitives -> one template of the closed library by structure, or a refusal. Agent-owned.

Every template is a small scene graph of primitives with contact relations; a sketch is accepted only
when one template explains EVERY primitive, and refused when none or more than one does:
  incline     slope line standing on a base (ground) line, optional back side from the slope top down
              to the ground; nothing else
  ramp_ball   incline + one circle resting on the upper side of the slope
  pendulum    string line hanging below a base (ceiling) line + one circle (bob) at its lower end
  projectile  launcher line standing on the ground + >= 2 short straight dashes that form one flight
              path from the launcher tip: their midpoints lie on a parabola through the tip that
              curves down the page (gravity), leaves the tip along the launcher, and every dash runs
              along that parabola (`flight_path`)
  wall        steep wall line standing on the ground + one circle resting on the ground
A base line (ground or ceiling) is near the page horizontal (gravity points down the page); "up" is
the side of the base line away from the bottom of the page. Contacts are tested with tolerances that
grow with the size of the parts (hand-drawn overshoot, hooks, wobble).

Parameters are measured on the fitted lines (angles against the drawn base line, so page rotation
cancels). Where a line meets another one, the junction is a mix of the drawn end and the intersection
of the fitted lines (`end_on`); a free end is the drawn end; a pendulum string ends at the bob's
surface. length = junction..end in canvas px (divided by CANVAS_W in `extract`).
"""
from __future__ import annotations

import itertools

import numpy as np

from .primitives import Prim

BASE_MAX_TILT_DEG = 25.0    # a ground/ceiling line is within this of the page horizontal
JUNC_ABS_PX = 10.0          # an end meets a line within JUNC_ABS_PX + JUNC_REL * (sum of both lengths)
JUNC_REL = 0.02
SLOPE_DEG = (3.0, 80.0)     # incline / launcher angle against the ground
STEEP_DEG = 60.0            # back side of an incline, a wall: at least this steep against the ground
STRING_MAX_DEG = 60.0       # pendulum string from the vertical (ceiling normal)
REST_REL = 0.35             # a circle touches a line: |distance - radius| <= REST_REL * r + REST_ABS_PX
REST_ABS_PX = 4.0           #   + JUNC_REL * line length
DASH_REL = 0.5              # a dash is shorter than DASH_REL * launcher length ...
DASH_REL_GROUND = 0.15      # ... and than DASH_REL_GROUND * ground length
MIN_DASHES = 2
PATH_LAUNCH_DEG = 20.0      # the dashed path leaves the tip within this of the launcher direction
PATH_RES_REL = 0.08         # dash midpoints within PATH_RES_REL * path span + PATH_RES_PX of the parabola
PATH_RES_PX = 3.0
PATH_DIR_DEG = 20.0         # each dash runs along the path within PATH_DIR_DEG + atan(PEN_JITTER_PX / len)
PEN_JITTER_PX = 2.0


class Fit:
    """Collects contact checks; `worst` is the largest measured/tolerance ratio (<= 1 when all pass)."""

    def __init__(self):
        self.worst = 0.0

    def within(self, value: float, tol: float) -> bool:
        r = abs(float(value)) / max(float(tol), 1e-9)
        self.worst = max(self.worst, r)
        return r <= 1.0


def _normal(d):
    return np.array([-d[1], d[0]])


def acute_deg(d1, d2) -> float:
    """Angle between two undirected lines, in [0, 90] degrees."""
    return float(np.degrees(np.arccos(np.clip(abs(float(d1 @ d2)), 0.0, 1.0))))


def intersect(c1, d1, c2, d2):
    """Intersection of two infinite lines (point + direction); None when (near) parallel."""
    A = np.c_[d1, -d2]
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    s, _ = np.linalg.solve(A, c2 - c1)
    return c1 + s * d1


def up_normal(base: Prim):
    """Unit normal of a base line pointing up the page (canvas y grows downwards)."""
    n = _normal(base.d)
    return n if n[1] < 0 else -n


def is_base(line: Prim) -> bool:
    return acute_deg(line.d, np.array([1.0, 0.0])) <= BASE_MAX_TILT_DEG


def junction_tol(a: Prim, b: Prim) -> float:
    return JUNC_ABS_PX + JUNC_REL * (a.length + b.length)


def end_on(s: Prim, end, other: Prim):
    """Where line `s` ends on line `other`: a mix of s's drawn end and the intersection of the fitted
    lines. Both carry about the same px error (overshoot vs. wobble), but an offset of `other` slides
    the intersection along s by 1/sin(angle), so the weights are 1 : sin^2(angle)."""
    X = intersect(s.c, s.d, other.c, other.d)
    if X is None:
        return np.asarray(end, float)
    sa2 = float(np.sin(np.radians(acute_deg(s.d, other.d)))) ** 2
    w = sa2 / (1.0 + sa2)
    t = (1 - w) * float((end - s.c) @ s.d) + w * float((X - s.c) @ s.d)
    return s.c + t * s.d


def stands(s: Prim, base: Prim, side: int, fit: Fit):
    """Does line `s` start on `base` and go to `side` (+1 up, -1 down the page) of it?

    Returns (foot, far_end, angle_deg) or None. foot = `end_on` estimate of the junction."""
    n = up_normal(base)
    ends = (s.p0, s.p1)
    h = [float((e - base.c) @ n) for e in ends]
    k = int(np.argmin(np.abs(h)))
    tol = junction_tol(s, base)
    if not fit.within(h[k], tol):
        return None
    tb = float((ends[k] - base.p0) @ base.d)
    if not fit.within(max(-tb, tb - base.length, 0.0), tol):
        return None
    if side * h[1 - k] <= abs(h[k]):
        return None
    return end_on(s, ends[k], base), ends[1 - k], acute_deg(s.d, base.d)


def rests_on(circ: Prim, line: Prim, side_normal, fit: Fit) -> bool:
    """Circle touches `line` from the side `side_normal` points to, within the segment."""
    h = float((circ.center - line.c) @ side_normal)
    if not fit.within(h - circ.radius, REST_REL * circ.radius + REST_ABS_PX + JUNC_REL * line.length):
        return False
    t = float((circ.center - line.p0) @ line.d)
    return -circ.radius <= t <= line.length + circ.radius


def _side_normal_up(s: Prim, base: Prim):
    """Normal of line s on the side away from the base region (up the page w.r.t. the base)."""
    n = _normal(s.d)
    return n if n @ up_normal(base) > 0 else -n


def _split(prims):
    return ([p for p in prims if p.kind == "line"], [p for p in prims if p.kind == "circle"],
            [p for p in prims if p.kind not in ("line", "circle")])


def _incline_core(lines):
    """Yield (fit, ground, slope, foot, top, angle) for every consistent incline in `lines`
    (ground + slope, optionally + a steep back side from the slope top down to the ground)."""
    for g, s in itertools.permutations(lines, 2):
        if not is_base(g):
            continue
        fit = Fit()
        st = stands(s, g, +1, fit)
        if st is None:
            continue
        foot, top, ang = st
        if not SLOPE_DEG[0] <= ang <= SLOPE_DEG[1]:
            continue
        rest = [x for x in lines if x is not g and x is not s]
        if len(rest) > 1:
            continue
        if rest:
            v = rest[0]
            sv = stands(v, g, +1, fit)
            if sv is None or sv[2] < STEEP_DEG:
                continue
            if not fit.within(np.linalg.norm(sv[1] - top), junction_tol(s, v)):
                continue
            top = end_on(s, top, v)
        yield fit, g, s, foot, top, ang


def match_incline(prims):
    lines, circles, others = _split(prims)
    if circles or others or len(lines) not in (2, 3):
        return []
    return [{"angle_deg": ang, "length": float(np.linalg.norm(top - foot)), "fit": fit.worst}
            for fit, g, s, foot, top, ang in _incline_core(lines)]


def match_ramp_ball(prims):
    lines, circles, others = _split(prims)
    if len(circles) != 1 or others or len(lines) not in (2, 3):
        return []
    out = []
    for fit, g, s, foot, top, ang in _incline_core(lines):
        if rests_on(circles[0], s, _side_normal_up(s, g), fit):
            out.append({"angle_deg": ang, "length": float(np.linalg.norm(top - foot)), "fit": fit.worst})
    return out


def match_wall(prims):
    lines, circles, others = _split(prims)
    if len(circles) != 1 or others or len(lines) != 2:
        return []
    out = []
    for g, w in itertools.permutations(lines, 2):
        if not is_base(g):
            continue
        fit = Fit()
        st = stands(w, g, +1, fit)
        if st is None or st[2] < STEEP_DEG:
            continue
        if rests_on(circles[0], g, up_normal(g), fit):
            out.append({"length": float(np.linalg.norm(st[1] - st[0])), "fit": fit.worst})
    return out


def match_pendulum(prims):
    lines, circles, others = _split(prims)
    if len(circles) != 1 or others or len(lines) != 2:
        return []
    bob = circles[0]
    out = []
    for k, s in itertools.permutations(lines, 2):
        if not is_base(k):
            continue
        fit = Fit()
        st = stands(s, k, -1, fit)
        if st is None:
            continue
        top, bottom, ang = st
        if 90.0 - ang > STRING_MAX_DEG:
            continue
        # the bob hangs at the lower end, on the string's continuation
        down = s.d if (bottom - top) @ s.d > 0 else -s.d
        tol = REST_REL * bob.radius + REST_ABS_PX + JUNC_REL * s.length
        along = float((bob.center - bottom) @ down)
        across = float((bob.center - bottom) @ _normal(down))
        if not (fit.within(along - bob.radius, tol) and fit.within(across, tol)):
            continue
        # the string ends where the bob begins (the drawn end over- or undershoots the circle)
        length = float((bob.center - top) @ down) - bob.radius
        if not length > 0:
            continue
        out.append({"angle_deg": 90.0 - ang, "length": length, "fit": fit.worst})
    return out


def _deg_between(a: float, b: float) -> float:
    """Difference of two undirected line angles (degrees), in [-90, 90)."""
    return (a - b + 90.0) % 180.0 - 90.0


def flight_path(dashes, foot, tip, ground: Prim, fit: Fit) -> bool:
    """Do the dashes form one flight path from the launcher tip?

    In the ground frame (x along the ground towards where the launcher leans, y up the page), the dash
    midpoints are fitted by y = b x + c x^2 through the tip. A path needs every dash in front of the
    tip (x > 0), c < 0 (gravity bends it down), atan(b) within PATH_LAUNCH_DEG of the launcher, small
    residuals, and each dash pointing along the parabola's tangent at its position."""
    up = up_normal(ground)
    u = np.array([up[1], -up[0]])
    if float((tip - foot) @ u) < 0:
        u = -u
    M = np.array([p.mid - tip for p in dashes])
    X, Y = M @ u, M @ up
    if np.any(X <= 0):
        return False
    A = np.c_[X, X ** 2]
    (b, c), *_ = np.linalg.lstsq(A, Y, rcond=None)
    if not c < 0:
        return False
    res = Y - A @ np.array([b, c])
    if not fit.within(np.abs(res).max(), PATH_RES_REL * X.max() + PATH_RES_PX):
        return False
    launcher = float(np.degrees(np.arctan2((tip - foot) @ up, (tip - foot) @ u)))
    if not fit.within(float(np.degrees(np.arctan(b))) - launcher, PATH_LAUNCH_DEG):
        return False
    for p, x in zip(dashes, X):
        tangent = float(np.degrees(np.arctan(b + 2 * c * x)))
        along = float(np.degrees(np.arctan2(p.d @ up, p.d @ u)))
        tol = PATH_DIR_DEG + float(np.degrees(np.arctan2(PEN_JITTER_PX, p.length)))
        if not fit.within(_deg_between(along, tangent), tol):
            return False
    return True


def match_projectile(prims):
    lines, circles, others = _split(prims)
    if circles or others:
        return []
    out = []
    for g, s in itertools.permutations(lines, 2):
        if not is_base(g):
            continue
        fit = Fit()
        st = stands(s, g, +1, fit)
        if st is None:
            continue
        foot, tip, ang = st
        if not SLOPE_DEG[0] <= ang <= SLOPE_DEG[1]:
            continue
        dashes = [p for p in prims if p is not g and p is not s]
        if len(dashes) < MIN_DASHES:
            continue
        lim = min(DASH_REL * s.length, DASH_REL_GROUND * g.length)
        if any(p.arc_len > lim for p in dashes):
            continue
        up = up_normal(g)
        # dashes fly above the ground, beyond the launcher tip (farther from the foot than the tip)
        if any(float((p.mid - foot) @ up) <= 0 for p in dashes):
            continue
        reach = np.linalg.norm(tip - foot)
        if any(np.linalg.norm(p.mid - foot) < reach for p in dashes):
            continue
        if not flight_path(dashes, foot, tip, g, fit):
            continue
        out.append({"angle_deg": ang, "fit": fit.worst})
    return out


MATCHERS = {"incline": match_incline, "ramp_ball": match_ramp_ball, "pendulum": match_pendulum,
            "projectile": match_projectile, "wall": match_wall}
