"""Sketch -> simulation (M4). Agent-owned (system side). Gates AC-4.1..4.5, docs/SPEC.md §5.3.

Input: pen strokes from a tablet/phone (RealitySketch's input), each with .xy (N,2 canvas px, y down)
and .t (N,) seconds. Output: one template of the CLOSED library with its parameters, or a refusal.
The physics that runs afterwards is ours and deterministic; the extractor never generates code.

Templates and parameters (angle in degrees against the drawn ground/ceiling line; length = drawn
length of the parameter segment / canvas width 1000 px):
  incline, ramp_ball : angle_deg (slope vs ground), length (slope)
  pendulum           : angle_deg (string vs the vertical to the ceiling), length (string)
  projectile         : angle_deg (launcher vs ground)   (launch speed is set in the UI)
  wall               : length (wall height)

Method (rule-based, deterministic, no learned weights, no code generation):
  1. `primitives.find_primitives`: every stroke becomes a line, a circle or "other" by fitting
     (robust TLS line, Kasa circle + sweep); a line split into two strokes is merged back.
  2. `structure`: each template is tested as a scene graph of contacts (slope stands on the ground,
     ball rests on the slope, string hangs from the ceiling with the bob at its end, launcher stands
     on the ground with straight dashes along one falling parabola from its tip, wall stands on the
     ground with a ball on the ground).
  3. Accept only when exactly one template explains every primitive; refuse otherwise, with a reason
     (an unexplained stroke, no template, two templates, or two inconsistent readings). Parameters
     are measured on the fitted lines of the accepted structure.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .primitives import find_primitives
from .structure import MATCHERS

TEMPLATES = ("incline", "ramp_ball", "pendulum", "projectile", "wall")
CANVAS_W = 1000.0
PARAM_AGREE = {"angle_deg": 3.0, "length": 0.05}   # two readings of one template must agree this well


@dataclass
class SketchResult:
    template: str | None                       # None = refused
    params: dict = field(default_factory=dict)
    reason: str = ""


class _Stroke:
    def __init__(self, xy):
        self.xy = xy


def clean_strokes(strokes) -> list:
    """Strokes as (N, 2) float arrays; drops non-finite points and strokes without extent."""
    out = []
    for st in strokes or []:
        xy = np.asarray(getattr(st, "xy", st), float)
        if xy.ndim != 2 or xy.shape[1] != 2:
            continue
        xy = xy[np.isfinite(xy).all(1)]
        if len(xy) >= 2 and np.ptp(xy, axis=0).max() > 0:
            out.append(xy)
    return out


def readings_agree(a: dict, b: dict) -> bool:
    """Two parameter readings agree within PARAM_AGREE (angle in degrees, length relative)."""
    for k, tol in PARAM_AGREE.items():
        if k in a and k in b:
            va, vb = float(a[k]), float(b[k])
            err = abs(va - vb) / max(abs(vb), 1e-9) if k == "length" else abs(va - vb)
            if not err <= tol:
                return False
    return True


def extract(strokes) -> SketchResult:
    """Strokes -> SketchResult(template, params) or SketchResult(None, reason=...) (refusal).

    Taps (strokes without extent) and non-finite points are ignored; every other stroke must be
    explained by the accepted template."""
    xys = clean_strokes(strokes)
    if not xys:
        return SketchResult(None, reason="no usable strokes")
    prims = find_primitives([_Stroke(xy) for xy in xys])
    found = {name: m for name, f in MATCHERS.items() if (m := f(prims))}
    if not found:
        n_l, n_c = sum(p.kind == "line" for p in prims), sum(p.kind == "circle" for p in prims)
        n_o = len(prims) - n_l - n_c
        if n_o:
            return SketchResult(None, reason=f"{n_o} stroke(s) are neither a line nor a closed circle")
        return SketchResult(None, reason=f"no template explains {n_l} line(s) + {n_c} circle(s)")
    if len(found) > 1:
        return SketchResult(None, reason="ambiguous: " + " / ".join(sorted(found)))
    name, readings = next(iter(found.items()))
    readings = sorted(readings, key=lambda r: r["fit"])          # tightest contacts first
    if any(not readings_agree(readings[0], r) for r in readings[1:]):
        return SketchResult(None, reason=f"{name}: the parts can be read in two inconsistent ways")
    params = {k: float(v) / CANVAS_W if k == "length" else float(v)
              for k, v in readings[0].items() if k in ("angle_deg", "length")}
    if not all(np.isfinite(v) for v in params.values()) or params.get("length", 1.0) <= 0:
        return SketchResult(None, reason=f"{name}: parameters cannot be measured")
    return SketchResult(name, params, reason="")
