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
Baseline: refuses everything.
"""
from __future__ import annotations

from dataclasses import dataclass, field

TEMPLATES = ("incline", "ramp_ball", "pendulum", "projectile", "wall")
CANVAS_W = 1000.0


@dataclass
class SketchResult:
    template: str | None                       # None = refused
    params: dict = field(default_factory=dict)
    reason: str = ""


def extract(strokes) -> SketchResult:
    return SketchResult(None, reason="extractor not implemented yet")
