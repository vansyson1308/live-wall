"""Trackers. Agent-owned. Register a tracker here so `python -m livewall bench --tracker NAME` finds it.

Boundary (tests/test_harness.py::test_system_never_imports_the_referee): nothing under
livewall/track/ may import livewall.synth, livewall.metrics or livewall.bench. A tracker sees only
camera images, timestamps and the projector mask the system itself drew.

"baseline" is the tracker the bench and CI run by default: the prior-scored `BallTracker`
(livewall/track/ball.py). The original colour-only tracker stays available as "baseline_color".
"""
from livewall.track.ball import BallTracker
from livewall.track.base import BaselineColorTracker
from livewall.track.outline import OutlineTracker, wall_radius

REGISTRY = {"baseline": BallTracker, "ball": BallTracker, "baseline_color": BaselineColorTracker}


def make_tracker(name: str, wall_radius_px=None):
    """A new tracker from REGISTRY. With the size of the ball on the wall (`wall_radius` of a real calibration, never of
    an assumed one) `BallTracker` also finds a ball that is half hidden when it is first seen."""
    cls = REGISTRY[name]
    return cls() if wall_radius_px is None or cls is not BallTracker else OutlineTracker(wall_radius_px)
