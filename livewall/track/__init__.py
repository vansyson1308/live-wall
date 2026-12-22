"""Trackers. Agent-owned. Register a tracker here so `python -m livewall bench --tracker NAME` finds it.

Boundary (tests/test_harness.py::test_system_never_imports_the_referee): nothing under
livewall/track/ may import livewall.synth, livewall.metrics or livewall.bench. A tracker sees only
camera images, timestamps and the projector mask the system itself drew.

"baseline" is the tracker the bench and CI run by default: the prior-scored `BallTracker`
(livewall/track/ball.py). The original colour-only tracker stays available as "baseline_color".
"""
from livewall.track.ball import BallTracker, wall_radius
from livewall.track.base import BaselineColorTracker

REGISTRY = {"baseline": BallTracker, "ball": BallTracker, "baseline_color": BaselineColorTracker}


def make_tracker(name: str, ball_radius_px=None):
    """A new tracker from REGISTRY. One that uses the ball's size is told how large the ball looks on the wall
    (`wall_radius` of a real calibration, never of an assumed one); None: it learns the size."""
    cls = REGISTRY[name]
    if ball_radius_px is None or not (isinstance(cls, type) and issubclass(cls, BallTracker)):
        return cls()
    return cls(ball_radius_px=ball_radius_px)
