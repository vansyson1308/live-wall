"""Trackers. Agent-owned. Register a tracker here so `python -m livewall bench --tracker NAME` finds it.

Boundary (tests/test_harness.py::test_system_never_imports_the_referee): nothing under
livewall/track/ may import livewall.synth, livewall.metrics or livewall.bench. A tracker sees only
camera images, timestamps and the projector mask the system itself drew.

"baseline" is the tracker the bench and CI run by default: the prior-scored `BallTracker`
(livewall/track/ball.py). The original colour-only tracker stays available as "baseline_color".
"""
from livewall.track.ball import BallTracker
from livewall.track.base import BaselineColorTracker

REGISTRY = {"baseline": BallTracker, "ball": BallTracker, "baseline_color": BaselineColorTracker}
