"""Glass-to-glass latency from a slow-motion phone video (M3 tool used in M6). Agent-owned.

analyze_video(path, led_roi, wall_roi) -> {"events": [{"t_event_s": float, "latency_ms": float}], ...}
led_roi / wall_roi = (x, y, w, h) in video pixels: the LED the system watches and the wall patch the
projector lights in response. Gates AC-3.10, 3.11 (docs/ACCEPTANCE.md §3), procedure in
docs/HARDWARE_RUNBOOK.md. Baseline: not implemented.
"""
from __future__ import annotations


def analyze_video(path: str, led_roi, wall_roi) -> dict:
    raise NotImplementedError("glass-to-glass video analysis not implemented yet")
