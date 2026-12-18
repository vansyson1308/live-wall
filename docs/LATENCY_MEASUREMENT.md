# Measuring end-to-end latency (hardware phase, M6)

Software timestamps miss camera exposure/readout/USB and projector processing/scan-out, so the
number that matters is measured optically.

## Setup
1. A phone filming at ≥ 240 fps sees, in one shot: an **event LED** (or the ball crossing a taped
   line) and the **response patch** that LiveWall flips when *it* detects that event, plus the
   **frame-counter barcode** LiveWall draws (Gray-coded, `latency/glass2glass.py`).
2. Trigger ≥ 50 events, spaced ≥ 0.5 s, during each condition (idle, ball tracking, walk mode).
3. Analyse with `paired_latencies()` (event onset → next response onset, sub-frame interpolation).
   The barcode tells which camera frame produced each response, splitting the total into
   capture→processing→display.

## Accuracy
At 240 fps onset uncertainty is about ±4.2 ms per edge [Warburton 2022, doi:10.3758/s13428-022-01983-5];
Gray-coded optical markers reach < 1 ms [Billeter 2016, doi:10.1109/ISMAR-Adjunct.2016.0072].
Cross-check one session with a second method (photodiode or a second camera), as recommended by
[Penner 2026, doi:10.1145/3811335]. The analyzer is validated in simulation by AC-3.3/AC-3.4.

## Report
Distribution (P50/P95/SD) per condition, separately for movement onset, steady motion, reversals
and impacts — prediction can hide steady-state lag but overshoot at stops [Warburton 2022].
Spatial registration is measured separately against the physical object (static and moving).
