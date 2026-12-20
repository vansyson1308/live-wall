# Measuring end-to-end latency (hardware phase, M6)

Software timestamps miss camera exposure/readout/USB and projector processing/scan-out, so the
number that matters is measured optically.

## Setup
1. A phone filming at ≥ 240 fps sees, in one shot: an **event LED** (or the ball crossing a taped
   line) and the **response patch** that LiveWall flips when *it* detects that event, plus the
   **frame-counter barcode** LiveWall draws (Gray-coded, `latency/glass2glass.py`).
2. Trigger ≥ 50 events, spaced ≥ 0.5 s, during each condition (idle, ball tracking, walk mode).
3. Analyse with `paired_latencies()` / `pair_events()` (event onset → next response onset, see
   *Onset analysis* below). The barcode tells which camera frame produced each response, splitting
   the total into capture→processing→display.

## Onset analysis (`latency/glass2glass.py`)
- **Onset = start of the rise**, not a threshold crossing: a fixed threshold crosses a slow or dim
  rise later than a fast, bright one and biases the latency. Each edge is normalised by its own
  baseline and plateau and fitted with a linear rise averaged over the camera exposure
  (`exposed_ramp`); the onset is the posterior mean of the rise start. The rise time is pooled over
  all edges of one signal (empirical Bayes), so the fast LED and the slow projector are both
  handled without telling the analyser which is which.
- **Detection thresholds are relative**: `thresholds=(0.5, 0.3)` are fractions of each signal's own
  low→high range (hysteresis: re-armed below 0.3).
- **Exposure**: `exposure_s` defaults to one frame interval. Pass the real shutter time when the
  camera app reports it: with a short shutter and a rise shorter than a frame, the default puts the
  start up to half the rise late.
- **Refusals** (onset NaN, per-event reason from `pair_events`): `no_baseline` / `no_plateau` (rise
  at the start or end of the recording, one-frame flash), `low_snr` (edge height < 10 noise SD),
  `rise_too_slow` (the 10–90 % part spans > 32 frames: fades, not rises), `non_finite` (a dropped
  frame or broken timestamp inside the fitted samples; elsewhere such samples are just skipped). An
  event whose response cannot be timed gets no latency; it is never paired with a later response.

### Limits
- Only rising (dark → bright) edges are timed. A bright → dark response is timed at its *end* (the
  next rising edge): make the response patch switch dark → bright, or invert the signal first.
- The signal must be proportional to light. A gamma-encoded video (e.g. 2.2) makes a linear rise
  concave and puts the start up to ~2 ms early (simulation, 8 ms rise at 240 fps): linearise first.
- A fast edge (rise shorter than the exposure) is located from many edges with different sub-frame
  phases; with few edges (~12) at low SNR it can come out up to half an exposure early. Record
  ≥ 50 events per condition as above.
- Simulated accuracy (AC-3.3 recording, 26 seeds): per-event P95 0.63–1.12 ms; exponential (3 ms)
  response instead of linear: P95 < 3 ms.

## Accuracy
At 240 fps onset uncertainty is about ±4.2 ms per edge [Warburton 2022, doi:10.3758/s13428-022-01983-5];
Gray-coded optical markers reach < 1 ms [Billeter 2016, doi:10.1109/ISMAR-Adjunct.2016.0072].
Cross-check one session with a second method (photodiode or a second camera), as recommended by
[Penner 2026, doi:10.1145/3811335]. The analyzer is validated in simulation by AC-3.3/AC-3.4.

## Report
Distribution (P50/P95/SD) per condition, separately for movement onset, steady motion, reversals
and impacts — prediction can hide steady-state lag but overshoot at stops [Warburton 2022].
Spatial registration is measured separately against the physical object (static and moving).
