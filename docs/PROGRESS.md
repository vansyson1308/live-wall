# PROGRESS — memory between sessions (lead keeps this true)

Update after every merge. A fresh session reads this first and continues from "Next".

## Status (main)
- Bench 2026-12-19, baseline system: 20 pass / 30 fail / 5 missing / 2 skip-machine / 8 pending hw.
- Open gates by workstream: A tracking (AC-1.4–1.6, 1.9, 1.10, 1.13, 2.2, 2.6), B kinematics &
  geometry (AC-2.7–2.10, 2.12, 2.13, 2.15–2.19, 2.21, 2.22), C instrument & study (AC-3.3–3.5, 3.7,
  5.4, 5.5), D sketch (AC-4.1–4.3), E projector & app (AC-5.1–5.3, 5.6, 5.7).

## Rounds
| Date | WS | PR | Hypothesis | Gates before → after | Result |
|---|---|---|---|---|---|

## Tried and failed (do not repeat without new evidence)

## Next
- A: initialise only on moving candidates with a size prior (S2 poster lock).
- B: heel-midpoint WalkEstimator; MAGE MAP in scale.py; size-depth in depth.py.
- C: onset by rise extrapolation; sub-pixel barcode corners; more reversals; runner + nearest frame.
- D: stroke primitives + template rules.
- E: normalised checkerboard calibration; quadratic predictor; app.py.
