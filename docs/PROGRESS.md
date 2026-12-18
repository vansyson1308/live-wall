# PROGRESS — memory between sessions (lead keeps this true)

Update after every merge. A fresh session reads this first and continues from "Next".

## Status (main)
- Bench after PR #1 (2026-12-18, Linux x86_64, 4 cores, Python 3.13, ~95 s/bench): 21 pass / 29 fail /
  5 missing / 2 skip-machine / 8 pending hw (seed 0 and --seed-start 2000 alike).
- Baseline 2026-12-19: 20 pass / 30 fail / 5 missing / 2 skip-machine / 8 pending hw.
- Open gates by workstream: A tracking (AC-1.4–1.6, 1.9, 1.10, 1.13, 2.2, 2.6), B kinematics &
  geometry (AC-2.7–2.10, 2.12, 2.13, 2.15–2.19, 2.21, 2.22), C instrument & study (AC-3.3–3.5, 3.7,
  5.4, 5.5), D sketch (AC-4.1–4.3), E projector & app (AC-5.1–5.3, 5.6, 5.7).

## Rounds
| Date | WS | PR | Hypothesis | Gates before → after | Result |
|---|---|---|---|---|---|
| 2026-12-18 | C | #1 | Staircase error is run-to-run noise: use the whole 80-trial budget (hard cap) and average every final-step reversal (even count) | AC-3.5 0.107 → 0.0797 (seed 2000 run identical: bench uses a fixed seed; bench_staircase seeds 1–10, 2000–2004: 0 of 16 over 0.10, main 9 of 16); AC-3.6 59 → 80 (cap); AC-3.8 0.010 → 0.022 | merged |

## Tried and failed (do not repeat without new evidence)

## Blocked by the referee (evidence in QUESTIONS.md)
- AC-5.3 (Q-1): protected test_baseline_predictor_shows_the_full_lag runs the live Predictor and needs
  lag > 15 cm; a quadratic predictor gives 2.71 cm (gate ≤ 5). Mutually exclusive.
- AC-2.16–2.18 (Q-2): protected test_plane_only_estimator_fails_offplane runs the live OffPlaneEstimator
  and needs O12 g error > 0.15 on seed 0; AC-2.17 needs ≤ 0.10 on seeds 0–3 (superset, worst flight).
- D-013 ±5% refusal on R3 (Q-3): protected test_r3_is_actually_biased divides `.scale` without a None
  check, so any R3 refusal crashes the unit suite.

## Process notes (lead)
- Bench queue: scratchpad benchq.sh (flock, two slots); builders/QC run `python -m` from their worktree
  root; ad-hoc scripts need PYTHONPATH=<worktree> (the editable install otherwise loads main).
- Merge order: reviewer + qc on the PR head; then main is merged into the branch, reports regenerated
  with a seed-0 bench, this file updated, CI green, squash-merge via the API with an explicit message.

## Next
- A: initialise only on moving candidates with a size prior (S2 poster lock).
- B: heel-midpoint WalkEstimator; MAGE MAP in scale.py; size-depth in depth.py.
- C: onset by rise extrapolation; sub-pixel barcode corners; more reversals; runner + nearest frame.
- D: stroke primitives + template rules.
- E: normalised checkerboard calibration; quadratic predictor; app.py.
