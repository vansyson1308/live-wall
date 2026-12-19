# PROGRESS — memory between sessions (lead keeps this true)

Update after every merge. A fresh session reads this first and continues from "Next".

## Status (main)
- Bench 2026-12-19, baseline system: 20 pass / 30 fail / 5 missing / 2 skip-machine / 8 pending hw.
  Re-run 2026-12-18 on the run machine (Linux x86_64, 4 cores, 15 GB, Python 3.13, ~95 s/bench): same
  totals on seed 0 and on --seed-start 2000; unit suite 46 passed.
- main is unchanged by the autonomous run: the agent may not merge (Q-7). Approved rounds wait as open
  PRs; the table below says which are ready.
- Open gates by workstream: A tracking (AC-1.4–1.6, 1.9, 1.10, 1.13, 2.2, 2.6), B kinematics &
  geometry (AC-2.7–2.10, 2.12, 2.13, 2.15–2.19, 2.21, 2.22), C instrument & study (AC-3.3–3.5, 3.7,
  5.4, 5.5), D sketch (AC-4.1–4.3), E projector & app (AC-5.1–5.3, 5.6, 5.7).

## Rounds
| Date | WS | PR | Hypothesis | Gates before → after (seed 0 / seed 2000) | Result |
|---|---|---|---|---|---|
| 2026-12-18 | C | #1 | Staircase error is run-to-run noise: use the whole 80-trial budget (hard cap) and average every final-step reversal (even count) | AC-3.5 0.107 → 0.0797 PASS (bench uses a fixed seed; off-bench seeds 1–10, 2000–2004: 0 of 16 over 0.10, main 9 of 16); AC-3.6 59 → 80 (at cap, Q-5); AC-3.8 0.010 → 0.022 | reviewer APPROVE, qc PASS, CI green; ready, awaiting owner merge |
| 2026-12-18 | B | #2 | Walk position from the heel floor contacts through the floor homography + constant-velocity Kalman; one-foot frames coast ≤ 0.1 s then refuse | AC-2.7 33.21 → 0.9555 PASS; AC-2.8 0.4027 → 0.1013 PASS (identical on 2000 — WALK uses walker seeds 0–4 always; qc off-bench walkers 500–519, 9000–9009, 777000–777049, 300 pooled: all pass) | reviewer APPROVE (after one fix round), qc PASS, CI green; ready, awaiting owner merge |
| 2026-12-18 | E | #4 | Projector calibration by Gray-code + complement structured light (24 captures) instead of a checkerboard | AC-5.1 72.5 → 0.0039 / 70.22 → 0.0015 PASS; AC-5.2 20.88 → 0.0015 / 21.58 → 0.0005 PASS (qc: unseen rooms and keystone/scale/rotation stress ≤ 0.004 px) | reviewer APPROVE, qc PASS, CI green; ready, awaiting owner merge |
| 2026-12-18 | D | #3 | Rule-based stroke primitives + structural template matching (projectile needs dashes on a falling parabola from the launcher tip) | AC-4.1 0 → 1.0 / 1.0; AC-4.2 MISSING → 0.7334 / 0.7895; AC-4.3 MISSING → 0.0133 / 0.0141 PASS (qc: 14 off-bench seed groups + 14,400 sketches, 0 misclassified) | reviewer APPROVE (after one fix round), qc PASS, CI green; ready, awaiting owner merge |
| 2026-12-18 | C | #6 | Glass-to-glass onset = start of the rise, from an exposure-averaged ramp fit per edge with a rise-time prior pooled per signal (EM); non-finite samples and too-slow rises refused per edge | AC-3.3 7.337 → 0.663 / 0.663 PASS (bench uses one fixed recording; qc: 25 unseen seeds max 1.11 ms, 54 recording variants × 13 seeds, no case where main passes and the PR fails) | reviewer APPROVE (after one fix round), qc PASS (re-qc at 2bfb869: 37 unseen seeds max 1.12 ms; 61 recording variants, none fails more seeds than main), CI green; ready, awaiting owner merge |
| 2026-12-18 | E | #7 | Demo app: `python -m livewall app` = the bench's per-frame chain on a webcam or clip, no video kept; live sources never paced; no stale arrow on misses | AC-5.6 MISSING → PASS / PASS; AC-5.7 MISSING → SKIP_MACHINE(PASS) (Q-8: the referee also passes with no tracking) | reviewer APPROVE (after one fix round), qc PASS, CI green; ready, awaiting owner merge |
| 2026-12-18 | B | #8 | Auto-scale as MAGE MAP: Student-t prior per category, shared size per category, looked-up categories pooled, RANSAC + refusal with reasons | AC-2.9, 2.10, 2.12, 2.13, 2.15, 2.21, 2.22 FAIL → PASS on both seeds (2.11, 2.14 stay PASS); totals 27/23 (D-013 variant: Q-3) | first head: qc PASS, reviewer CHANGES (a wrong manufactured ruler could beat agreeing independent rulers; support counted per instance). Fix 1c03c37: consensus over subsets of categories, ties refused, 1% rectification noise; reviewer's probe confident-wrong 42/63 → 0/63; all 9 scale gates still PASS on both seeds; CI green; re-qc PASS (68 R1 / 38 R2 / 23 R3 / 38 R4 hold-out ranges: only AC-2.10 fails 1 of 68 at 0.0206, same ~2% risk as the first head, Q-9); re-review APPROVE (tie threshold and noise constants swept: no gate depends on them); ready, awaiting owner merge (merge #5 with or before it: scale.py cites Q-3) |
| 2026-12-18 | B | #9 | Planar flag from depth-from-size alone: noise-aware test of the radius trend against the 3 cm bound (push() positions unchanged, Q-2) | AC-2.19 0.6667 → 1.0 / 1.0 PASS (qc: 18,000 pooled hold-out clips 0.9997) | first head: qc PASS, reviewer CHANGES (out-and-back / toward-camera pendulum depth called planar). Fix 00c9509: planar only with no significant trend above 3 cm (t pivot), enough resolution and a passed lack-of-fit check, else None + reason; reviewer's probes wrongly-planar 74–100% → 0%; AC-2.19 1.0 / 1.0; pooled 18,000 clips 0.9937; re-review APPROVE (statistics checked by Monte Carlo; near-bound power limit stated in the reason, Q-11); re-qc PASS (positions bit-identical to main; 180,000 hold-out clips 0.9932, P(a hidden 72-clip run < 0.95) ≈ 0.15%); CI green (one checkout network timeout re-run); ready, awaiting owner merge |
| 2026-12-18 | C | #10 | Study instrument: nearest-frame DelayLine (D-017) + seeded, replayable runner over the staircases | AC-5.4 MISSING → PASS / PASS; AC-5.5 15.99 → 7.714 / 15.08 → 8.150 PASS | first head: qc PASS (405 unseen seed triplets: worst p95 8.19 ms; replay 610/610), reviewer CHANGES (DelayLine showed near-undelayed or stale frames across capture gaps). Fix ea6b798: refuse reads whose nearest frame is more than one robust frame interval off, config digest in the log; reviewer APPROVE (0 refusals in 207,366 bench-style reads; demo never > 1 frame off); re-qc PASS (no refusal in 26.6 M scored reads; replay refused under another config); CI green; ready, awaiting owner merge |
| 2026-12-18 | C | #11 | G2G barcode losses are the locator, not the code: locate by the frame's inner edge, sub-pixel line fit, normalise by the guard cells, read a consecutive-counter blend as one of the two (Gray code + parity) | AC-3.4 0.825 → 1.0 / 1.0 PASS; AC-3.7 0.05 → 0.0 / 0.0 PASS (bench_g2g always uses seed 0; builder's direct sweep over 26 seeds: 1.0 / 0.0 on every seed, main 0.775–0.890 / 0.01–0.11) | qc PASS (130 unseen bench_g2g seeds: 1.0 / 0.0 on every seed, 26,000 clean + 13,000 blends read, 0 wrong; own harsh warps: 0 wrong codes, the rest refused); reviewer CHANGES (the blend rule rounds any one payload cell + parity, so a non-consecutive pair can read as a wrong code). Fix ecb0f54: a blend is read only between consecutive counters (mod 2^16), short-side frame check with blur-light credit, two-strip refusal, cheap filters before hull work (1080p no-strip 1.14 s → 0.15 s); bench 22/28 on both seeds, only AC-3.4/3.7 change; re-review APPROVE (greyed cells: thousands off → ±1 only, documented; grey bar at strip start 11 → 3 of 3000); re-qc PASS (same 130 unseen seeds: 26,000 clean + 13,000 blends, 0 wrong; merged with #6: code merges cleanly, 110 tests, AC-3.3/3.4/3.7 all pass; reports conflict, re-bench after merge); CI green; ready, awaiting owner merge. Orientation mark: Q-12 |
| 2026-12-19 | A | #12 | S2 locks on the largest ball-coloured blob (the poster): score candidates with priors the system has (ball size learnt at first lock, disc or motion-blur capsule, motion, per-clip colour model, local background around ball-coloured structures); coast only while the prediction is precise (D-010) | AC-1.4 95.67 → 0.193 / 88.13 → 0.167; AC-1.5 240 → 0.545 / 221.4 → 0.347; AC-1.6 0 → 1 / 1; AC-2.2 1.002 → 0.0019 / 0.0028; AC-2.6 1.07 → 0.070 / 0.054 PASS; AC-1.9, 1.10, 1.13 still FAIL (S4); totals 25/25 both. Hold-out: ~3% of S2 clips fail availability (ball resting inside a same-coloured poster), ~5% of free_fall/projectile clips fail AC-2.6 by a referee artefact (Q-10) | qc BLOCK: seeds 0/2000 clean, but on 33 hidden-style pairs the PR fails S3/S5 gates that main passes (AC-1.8 5/33, AC-1.7 3/33, AC-1.11 3/33; main AC-1.7/1.8 33/33). Causes: no re-acquisition of a half-visible ball after a long occlusion, acquisition blocked during an invisible coast, learnt radius drifting down on motion blur. qc confirmed the AC-2.6 artefact and found it larger (Q-10). Fix round in progress; review pending |

## Tried and failed (do not repeat without new evidence)

## Blocked by the referee (evidence in QUESTIONS.md)
- AC-5.3 (Q-1): protected test_baseline_predictor_shows_the_full_lag runs the live Predictor and needs
  lag > 15 cm; a quadratic predictor gives 2.71 cm (gate ≤ 5). Mutually exclusive.
- AC-2.16–2.18 (Q-2): protected test_plane_only_estimator_fails_offplane runs the live
  OffPlaneEstimator and needs O12 g error > 0.15 on seed 0; AC-2.17 needs ≤ 0.10 on seeds 0–3.
- D-013 ±5% refusal on R3 (Q-3): protected test_r3_is_actually_biased divides `.scale` without a None
  check, so any R3 refusal crashes the unit suite.

## Process notes (lead)
- Bench queue: a flock wrapper with two slots; builders and qc run `python -m` from their worktree root;
  ad-hoc scripts need PYTHONPATH=<worktree> (the editable install otherwise loads the main checkout).
- One worktree per round under ../wt/<branch>; reviewer and qc get their own read-only checkouts.

## Next
- A: initialise only on moving candidates with a size prior (S2 poster lock).
- B: heel-midpoint WalkEstimator; MAGE MAP in scale.py; size-depth in depth.py.
- C: onset by rise extrapolation; sub-pixel barcode corners; more reversals; runner + nearest frame.
- D: stroke primitives + template rules.
- E: normalised checkerboard calibration; quadratic predictor; app.py.
