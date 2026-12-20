# HANDOFF — autonomous run of 2026-12-18/19

Owner: read this, then docs/QUESTIONS.md, then docs/PROGRESS.md › Rounds.

## 1. Where things stand
- **main is unchanged** (db58a7f): the agent could not merge (Q-7). Every round is an open PR,
  built and benched against main, with an independent reviewer APPROVE, an independent qc PASS and
  green CI before it was marked ready. Merging them is the owner's step (section 3).
- Machine: Linux x86_64 VM, 4 cores (Xeon 2.1 GHz), 15 GB, Python 3.13, opencv-python-headless 5.1.
  A bench takes ~95 s idle and 150–300 s while other benches run. Load average reached 40–60 while
  reviewers and qc ran, which inflates the machine-skipped timing gates (AC-3.1, 3.2, 5.7); section 6
  gives the CPU-time projections.
- Hardware gates (M6, AC-6.x) are out of scope and stay PENDING_HW.

## 2. Gate table (M1–M5 software gates)
Columns:
- **main**: origin/main (db58a7f), seeds 0 and `--seed-start 2000`.
- **final**: main with every PR of section 3 merged, in a scratch tree, benched on this machine at
  load 1–3 (2026-12-19 10:09–10:20). The heads were #1 82f0e65, #2 6400f6b, #3 775a46e,
  #4 4f329f1, #6 2bfb869, #7 9a588c6, #8 1c03c37, #9 00c9509, #10 ea6b798, #11 ecb0f54,
  #12 1802407, #13 8e7f56c and #14 9a9afca. `--seed-start 1000` is the seed set CI prints.

Totals over the 57 M1–M5 software gates:
- main: 20 PASS + 2 SKIP_MACHINE(PASS), with 30 FAIL and 5 MISSING.
- final: 50 PASS + 3 SKIP_MACHINE(PASS), with 4 FAIL, on all three seed sets.

The 4 remaining FAILs are blocked by the referee: AC-2.16, 2.17 and 2.18 (Q-2), and AC-5.3 (Q-1). In
each case a protected test pins the system to the baseline the gate rejects. M6 (8 hardware gates)
stays PENDING_HW.

| Gate | Metric | Threshold | main, seed 0 | main, 2000 | final, seed 0 | final, 2000 | final, 1000 (CI) | Moved by |
|---|---|---|---|---|---|---|---|---|
| AC-1.1 | `S1_clean.median_err_cm` | <= 0.5 | 0.1113 PASS | 0.1167 PASS | 0.1113 PASS | 0.1167 PASS | 0.1145 PASS | — |
| AC-1.2 | `S1_clean.p95_err_cm` | <= 1.5 | 0.2904 PASS | 0.3075 PASS | 0.2904 PASS | 0.3075 PASS | 0.2741 PASS | — |
| AC-1.3 | `S1_clean.availability` | >= 0.99 | 1 PASS | 1 PASS | 1 PASS | 1 PASS | 1 PASS | — |
| AC-1.4 | `S2_hard.median_err_cm` | <= 1.0 | 95.67 FAIL | 88.13 FAIL | 0.1934 PASS | 0.1672 PASS | 0.1709 PASS | #12 |
| AC-1.5 | `S2_hard.p95_err_cm` | <= 3.0 | 240 FAIL | 221.4 FAIL | 0.5454 PASS | 0.347 PASS | 0.4411 PASS | #12 |
| AC-1.6 | `S2_hard.availability` | >= 0.95 | 0 FAIL | 0 FAIL | 1 PASS | 1 PASS | 1 PASS | #12 |
| AC-1.7 | `S3_occlusion.availability` | >= 0.85 | 1 PASS | 1 PASS | 1 PASS | 1 PASS | 1 PASS | — |
| AC-1.8 | `S3_occlusion.max_loss_run` | <= 6 | 0 PASS | 0 PASS | 0 PASS | 0 PASS | 0 PASS | — |
| AC-1.9 | `S4_projector_feedback.false_lock_rate` | <= 0.01 | 0.09091 FAIL | 0.08571 FAIL | 0 PASS | 0 PASS | 0 PASS | #12 |
| AC-1.10 | `S4_projector_feedback.availability` | >= 0.95 | 0.75 FAIL | 0.7333 FAIL | 1 PASS | 0.9833 PASS | 1 PASS | #13 |
| AC-1.11 | `S5_fast.availability` | >= 0.9 | 1 PASS | 1 PASS | 1 PASS | 1 PASS | 0.9792 PASS | — |
| AC-1.12 | `S5_fast.median_err_cm` | <= 1.5 | 0.2334 PASS | 0.2511 PASS | 0.2076 PASS | 0.2409 PASS | 0.2358 PASS | #12 |
| AC-1.13 | `ALL.false_lock_rate` | <= 0.01 | 1 FAIL | 1 FAIL | 0 PASS | 0 PASS | 0 PASS | #12 |
| AC-1.14 | `S3_occlusion.max_reacquire_frames` | <= 6 | 0 PASS | 0 PASS | 0 PASS | 0 PASS | 0 PASS | — |
| AC-2.1 | `S1_clean.phys_rel_err.g` | <= 0.02 | 0.001451 PASS | 0.001591 PASS | 0.001451 PASS | 0.001591 PASS | 0.002936 PASS | — |
| AC-2.2 | `S2_hard.phys_rel_err.g` | <= 0.04 | 1.002 FAIL | 1.002 FAIL | 0.001872 PASS | 0.002828 PASS | 0.01185 PASS | #12 |
| AC-2.3 | `S1_clean.phys_rel_err.half_period` | <= 0.01 | 0.000138 PASS | 0.0005577 PASS | 0.000138 PASS | 0.0005577 PASS | 0.0009738 PASS | — |
| AC-2.4 | `S1_clean.phys_rel_err.a_along` | <= 0.03 | 0.001175 PASS | 0.0006977 PASS | 0.001175 PASS | 0.0006977 PASS | 0.002302 PASS | — |
| AC-2.5 | `S1_clean.speed_rel_rmse` | <= 0.05 | 0.03508 PASS | 0.04303 PASS | 0.02971 PASS | 0.03067 PASS | 0.03706 PASS | #14 (margin) |
| AC-2.6 | `S2_hard.speed_rel_rmse` | <= 0.12 | 1.074 FAIL | 1.077 FAIL | 0.07112 PASS | 0.0428 PASS | 0.04392 PASS | #12 |
| AC-2.7 | `WALK.pos_rmse_cm` | <= 5.0 | 33.21 FAIL | 33.21 FAIL | 0.9555 PASS | 0.9555 PASS | 0.9555 PASS | #2 |
| AC-2.8 | `WALK.vel_rmse_mps` | <= 0.15 | 0.4027 FAIL | 0.4027 FAIL | 0.1013 PASS | 0.1013 PASS | 0.1013 PASS | #2 |
| AC-2.9 | `SCALE.R1.median_rel_err` | <= 0.01 | 0.0129 FAIL | 0.01394 FAIL | 0.004554 PASS | 0.004723 PASS | 0.004465 PASS | #8 |
| AC-2.10 | `SCALE.R1.p95_rel_err_accepted` | <= 0.02 | 0.06014 FAIL | 0.06095 FAIL | 0.01583 PASS | 0.01592 PASS | 0.01647 PASS | #8 |
| AC-2.11 | `SCALE.R1.refuse_rate` | <= 0.02 | 0 PASS | 0 PASS | 0 PASS | 0.0025 PASS | 0 PASS | #8 |
| AC-2.12 | `SCALE.R1.coverage95` | >= 0.9 | 0 FAIL | 0 FAIL | 0.9875 PASS | 0.995 PASS | 0.9925 PASS | #8 |
| AC-2.13 | `SCALE.R2.p95_rel_err_accepted` | <= 0.05 | 0.06463 FAIL | 0.0796 FAIL | 0.01661 PASS | 0.02127 PASS | 0.01973 PASS | #8 |
| AC-2.14 | `SCALE.R2.refuse_rate` | <= 0.1 | 0 PASS | 0 PASS | 0.0225 PASS | 0.0275 PASS | 0.02 PASS | #8 |
| AC-2.15 | `SCALE.R2.coverage95` | >= 0.88 | 0 FAIL | 0 FAIL | 0.9821 PASS | 0.9871 PASS | 0.9847 PASS | #8 |
| AC-2.21 | `SCALE.R3.honest_rate` | >= 0.9 | 0 FAIL | 0 FAIL | 1 PASS | 1 PASS | 1 PASS | #8 |
| AC-2.22 | `SCALE.R4.refuse_rate` | >= 0.95 | 0.3525 FAIL | 0.375 FAIL | 0.975 PASS | 0.995 PASS | 0.99 PASS | #8 |
| AC-2.16 | `OFFPLANE.O12.pos3d_rmse_cm` | <= 6.0 | 48.49 FAIL | 47.8 FAIL | 48.49 FAIL | 47.8 FAIL | 49.05 FAIL | blocked (Q-2) |
| AC-2.17 | `OFFPLANE.O12.g_rel_err` | <= 0.1 | 0.3373 FAIL | 0.452 FAIL | 0.3373 FAIL | 0.452 FAIL | 0.4399 FAIL | blocked (Q-2) |
| AC-2.18 | `OFFPLANE.O12.speed_scale_err` | <= 0.12 | 0.2815 FAIL | 0.3519 FAIL | 0.2815 FAIL | 0.3519 FAIL | 0.273 FAIL | blocked (Q-2) |
| AC-2.19 | `OFFPLANE.flag_acc` | >= 0.95 | 0.6667 FAIL | 0.6667 FAIL | 1 PASS | 1 PASS | 0.9861 PASS | #9 |
| AC-2.20 | `OFFPLANE.O3.g_rel_err` | <= 0.02 | 0.00538 PASS | 0.004547 PASS | 0.00538 PASS | 0.004547 PASS | 0.004415 PASS | — |
| AC-2.23 | `OFFPLANE.O3.speed_scale_err` | <= 0.03 | 0.01041 PASS | 0.01928 PASS | 0.01041 PASS | 0.01928 PASS | 0.01051 PASS | — |
| AC-3.1 | `LATENCY.total.p95` | <= 25.0 | 3.814 SKIP(PASS) | 3.803 SKIP(PASS) | 9.971 SKIP(PASS) | 9.892 SKIP(PASS) | 10.35 SKIP(PASS) | timing (all) |
| AC-3.2 | `LATENCY.total.jitter_sd` | <= 5.0 | 0.3989 SKIP(PASS) | 0.4774 SKIP(PASS) | 2.077 SKIP(PASS) | 2.078 SKIP(PASS) | 2.225 SKIP(PASS) | timing (all) |
| AC-3.3 | `G2G.per_event_p95_abs_err_ms` | <= 4.2 | 7.337 FAIL | 7.337 FAIL | 0.6628 PASS | 0.6628 PASS | 0.6628 PASS | #6 |
| AC-3.4 | `G2G.barcode_decode_rate` | >= 0.995 | 0.825 FAIL | 0.825 FAIL | 1 PASS | 1 PASS | 1 PASS | #11 |
| AC-3.7 | `G2G.blend_wrong_rate` | <= 0.0 | 0.05 FAIL | 0.05 FAIL | 0 PASS | 0 PASS | 0 PASS | #11 |
| AC-3.5 | `STAIR.median_rel_abs_err` | <= 0.1 | 0.107 FAIL | 0.107 FAIL | 0.07971 PASS | 0.07971 PASS | 0.07971 PASS | #1 |
| AC-3.8 | `STAIR.abs_median_bias` | <= 0.05 | 0.009985 PASS | 0.009985 PASS | 0.02244 PASS | 0.02244 PASS | 0.02244 PASS | #1 |
| AC-3.6 | `STAIR.median_trials` | <= 80 | 59 PASS | 59 PASS | 80 PASS | 80 PASS | 80 PASS | #1 |
| AC-4.1 | `SKETCH.template_acc` | >= 0.95 | 0 FAIL | 0 FAIL | 1 PASS | 1 PASS | 1 PASS | #3 |
| AC-4.2 | `SKETCH.angle_mae_deg` | <= 3.0 | nan MISSING | nan MISSING | 0.7334 PASS | 0.7895 PASS | 0.7244 PASS | #3 |
| AC-4.3 | `SKETCH.length_rel_mae` | <= 0.05 | nan MISSING | nan MISSING | 0.01332 PASS | 0.01412 PASS | 0.01264 PASS | #3 |
| AC-4.4 | `SKETCH.unsupported_reject_rate` | >= 0.95 | 1 PASS | 1 PASS | 1 PASS | 1 PASS | 1 PASS | — |
| AC-4.5 | `SKETCH.p95_latency_s` | <= 3.0 | 1.269e-06 PASS | 2.964e-06 PASS | 0.003696 PASS | 0.004593 PASS | 0.003166 PASS | #3 |
| AC-5.1 | `PROJ.sim_reproj_mean_px` | <= 1.0 | 72.5 FAIL | 70.22 FAIL | 0.003885 PASS | 0.00154 PASS | 0.001961 PASS | #4 |
| AC-5.2 | `PROJ.sim_static_registration_cm` | <= 1.0 | 20.88 FAIL | 21.58 FAIL | 0.0015 PASS | 0.0005122 PASS | 0.0007652 PASS | #4 |
| AC-5.3 | `PROJ.sim_dynamic_lag_cm_at_3mps_pred` | <= 5.0 | 18.4 FAIL | 18.47 FAIL | 18.4 FAIL | 18.47 FAIL | 18.43 FAIL | blocked (Q-1) |
| AC-5.4 | `STUDY.replay_identical` | >= 1 | — MISSING | - MISSING | 1 PASS | 1 PASS | 1 PASS | #10 |
| AC-5.5 | `STUDY.injected_delay_abs_err_ms_p95` | <= 9.0 | 15.99 FAIL | 15.08 FAIL | 7.714 PASS | 8.15 PASS | 8.153 PASS | #10 |
| AC-5.6 | `APP.frames_ok` | >= 1 | — MISSING | - MISSING | 1 PASS | 1 PASS | 1 PASS | #7 |
| AC-5.7 | `APP.p95_frame_ms` | <= 33.0 | — MISSING | - MISSING | 7.238 SKIP(PASS) | 5.498 SKIP(PASS) | 5.275 SKIP(PASS) | #7 |

## 3. Merging the PRs (owner)
Every PR below was built on the original main (db58a7f). Each has an independent reviewer APPROVE,
an independent qc PASS (benched on seeds 0 and 2000 plus unseen seeds) and green CI. Squash-merge
them in this order:

1. **#5** (this branch: docs only — PROGRESS, QUESTIONS, HANDOFF). `livewall/scale.py` in #8 cites
   Q-3, so #5 goes in with or before #8.
2. Independent rounds, in any order: #1 (staircase), #2 (heel walk), #3 (sketch), #4 (projector
   calibration), #6 (g2g onset), #7 (demo app), #8 (scale), #9 (planar flag), #10 (study runner and
   delay line), #11 (barcode locator).
3. **#12** (ball tracker), then **#13** (seeing the ball under our own projected light). #13 is
   stacked on #12: its branch already contains #12's head (1802407) through a merge commit, so after
   #12 is squash-merged, #13's diff is A2's change alone. Do not merge #13 first.
4. **#14** (live velocity: kinematics only), independent of the others, in any order.

Conflicts: every PR regenerates `reports/BENCH.md` and `reports/bench.json`, so each merge after the
first conflicts there. Take either side. Three code files are shared:
- `livewall/latency/glass2glass.py` is touched by #6 and #11. Their code merges cleanly; qc
  checked the merged tree: 110 tests pass, and AC-3.3, 3.4 and 3.7 all pass on seeds 0 and 2000.
- `livewall/demo.py` in #10 uses `Overlay`, which #7 changes. The combined unit suite passes.
- `livewall/track/ball.py` is shared by #12 and #13 (stacked, see above).
The lead merged every ready PR onto main in a scratch tree (only `reports/` conflicted), checked
`PROTECTED.sha256`, ran the unit suite and benched it: section 2.

After the last merge, run this on an idle machine and commit `reports/`:
```bash
pip install -e ".[dev]"
pytest -q -m "not acceptance"
python -m livewall bench
python -m livewall bench --seeds 2 --seed-start 2000
```
Several PRs' reports were measured under load (see section 6). Bumping `MILESTONE` and
`reports/RATCHET.json` after your hidden-seed QC is yours (AGENTS.md rule 8). The agent never
touched them.

## 4. Run the demo on a laptop webcam
The app is PR #7 (`livewall/app.py`); it exists on main only once that PR is merged.

```bash
pip install -e ".[dev]"
pip uninstall -y opencv-python-headless
pip install opencv-python
python -m livewall app --webcam 0
```
- The package depends on `opencv-python-headless`, which cannot open windows; the GUI build
  (`opencv-python`) can. Without it the window mode stops with that hint; `--headless` still works.
- Keys: **q** / **Esc** quit, **m** cycles the mode (throw → walk → off), **h** toggles the latency HUD
  (software ms, capture-to-screen ms, p50/p95 over 120 frames, display rate), **f** toggles full screen.
- throw mode tracks the kit ball (an orange ball) with the default tracker `baseline` — after #12 that
  is the prior-scored `BallTracker`; `--tracker baseline_color` selects the old colour-only one — and
  draws trail, velocity arrow and the live height/speed graph. walk mode is a placeholder (pose model
  not wired into the app). In screen mode the camera never sees the drawing, so #13's projector model
  stays idle.
- Scale: without `--calib` the frame is treated as a fronto-parallel wall `--wall-width-m` wide
  (default 4.0 m) and the frame carries a permanent UNCALIBRATED tag. With a calibration:
  `python -m livewall app --webcam 0 --calib wall.json`, where wall.json is
  `{"wall_points": [[x, y], ...], "image_points": [[u, v], ...], "image_size": [w, h]}` (≥ 4 points,
  metres and pixels; measure four marks on the wall with a tape) or `{"H_img_from_world": [[...]]}`.
- Other options: `--video clip.mp4` (recorded clip, paced to its own timestamps), `--headless
  --max-frames 300` (smoke run that prints timing), `--width/--height` (requested camera size),
  `--no-hud`, `--fullscreen`, `--mode`.
- Privacy: the app never writes frames or video to disk.

## 5. Point it at a projector
There is no projector-pixel output mode yet: wall-aligned projection is milestone M6 (hardware), and
the projector calibration code is not wired into the app. What works today:

1. Connect the projector as a second display (extend, not mirror) and run
   `python -m livewall app --webcam 0 --calib wall.json`.
2. Drag the window onto the projector's display and press **f** for full screen (or start with
   `--fullscreen` when the projector is the primary display).
3. Point the webcam at the wall area the projector lights and measure `wall.json` on that wall
   (four tape-measured marks, section 4). The overlay is then the camera picture with the drawing on
   top, shown full screen: a "mirror" of the wall, not light that lands on the ball.

What exists for the real projector step (PR #4, `livewall/projector.py`, not called by the app):
- `calibrate(capture)` projects 24 Gray-code patterns through your `capture(pattern)` callback
  (a 720×1280 uint8 image to show full screen on the projector; return the camera frame) and returns
  `H_cam_from_proj` (3×3), or `None` when it cannot defend the fit (`calibrate_report` says why).
- `proj_from_world(H_cam_from_proj, cam, xy_m)` gives the projector pixels that light wall points
  `xy_m`, given the calibrated wall camera.
- `Predictor` (baseline: last observation) is where motion-to-photon compensation goes; AC-5.3 is
  blocked by the referee (Q-1).
On hardware this needs: a `capture` that shows a pattern full screen on the projector, waits for the
camera to see it (≥ 2 frames), and returns the frame; then an app mode that warps the overlay with
`proj_from_world`. AC-6.1 (≤ 3 px reprojection) is the hardware gate for it.

## 6. Known limits
Measured limits that reviewers and qc reported. None of them fails a gate on seeds 0 or 2000.
- **Reports and timing.** Several PRs committed `reports/` measured while other benches ran, so their
  AC-3.1/3.2 rows read high. At load 40–60 even main's own bench showed AC-3.1 near 25 ms. Measured
  instead as per-frame CPU time, interleaved with main on the same frames, and scaled to main's idle
  numbers (AC-3.1 3.8 ms, AC-3.2 0.40 ms): #12 ≈ 5–7 ms / 0.7–1.3 ms; #12 + #13 ≈ 7–9 ms / 1.2–2.0 ms
  (gates 25 / 5 ms). The jitter grows because S4 frames (one suite in five) cost about 2.3× the
  others with #13. Measured directly at load ≈ 0.7 (wall time ≈ CPU time), with #13's tracker and
  #14's kinematics on jittered timestamps: frame total p95 10.8 ms and SD 2.3 ms; with main's
  kinematics 10.1 / 2.2 ms. The final tree's own bench (section 2, load 1–3) reads 9.9–10.4 ms and
  2.1–2.2 ms. So both gates pass on this VM core with about 2.3× (AC-3.1) and 2.2× (AC-3.2) margin. A reference laptop
  whose single core is about 2× slower than this 2.1 GHz Xeon would bring AC-3.2 near 5 ms; #13's
  `_refit` (about 1.8 ms on every S4 frame) is the first saving if it does.
  After merging, re-run `python -m livewall bench` once on an idle machine and commit `reports/`.
- **Tracking (PR #12).** Hidden-seed qc (over 1,000 unseen clips) found no systematic regression,
  but:
  - S2 is hard: on fresh pairs 9000–9059 AC-1.6 fails 3/30 and AC-2.6 8/30 (7 clips from the Q-10
    landing artefact, 4 from the tracker: hand or poster false locks, a ball resting inside a
    same-coloured poster). Main fails every S2 gate.
  - S3 pair 9040: a 5 px sliver of the ball at the pendulum arm's edge became the first lock, so the
    learnt radius was 2.6 px instead of 7.1 and the size clamp refused the whole ball for 26 frames.
    About 1 in 800 S3 clips. Fix for a next round: do not learn the size from a partial first view.
  - S5 pair 6030 lost AC-1.11 by one frame after a throw from rest (2/193 hidden S5 pairs fail it,
    as on main).
  - A second ball-like object inside the gate can still take the track after a short hide, as on main.
  - Cost: about 1.5× main's per-frame CPU on the bench scenes, and up to 9× on a frame full of
    ball-coloured structure (an orange curtain).
- **S4 projector feedback (PR #13).**
  - AC-1.10 margin is thin: the worst of 36 hidden pairs is exactly 0.950. Expect an occasional
    hidden-pair miss (the builder's fresh set had 2 clips below 0.95 in 150).
  - A ball resting from the first frame under our own trail on wall never seen without it is not
    shown for up to about 13 frames (Q-14). No false lock.
  - A skin-coloured hand under our trail, at the spot where the ball just vanished, can be taken for
    the ball for up to about 0.5 s (reviewer probe; the bench never does this).
  - A ball that leaves unseen from under its trail gets 3–5 wrong coasted frames.
  - S4 frames cost about +5.6 ms CPU; `_refit` runs nearly every frame and is the obvious saving.
- **Live velocity (PR #14).** It changes no pass/fail on seeds 0, 2000 or 1000 in the final tree;
  it widens AC-2.5's margin. Alone on main, seed-start 1000 goes from 0.0526 FAIL to 0.0371 PASS.
  - Cost: hardware timestamps always miss its cache. The miss path costs 0.52 / 1.15 ms per push on this
    VM (p50 / p95, ±1 ms jitter; main's kinematics 0.07 / 0.13 ms), about +0.7 ms on the frame p95.
  - The bench is 60 fps. At 120 fps, fast swings are up to 2.1–2.3× main's error before the
    curvature adaptation switches on, and up to 1.5× over 3 s.
  - Heavy-tailed 4 mm noise on fast swings is 5–10% worse than PR #14's first round, and a 0.75 m 90°
    swing 5% worse. A short pendulum (0.25 m, 35°) is 1.02× main.
  - Frames that straddle a landing still decide most AC-2.5/2.6 misses on hidden seeds (Q-10). On
    fresh S1 pairs (10000–10079, 15000–15079) no pair fails without those frames (main: 4 of 40 per set).
  - Under heavy-tailed noise or outliers the curvature measurement restarts more often (up to 48 per
    1000 pushes at 120 fps with 3% outliers), which costs up to 7% mean error at 120 fps.
  - The adapted span follows the swing's phase: at the end of a 0.5 m 35° clip it is 13 samples against
    an optimum of 11 (11 over the clip). The unit test checks the median over the clip.
- **Walk (PR #2).** It needs the heel keypoints from the synthetic pose. A real pose model is not
  wired into the app, so walk mode there is a placeholder.
- **Scale (PR #8).**
  - When one category holds a wrong majority, the scale is wrong and still accepted.
  - The tie-break runs over every subset: 2ⁿ time, fine for 9 or fewer categories, and that limit
    is not enforced.
  - AC-2.10 fails about 2% of hidden blocks against the ±5% D-013 errors (Q-9).
  - `STRICT_D013` switches the R3 behaviour (Q-3).
- **Planar flag (PR #9).**
  - Correlated radius noise (AR(1), ρ 0.6–0.9) marks 5–20% of planar clips "not planar".
  - About 1% of planar clips get `None` by design.
  - A UI that shows `.planar` must also show `detectable_sd_m` (Q-11).
- **Glass-to-glass onset (PR #6).**
  - `MAX_RISE_SAMPLES=32` is counted in frames, so at 960 fps a 40 ms rise is refused.
  - About 2.3 s of CPU per `paired_latencies` call.
  - One test has a 5 s wall-clock limit.
- **Barcode (PR #11).**
  - The strip has no orientation mark: a strip turned 180° or mirrored, with parity 1, reads as
    another valid code (Q-12). Tilt above 60° is refused.
  - An artefact that greys cells 18 and 19 can still read ±1.
  - Decoding takes about 9 ms on a bench-size frame and about 150 ms on a 1080p frame with no strip.
- **Delay line (PR #10).**
  - Feed it every camera frame stamped at capture, not detections only. On a drop-heavy push stream
    a shown frame can be up to about 106 ms off a 300 ms request.
  - One read can leak at start-up when the first interval is a gap.
  - Bursty arrival stamps cause mass refusals (it fails safe).
  - Suggested: `Overlay.reset()` instead of `demo.py` clearing the overlay's fields directly.
- **Projector (PR #4).** Calibration is simulated only (AC-5.1/5.2). Real optics, keystone and
  auto-exposure are untested (M6). The predictor is the baseline (AC-5.3 blocked, Q-1).
- **Depth (AC-2.16–2.18).** Blocked by the referee (Q-2): no off-plane 3-D reconstruction ships.
- **Staircase (PR #1).** AC-3.6 sits at the trial cap of 80; the stop rule is not in
  STUDY_PROTOCOL (Q-5).
- **App (PR #7).** AC-5.6 passes without exercising tracking (Q-8).

## 7. Open questions for the owner
Full evidence is in docs/QUESTIONS.md. In short:

| Q | Gate | What the owner decides |
|---|---|---|
| Q-1 | AC-5.3 | A protected test pins the live `Predictor` to the baseline, so AC-5.3 and the test exclude each other. A causal quadratic predictor scores 2.71 cm (gate 5). Freeze the baseline inside the test. |
| Q-2 | AC-2.16–2.18 | Same pattern for `OffPlaneEstimator`. Freeze the plane-only baseline inside the test. |
| Q-3 | AC-2.21 | A protected test crashes when the scale estimator refuses an R3 scene. PR #8 ships "approximate" R3 scales. Strict D-013 is one constant (`STRICT_D013`) once the test skips refusals. |
| Q-4 | M1 tracking | There is no feasibility reference for the S2/S4 tracking gates. |
| Q-5 | AC-3.5/3.6 | Write the staircase stop rule and estimator (PR #1) into STUDY_PROTOCOL. AC-3.6 sits at the cap. |
| Q-6 | — | The session's GitHub tooling appends an AI footer to PR bodies. Commits carry none. |
| Q-7 | — | The agent cannot merge: section 3. |
| Q-8 | AC-5.6 | The referee counts a frame as drawn without any ball on it. |
| Q-9 | AC-2.10 | About a 2% chance per hidden block of failing against D-013's ±5%. Align the two numbers. |
| Q-10 | AC-2.5, AC-2.6 | The referee scores the frame that straddles a landing (and the frames after an incline's floor contact). About 5% of free-fall and projectile clips fail even for a perfect causal display: about 21% of hidden S2 pairs fail AC-2.6 and about a third to a half of hidden S1 pairs fail AC-2.5, whatever the system does. Add one settle sample after the frame. |
| Q-11 | AC-2.19 | Does "planar" mean "no evidence of a depth SD above 3 cm" (current) or an equivalence bound? |
| Q-12 | (AC-6.2/6.3) | The barcode strip has no orientation mark. Approve a strip-design round (asymmetric guards or an orientation cell) before hardware. |
| Q-13 | AC-2.3 | The pendulum half-period scores inf when the third zero crossing falls on the last frame and 1–2 mm of noise removes it (1 of 40 hidden pairs, main too). Ignore a crossing in the last interval. |
| Q-14 | AC-1.10 | A ball resting from frame 0 under our own trail, on wall never seen without it, cannot be told from our light. Count those frames as not visible? |
