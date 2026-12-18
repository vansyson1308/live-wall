# Acceptance — definitions and rationale

The gates themselves live in `acceptance.yaml` (single source of truth). This file defines every
metric so a number means the same thing in every report.

## 0. Why the numbers are what they are
LiveWall is the instrument of a threshold study. The study injects controlled latency (planned
levels start at +33 ms) and spatial error (planned levels start at 1 cm). An instrument must be
clearly more precise than the smallest difference it is used to detect, so:
- base tracking error on realistic clips ≤ 1 cm median (S2), ≤ 0.5 cm on the clean check (S1);
- base software latency ≤ 25 ms P95 with jitter SD ≤ 5 ms (< 1/6 of the smallest delay step);
- base glass-to-glass ≤ 60 ms P95: below the ~75–80 ms region where full-body interaction
  effects are reported [Waltemate 2016, doi:10.1145/2993369.2993381; Hoyet 2019,
  doi:10.1109/AIVR46125.2019.00066], otherwise the most interesting part of the curve is unmeasurable.
Thresholds for *children in classrooms* are not in the literature; they are what Study A produces.
When it does, product gates (not instrument gates) are set from it via a DECISIONS entry.

## 1. Tracking (metres on the wall plane)
- **error** = Euclidean distance between the tracker's output (mapped to the wall) and ground truth
  at the frame's capture time. Computed on *visible* frames with a real (non-coasting) detection.
- **visible** = at least 40% of the ball's rendered coverage is unoccluded and inside the frame.
- **hit** = real detection with error ≤ 5 cm on a visible frame. **availability** = hits / visible frames.
- **false lock** = real detection with error > 5 cm (visible or not). **false_lock_rate** = false
  locks / real detections. A Kalman coast never counts as a hit or a false lock.
- **max_loss_run** = longest run of consecutive visible frames without a hit.
- Suite pooling (conservative): median error frame-weighted; P95 error = worst clip; availability =
  worst clip; false lock = worst clip; loss run = worst clip.

## 2. Kinematics
- **phys_rel_err.g / a_along / half_period**: relative error of the constant recovered from the
  track vs. the *same estimator applied to the ground-truth track* (so estimator bias cancels and
  only tracking error is scored). Missing estimate = reported as `missing_*` = 1.0 (fail).
- **speed_rel_rmse**: RMSE of displayed speed / mean true speed, over frames whose Savitzky–Golay
  window does not straddle a true motion discontinuity (release, impact).
- **WALK.pos_rmse_cm / vel_rmse_mps**: floor-position and velocity error of walk-the-graph over 5
  synthetic walkers (stand, walk away 0.9 m/s, stop, walk back 1.2 m/s).

## 3. Latency and the study instrument
- **LATENCY.total**: software time from frame arrival to overlay drawn, per frame, on S1+S2;
  `p95`, `jitter_sd` (SD of per-frame latency). Machine is recorded in the report.
- **G2G.sim_mean_abs_err_ms**: the glass-to-glass analyzer on a simulated 240 fps recording with
  known latencies (incl. 60 Hz display quantisation) — |mean measured − mean true|.
- **G2G.barcode_decode_rate**: frame-counter barcode decoded correctly under warp/blur/noise.
- **STAIR.median_rel_bias / median_trials**: 1-up/3-down staircase on 200 simulated 2AFC observers
  (Weibull, random slope/threshold, 2% lapse): |estimate − true 79.4% point| / true point.

## 4. Sketch → simulation (M4)
Synthetic set defined in SPEC §5.3. **template_acc** = correct template on supported drawings;
**angle_mae_deg**, **length_rel_mae** on correctly classified ones; **unsupported_reject_rate** =
out-of-library drawings refused; **p95_latency_s** = photo in → simulation JSON out, CPU.

## 5. Projector bridge and study runner (M5, simulation)
- **PROJ.sim_reproj_mean_px**: calibration from a projected pattern seen by the synthetic camera.
- **PROJ.sim_static_registration_cm**: overlay drawn at a static ball lands within this on the wall.
- **PROJ.sim_dynamic_lag_cm_at_3mps_pred**: attached overlay slip for a ball at 3 m/s with the
  simulated base latency, with motion prediction on.
- **STUDY.replay_identical**: 1 if a logged session replays to an identical event log hash.
- **STUDY.injected_delay_abs_err_ms_p95**: |delay actually shown − delay requested|, P95.

## 6. Changing a gate
Never to make a run pass. Open a DECISIONS entry with: the evidence (bench numbers before/after,
or a paper), the new value, and who approved (owner). Then edit `acceptance.yaml` in the same commit.
