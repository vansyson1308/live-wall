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

## 1. Tracking (metres on the wall plane) — `livewall/metrics/tracking.py`
What is scored is **what the wall shows**, on every visible frame, whether the tracker measured or
coasted. The tracker's own `predicted` flag is diagnostic only (D-010).
- **visible** = at least 40% of the ball disc is unoccluded and inside the frame.
- **error** = distance between the shown position and ground truth at capture time. Nothing shown on
  a visible frame = miss = error +inf.
- **median_err_cm / p95_err_cm** over visible frames (misses included as inf; P95 uses the
  `higher` method, so ≥ 5% misses makes P95 = inf).
- **availability** = visible frames shown within 5 cm / visible frames.
- **false_lock_rate** = shown frames more than 5 cm off / shown frames (visible or not).
- **max_loss_run** = longest run of visible frames without a hit; **max_reacquire_frames** = after
  each invisible→visible transition, frames until the first hit.
- **Suite pooling**: median and P95 over the concatenated per-frame errors of all clips; rates and
  runs take the worst clip; a clip with no visible frame makes the suite NaN (= MISSING).
- **S4 projector feedback** is closed-loop: the projector draws the system's own shown positions
  (3 frames late, trail) plus an independent virtual ball, OVER the real ball. A tracker that reads
  the projector mask instead of the image fails (tests/test_harness.py::test_mask_only_tracker_fails_s4).

## 2. Kinematics — `livewall/metrics/kinematics.py`
- **phys_rel_err.g / a_along / half_period**: the constant estimated from the shown track vs. the same
  estimator on dense ground truth. A missing estimate scores +inf (fail), never "skipped".
- **speed_rel_rmse**: RMSE of the *displayed causal velocity* / mean true speed, worst clip of the
  suite. Frames within 150 ms after a true discontinuity (release, impact) are excluded; any other
  frame with no velocity shown scores error = true speed.
- **WALK.pos_rmse_cm / vel_rmse_mps**: 5 synthetic walkers (stand, walk away, stop, walk back, with
  0.8 s raised-cosine speed changes), 26 Halpe keypoints at 30 fps with 2 px noise, 3% low-confidence
  points, 2% left/right swaps, random ankle height 6–11 cm. Truth = midpoint of the two heels' floor
  contacts; students face the wall. Nothing shown = 1 m error; velocity scored after the first 0.3 s.

## 2b. Auto-scale from accidental rulers (MAGE) — `livewall/metrics/scale.py`
Scene = a plane rectified up to one unknown scale + rulers (category, measured length in px). Truth
and priors come from the same protected catalogue. 400 scenes per suite.
- **rel_err** = |ŝ/s − 1|; a refusal on a solvable scene counts as inf in `p95_rel_err` and is gated
  separately as **refuse_rate**; **p95_rel_err_accepted** is over scenes not refused.
- **coverage95** = share of accepted scenes whose reported 95% interval contains the true scale.
- **honest_rate** = refused, or interval covers the truth (R3, where data cannot reveal the bias).
- Suites: R1 clean (solvable: manufactured rulers span ≥ 150 px); R2 + 25% misidentified/truncated;
  R3 all categories at the same extreme of their size distribution; R4 unsolvable (refuse).

## 2c. Off the wall plane (WildTrack3D) — `livewall/metrics/offplane.py`
Detector-level clips (centre + apparent radius per frame, 0.3 px / 0.2 px noise, ±1% per-clip radius
bias), camera 3.5 m from the wall, ball radius 3.3 cm (~7–11 px). O1 flights/pendulums 0.15–0.8 m in
front of the wall; O2 throws toward the camera; O3 on the wall.
- **pos3d_rmse_cm** after 0.1 s; nothing shown = 1 m. **g_rel_err**: quadratic fit of y(t) on the shown
  track, worst flight. **speed_scale_err**: median in-plane speed shown / true (what the wall draws),
  worst clip. **flag_acc**: the system's "planar" answer about the last 4 s of seen ball vs truth (depth SD < 3 cm).

## 3. Latency and the study instrument
- **LATENCY.total.p95 / jitter_sd**: software time from frame arrival to overlay drawn, all suites.
  Judged only when `LIVEWALL_MACHINE_ID=reference-laptop` (the owner's laptop); elsewhere SKIP_MACHINE.
- **G2G.per_event_p95_abs_err_ms**: simulated 240 fps phone recording, 60 events; event LED rises in
  1 ms, the projected response rises in 8 ms at 60% brightness after a 60 Hz refresh. Per-event
  |measured − true| latency, P95 (errors cannot cancel). True onset = start of the rise.
- **G2G.barcode_decode_rate**: frame-counter barcode found *and* decoded in a warped, blurred, noisy
  frame — the decoder must locate the strip itself. **blend_wrong_rate**: every 3rd frame blends two
  consecutive counters (projector refreshed mid-exposure); returning anything other than one of the
  two, or None, is wrong.
- **G2G.reversed_reject_rate**: 120 strips shown mirrored or turned 180°; the decoder must return None.
- **G2G_VIDEO.\***: a synthetic 240 fps phone video (`synth/g2gvideo.py`, 40 events): LED ROI and wall
  ROI given; each frame integrates light over its exposure; the response starts on the next 60 Hz
  refresh and rises in 8 ms. `per_event_p95_abs_err_ms` against the true latency, `detect_rate`
  (events matched within 20 ms of the LED onset), `spurious_events` (reported events with no match).
- **STAIR.median_rel_abs_err / abs_median_bias / median_trials**: 200 simulated 2AFC Weibull observers
  (2% lapse, random slope/threshold), start 2–4× above threshold; error vs. the true 79.4% point.

## 3b. Feasibility (D-009)
`python -m livewall feasibility` runs simple reference implementations (not shipped to the agent)
against every software gate and writes `reports/FEASIBILITY.md`. A gate is kept only if a reference
reaches it; values are ≥ 1.1× the reference where the reference is simple.

## 4. Sketch → simulation (M4) — `livewall/metrics/sketch.py`
480 synthetic stroke sketches (seeds 0–3 × 120; 3 supported : 1 unsupported), D-016.
- **template_acc** = correct template / supported sketches (a refusal is wrong).
- **angle_mae_deg**, **length_rel_mae** over correctly classified sketches; a missing parameter scores
  90° / 100%. **unsupported_reject_rate** = refused / unsupported. **p95_latency_s** of `extract()`.

## 5. Projector bridge, study runner, demo app (M5, simulation)
- **PROJ.sim_reproj_mean_px**: mean camera-px distance between the estimated and true
  projector→camera homography over a 20×12 projector grid; worst of 3 simulated rooms.
- **PROJ.sim_static_registration_cm**: 50 wall points; the system chooses projector pixels; mean
  distance between where the light lands and where it was meant to; worst room.
- **PROJ.sim_dynamic_lag_cm_at_3mps_pred**: flights/rolls at 3 m/s seen at 60 fps with 3 mm noise; the
  overlay appears 60 ms after its camera frame; p95 distance between the predicted and true position
  at display time (no prediction = 18 cm).
- **STUDY.replay_identical** = 1 if, for 3 seeded sessions, run twice and replayed from the log give
  byte-identical canonical JSON, every event has trial/condition/level/response, and each condition
  ran ≥ 20 trials.
- **STUDY.injected_delay_abs_err_ms_p95**: |displayed delay − requested| over 6 delays × 3 seeds, camera
  60 fps (0.4 ms jitter) vs display 59.94 Hz with a random phase (D-017).
- **APP.frames_ok** = 1 if `livewall.app.run()` returns one output frame per input frame and changes
  ≥ 15 pixels within 25 px of the true ball on ≥ 90% of the frames where the ball is visible (D-020); **APP.p95_frame_ms** per-frame processing time (reference machine only).

- **APP_PROJ.marker_present_rate / marker_err_cm_p95** (D-021): 2 simulated rooms × (projectile, free
  fall). `projector.calibrate(sim.capture)` → `app.ProjectorRenderer(H, cam).render(t, frame)` →
  720×1280 BGR projector frame. The ball marker is the pure-green (0,255,0) blob; it is mapped through
  the TRUE projector→wall homography and compared with the ball's true position at t + 60 ms. Scored on
  visible frames after 0.15 s whose motion is smooth from 210 ms before to 8 ms after t + 60 ms; no
  marker = 100 cm.
- **LOOP.\*** (D-022, `synth/closedloop.py`): the renderer's picture is added to the camera picture 60 ms
  later (surface colour × light, 0.5/1/1.5 × the room light), 3 s per scene: ball at rest, slow roll,
  swing, and a ball that a hand takes away at 1.5 s. `learn_light` is called first if it exists.
  `off_rate` = shown markers > 2 cm from the ball when the light lands; `marker_present_rate`;
  `max_gap_frames` = longest run without a marker; `ghost_frames` = markers later than 0.3 s after
  the ball has gone. Start-up (0.3 s) is not scored.
- **APP_G2G.same_frame_rate / false_on_frames** (D-021): `app.G2GResponder(led_roi).render(t, frame)`
  gets 600 camera frames with an LED toggling; the projector frame must be lit (mean > 20) on every
  frame where the LED first appears and never while it is off.

## 6. Changing a gate
Never to make a run pass. Open a DECISIONS entry with: the evidence (bench numbers before/after,
or a paper), the new value, and who approved (owner). Then edit `acceptance.yaml` in the same commit.
