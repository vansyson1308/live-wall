# LiveWall — specification (source of truth)

LiveWall turns any wall into a responsive physics surface: a camera tracks a student's body or a
real ball, and the wall (projector; laptop screen until hardware arrives) draws the trajectory,
velocity and live graphs, next to the student's own prediction. It is built first as a **measuring
instrument** for one research question, then as a classroom product.

> **Research question.** How much end-to-end latency and spatial tracking error can an embodied,
> projected physics activity tolerate before (a) students detect it, (b) their task performance
> drops, and (c) their sense of causing the graph breaks — for children, by movement type and speed,
> for overlays attached to the moving object vs. detached graphs?
> No published study measures this for camera–projector classroom systems or for children
> (Undermind review, 2026-12-18; see STUDY_PROTOCOL.md §1).

Decisions the spec leaves open go to `DECISIONS.md` (D-xxx). Acceptance = `acceptance.yaml`.

## 1. What we build on (and what is new)

| Source | Taken | Missing there, added here |
|---|---|---|
| RealitySketch (UIST 2020, doi:10.1145/3379337.3415892) | bind sketched graphics to a tracked object; live plots of real motion | colour-only tracking that fails; no physics inference; mobile AR only; no learning or latency evaluation |
| Our athletics-tracking repo | sub-frame tracking, Butterworth/SG filtering, ground-contact homography, "null + reason, never a wrong number" | — |
| MBL / embodied-graphing research (Brasell 1987; Duijzer 2019) | real-time graph of the student's *own* motion; a 20–30 s delay erased most of the gain | latency between 0 and 20 s never mapped |
| SMALLab / STEP (Johnson-Glenberg 2014; Enyedy 2017) | whole-class embodied mixed reality, observer roles | thresholds, low-cost hardware |
| Augmented Physics, LivePhys, sketch2sim | diagram → simulation pipelines | constrained, verifiable templates; refusal of unsupported drawings |
| WildTrack3D (arXiv 2612.12963) | promptable metric 3D tracking (SAM 3.1 + depth + 3D head, 1.28 B params) | **offline only** here: reference labels and the accuracy end of the Pareto front (§6). SAM licence restricts commercial use (D-004) |
| MAGE | *to be identified* — the owner referenced it with WildTrack3D; no matching paper was found under that name. Slot reserved in §6 (D-006) | |

## 2. Conventions
- **Time** is capture time (mid-exposure), seconds, monotonic. Never use wall-clock for physics.
- **Wall frame**: metres on the wall plane, X right, Y up, origin bottom-left of the active area.
  **Floor frame** (walk mode): metres, X along the walking axis away from the wall. **Image**: px, x right, y down.
- Every mapping between planes is a homography (`livewall/geometry.py`).
- Invalid measurement → `None` plus a reason, never a guessed number (velocity over a gap is NaN).
- All randomness is seeded; a session log + seed replays bit-for-bit.

## 3. Pipeline (one frame)
```
camera frame (t_capture)
  -> tracker.update(image, t, proj_mask)      # livewall/track/*
  -> world mapping (homography)               # geometry.py / floor.py
  -> kinematics (causal, LiveKinematics)       # kinematics.py
  -> study injectors (DelayLine, ErrorInjector)# inject.py  (identity outside studies)
  -> overlay render (wall or projector pixels) # overlay.py
```
Each stage is timed (`latency/timing.py`); the software latency of a frame is render-submit minus
capture-arrival. Camera exposure, USB and projector scan-out are measured glass-to-glass (§7).

## 4. Surfaces
4.1 **Screen mode (now):** camera image + overlay on the laptop screen.
4.2 **Projector mode (built and gated in simulation in M5, measured on hardware in M6):** the overlay is
drawn in projector pixels through `H_proj_from_world`, estimated by projecting patterns and detecting
them with the camera. Contracts (D-021):
- `livewall.app.ProjectorRenderer(H_cam_from_proj, cam)`: `.render(t, camera_frame)` → 720×1280 BGR
  projector frame, black except what we draw; the ball marker is a pure-green (0,255,0) RING centred
  on the position predicted for t + motion-to-photon, inner radius ≥ 1.6 ball radii: our light must
  not fall on the ball (D-022); nothing else on the frame is pure green. The
  projector feedback path (§4.3) receives what it drew, mapped into camera pixels.
- `livewall.app.G2GResponder(led_roi)`: `.render(t, camera_frame)` → projector frame, a white response
  patch (or full white) on every frame where the LED in `led_roi` is on, black otherwise.
- CLI: `python -m livewall calibrate --webcam N --display K --out room.json` (fullscreen patterns on
  projector display K, waits until the camera sees each one, saves `H_cam_from_proj` + the wall
  camera + a reprojection report and refuses a bad fit); `python -m livewall app --projector
  room.json --display K` (fullscreen projector output); `python -m livewall app --g2g --led-roi
  x,y,w,h --display K` (latency-test mode with the frame-counter barcode on screen);
  `python -m livewall g2g --video phone.mp4 --led-roi … --wall-roi …` (report, `latency.video`).
  Procedure for the owner: docs/HARDWARE_RUNBOOK.md.
4.3 **Projector feedback:** the camera sees what we project. Overlays may share the ball's colour.
The tracker receives `proj_mask` (what we drew, mapped into camera pixels) and must neither lock onto
it (AC-1.9) nor lose the real ball when they overlap (AC-1.10). In simulation (S4) the loop is closed:
the projector draws the system's own shown positions 3 frames late plus an independent virtual ball,
composited over the real ball; `proj_mask` is unshaken while the camera image shakes, so the mask is
slightly misaligned as on real hardware. Masking alone fails AC-1.10; reading the mask fails both.

## 5. Modes
5.1 **Throw / roll (ball).** Free fall, horizontal/oblique throw, pendulum, incline. Shows trail,
velocity arrow, x(t)/y(t)/v(t), recovered g or a. Synthetic suites S1–S5 (`synth/suites.py`).
5.2 **Walk the graph (body).** Student walks toward/away from the wall; the wall draws their x(t)
and v(t) live, optionally against a target graph to match. Students face the wall (they watch their
graph), so walking away is walking backwards. **Position = midpoint of the two heels' floor contacts**,
from Halpe26 foot keypoints (rtmlib, Apache-2.0) through a floor homography from 4 tape marks; ankles
sit 6–11 cm above the floor and must not be mapped as floor points. The camera looks along the walking
axis, so pixel noise is largest in depth. Implementation: `floor.WalkEstimator` (agent-owned).
Tested now on synthetic keypoints (exact geometry + noise, swaps, low confidence, smooth speed changes).
5.3 **Draw the world (sketch → simulation).** A drawing (pen strokes on a phone/tablet, as in RealitySketch;
photo input later, D-016) becomes one of a
**closed library** of templates (incline, ramp+ball, pendulum, projectile launcher, wall/obstacle);
the model only extracts template + parameters into a JSON the teacher can inspect and edit; physics
is ours (deterministic). Out-of-library drawings are refused. Synthetic stroke generator
(`synth/sketches.py`): 360 template sketches + 120 unsupported, with wobble, pen jitter, overshoot,
end hooks, split strokes, random stroke order, rotation ±8°, scale 0.7–1.2. API: `sketch.extract`.
Gates AC-4.x.
5.4 **Study mode.** Runs Study A/B trials (STUDY_PROTOCOL.md): applies injected delay/error per
trial, presents 2AFC or rating prompts, logs everything needed to replay the session.

5.5 **Metric scale without a tape measure (MAGE).** At set-up the camera looks at the room; known
objects (A4 sheets, A1 posters, 60 cm tiles, the kit ball, plus wide-prior doors/desks/whiteboards/
textbooks) are detected, their edge lengths measured on the rectified plane, and `scale.estimate_scale`
returns metres per px with a 95% interval, or refuses with a reason ("put an A4 sheet on the wall").
Applies to the wall and to the floor (walk mode). Detection of the objects is M5 work; M2 tests the
estimator on synthetic rulers (§ACCEPTANCE 2b).
5.6 **Off the wall plane (WildTrack3D).** `depth.OffPlaneEstimator` lifts each detection to 3D using the
known ball radius (Z = f·R/r) and the calibrated camera, keeps on-wall motion exact (plane snap), and
says whether the motion was planar over the last 4 s in which the ball was seen; if not, the wall labels the 2D graph as a
projection and reports g with its larger error. WildTrack3D itself runs offline only (labels for M6).

## 6. Trackers and the latency–accuracy front
All trackers implement `Tracker.update(image, t, proj_mask) -> Detection | None`.

| Tracker | Role | Licence | Status |
|---|---|---|---|
| `baseline_color` | floor to beat; harness smoke | ours | done |
| learned ball detector (RT-DETR / D-FINE family, Apache-2.0) | real-time candidate | Apache-2.0 (check checkpoint licences) | M1 option |
| rtmlib body/hand pose | walk mode, hand-as-paddle | Apache-2.0 | M2 |
| WildTrack3D | offline reference: pseudo-labels on real recordings *after* agreement with manual labels on a subset; heavy end of the front | SAM licence (non-commercial constraints) | M7, offline |
| MAGE | unknown — D-006 | — | blocked on owner link |

Paper figure planned: median error vs. P95 latency for each tracker on S1–S5 and real clips,
with the Study A thresholds drawn as bands. Forbidden dependencies: Ultralytics/YOLO (AGPL),
OpenPose (non-commercial), anything without a clear licence.

## 7. Latency budget and measurement
Target end-to-end (glass-to-glass) floor ≤ 60 ms P95 (AC-6.2) so that the study can probe the
75–125 ms region where full-body interaction effects are reported. Software share ≤ 25 ms P95
(AC-3.1) measured by `bench`; jitter SD ≤ 5 ms (AC-3.2). CI runners are slower and shared: CI
records latency but the gate is judged on the reference laptop (the owner's Windows machine),
reported in `reports/BENCH.md` with the machine line. Method for the hardware phase:
`LATENCY_MEASUREMENT.md`.

## 8. Privacy and law (Vietnam)
Children's images are personal data (Law 91/2025/QH15; Decree 356/2025/NĐ-CP). Defaults: process
on the classroom machine; keep **no video** unless a study session explicitly records with consent;
store tracks, not images; no face recognition; blur people outside the activity area if frames are
ever saved. Study recordings follow STUDY_PROTOCOL.md §6 consent rules.

## 9. Milestones (stop for QC at each; gates in acceptance.yaml)
| M | Deliverable | Gates |
|---|---|---|
| M0 | harness (this repo state): synth, metrics, bench, CI | unit tests green |
| M1 | ball tracking robust to S2–S5 | AC-1.x |
| M2 | kinematics on the wall; walk-the-graph | AC-2.x |
| M3 | latency instrumentation; glass-to-glass analyzer; staircase | AC-3.x |
| M4 | sketch → constrained simulation | AC-4.x |
| M5 | projector bridge in simulation; screen demo app with webcam; study runner | AC-5.x |
| M6 | **hardware bring-up** (owner connects projector) | AC-6.x |
| M7 | pilot Study A (adults), then children; paper draft | protocol milestones |
