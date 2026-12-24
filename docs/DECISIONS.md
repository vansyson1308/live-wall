# Decisions

- **D-001 (2026-12-19) Software first, hardware last.** No projector or classroom camera yet. All
  milestones up to M5 are verified on synthetic data with exact ground truth; M6 is bring-up.
- **D-002 Instrument before product.** Gates are set so the system is more precise than the smallest
  injected step of the study (ACCEPTANCE.md §0). Product gates come from Study A results.
- **D-003 Constrained sketch→simulation.** Template library + extracted parameters, deterministic
  physics; no free-form code generation shown to students. Reason: sketch→code success 48% (78% with
  text) [Perception Before Simulation, arXiv 2611.41871]; constrained generation safer than
  unconstrained [doi:10.1088/1361-6552/aea25e].
- **D-004 WildTrack3D offline only.** 1.28 B params, 5.13 GB checkpoint, speed not reported, SAM
  licence. Used for reference labels (after agreement check vs manual labels) and as the heavy end
  of the latency–accuracy front. Not in the live loop unless a measured run meets AC-3.1.
- **D-005 If the base floor > 60 ms on available hardware:** report the floor, add a motion-prediction
  condition (projector-camera prediction reported ~37% error reduction for free-flight objects,
  Knibbe et al. 2015), and restrict threshold claims to the measurable range.
- **D-006 MAGE: open.** Referenced by the owner together with WildTrack3D; no paper of that name
  matched in arXiv/Undermind searches (candidates found: MAGE avatar generator arXiv 2505.06411;
  Mage-VL streaming VLM). Waiting for the exact link before assigning a role.
- **D-007 Projector feedback is a first-class test (S4).** Render-aware masking alone loses the real
  ball when an overlay overlaps it; the baseline fails AC-1.10 by design to make this visible.
- **D-008 (2026-12-19) Independent review of the M0 harness; all 15 findings fixed.** Main ones:
  `proj_mask` leaked ground truth (now a closed-loop projector built from the system's own output);
  coasts were self-labelled and unscored (now everything shown is scored, a miss = inf); speed was
  scored offline instead of as displayed; sensor noise repeated every 6 frames (now fresh per frame,
  seeded per frame so clips are deterministic even when interleaved); one fixed trajectory per scene
  (now parameters drawn per seed); a missing physics estimate was skipped (now inf); the
  glass-to-glass test gave the decoder its corners and averaged errors (now self-locating decoder,
  per-event P95, blended frames); latency judged on any machine (now reference laptop only).
- **D-009 Every software gate must be reachable.** `python -m livewall feasibility` runs simple
  reference implementations (not shipped) and writes reports/FEASIBILITY.md. Recalibrated on that
  evidence: AC-2.6 0.10 → 0.12 (reference 0.091), AC-2.8 0.10 → 0.15 m/s (reference 0.135: 2 px heel
  noise along the camera's depth axis). All other values unchanged; each is reached by a reference.
- **D-010 Score what the wall shows.** The tracker's `predicted` flag never changes a score; a
  coasting prediction that is wrong is a false lock, a frame with nothing shown is a miss.
- **D-011 Walk-the-graph truth = midpoint of the two heels' floor contacts; students face the wall;
  speed changes are smooth (0.8 s raised cosine, peak ~2.4 m/s²).** A point-mass walker with instant
  speed changes made the velocity gate unreachable by any causal estimator.
- **D-012 Anti-gaming.** Protected files (PROTECTED.sha256, owner/QC regenerate with
  `python -m livewall protect`), import boundary (system code may not import synth/metrics/bench),
  hidden seeds (QC runs `--seed-start 1000`, results printed, never written), and a ratchet
  (reports/RATCHET.json: gates passing at the last sign-off may not regress).
- **D-013 (2026-12-19) MAGE → auto-scale from accidental rulers.** MAGE (He et al., arXiv 2612.17342)
  turns relative geometry metric using objects of known or looked-up size: log-space Student-t per
  ruler (known size, distribution, or samples with M-1 degrees of freedom), uniform prior, RANSAC,
  grid of 6001 values + golden-section MAP. Its scale posterior SD is 1.62% median (2.02% max); it
  cuts average AbsRel 24.2% vs the best prior model (10.88 vs 14.36). Its own failure case: three
  traffic signs all larger than the retrieved standard, scale 14% short, kept by RANSAC. We use the
  method at set-up time (no live cost) so a teacher does not need a tape measure, and we add what
  that failure calls for: instances of a category share one true size (same desks, same doors), so
  stacking them does not shrink the interval; and the system refuses when the 95% interval is wider
  than ±5% (scale error goes 1:1 into g, AC-2.1 allows 2%). Suites R1–R4, gates AC-2.9..2.15,
  2.21, 2.22; catalogue `livewall/data/ruler_catalogue.yaml` is protected and read by both sides.
  MAGE's own model (MoGe-3 backbone, offline agent ~11 s/image + VLM calls) is not in the live loop.
- **D-014 WildTrack3D → off-plane 3D, live by size-depth, network offline.** WildTrack3D (Huang et
  al., arXiv 2612.12963) tracks prompted objects to oriented 3D boxes per frame: SAM 3.1 tracker +
  LingBot-Depth metric depth + a 3D head that predicts the centre as a projected offset plus a
  correction on the median depth inside the mask. 3D AUC 37.4 vs 26.6 (depth lifting, seen) and 49.0
  vs 30.5 (unseen); RGB-only 25.4 vs 13.0 (MoGe-2 lifting). No tracker FPS reported; one policy step
  255 ms. So: (a) live, we keep its structure and replace the depth network with the known ball size
  (Z = f·R/r), which costs nothing; suites O1–O3, gates AC-2.16..2.20, 2.23. The plane-only baseline
  reads g 24–43% wrong on these flights without knowing it. (b) offline, WildTrack3D labels real
  classroom video for M6, used as a reference only after AC-6.7 (agreement with manual 3D labels).
- **D-015 Science claim this enables.** Study A's spatial-error budget can now be stated end to end
  (scale from rulers + tracking + off-plane depth), and the instrument refuses instead of showing a
  wrong number. Measured on synthetic data now; on real classrooms in M6 (AC-6.6..6.8).
- **D-016 (2026-12-19) M4 input = pen strokes, not photos.** RealitySketch (Suzuki et al., UIST 2020)
  takes strokes drawn on a tablet; a teacher's phone or tablet gives the same. Strokes make the
  template and parameters measurable (angle MAE 0.84°, length 2.0% by a reference) instead of an OCR
  problem; photo input is future work and must meet the same gates. Projectile length dropped: launch
  speed is set in the UI. Generator: `synth/sketches.py`, 480 sketches (25% unsupported: house, tree,
  sun, smiley, stick figure, car, star, scribble).
- **D-017 AC-5.5 2.0 → 9.0 ms.** A 60 fps camera and a 59.94 Hz projector are not synchronised, so the
  frame shown is at best the captured frame nearest the target: half a frame (8.3 ms). The reference
  reaches 7.7 ms p95. The study logs the actual delay of every trial and analyses that, not the
  requested one; a 120 fps camera halves the error.
- **D-018 M5 referees in place.** Projector-camera simulator (keystoned 1280×720 projector, wall
  albedo, ambient, gamma, blur, 60-capture budget), attached-overlay lag at 3 m/s with 60 ms
  motion-to-photon, session replay check, delay check, headless app smoke (AC-5.6/5.7). Every gate is
  reached by a reference in reports/FEASIBILITY.md. The agent never grades its own M4/M5 work.
- **D-019 Operating model.** One prompt; a lead session runs M1→M5 in rounds of one hypothesis = one
  PR, with builder / reviewer / qc roles (AGENTS.md › Run protocol), merges on green CI with no
  regression, and keeps docs/PROGRESS.md as the memory between sessions. MILESTONE and RATCHET are
  moved only by the owner's QC after hidden-seed re-runs.
- **D-020 (2026-12-20) Owner QC of the autonomous run; answers to Q-1…Q-14.** Main df0d635 + #15:
  protected files untouched since db58a7f; unit suite green; bench 50 pass / 4 fail on seed 0 and on
  unseen seed sets 7000 and 8000 (only the 4 referee-blocked gates fail on 7000; on 8000 AC-2.5/2.6
  also failed, all from the Q-10 artefact). Referee fixes, each a referee bug the agent found:
  Q-1/Q-2/Q-3 the three tests now use frozen controls (`_LastValue`, `_PlaneOnly`, a naive median)
  instead of the live modules; Q-10 a frame is scored only if the true motion is smooth (no velocity
  jump, sampled every 2 ms) from 150 ms before to 8 ms after it (landing, bounce, floor contact);
  Q-13 a pendulum crossing in the last frame interval is ignored by both estimate and reference;
  Q-8 AC-5.6 counts a frame as drawn only if pixels changed within 25 px of the true ball;
  Q-9 AC-2.10 0.02 → 0.025 (an honest estimator failed ~2% of 400-scene blocks at 0.02).
  Decisions without code change: Q-4 the shipped tracker passes every tracking gate on seeds 0, 1000,
  2000, 7000 and 8000, which is the reachability evidence; Q-5 stop rule written into
  STUDY_PROTOCOL; Q-6 PR-body footers are added by the hosting tool, commits are clean — accepted;
  Q-11 "planar" means no evidence of a depth SD above 3 cm, and any UI showing it must also show
  `detectable_sd_m`; Q-12 approved: orientation-proof strip, gated (AC-3.9); Q-14 no change: the
  case is 2–3 clips in 150 and the 0.95 threshold already absorbs it.
- **D-021 Projector readiness gates (simulation).** Before the owner connects a projector the
  software must pass end to end what it will do on the wall: AC-5.8/5.9 calibrate the simulated
  projector with the system's own calibrate(), track, predict 60 ms ahead and draw the ball marker in
  projector pixels (reference p95 1.2 cm); AC-5.10/5.11 the latency-test mode lights the response on
  the frame the LED is first seen and never otherwise; AC-3.10–3.12 the glass-to-glass tool works on
  a 240 fps phone video with partial-frame exposure (reference 0.75–1.1 ms p95); AC-3.9 a mirrored or
  rotated barcode strip is refused. Every value is reached by a reference (reports/FEASIBILITY.md).
- **D-022 (2026-12-22) Owner QC of round 2; answers to Q-15…Q-18 and HANDOFF §7.** Main 6ab22b4:
  protected files untouched, unit suite green, 62 pass / 0 fail on seed 0 and on the unseen set 11000;
  on 12000 AC-1.6 (0.77: one ball resting 22 frames before it is first seen, nothing wrong shown) and
  AC-2.18 (0.135) fail.
  - **The marker is a ring, not a disc (Q-17, §7.1).** Cause of the jumps: our light falls on the ball
    and pulls the measured centre. A ring of 1.7–2.3 ball radii leaves the ball unlit, so there is
    nothing to separate and no dark look (blink) is needed. New closed-loop simulation (4 rooms ×
    light 0.5/1/1.5 × 3 s): disc 6.8% (rest), 0.6% (roll), 0.7% (swing) of the markers > 2 cm off,
    worst 18.6 cm; ring 0%, worst 1.4 cm, present in 100% of the frames, no ghost after a hand takes
    the ball. It also stands a measured delay that is wrong by −10 to +15 ms (≤ 0.3% off); at −20/+30 ms the
    light reaches a fast ball again, so the delay must still be measured. A blinking marker would be
    a confound in the latency study: refused. Gates AC-5.12…5.15 (`LOOP`).
  - **Q-18**: AC-1.10 = share of all visible S4 frames ≥ 0.97; new AC-1.15 = worst clip ≥ 0.70.
  - **Q-16**: S1/S2 pendulum clips last 3.5 s, so every clip has 3 crossings.
  - **Q-15**: no suite with a second ball-like object. The room is ours to control: the runbook
    allows one ball and nothing else ball-coloured. The hand that takes the ball cannot be avoided,
    so it is in the closed-loop suite (AC-5.15).
  - **Hidden seeds**: worst-clip gates fail now and then for any system (the off-plane reference
    itself fails AC-2.18 on 8 of 30 sets, the shipped code on 0 of those 30). Sign-off rule: a gate
    holds if it passes on seed 0 and on at least 9 of 10 unseen sets; AC-1.9 and AC-5.15 (something
    false shown) must hold on every set.
  - CI runs on pull requests and on main only. Runbook changed as proposed. MILESTONE → M4.
- **D-023 (2026-12-25) Owner QC of round 3; answers to Q-19…Q-24. The projector may be connected.** Main
  e39f927: protected files untouched, unit suite green, 67 pass / 0 fail on seed 0 and on four unseen sets.
  - **Rehearsal by QC**: the real commands (`calibrate`, `scale-check`, `app --g2g`, `g2g --video`, `app
    --projector --log-positions`) run in one go against a simulated webcam (60 fps, 25 ms), projector (60 Hz,
    20–28 ms), LED and 240 fps phone film, in 2 rooms and 2 picture sizes. Latency read 76.9 and 69.9 ms,
    true 76.8 and 69.7; ring centre 0.2 cm off at rest, about 1.0 cm (p95 2.1) on a pendulum; logged position
    0.13 cm off; `scale-check` right within 0.2 % and refuses a wall that is 3–4 % wrong in one direction.
    Not covered: Windows, real drivers, real optics.
  - **Q-19** yes: white, grey or light blue wall, ball in the fingers. **Q-20** enough for the hardware
    sessions; for study A a check of the delay at the start of each session is required.
  - **Q-21** SPEC 5.6 and ACCEPTANCE 2c say "last 4 s of seen ball".
  - **Q-22** AC-6.6 is the worse of the two directions, 4 sheets.
  - **Q-23** AC-6.4 is the measured position; the comparison with a film becomes a command (round 4).
  - **Q-24** yes: the bench gives the tracker the ball's radius, because the app always has it after
    `calibrate`. Gates S1–S5 now score the tracker that is used.
  - **Sign-off by the rule of D-022**, bench as changed here, ten sets drawn before any look (3054167,
    3071358, 3262810, 3283826, 3533615, 3763451, 3780777, 3782497, 3890045, 3894310): eight pass everything;
    AC-2.23 fails on one (0.037) and AC-2.17 on another (0.111), both depth, which the app does not use yet.
    AC-1.8, 1.9 and 5.15: 10 of 10. The three old AC-1.8 failures: 1700110 now passes, the other two still
    miss by one frame (A2). MILESTONE → M5: the software gates are signed off.
