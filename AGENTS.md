# AGENTS.md — how a coding agent works on LiveWall

Read first, in order: `docs/SPEC.md`, `acceptance.yaml`, `docs/ACCEPTANCE.md`, `docs/DECISIONS.md`,
`reports/BENCH.md` (latest numbers). The goal of every round is to move gates from FAIL to PASS
without breaking a passing one.

## Hard rules
1. **The referee is not yours.** Protected (owner/QC only, listed in `PROTECTED.sha256`):
   `livewall/synth/**`, `livewall/metrics/**`, `livewall/bench.py`, `livewall/feasibility.py`,
   `livewall/geometry.py`, `livewall/protect.py`, `livewall/data/**`, `tests/test_acceptance.py`, `tests/test_harness.py`,
   `acceptance.yaml`, `MILESTONE`, `reports/RATCHET.json`. Never edit them and never run
   `python -m livewall protect`. If a gate looks wrong, write the evidence in `docs/QUESTIONS.md`.
2. **Yours:** `livewall/track/**` (register trackers in `track/__init__.py: REGISTRY`), `kinematics.py`,
   `scale.py` (auto-scale), `depth.py` (off-plane),
   `floor.py` (`WalkEstimator`), `overlay.py`, `inject.py`, `latency/**`, `study/**`, `demo.py`, new
   modules (`sketch/`, `app.py`, `projector/`, `pose/`). System code must never import
   `livewall.synth`, `livewall.metrics`, `livewall.bench` (test-enforced): a tracker sees only images,
   timestamps and the mask of what the system itself drew.
3. **One hypothesis per round.** State it, change one thing, run the bench before and after.
4. **Numbers only from the bench** (`reports/bench.json`, machine line included). QC re-runs on hidden
   seeds (`--seed-start 1000`): a gain that holds only on seeds 0–1 is overfitting and is rejected.
5. `pytest -q -m "not acceptance"` must stay green. Add unit tests for every new module.
6. No forbidden dependencies (Ultralytics/YOLO AGPL, OpenPose, unlicensed weights). Weights are never
   committed; download on first use into `~/.cache/livewall/`. WildTrack3D: offline labels only (D-004).
7. Invalid → `None` + reason. Never forward-fill across gaps, never show a number you cannot defend.
   Everything shown is scored (D-010): coasting is allowed but a wrong coast is a false lock.
8. Small commits as vansyson1308 only (no AI attribution lines). When all gates of the current
   milestone pass, write the evidence in the commit and stop for QC; QC bumps `MILESTONE`.

## Commands
```bash
pip install -e ".[dev]"            # add [pose] for rtmlib
pytest -q -m "not acceptance"      # unit tests (~10 s)
python -m livewall bench           # all suites + gate table -> reports/BENCH.md (~2 min)
python -m livewall bench --seeds 2 --seed-start 1000   # hidden-style check, prints only
pytest -q -m acceptance            # enforces gates up to the current MILESTONE
python -m livewall demo --scene projectile --delay-ms 0   # MP4 of what the wall shows
```

## Backlog (bench 2026-12-19, baseline system: 18 pass / 25 fail / 10 missing)
Root causes were observed, not guessed; fixes are hypotheses to test. Every gate is reachable by a
reference implementation (`reports/FEASIBILITY.md`).

**M1 tracking**
- AC-1.4–1.6, 1.13, 2.2, 2.6 (S2_hard: availability 0, false lock 1.0): initialises on the largest
  ball-coloured blob = the orange poster; skin hands and colour cast add more. Try: initialise only on
  *moving* candidates (frame difference / running background), size and circularity priors from the
  known ball radius in px, per-clip adaptive colour model.
- AC-1.9/1.10 (S4: availability 0.75, false lock 0.09, P95 inf): the closed-loop trail and the virtual
  ball sit on top of the real ball. Try: predict what the camera sees of our own projection and detect
  the *residual*; motion consistency with the track; or an overlay keep-out gap near the live object
  (overlay design change → ask the owner via QUESTIONS.md).

**M2 kinematics**
- AC-2.7/2.8 (WALK 33.2 cm, 0.40 m/s): `WalkEstimator` maps ankles, which are 6–11 cm above the floor,
  through the floor homography. Use the heel floor contacts (Halpe 24/25), keep a position when one
  heel drops out, then a causal filter for velocity. Reference reaches 1.3 cm / 0.135 m/s.

- AC-2.9..2.15, 2.21, 2.22 (SCALE, baseline median of nominal/measured): no outlier handling, no
  interval, no refusal (R1 p95 6.0%, coverage 0, R3 honest 0, R4 refuse 0.35). Implement MAGE's MAP
  (D-013, formulas in the catalogue header): Student-t per ruler in log space, one shared size per
  category, RANSAC across categories, grid posterior for the interval, refuse when ±5% is not met.
- AC-2.16..2.19 (OFFPLANE, baseline intersects rays with the wall): pos 48 cm, g 34%, flag 0.67. Depth
  from the known ball radius (Z = f·R/r), causal smoothing of 1/r, keep O3 exact (AC-2.20/2.23 already
  pass: do not regress them), planar flag from the depth trend.

**M3 study instrument**
- AC-3.3 (per-event P95 7.3 ms): onsets are taken at a fixed threshold, so the slow, dim response is
  detected late. Estimate the start of each rise (normalise per edge, extrapolate the rising slope).
- AC-3.4/3.7 (decode 0.825, blend wrong 0.05): with true corners the decoder reaches 1.0 / 0.0, so the
  loss is in `locate_barcode` (corner precision). Try sub-pixel corners, refine on the frame edges.
- AC-3.5 (0.107): 12 reversals is short; more reversals within 80 trials or ML/QUEST+ estimation.

**M4** sketch generator + constrained template extractor (SPEC §5.3) — new module `livewall/sketch/`,
bench section `SKETCH` (QC adds it to bench.py when the module exists).
**M5** projector bridge in simulation, webcam screen demo app (`livewall/app.py`), study runner with
session log + replay.

## Done means
Gate table in `reports/BENCH.md` shows PASS for every gate of the milestone, the unit tests are green,
and the commit message lists before/after numbers for the gates the round touched.
