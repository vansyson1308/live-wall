# AGENTS.md — how a coding agent works on LiveWall

Read first, in order: `docs/SPEC.md`, `acceptance.yaml`, `docs/ACCEPTANCE.md`, `docs/DECISIONS.md`,
`reports/BENCH.md` (latest numbers). The goal of every round is to move gates from FAIL to PASS
without breaking a passing one.

## Hard rules
1. **acceptance.yaml is not yours.** Never edit a gate, a suite (`synth/suites.py`), a metric
   definition (`metrics/`, `kinematics.py` scoring functions) or the renderer's ground truth to make a
   run pass. If a gate looks wrong, write the evidence in `docs/QUESTIONS.md` and continue elsewhere.
2. **One hypothesis per round.** State it, change one thing, run the bench before and after.
3. **Numbers only from the bench.** Every number in a commit message, PR or doc comes from
   `python -m livewall bench` output (`reports/bench.json`), with the machine line.
4. `pytest -q -m "not acceptance"` must stay green. Add unit tests for every new module.
5. No forbidden dependencies (Ultralytics/YOLO AGPL, OpenPose, unlicensed weights). Model weights are
   never committed; download on first use into `~/.cache/livewall/`.
6. Invalid → `None` + reason. Never forward-fill across gaps, never show a number you cannot defend.
7. Small commits; when a milestone's gates all pass, bump `MILESTONE` in the same commit as the
   evidence (BENCH.md) and stop for QC.

## Commands
```bash
pip install -e ".[dev]"            # add [pose] for rtmlib
pytest -q -m "not acceptance"      # unit tests (~10 s)
python -m livewall bench           # all suites + gate table -> reports/BENCH.md (~1 min)
pytest -q -m acceptance            # enforces gates up to the current MILESTONE
python -m livewall demo --scene projectile --delay-ms 0   # MP4 of what the wall shows
```

## Backlog (from the first bench, baseline tracker, 2026-12-19: 17 pass / 10 fail)
Ordered by milestone. Root causes were observed, not guessed; fixes are hypotheses to test.

**M1 tracking**
- AC-1.4–1.6, 1.13 (S2_hard, availability 0, false lock 1.0): the baseline initialises on the largest
  ball-coloured blob, which is the orange poster; skin-coloured hands and colour cast add more.
  Try: initialise only on *moving* candidates (frame difference / running background), circularity
  and size priors from the known ball radius in px, per-clip adaptive colour model.
- AC-1.10 (S4, availability 0.81–0.84, 0 on free fall): render-aware masking deletes the real ball
  when our own trail overlaps it. Try: predict the camera's view of the projected overlay and
  detect *residual* ball pixels; or keep a keep-out gap in the trail near the live object (overlay
  design change → DECISIONS entry); or use motion consistency instead of a hard mask.

**M2 kinematics**
- AC-2.7/2.8 (WALK 25.6 cm, 0.147 m/s): ankle keypoints sit ~8 cm above the floor, so the floor
  homography projects them behind the true position. Try: Halpe26 heel/toe keypoints (on the floor),
  or correct with camera geometry and a fixed ankle height; then tune the velocity window.

**M3 study instrument**
- AC-3.5 (staircase bias 0.107 > 0.10): try more reversals / a smaller final step, or switch to an
  adaptive Bayesian method (QUEST+/Psi) and compare trials needed (AC-3.6).

**M4** sketch generator + constrained template extractor (SPEC §5.3) — new module `livewall/sketch/`.
**M5** projector bridge in simulation (pattern projection + detection), webcam screen demo app
(`livewall/app.py`, OpenCV window, keyboard to switch modes, latency HUD), study runner with session
log + replay.

## Done means
Gate table in `reports/BENCH.md` shows PASS for every gate of the milestone, the unit tests are green,
and the commit message lists before/after numbers for the gates the round touched.
