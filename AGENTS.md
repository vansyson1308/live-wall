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
   modules (`sketch/`, `projector.py`, `app.py`, `pose/`), `docs/PROGRESS.md`, `docs/QUESTIONS.md`. System code must never import
   `livewall.synth`, `livewall.metrics`, `livewall.bench` (test-enforced): a tracker sees only images,
   timestamps and the mask of what the system itself drew.
3. **One hypothesis per round.** State it, change one thing, run the bench before and after.
4. **Numbers only from the bench** (`reports/bench.json`, machine line included). Check every gain
   also on `--seed-start 2000` before merging; the owner's QC re-runs other hidden seeds, and a gain
   that holds only on seeds 0–1 is overfitting and is rejected.
5. `pytest -q -m "not acceptance"` must stay green. Add unit tests for every new module.
6. No forbidden dependencies (Ultralytics/YOLO AGPL, OpenPose, unlicensed weights). Weights are never
   committed; download on first use into `~/.cache/livewall/`. WildTrack3D: offline labels only (D-004).
7. Invalid → `None` + reason. Never forward-fill across gaps, never show a number you cannot defend.
   Everything shown is scored (D-010): coasting is allowed but a wrong coast is a false lock.
8. Commits as vansyson1308 <sonnv.hd34@gmail.com> only: no `Co-Authored-By`, no "Generated with"
   line, no AI attribution anywhere (owner's rule). `MILESTONE` and `reports/RATCHET.json` are bumped
   by the owner's QC after it re-runs hidden seeds; you never edit them.
9. **Never regress main.** A gate that is PASS in `reports/bench.json` on main must still PASS after your
   merge (SKIP_MACHINE(PASS) counts as PASS). If a fix for one gate breaks another, it is not a fix.

## Commands
```bash
pip install -e ".[dev]"            # add [pose] for rtmlib
pytest -q -m "not acceptance"      # unit tests (~10 s)
python -m livewall bench           # all suites + gate table -> reports/BENCH.md (~2 min)
python -m livewall bench --seeds 2 --seed-start 2000   # hidden-style check, prints only
python -m livewall feasibility     # (owner/QC) reference implementations vs gates
pytest -q -m acceptance            # enforces gates up to the current MILESTONE
python -m livewall demo --scene projectile --delay-ms 0   # MP4 of what the wall shows
```

## Run protocol (autonomous, M1 → M5)
The owner pastes one prompt and is not watching. Work until every software gate of M1–M5 is PASS (or
SKIP_MACHINE(PASS)), or every remaining FAIL is blocked with a `docs/QUESTIONS.md` entry. The same
prompt resumes the work in a fresh session: `docs/PROGRESS.md` is the memory between sessions.

**Roles** (Claude Code: `.claude/agents/`; other tools: separate agents/sessions with these briefs):
- **lead** (you, the main session): reads PROGRESS.md, picks the next hypotheses, assigns workstreams,
  merges, keeps PROGRESS.md true. Never grades its own work.
- **builder** (one per workstream, own git worktree + branch): one hypothesis, code + unit tests,
  bench before/after on seeds 0 and 2000, opens a PR with the numbers.
- **reviewer** (fresh context, read-only): diff vs Hard rules, protected paths, import boundary,
  invalid→None, tests added, PR numbers match `reports/bench.json`. Verdict: APPROVE / CHANGES.
- **qc** (fresh context, read-only): re-runs the full bench and `--seed-start 2000` on the PR branch,
  compares every gate with main, lists regressions. A regression blocks the merge.

**Workstreams** (disjoint files, so builders can run in parallel):
| WS | Files | Gates |
|---|---|---|
| A tracking | `livewall/track/**` | AC-1.x, 2.2, 2.6 |
| B kinematics & geometry | `kinematics.py`, `floor.py`, `scale.py`, `depth.py` | AC-2.5–2.23 (not 2.2/2.6) |
| C instrument & study | `latency/**`, `study/**`, `inject.py` | AC-3.x, 5.4, 5.5 |
| D sketch | `livewall/sketch/**` | AC-4.x |
| E projector & app | `projector.py`, `app.py`, `overlay.py`, `__main__.py` | AC-5.1–5.3, 5.6, 5.7 |
Start A (hardest, longest) first and keep one builder on it; run B–E alongside. The bench runs about
2 min; on a 2–4 core machine run at most two benches at once.

**Round** (one hypothesis, one PR):
1. Builder: branch `ws<X>/<short-name>` from main; write the hypothesis in the PR body (cause seen in
   the bench, change, expected gate movement).
2. Implement + unit tests; `pytest -q -m "not acceptance"` green.
3. `python -m livewall bench` and `--seeds 2 --seed-start 2000`; paste before/after for every gate
   touched and the totals line into the PR body. Commit `reports/BENCH.md` and `reports/bench.json`.
4. reviewer + qc on the PR. Fix and repeat until APPROVE and no regression.
5. Wait for CI green on GitHub, squash-merge, delete the branch, update PROGRESS.md (gates, what was
   tried, what is next) in the same or a follow-up commit on main.

**Stop rules**: three hypotheses in a row that do not move a gate → write the evidence in
QUESTIONS.md (what was tried, numbers, why the gate may be wrong) and switch workstream. Never edit a
protected file to get unstuck. When done: write `docs/HANDOFF.md` (gate table, how to run the demo
on a webcam and on a projector, known limits) and stop.

## Backlog (bench 2026-12-19, baseline system: 20 pass / 30 fail / 5 missing / 2 skip-machine / 8 pending hw)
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

**M4 sketch** (`livewall/sketch/extract`, baseline refuses everything: accuracy 0). Input is pen
strokes (D-016). Classify strokes into lines / circles / short dashes / other (fit and residuals,
merge split lines), then match the closed library by structure (what stands on what, which side the
ball is), measure angle and length on the fitted lines, refuse when any stroke is unexplained.

**M5 projector & app** (`projector.py`): calibration baseline assumes the projector fills the camera
(72 px error): project white/black frames to normalise the wall, then a checkerboard or Gray code,
fit the homography, resolve the corner order (budget 60 captures). Predictor baseline shows the last
position (18.4 cm lag at 3 m/s): extrapolate over the 60 ms motion-to-photon. `livewall/app.py` does
not exist: `run(source, headless, max_frames) -> {"frames", "out_frames", "frame_ms"}`, plus a
`python -m livewall app --webcam 0` command for the real demo (screen mode, keyboard to switch modes,
latency HUD).

**M5 study** (`study/runner.py` not implemented; `inject.DelayLine` picks the latest frame before the
target: p95 16.0 ms): implement `run_session`/`replay` (seeded interleaving, replay from logged
answers, byte-identical canonical JSON) and pick the captured frame nearest to the target time;
log the actual delay of every trial.

## Done means
Gate table in `reports/BENCH.md` shows PASS for every gate of the milestone, the unit tests are green,
and the commit message lists before/after numbers for the gates the round touched.
