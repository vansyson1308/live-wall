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

## Backlog — round 2 (owner QC 2026-12-20, D-020/D-021)
Round 1 (PRs #1–#14) is merged. Referee questions Q-1…Q-14 are answered in D-020; the three tests
that pinned live modules now use frozen controls, so the blocked gates are open. Open gates:

**E projector & app (priority: the owner connects a projector after this round)**
- AC-5.3 (18.4 cm): `projector.Predictor` = last value. Causal prediction over the 60 ms
  motion-to-photon (the round-1 lead prepared a quadratic predictor: 2.71 cm).
- AC-5.8/5.9 (missing): `app.ProjectorRenderer` (SPEC §4.2 contract): tracker → wall metres →
  predictor → `proj_from_world` → pure-green marker on a black 720×1280 frame; also feed what was drawn
  back as the tracker's `proj_mask`.
- AC-5.10/5.11 (missing): `app.G2GResponder` (latency-test mode).
- CLI, not gated but required by docs/HARDWARE_RUNBOOK.md: `python -m livewall calibrate`,
  `app --projector room.json --display K`, `app --g2g`, and `python -m livewall g2g --video`. Fullscreen
  output on a chosen display; calibrate() wired to a real capture (show pattern, wait ≥ 2 camera
  frames, return frame); refuse a bad fit with a reason. Unit-test them with fakes (no hardware).

**C instrument**
- AC-3.9 (0.49): the barcode strip reads mirrored/rotated as another code. Make it orientation-proof
  (e.g. asymmetric guards or fixed sentinel payload bits) without breaking AC-3.4/3.7.
- AC-3.10–3.12 (missing): `latency/video.py: analyze_video` for 240 fps phone videos; the LED rises
  within one frame, so use the partly lit first frame; the wall response rises over ~2 frames.

**B kinematics & geometry**
- AC-2.16–2.18 (O12 pos 48 cm, g 34%, speed 28%): depth from the known ball radius in
  `depth.OffPlaneEstimator` (feasibility reference: 3.8 cm / 9.1% / 8.7%), keep O3 exact (AC-2.20/2.23).

**A tracking (robustness, no gate moves)**: do not learn the ball's size from a partial first view
(S3 9040); in-gate `born` rule for a second ball-like object; `_refit` cost on S4 frames.

## Done means
Gate table in `reports/BENCH.md` shows PASS for every gate of the milestone, the unit tests are green,
and the commit message lists before/after numbers for the gates the round touched.
