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

## Backlog — round 3 (owner QC 2026-12-22, D-022)
Round 2 is merged. Q-15…Q-18 are answered in D-022. In this order:

**E1 ring marker** (AC-5.12, 5.14 fail; 5.13, 5.15 pass and must stay): `ProjectorRenderer` draws a ring
that leaves the ball unlit (SPEC §4.2) instead of a disc on it. Then nothing has to be learnt or
looked at in the dark: remove what the ring makes unnecessary (dark looks; `learn_light` if the LOOP
gates and your own tests hold without it) instead of keeping both. Thrown balls with bounces are the
case where the ring does touch the ball: test it. Update the runbook's wording in a QUESTIONS entry.
**E2 position log** (needed for AC-6.4): `app --projector … --log-positions FILE.csv`: time, measured
wall position, predicted marker position, status. Numbers only, no pictures.
**E3 scale check on the wall** (needed for AC-6.6): `python -m livewall scale-check --calib room.json`:
the user clicks the corners of the A4 sheets in one camera picture; print the scale from
`scale.estimate_scale` with its interval next to the calibration's scale.
**A1 radius from the calibration**: give the tracker the ball's radius in camera pixels; aim at the
late first sighting (S2 12001: a resting ball unseen for 22 frames) and the half-hidden start (S3
4000–4038). No false lock may appear (AC-1.9, 1.13).
**B1** `OffPlaneEstimator`: bounded memory.

Not now: second ball-like objects, nets, photo input, pose model.

## Done means
Gate table in `reports/BENCH.md` shows PASS for every gate of the milestone, the unit tests are green,
and the commit message lists before/after numbers for the gates the round touched.
