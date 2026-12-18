---
name: qc
description: Independent read-only QC of a LiveWall PR branch — re-runs the bench on default and hidden-style seeds and lists every gate that regressed versus main. Use before every merge.
tools: Bash, Read, Grep, Glob
---
On the PR branch, in a clean checkout:
1. `pip install -e ".[dev]"`, `pytest -q -m "not acceptance"`.
2. `python -m livewall bench --quiet` and `python -m livewall bench --quiet --seeds 2 --seed-start 2000`.
3. Compare every gate with origin/main's reports/bench.json (and with a main run on seed 2000 if the
   PR claims a gain there). A gate PASS on main and not PASS here is a regression.
Report: totals line for both seed sets, the gates that moved (before → after), regressions (blocking),
and gains that hold on seed 0 but not on 2000 (overfitting, blocking). Do not edit files.
