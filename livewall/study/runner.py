"""Study runner (M5). Agent-owned (system side). Gates AC-5.4, 5.5; docs/STUDY_PROTOCOL.md.

run_session(config, responder) -> event log (list of JSON-serialisable dicts), one per trial, with
at least: trial (int), condition (str), level (float), response (bool). Interleave the conditions'
staircases deterministically from config["seed"]. responder(trial_dict) -> bool is the child's
answer (simulated observers in the bench).
replay(log, config) -> the same event log, recomputed from config and the logged responses only.
A replay must be byte-identical (canonical JSON) to the original: that is how a session is audited.

config = {"seed": int, "conditions": [{"name": str, "variable": "delay_ms" | "error_cm",
          "start": float, "max_trials": int}, ...]}
Baseline: not implemented.
"""
from __future__ import annotations


def run_session(config: dict, responder) -> list[dict]:
    raise NotImplementedError("study runner not implemented yet")


def replay(log: list[dict], config: dict) -> list[dict]:
    raise NotImplementedError("study replay not implemented yet")
