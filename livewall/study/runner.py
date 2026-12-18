"""Study runner (M5). Agent-owned (system side). Gates AC-5.4, 5.5; docs/STUDY_PROTOCOL.md.

run_session(config, responder) -> event log (list of JSON-serialisable dicts), one per trial.
replay(log, config) -> the same event log, recomputed from config and the logged answers only.
A replay is byte-identical (canonical JSON) to the original: that is how a session is audited.

config = {"seed": int, "conditions": [{"name": str, "variable": "delay_ms" | "error_cm",
          "start": float, "max_trials": int}, ...]}
Optional per-condition staircase keys (passed to `staircase.Staircase`): step_factor,
final_step_factor (> 1), lo, hi (0 < lo <= start <= hi). The rule itself is fixed at 1-up/3-down
(STUDY_PROTOCOL.md, Study A task 1), so n_down is not configurable. Any other key, a duplicate
name, an unknown variable or a non-positive start is refused (ValueError).

Procedure
- One 1-up/3-down `Staircase` per condition, started at `start`. A condition ends when its
  staircase says `done` or after `max_trials` trials, whichever comes first.
- Interleaving: trials run in blocks; each block presents every still-running condition once, in
  an order shuffled from (seed, block) by a SHA-256 counter (Fisher-Yates). No library RNG, no
  wall clock, no dict order: the schedule is the same on every machine and Python/NumPy version.
- responder(trial) is the presentation + the child's answer. It gets a copy of
  {trial, block, slot, condition, variable, condition_trial, level} and returns either
  * a bool (the 2AFC answer: True = correct), or
  * {"response": bool, "shown": {...}}: the answer plus what the presentation measured it
    actually showed. For a delay trial that is `inject.DelayLine.shown_stats()` (actual delay of
    every displayed frame, D-017): the camera and the display are not synchronised, so the delay
    a child saw differs from the requested level by up to half a frame, and the analysis uses
    the logged actual delay, or
  * None: the session stops here (child left); the log so far is returned.
- Every event: trial (0-based, whole session), block, slot (position in the block), condition,
  variable, condition_trial (0-based), level (requested, the staircase's level), response,
  shown (measurement dict, or None when the presentation reported none), shown_reason (None, or
  why `shown` is missing: then only the requested level is known), next_level (staircase level
  after the answer), reversals (count after the answer), stop (None, "staircase" or "max_trials"
  on the condition's last trial), session_done (True only on the last event of a session that
  ran to its end), config_sha256 (digest of the normalised config the session ran with).
- replay(log, config) re-runs the procedure feeding back, in order, each logged response and its
  `shown` measurement (recorded observations, copied verbatim). Everything else is recomputed.
  A log recorded with another config (config_sha256), a condition order that does not match the
  schedule the config produces, an unknown condition, a missing/non-bool response or events
  after the session's end are refused (ValueError). A truncated log (session stopped early)
  replays to the same prefix.
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers

import numpy as np

from livewall.study.staircase import Staircase

VARIABLES = {"delay_ms": "ms", "error_cm": "cm"}
_REQUIRED = ("name", "variable", "start", "max_trials")
_OPTIONAL = ("step_factor", "final_step_factor", "lo", "hi")
_TOP_KEYS = ("seed", "conditions")
_ANSWER_KEYS = ("response", "shown")
_NO_SHOWN = "not reported by the presentation: only the requested level is known"


# ---------- config ----------
def _number(x, what) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Real):
        raise ValueError(f"{what} must be a number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{what} must be finite, got {x!r}")
    return v


def _integer(x, what) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Integral):
        raise ValueError(f"{what} must be an integer, got {x!r}")
    return int(x)


def validate_config(config) -> dict:
    """Normalised copy of `config` (plain Python types), or ValueError saying what is wrong."""
    if not isinstance(config, dict):
        raise ValueError("config must be a dict")
    extra = sorted(map(str, set(config) - set(_TOP_KEYS)))
    if extra:
        raise ValueError(f"unknown config key(s): {extra}")
    if "seed" not in config:
        raise ValueError("config needs 'seed'")
    seed = _integer(config["seed"], "seed")
    conds = config.get("conditions")
    if not isinstance(conds, (list, tuple)) or not conds:
        raise ValueError("config needs a non-empty list 'conditions'")
    out, names = [], set()
    for k, c in enumerate(conds):
        if not isinstance(c, dict):
            raise ValueError(f"condition {k} must be a dict")
        missing = [key for key in _REQUIRED if key not in c]
        if missing:
            raise ValueError(f"condition {k} misses {missing}")
        extra = sorted(map(str, set(c) - set(_REQUIRED) - set(_OPTIONAL)))
        if extra:
            raise ValueError(f"condition {k}: unknown key(s) {extra}")
        name = c["name"]
        if not isinstance(name, str) or not name:
            raise ValueError(f"condition {k}: name must be a non-empty string")
        if name in names:
            raise ValueError(f"duplicate condition name {name!r}")
        names.add(name)
        if not isinstance(c["variable"], str) or c["variable"] not in VARIABLES:
            raise ValueError(f"condition {name!r}: unknown variable {c['variable']!r} "
                             f"(known: {sorted(VARIABLES)})")
        start = _number(c["start"], f"condition {name!r}: start")
        if start <= 0:
            raise ValueError(f"condition {name!r}: start must be > 0 (multiplicative staircase)")
        max_trials = _integer(c["max_trials"], f"condition {name!r}: max_trials")
        if max_trials < 1:
            raise ValueError(f"condition {name!r}: max_trials must be >= 1")
        stair = {}
        for key in ("step_factor", "final_step_factor"):
            if key in c:
                stair[key] = _number(c[key], f"condition {name!r}: {key}")
                if stair[key] <= 1:
                    raise ValueError(f"condition {name!r}: {key} must be > 1")
        for key in ("lo", "hi"):
            if key in c:
                stair[key] = _number(c[key], f"condition {name!r}: {key}")
        lo, hi = stair.get("lo"), stair.get("hi")
        if lo is not None and lo <= 0:
            raise ValueError(f"condition {name!r}: lo must be > 0")
        if (lo is not None and start < lo) or (hi is not None and start > hi):
            raise ValueError(f"condition {name!r}: start must lie in [lo, hi]")
        out.append({"name": name, "variable": c["variable"], "start": start,
                    "max_trials": max_trials, "stair": stair})
    return {"seed": seed, "conditions": out}


def _digest(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def config_digest(config) -> str:
    """SHA-256 of the normalised config (canonical JSON): which session a log belongs to."""
    return _digest(validate_config(config))


# ---------- deterministic interleaving ----------
def _uniform(seed: int, block: int, i: int) -> float:
    """U[0, 1) from (seed, block, i): SHA-256 counter, identical on every platform."""
    h = hashlib.sha256(f"livewall.study.interleave|{seed}|{block}|{i}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def block_order(names: list, seed: int, block: int) -> list:
    """`names` (in config order) shuffled for one block (Fisher-Yates driven by `_uniform`)."""
    out = list(names)
    for i in range(len(out) - 1, 0, -1):
        j = min(int(_uniform(seed, block, i) * (i + 1)), i)
        out[i], out[j] = out[j], out[i]
    return out


# ---------- answers ----------
def _jsonable(x, what):
    """Plain-JSON copy of a measurement (dict/list/str/bool/int/finite float/None) or ValueError."""
    if x is None or isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, numbers.Integral):
        return int(x)
    if isinstance(x, numbers.Real):
        v = float(x)
        if not math.isfinite(v):
            raise ValueError(f"{what}: non-finite number {x!r} (use None + a reason)")
        return v
    if isinstance(x, dict):
        if not all(isinstance(k, str) for k in x):
            raise ValueError(f"{what}: keys must be strings")
        return {k: _jsonable(x[k], f"{what}.{k}") for k in sorted(x)}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v, f"{what}[{i}]") for i, v in enumerate(x)]
    raise ValueError(f"{what}: not JSON-serialisable ({type(x).__name__})")


def _parse_answer(ans, where: str):
    """(response, shown) from a responder answer; None = stop the session."""
    if ans is None:
        return None
    if isinstance(ans, (bool, np.bool_)):
        return bool(ans), None
    if isinstance(ans, dict):
        extra = sorted(map(str, set(ans) - set(_ANSWER_KEYS)))
        if extra:
            raise ValueError(f"{where}: unknown answer key(s) {extra}")
        if not isinstance(ans.get("response"), (bool, np.bool_)):
            raise ValueError(f"{where}: answer needs a bool 'response'")
        shown = ans.get("shown")
        if shown is not None and not isinstance(shown, dict):
            raise ValueError(f"{where}: 'shown' must be a dict or None")
        return bool(ans["response"]), _jsonable(shown, f"{where}.shown")
    raise ValueError(f"{where}: responder must return a bool, a dict or None, got {type(ans).__name__}")


# ---------- the procedure ----------
def _run(cfg: dict, answer) -> list[dict]:
    """Run the session on a normalised config; answer(trial_info) -> (response, shown) or None."""
    seed = cfg["seed"]
    digest = _digest(cfg)
    conds = {c["name"]: c for c in cfg["conditions"]}
    stairs = {n: Staircase(start=c["start"], **c["stair"]) for n, c in conds.items()}
    count = {n: 0 for n in conds}
    running = [c["name"] for c in cfg["conditions"]]
    log: list[dict] = []
    block = 0
    while running:
        for slot, name in enumerate(block_order(running, seed, block)):
            c, st = conds[name], stairs[name]
            info = {"trial": len(log), "block": block, "slot": slot, "condition": name,
                    "variable": c["variable"], "condition_trial": count[name], "level": float(st.level)}
            got = answer(dict(info))
            if got is None:
                return log
            response, shown = got
            st.update(response)
            count[name] += 1
            stop = ("max_trials" if count[name] >= c["max_trials"] else
                    "staircase" if st.done else None)
            log.append(info | {"response": response, "shown": shown,
                               "shown_reason": None if shown is not None else _NO_SHOWN,
                               "next_level": float(st.level), "reversals": len(st.reversals),
                               "stop": stop, "session_done": False, "config_sha256": digest})
        running = [n for n in running if count[n] < conds[n]["max_trials"] and not stairs[n].done]
        block += 1
    if log:
        log[-1]["session_done"] = True
    return log


def run_session(config: dict, responder) -> list[dict]:
    """Run one session (see module docstring); returns the event log."""
    cfg = validate_config(config)
    return _run(cfg, lambda info: _parse_answer(responder(info), f"trial {info['trial']}"))


def replay(log: list[dict], config: dict) -> list[dict]:
    """Recompute the event log from `config` and the logged answers (see module docstring)."""
    cfg = validate_config(config)
    if not isinstance(log, (list, tuple)):
        raise ValueError("log must be a list of events")
    names = {c["name"] for c in cfg["conditions"]}
    digest = _digest(cfg)
    for k, e in enumerate(log):
        if not isinstance(e, dict):
            raise ValueError(f"event {k} is not a dict")
        if e.get("config_sha256") != digest:
            raise ValueError(f"event {k} was recorded with another config "
                             f"(config_sha256 {e.get('config_sha256')!r}, this config {digest})")
        if not isinstance(e.get("condition"), str) or e["condition"] not in names:
            raise ValueError(f"event {k}: unknown condition {e.get('condition')!r}")
        if not isinstance(e.get("response"), (bool, np.bool_)):
            raise ValueError(f"event {k}: response must be a bool")
    pos = [0]

    def answer(info):
        k = pos[0]
        if k >= len(log):
            return None
        e = log[k]
        if e["condition"] != info["condition"]:
            raise ValueError(f"event {k}: log has condition {e['condition']!r} but the config schedules "
                             f"{info['condition']!r}: log and config do not match")
        pos[0] += 1
        return _parse_answer({"response": e["response"], "shown": e.get("shown")}, f"event {k}")

    out = _run(cfg, answer)
    if pos[0] < len(log):
        raise ValueError(f"log has {len(log)} events but the session ends after {pos[0]}")
    return out
