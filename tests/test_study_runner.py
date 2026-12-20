"""Study runner (AC-5.4): seeded interleaving, replay from the logged answers, refusals."""
import hashlib
import json

import numpy as np
import pytest

from livewall.inject import DelayLine
from livewall.study import runner
from livewall.study.runner import block_order, config_digest, replay, run_session, validate_config
from livewall.study.staircase import SimulatedObserver, Staircase

NEED = {"trial", "condition", "level", "response"}


def canon(log):
    return hashlib.sha256(json.dumps(log, sort_keys=True, default=float).encode()).hexdigest()


def bench_cfg(seed=0, max_trials=40):
    return {"seed": seed, "conditions": [
        {"name": "delay", "variable": "delay_ms", "start": 250.0, "max_trials": max_trials},
        {"name": "error", "variable": "error_cm", "start": 10.0, "max_trials": max_trials}]}


def observers(cfg, seed):
    alpha = {"delay_ms": 90.0, "error_cm": 3.0}
    obs = {c["name"]: SimulatedObserver(alpha=alpha[c["variable"]], seed=abs(seed) + 7 * k)
           for k, c in enumerate(cfg["conditions"])}
    return lambda trial: obs[trial["condition"]].respond(trial["level"])


def roundtrip(log):
    return json.loads(json.dumps(log, default=float))


@pytest.mark.parametrize("seed", [0, 1, 2, 17, 2000000, -5])
def test_bench_style_session_replays_byte_identical(seed):
    cfg = bench_cfg(seed)
    a = run_session(cfg, observers(cfg, seed))
    b = run_session(cfg, observers(cfg, seed))
    c = replay(roundtrip(a), cfg)
    assert a and all(NEED <= set(e) for e in a)
    counts = {cd["name"]: sum(e["condition"] == cd["name"] for e in a) for cd in cfg["conditions"]}
    assert min(counts.values()) >= 20
    assert canon(a) == canon(b) == canon(c)
    assert json.dumps(a, sort_keys=True) == json.dumps(c, sort_keys=True)


def test_many_seeds_and_condition_sets_replay():
    sets = [
        bench_cfg()["conditions"],
        [{"name": "d_slow", "variable": "delay_ms", "start": 300.0, "max_trials": 25},
         {"name": "d_fast", "variable": "delay_ms", "start": 120.0, "max_trials": 60},
         {"name": "e", "variable": "error_cm", "start": 8.0, "max_trials": 33,
          "step_factor": 2.0, "final_step_factor": 1.25, "lo": 0.5, "hi": 16.0}],
        [{"name": "only", "variable": "error_cm", "start": 4.0, "max_trials": 1}],
    ]
    for conds in sets:
        for seed in range(30):
            cfg = {"seed": seed, "conditions": conds}
            a = run_session(cfg, observers(cfg, seed))
            assert canon(replay(roundtrip(a), cfg)) == canon(a)
            for cd in conds:
                n = sum(e["condition"] == cd["name"] for e in a)
                assert 1 <= n <= cd["max_trials"]


def test_levels_follow_one_staircase_per_condition():
    cfg = bench_cfg(3)
    log = run_session(cfg, observers(cfg, 3))
    for cd in cfg["conditions"]:
        st = Staircase(start=cd["start"])
        ev = [e for e in log if e["condition"] == cd["name"]]
        assert [e["condition_trial"] for e in ev] == list(range(len(ev)))
        for e in ev:
            assert e["level"] == st.level and e["variable"] == cd["variable"]
            st.update(e["response"])
            assert e["next_level"] == st.level and e["reversals"] == len(st.reversals)
        assert ev[-1]["stop"] in ("max_trials", "staircase")
        assert all(e["stop"] is None for e in ev[:-1])
    assert [e["trial"] for e in log] == list(range(len(log)))
    assert [e["session_done"] for e in log] == [False] * (len(log) - 1) + [True]


def test_interleaving_is_blocked_and_seeded():
    cfg = bench_cfg(5)
    log = run_session(cfg, observers(cfg, 5))
    by_block = {}
    for e in log:
        by_block.setdefault(e["block"], []).append(e)
    for b, ev in by_block.items():
        names = [e["condition"] for e in ev]
        assert len(names) == len(set(names))                  # each running condition once
        assert [e["slot"] for e in ev] == list(range(len(ev)))
        assert names == block_order(sorted(names, key=["delay", "error"].index), 5, b)
    orders = {tuple(e["condition"] for e in run_session(bench_cfg(s), lambda t: True)) for s in range(6)}
    assert len(orders) > 1                                     # the seed changes the order


def test_block_order_is_a_fair_deterministic_permutation():
    names = ["a", "b", "c"]
    firsts = {n: 0 for n in names}
    for b in range(3000):
        o = block_order(names, 11, b)
        assert sorted(o) == names and o == block_order(names, 11, b)
        firsts[o[0]] += 1
    assert all(abs(v / 3000 - 1 / 3) < 0.04 for v in firsts.values())
    assert block_order(["x"], 0, 0) == ["x"]


def test_actual_delay_is_logged_and_replayed():
    """A presentation that applies the delay with DelayLine logs what the child really saw."""
    cfg = bench_cfg(1, max_trials=20)
    obs = observers(cfg, 1)
    rng = np.random.default_rng(9)

    def present(trial):
        shown = None
        if trial["variable"] == "delay_ms":
            dl = DelayLine(trial["level"] / 1000)
            cam = np.arange(0, 2.0, 1 / 60) + rng.normal(0, 0.0004, 120)
            disp = rng.uniform(0, 1 / 60) + np.arange(0, 2.0, 1 / 59.94)
            ev = sorted([(t, 0) for t in cam] + [(t, 1) for t in disp])
            for t, kind in ev:
                dl.push(float(t), None) if kind == 0 else dl.read(float(t))
            shown = dl.shown_stats()
        return {"response": obs(trial), "shown": shown}

    a = run_session(cfg, present)
    for e in a:
        if e["variable"] == "delay_ms":
            s = e["shown"]
            assert s["requested_ms"] == pytest.approx(e["level"]) and s["n_frames"] > 0
            assert abs(s["mean_ms"] - e["level"]) <= 500 / 60 + 2.0
            assert s["max_abs_err_ms"] <= 500 / 60 + 2.0 and s["min_ms"] <= s["mean_ms"] <= s["max_ms"]
        else:
            assert e["shown"] is None
    assert canon(replay(roundtrip(a), cfg)) == canon(a)


def test_stopped_session_replays_to_the_same_prefix():
    cfg = bench_cfg(2)
    obs = observers(cfg, 2)
    a = run_session(cfg, lambda t: None if t["trial"] == 17 else obs(t))
    assert len(a) == 17 and not any(e["session_done"] for e in a)
    assert canon(replay(roundtrip(a), cfg)) == canon(a)
    assert run_session(cfg, lambda t: None) == []


def test_replay_exposes_a_tampered_log():
    cfg = bench_cfg(4)
    a = run_session(cfg, observers(cfg, 4))
    t = roundtrip(a)
    t[10]["level"] = t[10]["level"] * 0.5
    assert canon(replay(t, cfg)) != canon(t)
    t = roundtrip(a)
    t[10]["response"] = not t[10]["response"]
    assert canon(replay(t, cfg)) != canon(t)


def test_responder_gets_a_copy():
    cfg = bench_cfg(0, max_trials=5)

    def meddle(trial):
        trial["level"] = -1.0
        trial["condition"] = "nope"
        return True

    log = run_session(cfg, meddle)
    assert all(e["level"] > 0 and e["condition"] in ("delay", "error") for e in log)


def test_numpy_types_in_config_and_answers():
    cfg = {"seed": np.int64(3), "conditions": [
        {"name": "d", "variable": "delay_ms", "start": np.float64(200.0), "max_trials": np.int32(20)}]}
    a = run_session(cfg, lambda t: {"response": np.bool_(True), "shown": {"n": np.int64(2), "m": np.float32(1.5)}})
    assert type(a[0]["response"]) is bool and a[0]["shown"] == {"m": 1.5, "n": 2}
    assert json.dumps(a) and canon(replay(roundtrip(a), cfg)) == canon(a)


# ---------- refusals ----------
@pytest.mark.parametrize("bad", [
    None, [], {"conditions": bench_cfg()["conditions"]}, {"seed": True, "conditions": bench_cfg()["conditions"]},
    {"seed": 1.5, "conditions": bench_cfg()["conditions"]}, {"seed": 0, "conditions": []},
    {"seed": 0, "conditions": bench_cfg()["conditions"], "extra": 1},
    {"seed": 0, "conditions": [{"name": "x", "variable": "speed", "start": 1.0, "max_trials": 5}]},
    {"seed": 0, "conditions": [{"name": "x", "variable": "delay_ms", "start": 0.0, "max_trials": 5}]},
    {"seed": 0, "conditions": [{"name": "x", "variable": "delay_ms", "start": float("nan"), "max_trials": 5}]},
    {"seed": 0, "conditions": [{"name": "x", "variable": "delay_ms", "start": 9.0, "max_trials": 0}]},
    {"seed": 0, "conditions": [{"name": "x", "variable": "delay_ms", "start": 9.0, "max_trials": 5.0}]},
    {"seed": 0, "conditions": [{"name": "x", "variable": "delay_ms", "start": 9.0}]},
    {"seed": 0, "conditions": [{"name": "", "variable": "delay_ms", "start": 9.0, "max_trials": 5}]},
    {"seed": 0, "conditions": [{"name": "x", "variable": "delay_ms", "start": 9.0, "max_trials": 5, "typo": 1}]},
    {"seed": 0, "conditions": [{"name": "x", "variable": "delay_ms", "start": 9.0, "max_trials": 5,
                                "step_factor": 1.0}]},
    {"seed": 0, "conditions": [{"name": "x", "variable": "delay_ms", "start": 9.0, "max_trials": 5,
                                "n_down": 2}]},                    # 1-up/3-down is fixed by the protocol
    {"seed": 0, "conditions": [{"name": "x", "variable": "delay_ms", "start": 9.0, "max_trials": 5,
                                "lo": 10.0}]},
    {"seed": 0, "conditions": [{"name": "x", "variable": "delay_ms", "start": 9.0, "max_trials": 5,
                                "lo": 0.0}]},
    {"seed": 0, "conditions": [{"name": "x", "variable": "delay_ms", "start": 9.0, "max_trials": 5},
                               {"name": "x", "variable": "error_cm", "start": 9.0, "max_trials": 5}]},
    {"seed": 0, "conditions": ["x"]},
])
def test_bad_config_is_refused(bad):
    with pytest.raises(ValueError):
        validate_config(bad)
    with pytest.raises(ValueError):
        run_session(bad, lambda t: True)


@pytest.mark.parametrize("answer", [1, "yes", 0.0, {"shown": {}}, {"response": 1},
                                    {"response": True, "extra": 1}, {"response": True, "shown": [1]},
                                    {"response": True, "shown": {"x": float("nan")}},
                                    {"response": True, "shown": {1: 2.0}},
                                    {"response": True, "shown": {"x": object()}}])
def test_bad_answer_is_refused(answer):
    with pytest.raises(ValueError):
        run_session(bench_cfg(), lambda t: answer)


def test_replay_refusals():
    cfg = bench_cfg(6)
    a = roundtrip(run_session(cfg, observers(cfg, 6)))
    with pytest.raises(ValueError):
        replay("not a log", cfg)
    with pytest.raises(ValueError):
        replay(a[:3] + [{**a[3], "condition": "unknown"}] + a[4:], cfg)          # unknown condition
    with pytest.raises(ValueError):
        replay(a[:3] + [{k: v for k, v in a[3].items() if k != "response"}] + a[4:], cfg)
    with pytest.raises(ValueError):
        replay(a[:3] + [{**a[3], "response": 1}] + a[4:], cfg)                  # not a bool
    with pytest.raises(ValueError):
        replay(a + [dict(a[-1])], cfg)                                           # after the end
    swapped = [dict(e) for e in a]
    i = next(k for k in range(len(a) - 1) if a[k]["condition"] != a[k + 1]["condition"])
    swapped[i], swapped[i + 1] = swapped[i + 1], swapped[i]
    with pytest.raises(ValueError):
        replay(swapped, cfg)                                                     # order != schedule
    other = {**cfg, "seed": 7}                                                   # wrong session config
    assert [e["condition"] for e in run_session(other, observers(other, 6))] != [e["condition"] for e in a]
    with pytest.raises(ValueError):
        replay(a, other)
    with pytest.raises(ValueError):
        replay([1, 2], cfg)


def test_log_carries_the_config_digest_and_replay_refuses_another_config():
    cfg = {"seed": 0, "conditions": [{"name": "a", "variable": "delay_ms", "start": 100.0, "max_trials": 3}]}
    log = roundtrip(run_session(cfg, lambda t: True))
    assert all(e["config_sha256"] == config_digest(cfg) for e in log)
    # same normalised config written differently -> same digest
    assert config_digest({"seed": 0, "conditions": [{"max_trials": 3, "start": 100, "variable": "delay_ms",
                                                     "name": "a"}]}) == config_digest(cfg)
    for other in ({**cfg, "seed": 5},                       # one condition: same schedule, other seed
                  {"seed": 0, "conditions": [{**cfg["conditions"][0], "start": 120.0}]}):
        assert config_digest(other) != config_digest(cfg)
        with pytest.raises(ValueError, match="another config"):
            replay(log, other)
    with pytest.raises(ValueError):
        replay([{k: v for k, v in log[0].items() if k != "config_sha256"}], cfg)


def test_unhashable_condition_in_log_is_a_value_error():
    cfg = bench_cfg(0, max_trials=3)
    log = roundtrip(run_session(cfg, lambda t: True))
    for bad in (["delay"], {"x": 1}, None, 3):
        with pytest.raises(ValueError, match="unknown condition"):
            replay([{**log[0], "condition": bad}] + log[1:], cfg)


def test_missing_actual_stimulus_is_logged_with_a_reason():
    cfg = bench_cfg(0, max_trials=3)
    log = run_session(cfg, lambda t: True)
    assert all(e["shown"] is None and "requested level" in e["shown_reason"] for e in log)
    log = run_session(cfg, lambda t: {"response": True, "shown": {"mean_ms": 1.0}})
    assert all(e["shown"] == {"mean_ms": 1.0} and e["shown_reason"] is None for e in log)


def test_module_never_uses_wall_clock_or_unseeded_rng():
    src = open(runner.__file__).read()
    for bad in ("time.", "datetime", "random.", "default_rng", "uuid"):
        assert bad not in src
