"""Staircase run length and estimator (livewall/study/staircase.py; gates AC-3.5, 3.6, 3.8)."""
import math

import numpy as np
import pytest

from livewall.study.staircase import TARGET_P_1UP3DOWN, SimulatedObserver, Staircase, run_simulated


def _with_reversals(levels, **kw):
    s = Staircase(start=100.0, **kw)
    s.reversals = list(levels)
    return s


def test_run_stops_at_trial_budget():
    s = Staircase(start=100.0)
    obs = SimulatedObserver(alpha=40.0, seed=1)
    while not s.done:
        s.update(obs.respond(s.level))
    assert len(s.history) == s.max_trials == 80


def test_no_simulated_run_exceeds_budget():
    rng = np.random.default_rng(5)
    for _ in range(40):
        obs = SimulatedObserver(alpha=float(rng.uniform(40, 200)), beta=float(rng.uniform(1.8, 3.5)),
                                seed=int(rng.integers(1 << 30)))
        _, n = run_simulated(obs, start=obs.level_at(TARGET_P_1UP3DOWN) * 3.0, max_trials=60)
        assert n <= 60


def test_optional_reversal_stop():
    s = Staircase(start=100.0, max_reversals=4, max_trials=None)
    for c in [True, True, True, False] * 20:
        if s.done:
            break
        s.update(c)
    assert len(s.reversals) == 4 and s.done


def test_needs_a_stop_rule():
    with pytest.raises(ValueError):
        Staircase(start=1.0, max_trials=None, max_reversals=None)


def test_coarse_step_until_second_reversal_then_final_step():
    s = Staircase(start=100.0, step_factor=2.0, final_step_factor=1.25)
    for c in (True, True, True, False, True, True, True):  # down, up (rev 1), down (rev 2)
        s.update(c)
    assert s.level == pytest.approx(50.0) and len(s.reversals) == 2
    s.update(False)                                        # first final-step move (rev 3)
    assert s.level == pytest.approx(62.5)


def test_estimate_drops_coarse_reversals_and_keeps_even_count():
    s = _with_reversals([400.0, 1.0, 8.0, 2.0, 8.0])       # coarse: 400, 1; final: 8, 2, 8 -> odd
    assert s.used_reversals() == [2.0, 8.0]
    v, reason = s.estimate()
    assert v == pytest.approx(4.0) and "2 reversals" in reason
    assert s.threshold() == pytest.approx(4.0)


def test_estimate_none_without_two_final_step_reversals():
    s = _with_reversals([400.0, 1.0, 8.0])
    v, reason = s.estimate()
    assert v is None and "fewer than 2" in reason
    assert math.isnan(s.threshold())
    assert Staircase(start=1.0).estimate()[0] is None


def test_use_last_reversals_keeps_last_k():
    s = _with_reversals([1.0, 2.0, 4.0, 8.0], use_last_reversals=3)
    assert s.estimate()[0] == pytest.approx(4.0)


def test_simulated_runs_center_on_target_point():
    """Procedure sanity on observers unlike the bench draw: low bias, every run inside the budget."""
    rng = np.random.default_rng(11)
    errs = []
    for _ in range(150):
        obs = SimulatedObserver(alpha=float(rng.uniform(5, 500)), beta=float(rng.uniform(2.0, 3.0)),
                                seed=int(rng.integers(1 << 30)))
        truth = obs.level_at(TARGET_P_1UP3DOWN)
        est, n = run_simulated(obs, start=truth * float(rng.uniform(1.5, 4.0)))
        assert n <= 80 and np.isfinite(est)
        errs.append(np.log(est / truth))
    assert abs(np.median(errs)) < 0.05
    assert np.median(np.abs(errs)) < 0.15
