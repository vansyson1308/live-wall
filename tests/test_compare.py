"""The parts of `python -m livewall compare` that need no film (livewall/compare): which frames, the marks, late rows, the time
offset, the median. The paths in here are formulas; the log made from them is late by a known time and off by a known
vector, so the right answer is never taken from the code that is tested. All numbers are synthetic."""
import json
import re

import numpy as np
import pytest

from livewall import poslog
from livewall.compare import align, clicks, marks, rows, score, selection
from livewall.geometry import apply_h
from livewall.hardware import Refused

RECT = [[0, 0], [3, 0], [3, 1.5], [0, 1.5]]
PX = np.array([[190, 600], [1100, 590], [1090, 130], [200, 140]], float)


# ---------------------------------------------------------------- which frames
def test_the_frames_are_the_middles_of_200_equal_parts_of_what_is_visible():
    first, reserve = selection.choose([[1000, 1999], [5000, 5999]])
    assert first == [1005 + 10 * k for k in range(100)] + [5005 + 10 * k for k in range(100)]
    assert reserve[:7] == [5000, 1500, 5500, 1250, 5250, 1750, 5750]        # halves, quarters, eighths
    assert len(reserve) == selection.MAX_REPLACED and len({*first, *reserve}) == 250
    assert selection.choose([[5000, 5999], [1500, 1999], [1000, 1700]]) == (first, reserve)      # parts that overlap, in any order


@pytest.mark.parametrize("n", [200, 201, 249, 250, 251, 399, 14400])
def test_the_chosen_frames_are_different_ones_and_all_visible(n):
    first, reserve = selection.choose([[7, 6 + n]])
    assert len(first) == 200 == len(set(first)) and first == sorted(first)
    assert len(reserve) == min(n - 200, 50) and not {*first} & {*reserve} and 7 <= min(first + reserve) <= max(first + reserve) < 7 + n
    assert np.ptp(np.diff(first)) <= 1                                      # evenly spread


def test_199_visible_frames_are_not_enough():
    with pytest.raises(Refused, match="insufficient coverage: the ball is visible in 199 frames, 200"):
        selection.choose([[0, 98], [100, 199]])


def test_a_frame_that_cannot_be_used_gives_way_to_the_reserve_in_its_order():
    first, reserve = selection.choose([[0, 999]])
    assert selection.asked(first, reserve, {}) == first
    out = {first[3]: "why", first[90]: "why", reserve[1]: "why"}
    want = [f for f in first if f not in out] + [reserve[0], reserve[2]]
    assert selection.asked(first, reserve, out) == want
    assert selection.asked(first, reserve, dict(reversed(out.items()))) == want                  # whatever came first
    assert len(selection.asked(first, reserve, first[:50])) == 200
    with pytest.raises(Refused, match="insufficient coverage: 51 of the chosen frames"):
        selection.asked(first, reserve, first[:51])


# ---------------------------------------------------------------- the marks
def test_film_pixels_become_metres_of_the_marks():
    H = marks.film_to_wall(PX, RECT)
    assert np.allclose(marks.to_wall(H, PX), RECT, atol=1e-9)
    back = np.linalg.inv(H)
    places = np.array([[1.5, 0.75], [0.2, 1.4], [3.2, -0.1]])
    assert np.allclose(marks.to_wall(H, apply_h(back, places)), places, atol=1e-9)
    assert marks.moved_cm(H, PX, RECT) < 1e-6
    assert marks.moved_cm(H, PX + [3, 0], RECT) == pytest.approx(300 * 3 / 910, rel=0.05)
    assert 0.3 < marks.click_effect_cm(PX, np.array(RECT, float)) < 0.6


@pytest.mark.parametrize("px, why", [
    (PX[[1, 2, 3, 0]], "another order"), (PX[::-1], "mirrored"), (PX[[0, 2, 1, 3]], "crossed"), (PX[[0, 0, 2, 3]], "same mark"),
    (PX * [np.nan, 1], "four marks are needed"), (PX[:3], "four marks are needed"), (PX / 9, "too close"), (PX / 4, "off by one pixel"),
    (np.array([[190, 600], [1100, 590], [640, 345], [200, 140]], float), "off by one pixel")])
def test_marks_that_cannot_be_right_are_refused(px, why):
    with pytest.raises(Refused, match=why):
        marks.film_to_wall(px, RECT)


def test_a_click_above_the_horizon_is_refused():
    H = marks.film_to_wall([[200, 1400], [2360, 1400], [1720, 600], [840, 600]], RECT)              # steep: the horizon is at v = 50
    assert marks.to_wall(H, [[1280, 60]]).shape == (1, 2)
    with pytest.raises(Refused, match="outside of what the wall"):
        marks.to_wall(H, [[1280, 800], [1280, 40]])


@pytest.mark.parametrize("bad", [None, [[0, 0], [3, 0], [3, 1.5]], [[0, 0]] * 4, RECT[::-1], [[0, 0], [3, 0], [3, 1.5], [0, None]], "abc"])
def test_a_calibration_without_usable_marks_is_refused(bad):
    with pytest.raises(ValueError, match="marks"):
        marks.check_marks_m(bad)


# ---------------------------------------------------------------- the log's rows
def log(t, xy, wait=None):
    """PositionRows with one second of a busy computer: the row 3 has a wait of 0.2 ms, the others 8 ms or `wait`."""
    n = len(t)
    w = np.full(n, 8.0) if wait is None else np.array(wait, float)
    if wait is None:
        w[0], w[3] = np.nan, 0.2
    xy = np.array(xy, float).reshape(n, 2)
    status = tuple("ball" if np.isfinite(x) else "no ball" for x in xy[:, 0])
    none = np.full(n, np.nan)
    return poslog.PositionRows(np.array(t, float), w, status, xy, none, np.c_[none, none], ("",) * n, 60.0, "given", ("room.json",) * n)


def test_late_rows_are_those_without_a_wait_or_below_half_of_the_median():
    p = rows.path_of(log(np.arange(8) / 60, np.zeros((8, 2)), [np.nan, 8, 8, 0.2, 3.9, 4.0, 9, 30]))
    assert p.late.tolist() == [True, False, False, True, True, False, False, False]
    assert p.median_wait_ms == 8 and p.least_wait_ms == 0.2


@pytest.mark.parametrize("wait, why", [([np.nan, 8, 8, 2.0, 8, 8], "not below a quarter of the median"), ([np.nan] * 6, "no waiting times")])
def test_a_log_whose_late_rows_cannot_be_told_is_refused(wait, why):
    with pytest.raises(Refused, match=why):
        rows.path_of(log(np.arange(6) / 60, np.zeros((6, 2)), wait))
    assert rows.path_of(log(np.arange(6) / 60, np.zeros((6, 2)), [np.nan, 8, 8, 1.9, 8, 8])).late.sum() == 2


def test_a_camera_too_slow_for_the_25_ms_is_told():
    with pytest.raises(Refused, match="every 33 ms only"):
        rows.path_of(log(np.arange(9) / 30, np.zeros((9, 2))))


def test_neighbours_are_those_of_the_original_log():
    """Row 3 is late and rows 5, 6 have no position. A click beside row 3 is not used, whichever side: had the row been
    dropped first, rows 2 and 4 would be neighbours, 20 ms apart, and the click between them would look like any other."""
    t = np.arange(10) * 0.010
    xy = np.c_[np.arange(10.0), np.zeros(10)]
    xy[5:7] = np.nan
    p = rows.path_of(log(t, xy))
    at = [-0.001, 0.0, 0.005, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.055, 0.065, 0.070, 0.072, 0.090, 0.0901]
    state, found, pair = rows.look_up(p, np.array(at))
    L, M, X, O = rows.LATE, rows.MEASURED, rows.LOST, rows.OUTSIDE
    assert state.tolist() == [O, L, L, M, M, L, L, L, M, X, X, X, M, M, M, O]
    assert pair[[3, 4, 9]].tolist() == [[1, 2], [2, 2], [4, 5]] and pair[[0, 15]].tolist() == [[-1, -1]] * 2
    assert np.allclose(found[[3, 4, 13], 0], [1.5, 2, 7.2]) and np.isnan(found[state != M]).all()


def test_exactly_25_ms_are_bridged_and_no_more():
    t = np.round(np.r_[np.arange(5) * 0.0167, 0.0668 + 0.025, 0.0668 + 0.025 + 0.0251], 4)
    p = rows.path_of(log(t, np.c_[t, t]))
    state, found, _ = rows.look_up(p, np.array([0.08, 0.1]))
    assert state.tolist() == [rows.MEASURED, rows.GAP] and found[0, 0] == pytest.approx(0.08)


# ---------------------------------------------------------------- the median
def test_a_lost_ball_never_makes_the_median_better():
    n = 200
    t = np.arange(400) / 60
    clicks_t, xy = np.linspace(1, 5, n), np.zeros((n, 2))
    where = np.zeros((400, 2)) + [0.01, 0]
    whole = rows.path_of(log(t, where))
    e = score.errors(whole, clicks_t, xy, 0.0)
    assert score.median(e.distance) == pytest.approx(0.01) and e.used.all()
    lost = where.copy()
    lost[(t > 1) & (t < 3.5)] = np.nan
    e = score.errors(rows.path_of(log(t, lost)), clicks_t, xy, 0.0)
    assert (e.state == rows.LOST).sum() > 100 and np.isinf(score.median(e.distance))
    assert score.median(e.distance[np.isfinite(e.distance)]) == pytest.approx(0.01)


def test_the_median_counts_the_infinite_ones():
    near, far = [0.01] * 100, [np.inf] * 100
    assert score.median(np.array(near + far)) == np.inf                     # exactly half: between 0.01 and infinite
    assert score.median(np.array(near + far[:99])) == 0.01
    assert score.median(np.array(near[:99] + far)) == np.inf
    assert score.median(np.array([0.01, 0.03, np.nan, 0.05, np.inf])) == pytest.approx(0.04)     # NaN: not used
    assert np.isnan(score.median(np.array([np.nan])))


# ---------------------------------------------------------------- the time offset
FILM = np.arange(100, 700, 3) / 240                                          # the owner's fixture, word for word
WEBCAM = np.arange(0, 4, 1 / 60)


def path(f, late=0.073, off=(0.030, 0.0), t=WEBCAM):
    """The log of a system that is `late` s late and `off` m off, for a ball at f(t) metres (x, or x and y)."""
    x = np.asarray(f(t - late), float)
    xy = np.c_[x, 0 * t] if x.ndim == 1 else x
    return rows.Path(t, xy + off, np.zeros(len(t), bool))


def plane(f, t):
    x = np.asarray(f(t), float)
    return np.c_[x, 0 * t] if x.ndim == 1 else x


def even(t):
    return t


def turns(t):
    return 0.6 * np.sin(4 * t) + 0.09 * t ** 2


def test_an_even_roll_one_way_is_refused_although_a_perfect_offset_exists():
    p, xy = path(even), plane(even, FILM)
    tries = np.arange(-0.150, 0.1501, 0.0005)
    small = [np.abs(np.interp(FILM + d, WEBCAM, p.xy[:, 0]) - xy[:, 0]).mean() for d in tries]
    assert tries[np.argmin(small)] == pytest.approx(0.043) and min(small) < 1e-9      # the trap: 3 cm of error are gone
    for fit in (align.find(FILM, xy, p, -0.150, 0.150), align.find(FILM, xy, p)):
        assert "one way at an even speed" in fit.problem and fit.problem.startswith("A throw or a roll alone is often") and fit.medians is None


def test_a_ball_that_turns_back_gives_the_offset_and_keeps_the_3_cm():
    for low, high in ((-0.150, 0.150), (None, None)):
        fit = align.find(FILM, plane(turns, FILM), path(turns), low, high)
        assert fit.problem is None and fit.offset == pytest.approx(0.073, abs=2e-4)
        raw = score.median(score.errors(path(turns), FILM, plane(turns, FILM), fit.offset).distance)
        assert 100 * raw == pytest.approx(3.003, abs=0.005)
        assert fit.bias == pytest.approx((0.03, 0), abs=1e-4) and fit.unsure < 0.001 and fit.rate == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize("late", [-1.3, -0.073, 0.0, 0.5])
def test_offsets_of_both_signs_and_no_error_at_all(late):
    p = path(turns, late, (0, 0), np.arange(-2, 6, 1 / 60))
    fit = align.find(FILM, plane(turns, FILM), p)
    assert fit.problem is None and fit.offset == pytest.approx(late, abs=3e-4)
    assert score.median(score.errors(p, FILM, plane(turns, FILM), fit.offset).distance) < 1e-3


def pendulum(t):
    return 0.5 * np.sin(2 * np.pi * t / 1.4)


def test_a_steady_pendulum_is_refused_because_its_period_fits_again():
    t = np.linspace(0.5, 6, 200)
    fit = align.find(t, plane(pendulum, t), path(pendulum, t=np.arange(0, 9, 1 / 60)))
    assert "the motion repeats itself" in fit.problem and "hold the pendulum still and let it go" in fit.problem
    swings = abs(fit.rival[0] - fit.offset) / 1.4
    assert round(swings) >= 1 and swings == pytest.approx(round(swings), abs=0.01)


@pytest.mark.parametrize("height", [0.0, 0.6])
@pytest.mark.parametrize("first, last", [(0, 4.5), (2.0, 7.5), (1.5, 5.0)])
def test_the_other_swings_are_seen_when_film_and_log_overlap_in_part(height, first, last):
    """The clicks outside of the log have no difference, neither in x nor in height."""
    t = np.linspace(0.5, 6, 200)
    xy = plane(pendulum, t) + [0, height]
    p = path(pendulum, 0.0, (0.01, height), np.arange(first, last, 1 / 60))
    fit = align.find(t, xy, p)
    assert "the motion repeats itself" in fit.problem and fit.rival[1] < 0.001


def test_two_offsets_that_share_too_few_clicks_are_not_taken_for_a_clear_case():
    """The log begins 2.6 s into a film of 5 s. One swing on, it covers all of the film. Only the first 2.4 s are clicked at both,
    fewer than half: each fits on its own clicks."""
    def slow(t):
        return np.c_[1.5 + 0.5 * np.sin(2 * np.pi * t / 2.6), 0.6 + 0 * t]
    t = np.linspace(0, 5, 200)
    fit = align.find(t, slow(t), path(slow, 0.0, t=np.arange(2.6, 8, 1 / 60)))
    assert "the motion repeats itself" in fit.problem and fit.rival[1] < 0.001


def test_a_log_that_covers_less_than_half_of_the_film_is_refused():
    fit = align.find(FILM, plane(turns, FILM), path(turns, 0.0, t=np.arange(0.9, 1.9, 1 / 60)))
    assert "covers only 40 % of the clicks" in fit.problem


def test_a_ball_that_rests_before_and_after_is_still_found():
    """Held, rolled there and back, held at the same place. The first second of the film also fits the end of the log, but
    a ball at rest fits anywhere."""
    def there_and_back(t):
        s = np.clip(t - 1.2, 0, 2)
        return np.c_[0.5 + 0.9 * np.sin(np.pi * s / 2) ** 2, 0.4 + 0 * t]
    t = np.linspace(0, 4, 200)
    fit = align.find(t, there_and_back(t), path(there_and_back, 0.073, t=np.arange(-3, 9, 1 / 60)))
    assert fit.problem is None and fit.offset == pytest.approx(0.073, abs=3e-4)


def test_the_same_pendulum_let_go_in_the_film_is_measured():
    def let_go(t):
        s = np.maximum(t - 1.5, 0)
        return 0.5 * np.cos(2 * np.pi * s / 1.4) * np.exp(-0.02 * s)
    t = np.linspace(0.5, 6, 200)
    fit = align.find(t, plane(let_go, t), path(let_go, t=np.arange(0, 9, 1 / 60)))
    assert fit.problem is None and fit.offset == pytest.approx(0.073, abs=3e-4)


def test_a_ball_at_rest_is_refused():
    t = np.linspace(0.5, 6, 200)
    rng = np.random.default_rng(0)
    p = path(lambda s: rng.normal(1, 0.002, len(s)), t=np.arange(0, 9, 1 / 60))
    fit = align.find(t, np.c_[rng.normal(1, 0.003, 200), rng.normal(0, 0.003, 200)], p)
    assert "hardly moves in this film" in fit.problem and "tape" in fit.problem


@pytest.mark.parametrize("half, measured", [(0.06, False), (0.10, True)])
def test_a_motion_that_is_too_small_is_refused_and_how_large_it_should_be_is_true(half, measured):
    def let_go(t):
        s = np.maximum(t - 1.2, 0)
        return half * np.cos(2 * np.pi * s / 1.4) * np.exp(-0.05 * s)
    t, rng = np.linspace(0.5, 6, 200), np.random.default_rng(0)
    fit = align.find(t, plane(let_go, t) + rng.normal(0, 0.003, (200, 2)), path(let_go, t=np.arange(0, 9, 1 / 60)))
    assert (fit.problem is None) == measured
    if not measured:
        assert re.search(r"it stays 4\.\d cm from its mean place \(RMS\), and below 5 cm every offset", fit.problem)
        assert "10 cm or more to each side" in fit.problem


def still(rng, seconds, lost):
    """(times, clicks, log) of a ball that does not move, with this share of the log's rows lost here and there."""
    t = np.linspace(0.5, 0.5 + seconds, 200)
    p = path(lambda s: rng.normal(1, 0.002, len(s)), t=np.arange(0, seconds + 2, 1 / 60))
    p.xy[rng.random(len(p.t)) < lost] = np.nan
    return t, np.c_[rng.normal(1, 0.003, 200), rng.normal(0, 0.003, 200)], p


@pytest.mark.parametrize("seed", range(12))
def test_a_ball_at_rest_is_refused_also_with_lost_rows(seed):
    """At another offset other clicks are the lost ones. So no offset had enough clicks in common with the best one, all the
    others were taken for ones that say nothing, and the best one won without a rival."""
    rng = np.random.default_rng(seed)
    t, xy, p = still(rng, rng.uniform(2, 8), rng.uniform(0.15, 0.45))
    if seed % 3 == 0:                                         # a slip of the hand is no motion
        xy[50] += 1.0
    fit = align.find(t, xy, p)
    assert "hardly moves" in fit.problem and "tape" in fit.problem and fit.medians is None
    assert (seed % 3 == 0) == ("more than 5 cm off: 1" in fit.problem or "clicks that have a measured position" in fit.problem)


def test_a_held_ball_whose_throw_is_lost_is_refused_and_nobody_is_blamed_for_the_clicks():
    def thrown(t):
        s = np.maximum(t - 3, 0)
        return np.c_[0.5 + 1.5 * s, 0.5 + 3 * s - 4.905 * s ** 2]
    t = np.linspace(0.5, 3.6, 200)
    for seed in range(8):
        rng = np.random.default_rng(seed)
        p = path(thrown, t=np.arange(0, 6, 1 / 60))
        p.xy[(p.t > 3.073) | (rng.random(len(p.t)) < 0.3)] = np.nan
        fit = align.find(t, thrown(t) + rng.normal(0, 0.003, (200, 2)), p)
        assert "hardly moves in the" in fit.problem and "the system lost it then, and that is no mistake of the clicks" in fit.problem
        assert f"no measured position: {fit.missing[rows.LOST]}" in fit.problem


def test_the_log_of_another_trial_is_refused():
    t = np.linspace(0.5, 6, 200)
    other = path(lambda s: 0.6 * np.sin(3 * s + 1) + 0.12 * s, t=np.arange(0, 9, 1 / 60))
    problem = align.find(t, plane(lambda s: 0.6 * np.sin(4 * s) + 0.09 * s ** 2, t), other).problem
    assert "do not fit together" in problem and "were many clicks beside the ball?" in problem


def test_clocks_that_drift_apart_are_refused():
    t = np.linspace(0.5, 20, 200)
    def wander(s):
        return np.c_[0.8 * np.sin(1.9 * s) + 0.4 * np.sin(3.1 * s), 0.3 * np.cos(2.3 * s)]
    p = path(wander, off=(0, 0), t=np.arange(-1, 23, 1 / 60))
    assert align.find(t, wander(t), p).problem is None
    fit = align.find(t * 1.002, wander(t), p)
    assert "drift apart" in fit.problem and "slowed-down copy" in fit.problem and fit.rate == pytest.approx(1 / 1.002, abs=2e-4)
    assert align.find(t * 1.05, wander(t), p).problem                        # so wrong that nothing fits any more


def test_a_clock_that_is_a_little_off_is_said_and_the_range_of_the_offset_holds_for_the_whole_film():
    t = np.linspace(0.5, 20, 200)
    def wander(s):
        return np.c_[0.8 * np.sin(1.9 * s) + 0.4 * np.sin(3.1 * s), 0.3 * np.cos(2.3 * s)]
    p, noise = path(wander, off=(0, 0), t=np.arange(-1, 23, 1 / 60)), np.random.default_rng(0).normal(0, 0.003, (200, 2))
    right, fit = (align.find(t * rate, wander(t) + noise, p) for rate in (1, 1.0005))
    assert right.problem is None and abs(right.rate - 1) < right.rate_unsure < 0.0004 and right.unsure < 0.001
    assert fit.problem is None and fit.rate_unsure < abs(fit.rate - 1) == pytest.approx(0.0005, abs=1e-4)
    true = t + p.t[0] - 1.0005 * t + 0.073 - p.t[0]                          # the offset is another one at every click
    assert np.ptp(true) > 0.009 and np.abs(fit.offset - true).max() < fit.unsure < 0.008


@pytest.mark.parametrize("scale", [-0.015, 0.0, 0.015])
@pytest.mark.parametrize("v, brake, seconds", [(0.85, 0.37, 2.0), (1.6, 0.7, 1.7), (1.3, 0.6, 2.0)])
def test_a_roll_that_only_gets_slower_is_refused_or_its_range_holds_the_truth(scale, v, brake, seconds):
    """Metres that differ by 1.5 % (AC-6.6 allows 2 %) look like another moment here."""
    def roll(t):
        return np.c_[0.2 + v * t - 0.5 * brake * t ** 2, 0.03 + 0 * t]
    t, rng = np.linspace(0.1, seconds, 200), np.random.default_rng(0)
    p = path(lambda s: roll(s) * (1 + scale) + rng.normal(0, 0.0015, (len(s), 2)), 0.05, (0.012, 0), np.arange(-1, 4, 1 / 60))
    xy = roll(t) + rng.normal(0, 0.003, (200, 2))
    fit = align.find(t, xy, p)
    true = score.median(score.errors(p, t, xy, 0.05).distance)
    assert fit.medians[0] - 1e-4 < true < fit.medians[1] + 1e-4 and abs(fit.offset - 0.05) < fit.unsure
    assert fit.problem is None or fit.problem.startswith("A throw or a roll alone is often not enough: wave the ball")


def test_a_clock_that_runs_faster_and_metres_that_are_longer_look_the_same_when_the_speed_changes_evenly():
    """Up a slope and back: x goes with t^2, and so does what a wrong clock does (t v). Waving by hand first tells them apart."""
    def slope(t):
        return np.c_[0.4 + 1.5 * t - 0.5 * t ** 2, 0.03 + 0 * t]
    def waved(t):
        return slope(np.maximum(t, 0)) + np.c_[0.3 * np.sin(7 * np.minimum(t, 0)) * np.sin(np.pi * np.minimum(t, 0) / 3), 0 * t]
    for motion, begins, sure in ((slope, 0.0, False), (waved, -3.0, True)):
        t = np.linspace(begins, 3, 200)
        p = path(lambda s: motion(s) * 1.012, 0.05, (0, 0), np.arange(-5, 6, 1 / 60))
        fit = align.find(t, motion(t), p)
        assert (fit.problem is None) == sure and abs(fit.offset - 0.05) < fit.unsure
        assert sure or "or the metres of film and log differ" in fit.problem


def test_an_offset_at_the_edge_of_the_search_is_refused():
    p, xy = path(turns), plane(turns, FILM)
    assert align.find(FILM, xy, p, 0.071, 1.0).problem and align.find(FILM, xy, p, 0.120, 1.0).problem
    assert align.find(FILM, xy, p, -0.5, 0.074).problem and align.find(FILM, xy, p, -0.5, 0.5).problem is None


def test_too_few_clicks_with_a_position_are_refused():
    p = path(turns)
    p.xy[np.random.default_rng(0).random(len(p.t)) < 0.6] = np.nan
    fit = align.find(FILM, plane(turns, FILM), p)
    assert "50 of the 200 clicks" in fit.problem and f"no measured position: {200 - fit.clicks})" in fit.problem
    assert fit.offset is None and 20 < fit.clicks < 50 and "no mistake of the clicks" in fit.problem
    fit = align.find(FILM, plane(turns, FILM), path(turns, t=np.arange(0, 0.5, 1 / 60)))
    assert "50 of the 200 clicks" in fit.problem and f"(outside the log: {200 - fit.clicks})" in fit.problem


@pytest.mark.parametrize("share", [0.25, 0.3, 0.35, 0.4, 0.45])
def test_a_ball_that_is_lost_again_and_again_is_the_systems_error_and_no_refusal(share):
    """Rows lost here and there: each takes the clicks on both of its sides. The offset is still found on the others."""
    p = path(turns)
    p.xy[np.random.default_rng(1).random(len(p.t)) < share] = np.nan
    fit = align.find(FILM, plane(turns, FILM), p)
    e = score.errors(p, FILM, plane(turns, FILM), 0.073)
    lost = int((e.state == rows.LOST).sum())
    assert fit.problem is None and abs(fit.offset - 0.073) <= fit.unsure < 0.002
    assert fit.missing == {rows.LOST: pytest.approx(lost, abs=4)} and fit.clicks == 200 - fit.missing[rows.LOST]
    if lost > 104:
        assert share >= 0.3 and np.isinf(fit.medians).all()
    assert score.median(e.distance[e.state == rows.MEASURED]) == pytest.approx(0.03, abs=0.001)


def test_with_most_of_the_ball_lost_both_causes_are_named():
    """Nobody can tell a wrong log from a right one that has 40 clicks at the right offset and 50 at a wrong one."""
    p = path(lambda t: 0.6 * np.sin(3 * t + 1) + 0.12 * t)
    p.xy[np.random.default_rng(0).random(len(p.t)) < 0.4] = np.nan
    fit = align.find(FILM, plane(turns, FILM), p)
    assert "either the system loses the ball too often" in fit.problem and "or this is not the log of this film" in fit.problem
    assert f"only {fit.clicks} of the 200" in fit.problem and f"no measured position: {fit.missing[rows.LOST]}" in fit.problem


@pytest.mark.parametrize("off", [(0.12, 0.0), (-0.1, 0.25)])
def test_a_log_that_is_far_off_everywhere_gets_its_own_reason(off):
    """That is no other motion, and no ball that was lost."""
    fit = align.find(FILM, plane(turns, FILM), path(turns, off=off))
    assert f"({100 * off[0]:+.1f}, {100 * off[1]:+.1f}) cm from the clicks" in fit.problem and "four marks" in fit.problem
    assert fit.bias == pytest.approx(off, abs=1e-3) and fit.offset == pytest.approx(0.073, abs=2e-4) and fit.missing == {}


def noisy(motion, seed, cam, t, gone):
    """(log, clicks, the true offset): clicks 4 mm and log 2 mm off (SD, per direction), every 20th row lost, 2.5 cm of bias,
    a time offset between -0.3 and 0.3 s, no position after `gone`."""
    rng = np.random.default_rng(seed)
    late, off = rng.uniform(-0.3, 0.3), 0.025 * np.array([np.cos(seed), np.sin(seed)])
    p = path(motion, late, off, cam)
    p.xy[:] += rng.normal(0, 0.002, p.xy.shape)
    p.xy[(rng.random(len(cam)) < 0.05) | (cam - late > gone)] = np.nan
    return p, motion(t) + rng.normal(0, 0.004, (len(t), 2)), late


@pytest.mark.parametrize("seed", range(6))
def test_a_ball_that_is_waved_and_thrown_keeps_its_error(seed):
    v = np.random.default_rng(seed).uniform((1.2, 3.0), (2.4, 4.2))
    def motion(t):
        wave, s = 0.2 * np.sin(6 * np.clip(t, 0, 2.1)) + 0.1 * np.sin(3.7 * np.clip(t, 0, 2.1)), np.maximum(t - 2.6, 0)
        return np.c_[0.7 + wave + v[0] * s, 0.4 + v[1] * s - 4.905 * s ** 2]
    t = np.linspace(0.3, 3.3, 200)
    p, xy, late = noisy(motion, seed, np.arange(-1, 5, 1 / 60), t, 3.4)
    fit = align.find(t, xy, p)
    assert abs(fit.offset - late) < fit.unsure < 0.006
    got, true = (score.median(score.errors(p, t, xy, o).distance) for o in (fit.offset, late))
    assert got == pytest.approx(true, abs=align.TOLERANCE_M) and fit.medians[0] - 1e-4 < true < fit.medians[1] + 1e-4
    assert fit.problem is None or seed == 0 and "the speed of the ball changes too little" in fit.problem and "from 2.44 to 2.71 cm" in fit.problem


@pytest.mark.parametrize("seed", range(6))
def test_a_single_throw_is_either_right_or_refused(seed):
    """The speed of a thrown ball changes only downwards, so 2 % of error in the metres can look like some milliseconds."""
    v = np.random.default_rng(seed).uniform((1.2, 3.0), (2.4, 4.2))
    def motion(t):
        s = np.maximum(t - 1.0, 0)
        return np.c_[0.4 + v[0] * s, 0.4 + v[1] * s - 4.905 * s ** 2]
    t = np.linspace(0.4, 1.75, 200)
    p, xy, late = noisy(motion, seed, np.arange(-1, 3, 1 / 60), t, 1.85)
    fit = align.find(t, xy, p)
    assert abs(fit.offset - late) < fit.unsure < 0.006
    if fit.problem:
        assert "the speed of the ball changes too little" in fit.problem
    else:
        got, true = (score.median(score.errors(p, t, xy, o).distance) for o in (fit.offset, late))
        assert got == pytest.approx(true, abs=align.TOLERANCE_M)


# ---------------------------------------------------------------- what was clicked
def test_what_counts_after_undo_and_second_clicks():
    e = [{"do": "undo"}, {"do": "marks", "end": "first", "frame": 0, "px": PX.tolist()}, {"do": "undo"},
         {"do": "marks", "end": "first", "frame": 2, "px": PX.tolist()}, {"do": "visible", "first": 5, "last": 9}, {"do": "freeze"},
         {"do": "undo"}, {"do": "click", "frame": 6, "px": [1, 2]}, {"do": "ring", "frame": 6, "px": [1, 3]},
         {"do": "click", "frame": 6, "px": [3, 4]}, {"do": "click", "frame": 7, "px": [5, 6]}, {"do": "unusable", "frame": 7, "why": "x"},
         {"do": "click", "frame": 8, "px": [7, 8]}, {"do": "undo"}]
    s = clicks.state(e)
    assert s.marks["first"][0] == 2 and s.visible == [[5, 9]] and s.frozen
    assert s.clicks == {6: [3, 4]} and s.rings == {6: [1, 3]} and s.unusable == {7: "x"}
    assert clicks.state(e + [{"do": "undo"}]).clicks == {6: [3, 4], 7: [5, 6]}
    assert json.loads(json.dumps(e)) == e
