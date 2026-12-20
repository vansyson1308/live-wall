"""Unit tests of livewall.scale (MAGE auto-scale, D-013). Self-contained: no referee imports."""
import math
from collections import namedtuple

import numpy as np
import pytest
from scipy import stats

from livewall import scale as S

R = namedtuple("R", "category length_px")
CAT = S.load_catalogue()
DEF = CAT["known_defaults"]
SCALE = 0.004   # metres per px used to build exact scenes


def px(cat, factor=1.0, s=SCALE):
    """Exact rectified length of a catalogue item (samples: their log-mean size) times factor."""
    return S.nominal_size(CAT["rulers"][cat]) * factor / s


def half_width(e):
    return max(e.ci95[1] / e.scale - 1, 1 - e.ci95[0] / e.scale)


# ---------- priors and noise model ----------
def test_known_prior_uses_catalogue_and_defaults():
    p = S.ruler_prior(CAT["rulers"]["a4_long"], DEF)
    assert p.known and p.mu == pytest.approx(math.log(0.297)) and p.lam == 0.004 and p.nu == 30
    b = S.ruler_prior(CAT["rulers"]["ball_diameter"], DEF)
    assert b.lam == 0.012 and b.nu == 30           # per-entry lambda0 overrides the default


def test_samples_prior_is_mages_formula():
    v = np.log(CAT["rulers"]["door_h"]["values"])
    m = len(v)
    p = S.ruler_prior(CAT["rulers"]["door_h"], DEF)
    assert not p.known and p.nu == m - 1
    assert p.mu == pytest.approx(v.mean())
    assert p.lam ** 2 == pytest.approx((m + 1) / (m * (m - 1)) * np.sum((v - v.mean()) ** 2))
    assert S.ruler_prior({"kind": "samples", "values": [1.0]}, DEF) is None   # one sample: no spread


def test_prior_variance_is_student_t_variance():
    p = S.RulerPrior(0.0, 0.1, 5.0, False)
    assert p.var == pytest.approx(0.01 * 5 / 3)
    assert S.RulerPrior(0.0, 0.1, 2.0, False).var == pytest.approx(0.09)    # infinite -> (3 lambda)^2


def test_measurement_sd():
    assert S.measurement_sd(1e6) == pytest.approx(S.RECTIFY_REL_SD, rel=1e-6)
    assert S.measurement_sd(10.0) == pytest.approx(math.sqrt(S.RECTIFY_REL_SD ** 2 + 2 / 100))


def test_t_logpdf_matches_scipy():
    x = np.linspace(-1, 1, 41)
    assert np.allclose(S.t_logpdf(x, 0.07, 4.0), stats.t.logpdf(x, 4.0, scale=0.07))


def test_t_gauss_convolution():
    dx, n = 1e-3, 2001
    x = -1.0 + dx * np.arange(n)
    g = S.t_gauss_pdf(-1.0, dx, n, 0.05, 5.0, 0.03)
    assert g.sum() * dx == pytest.approx(1.0, abs=2e-3)
    assert np.sum(x * x * g) * dx == pytest.approx(0.05 ** 2 * 5 / 3 + 0.03 ** 2, rel=0.03)
    # nu -> large: t ~ normal, the convolution is a normal with summed variances
    g2 = S.t_gauss_pdf(-1.0, dx, n, 0.02, 1e6, 0.03)
    assert np.allclose(g2, stats.norm.pdf(x, scale=math.hypot(0.02, 0.03)), atol=1e-3 * g2.max())
    # sd below the grid step: plain Student-t
    g3 = S.t_gauss_pdf(-1.0, dx, n, 0.05, 5.0, 1e-5)
    assert np.allclose(g3, stats.t.pdf(x, 5.0, scale=0.05))


def test_golden_max():
    assert S._golden_max(lambda t: -(t - 0.123) ** 2, 0.0, 1.0) == pytest.approx(0.123, abs=1e-7)


# ---------- outliers: within a category, then across categories ----------
def unit(cat, *factors, s=SCALE):
    return S.make_unit(cat, S.ruler_prior(CAT["rulers"][cat], DEF), [px(cat, f, s) for f in factors])


def test_valid_length():
    assert S.valid_length(74.25) == 74.25 and S.valid_length(np.float32(10.0)) == 10.0 and S.valid_length(12) == 12.0
    for bad in (None, "74.25", True, float("nan"), float("inf"), 0.0, -3.0, 1.0):
        assert S.valid_length(bad) is None


def test_majority_cluster_keeps_the_strict_majority():
    z = np.log([100.0, 100.5, 141.4])                      # two sheets agree, one is an A3
    sig = np.array([S.measurement_sd(v) for v in (100.0, 100.5, 141.4)])
    assert S.majority_cluster(z, sig) == ([0, 1], False)
    assert S.majority_cluster(z[:1], sig[:1]) == ([0], False)


def test_even_split_keeps_all_and_widens():
    u = unit("a4_long", 1.0, 1.414)
    assert u.split and u.n == 2 and u.n_dropped == 0
    assert u.s > 0.2                                        # covers both readings
    v = unit("a4_long", 1.0, 1.0, 1.414)
    assert not v.split and v.n == 2 and v.n_dropped == 1 and v.s < 0.05


def test_consistent_uses_leave_one_out():
    assert S.consistent([unit("a4_long", 1.0), unit("tile_60", 1.0), unit("desk_w", 1.1)])
    assert not S.consistent([unit("a4_long", 1.0), unit("tile_60", 0.5)])
    assert S.consistent([unit("a4_long", 1.0)])


def test_consensus_counts_categories_not_instances():
    """Three A3 sheets read as A4 are one fact; a tile and an A1 that agree are two."""
    units = [S.make_unit("a4_long", S.ruler_prior(CAT["rulers"]["a4_long"], DEF), [px("a4_long", 1.414)] * 3),
             unit("tile_60", 1.0), unit("a1_long", 1.0)]
    assert S.consensus(units) == [(1, 2)]


def test_consensus_reports_a_tie_between_two_standards():
    units = [unit("a4_long", 1.0), unit("tile_60", 1.6)]
    assert len(S.consensus(units)) == 2


def test_tie_broken_by_fit_of_a_shared_category():
    """A4 x1.414 vs a door, with a desk that fits both: the desk sits at its typical size only if the
    door is right (chi^2 lower by >= TIE_CHI2), so the door's side wins."""
    units = [unit("a4_long", 1.414), unit("door_h", 1.0), unit("desk_w", 1.0)]
    best = S.consensus(units)
    assert best == [(1, 2)]
    assert S.chi2([units[0], units[2]]) - S.chi2([units[1], units[2]]) >= S.TIE_CHI2


def test_lone_looked_up_size_does_not_overrule_a_standard():
    units = [unit("tile_60", 1.0, 1.0, 1.0, 1.0), unit("door_h", 1.414)]
    assert S.consensus(units) == [(0,)]


def test_chi2_is_zero_for_one_category_and_grows_with_disagreement():
    assert S.chi2([unit("a4_long", 1.0)]) == 0.0
    assert S.chi2([unit("a4_long", 1.0), unit("a1_long", 1.03)]) > S.chi2([unit("a4_long", 1.0), unit("a1_long", 1.0)])


# ---------- estimate_scale ----------
def test_refuses_without_rulers():
    e = S.estimate_scale([], CAT)
    assert e.scale is None and e.ci95 is None and "no rulers" in e.reason and "A4" in e.reason
    e = S.estimate_scale([R("traffic_sign", 100.0)], CAT)
    assert e.scale is None and e.reason


def test_skips_invalid_lengths():
    rulers = [R("a4_long", px("a4_long")), R("a4_long", float("nan")), R("a4_long", 0.0), R("a4_long", -5.0),
              R("a4_long", None), R("a4_long", "74.25"), R("a1_long", px("a1_long"))]
    e = S.estimate_scale(rulers, CAT)
    assert e.scale == pytest.approx(SCALE, rel=0.005) and e.n_used == 2 and "skipped 5" in e.reason
    e = S.estimate_scale([R("a4_long", None), R(None, 100.0), R(["a4_long"], 100.0)], CAT)
    assert e.scale is None and "skipped 3" in e.reason


def test_exact_sheets_give_the_scale_with_a_tight_interval():
    rulers = [R("a4_long", px("a4_long")), R("a4_short", px("a4_short")), R("a1_long", px("a1_long")),
              R("door_h", px("door_h"))]
    e = S.estimate_scale(rulers, CAT)
    assert e.scale == pytest.approx(SCALE, rel=0.002)
    assert e.ci95[0] < SCALE < e.ci95[1] and half_width(e) < 0.03
    assert e.n_used == 4 and "MAP" in e.reason and not e.approximate


def test_outlier_is_dropped_and_reported():
    rulers = [R("a4_long", px("a4_long")), R("a4_long", px("a4_long")), R("a4_long", px("a4_long", 1.414)),
              R("whiteboard_h", px("whiteboard_h"))]
    e = S.estimate_scale(rulers, CAT)
    assert e.scale == pytest.approx(SCALE, rel=0.01) and e.n_used == 3 and "dropped 1" in e.reason


def test_exact_rulers_that_disagree_are_refused():
    e = S.estimate_scale([R("a4_long", px("a4_long")), R("tile_60", px("tile_60", 1.6))], CAT)
    assert e.scale is None and "disagree" in e.reason


LOOKED_UP = ("door_h", "desk_w", "whiteboard_h", "textbook_h")


@pytest.mark.parametrize("s", [0.002, 0.004, 0.008])
@pytest.mark.parametrize("known,f", [("a4_long", 1.414), ("a4_short", 1.414), ("a4_long", 0.6), ("a4_long", 0.75),
                                     ("tile_60", 0.5), ("a1_long", 0.707), ("a1_long", 1.414)])
@pytest.mark.parametrize("n_lookup", [2, 3, 4])
def test_one_wrong_standard_never_beats_agreeing_looked_up_sizes(s, known, f, n_lookup):
    """Reviewer B1(a): a misread / truncated sheet + furniture of typical size must not give a tight,
    wrong number (refusing is fine; an answer must cover the truth)."""
    rulers = [R(known, px(known, f, s))] + [R(c, px(c, 1.0, s)) for c in LOOKED_UP[:n_lookup]]
    e = S.estimate_scale(rulers, CAT)
    assert e.scale is None or e.ci95[0] <= s <= e.ci95[1]


def test_wrong_a4_with_furniture_is_refused_with_a_reason():
    e = S.estimate_scale([R("a4_long", px("a4_long", 1.414))] + [R(c, px(c)) for c in LOOKED_UP[:3]], CAT)
    assert e.scale is None and "a4_long" in e.reason and "looked-up" in e.reason


def test_misread_sheets_do_not_outvote_two_agreeing_categories():
    """Reviewer B1(b): three A3 sheets read as A4 vs a tile and an A1 that agree (+ door, desk)."""
    for extra in ([], ["door_h", "desk_w"]):
        rulers = [R("a4_long", px("a4_long", 1.414))] * 3 + [R("tile_60", px("tile_60")), R("a1_long", px("a1_long"))]
        rulers += [R(c, px(c)) for c in extra]
        e = S.estimate_scale(rulers, CAT)
        assert e.scale == pytest.approx(SCALE, rel=0.02) and e.ci95[0] <= SCALE <= e.ci95[1]
        assert "dropped a4_long" in e.reason and not e.approximate


def test_misread_sheets_against_one_standard_are_refused():
    e = S.estimate_scale([R("a4_long", px("a4_long", 1.414))] * 2 + [R("tile_60", px("tile_60"))], CAT)
    assert e.scale is None and "disagree" in e.reason


def test_one_looked_up_category_is_refused_however_many_instances():
    e = S.estimate_scale([R("door_h", px("door_h"))], CAT)
    assert e.scale is None and "only one looked-up size" in e.reason and "A4" in e.reason
    e = S.estimate_scale([R("door_h", px("door_h"))] * 12, CAT)        # same doors share one size
    assert e.scale is None and "only one looked-up size" in e.reason


def test_wide_interval_with_a_manufactured_ruler_is_refused():
    e = S.estimate_scale([R("ball_diameter", 8.0)], CAT)               # 8 px ball: +-35%
    assert e.scale is None and "wider than" in e.reason


def _all_at_max(s=SCALE, n=3):
    out = []
    for c in ("door_h", "desk_w", "whiteboard_h"):
        out += [R(c, max(CAT["rulers"][c]["values"]) / s)] * n
    return out


def test_looked_up_sizes_only_give_an_approximate_but_honest_answer():
    """MAGE's KITTI failure: every category at the same extreme. The answer is biased, so the
    interval must cover the truth (no 1/sqrt(k) shrink) and the reason must say how to fix it."""
    e = S.estimate_scale(_all_at_max(), CAT)
    assert e.scale is not None and e.scale / SCALE - 1 < -0.05           # biased, as it must be
    assert e.ci95[0] <= SCALE <= e.ci95[1]
    assert "approximate" in e.reason and "A4" in e.reason and e.approximate


def test_strict_d013_refuses_looked_up_only_scenes(monkeypatch):
    monkeypatch.setattr(S, "STRICT_D013", True)
    e = S.estimate_scale(_all_at_max(), CAT)
    assert e.scale is None and "wider than" in e.reason


def test_stacking_instances_does_not_shrink_the_interval():
    few = S.estimate_scale([R("door_h", px("door_h")), R("desk_w", px("desk_w"))], CAT)
    many = S.estimate_scale([R("door_h", px("door_h"))] * 20 + [R("desk_w", px("desk_w"))] * 20, CAT)
    assert half_width(many) > 0.9 * half_width(few)


def test_more_looked_up_categories_do_not_shrink_like_one_over_sqrt_k():
    two = S.estimate_scale([R("door_h", px("door_h")), R("whiteboard_h", px("whiteboard_h"))], CAT)
    four = S.estimate_scale([R(c, px(c)) for c in ("door_h", "whiteboard_h", "desk_w", "textbook_h")], CAT)
    assert half_width(four) > 0.85 * half_width(two)                  # independent pooling: ~0.64


def test_manufactured_rulers_do_add_up():
    one = S.estimate_scale([R("a4_short", 30.0)], CAT)
    six = S.estimate_scale([R("a4_short", 30.0)] * 6, CAT)              # same size, independent ends
    assert one.scale is None                                           # one 30 px sheet: too noisy
    assert six.scale == pytest.approx(0.21 / 30, rel=0.01) and half_width(six) < 0.05


def test_deterministic_and_does_not_touch_input():
    rulers = [R("a4_long", px("a4_long", 1.003)), R("a1_long", px("a1_long", 0.998)), R("desk_w", px("desk_w"))]
    copy = list(rulers)
    a, b = S.estimate_scale(rulers, CAT), S.estimate_scale(iter(rulers), CAT)
    assert rulers == copy and a == b
