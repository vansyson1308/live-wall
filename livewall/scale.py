"""Auto-scale from accidental rulers (MAGE, arXiv 2612.17342). Agent-owned (system side).

Given rulers measured on a plane rectified up to one scale, return metres per rectified pixel with an
honest 95% interval, or refuse (None + reason). Gates AC-2.9..2.15, 2.21, 2.22 (docs/ACCEPTANCE.md
§2b, docs/DECISIONS.md D-013).

Model (everything in log space, theta = log s, s = metres per rectified px):
- Prior of a category's true size l_c (log metres) is MAGE's Student-t from the protected catalogue:
  `known` -> t(log L0, lambda0, nu0); `samples` -> mu = mean(log v), nu = M - 1,
  lambda^2 = (M + 1) / (M (M - 1)) * sum (log v - mu)^2.
- All instances of a category share ONE true size (same desks, same doors), so stacking them does not
  shrink the size uncertainty; only their measurement noise averages. Measurement noise of one ruler
  (log px) is sqrt(RECTIFY_REL_SD^2 + 2 (ENDPOINT_SD_PX / length_px)^2): a rectification residual and
  ENDPOINT_SD_PX per endpoint, independent per instance. Both are ASSUMED detector noise (not given by
  the spec; 1 px per end, and a conservative 1% for rectifying a real wall); they must be calibrated on
  real detections (M5 detector, M6 tape-measure check, AC-6.6).
- With the instances of category c pooled (weighted mean m_c, SD s_c), the likelihood of theta is the
  Student-t convolved with the measurement Gaussian: f_c(theta) = (t(0, lambda_c, nu_c) * N(0, s_c^2))
  (theta - (mu_c - m_c)).
- Manufactured categories are independent. Looked-up (`samples`) categories may share a bias (a room
  with big doors often has big desks: MAGE's own KITTI failure, three signs all larger than the
  standard), so their evidence is pooled as a geometric mean (each log-likelihood weighted 1/k for k
  such categories): their precision is averaged, never added, and the interval does not shrink like
  1/sqrt(k).
- Uniform prior on theta; posterior on a grid of 6001 values (MAGE), MAP refined by golden-section
  search, 95% interval = equal-tailed quantiles of the grid posterior.

Outliers (misidentified / truncated rulers), counted by CATEGORY because a category is one fact:
1. Within a category the instances must agree to measurement noise (they share one size). The strict
   majority cluster is kept; if the instances split evenly, all are kept and the category is widened
   by their spread (it can no longer outvote anything).
2. Across categories: consensus over category subsets (RANSAC with every subset as a hypothesis; the
   catalogue has <= 9 categories). A subset is consistent if every member agrees, within OUTLIER_K SD,
   with the pooled estimate of the others. The largest consistent subset wins. A tie is broken by
   fit (chi^2 lower by >= TIE_CHI2: a category in both answers sits nearer its typical size under one
   of them), then by manufactured categories (one looked-up size alone cannot overrule a standard).
   Anything still tied (e.g. two standards that disagree) is ambiguous: refuse. One wrong A4 sheet
   (or three A3 sheets read as A4) therefore never outvotes categories that agree with each other.

Refusal (None + reason): no usable rulers; rulers that disagree (tie above); manufactured rulers that
all disagree with the looked-up sizes; one looked-up category only (its spread is the answer's
spread); and D-013's rule "the 95% interval is wider than +-5%". The width rule is applied to every
scene that contains a manufactured ruler. Scenes made only of looked-up sizes from >= 2 categories get
the MAP with an honest (wide) interval, `approximate=True` and a reason that says how to fix it,
unless STRICT_D013 is True (then they are refused on width as well: docs/QUESTIONS.md Q-3 explains
why that is not the default yet). Downstream code must not use an approximate scale for g.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import CubicSpline
from scipy.signal import fftconvolve

CATALOGUE_PATH = Path(__file__).resolve().parent / "data" / "ruler_catalogue.yaml"

ENDPOINT_SD_PX = 1.0        # ASSUMED endpoint localisation SD per end (px); calibrate in M5/M6
RECTIFY_REL_SD = 0.01       # ASSUMED relative length error left by plane rectification, per ruler
MAX_HALF_WIDTH = 0.05       # D-013: refuse when the 95% interval is wider than +-5%
STRICT_D013 = False         # True = refuse on width for every scene (D-013 as written), see Q-3
OUTLIER_K = 3.0             # consistency threshold in standard deviations
TIE_CHI2 = 4.0              # a tie between category sets is broken by fit only if chi^2 differs by >= 2 SD^2
GRID_N = 6001               # MAGE: grid of 6001 values + golden-section MAP
FIX_HINT = "put an A4 sheet on the wall"


@dataclass
class ScaleEstimate:
    scale: float | None               # metres per rectified px; None = refused
    ci95: tuple | None = None         # (lo, hi) metres per px
    n_used: int = 0
    reason: str = ""
    approximate: bool = False         # True: looked-up sizes only (wide interval); not for g


@dataclass(frozen=True)
class RulerPrior:
    """Student-t prior of a category's true size in log metres."""
    mu: float
    lam: float
    nu: float
    known: bool

    @property
    def var(self) -> float:
        """Variance used for consistency tests (Student-t variance; nu <= 2 -> (3 lambda)^2)."""
        return self.lam ** 2 * self.nu / (self.nu - 2) if self.nu > 2 else (3 * self.lam) ** 2


@dataclass(frozen=True)
class Unit:
    """One category: its prior and its instances pooled (shared size)."""
    cat: str
    prior: RulerPrior
    m: float           # pooled log length (px)
    s: float           # SD of m (measurement; widened when the instances split evenly)
    n: int             # instances used
    n_dropped: int = 0  # instances dropped as a minority within the category
    split: bool = False

    @property
    def a(self) -> float:            # this category's estimate of theta = log(L / length_px)
        return self.prior.mu - self.m

    @property
    def var(self) -> float:          # its variance (size prior + measurement)
        return self.prior.var + self.s ** 2


def load_catalogue(path=CATALOGUE_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


def nominal_size(entry: dict) -> float:
    return float(entry["L0"]) if entry["kind"] == "known" else float(np.exp(np.mean(np.log(entry["values"]))))


def ruler_prior(entry: dict, defaults: dict) -> RulerPrior | None:
    """MAGE's Student-t for one catalogue entry (formulas in the catalogue header); None if unusable."""
    if entry["kind"] == "known":
        return RulerPrior(math.log(float(entry["L0"])), float(entry.get("lambda0", defaults["lambda0"])),
                          float(entry.get("nu0", defaults["nu0"])), True)
    v = np.log(np.asarray(entry["values"], float))
    m = len(v)
    if m < 2:
        return None
    lam = math.sqrt((m + 1) / (m * (m - 1)) * float(np.sum((v - v.mean()) ** 2)))
    return RulerPrior(float(v.mean()), max(lam, 1e-3), float(m - 1), False)


def measurement_sd(length_px: float) -> float:
    """SD of log(length_px): rectification residual + ENDPOINT_SD_PX at each end."""
    return math.sqrt(RECTIFY_REL_SD ** 2 + 2.0 * (ENDPOINT_SD_PX / length_px) ** 2)


def valid_length(v) -> float | None:
    """A ruler length in px, or None: must be a real number (not bool/str/None), finite and > 1 px."""
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        return None
    y = float(v)
    return y if math.isfinite(y) and y > 1.0 else None


def t_logpdf(x, lam: float, nu: float):
    x = np.asarray(x, float)
    c = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi) - math.log(lam)
    return c - (nu + 1) / 2 * np.log1p((x / lam) ** 2 / nu)


def t_gauss_pdf(x0: float, dx: float, n: int, lam: float, nu: float, sd: float) -> np.ndarray:
    """(Student-t(0, lam, nu) * N(0, sd^2)) on the uniform grid x0 + dx * arange(n)."""
    if sd < 0.5 * dx:
        return np.exp(t_logpdf(x0 + dx * np.arange(n), lam, nu))
    m = int(math.ceil(8 * sd / dx))
    xe = x0 + dx * np.arange(-m, n + m)
    ker = np.exp(-0.5 * (dx * np.arange(-m, m + 1) / sd) ** 2)
    g = fftconvolve(np.exp(t_logpdf(xe, lam, nu)), ker / ker.sum(), mode="valid")
    return np.maximum(g, 1e-300)


def majority_cluster(z, sig, k=None):
    """Instances of one category share one size: find the clusters that agree to measurement noise.
    Returns (kept indices, split). A strict largest cluster is kept; an even split keeps everything."""
    k = OUTLIER_K if k is None else k
    z, sig = np.asarray(z, float), np.asarray(sig, float)
    n = len(z)
    if n == 1:
        return [0], False
    found = set()
    for i in range(n):
        m, s2, mem = z[i], sig[i] ** 2, None
        for _ in range(6):
            new = tuple(int(j) for j in np.flatnonzero(np.abs(z - m) <= k * np.sqrt(sig ** 2 + s2)))
            if new == mem:
                break
            mem = new
            w = 1 / sig[list(mem)] ** 2
            m, s2 = float(np.sum(w * z[list(mem)]) / w.sum()), float(1 / w.sum())
        found.add(mem)
    top = max(len(c) for c in found)
    tops = [c for c in found if len(c) == top]
    if len(tops) == 1:
        return list(tops[0]), False
    return list(range(n)), True


def make_unit(cat: str, prior: RulerPrior, lengths_px, k=None) -> Unit:
    """Pool the instances of one category (majority cluster; even split -> all, widened by spread)."""
    y = np.asarray(lengths_px, float)
    z = np.log(y)
    sig = np.array([measurement_sd(v) for v in y])
    keep, split = majority_cluster(z, sig, k)
    w = 1 / sig[keep] ** 2
    m = float(np.sum(w * z[keep]) / w.sum())
    s2 = float(1 / w.sum())
    if split:
        spread = float(np.sum(w * (z[keep] - m) ** 2) / w.sum()) * len(keep) / (len(keep) - 1)
        s2 = max(s2, spread)
    return Unit(cat, prior, m, math.sqrt(s2), len(keep), len(y) - len(keep), split)


def _weights(units) -> list:
    """Evidence weight per category: 1 for manufactured, 1/k for k looked-up categories (shared bias)."""
    k = sum(1 for u in units if not u.prior.known)
    return [1.0 if u.prior.known else 1.0 / k for u in units]


def pool(units):
    """Gaussian approximation of the posterior from the given categories: (theta, variance)."""
    num = den = 0.0
    for u, w in zip(units, _weights(units)):
        prec = w / u.var
        num += prec * u.a
        den += prec
    return num / den, 1.0 / den


def consistent(units, k=None) -> bool:
    """Every category agrees (within k SD) with the pooled estimate of the others."""
    k = OUTLIER_K if k is None else k
    if len(units) < 2:
        return True
    for i, u in enumerate(units):
        theta, var = pool(units[:i] + units[i + 1:])
        if abs(u.a - theta) > k * math.sqrt(u.var + var):
            return False
    return True


def chi2(units) -> float:
    """How well the given categories fit their own pooled estimate (weighted like the posterior)."""
    theta, _ = pool(units)
    return float(sum(w * (u.a - theta) ** 2 / u.var for u, w in zip(units, _weights(units))))


def consensus(units, k=None) -> list:
    """The best consistent subsets of categories (index tuples). More than one returned = ambiguous.
    Order: most categories; then a better fit (chi^2 lower by >= TIE_CHI2: a category shared by both
    answers sits nearer its typical size under one of them); then more manufactured categories (one
    looked-up size alone cannot overrule a standard). Two standards that still tie stay ambiguous."""
    for size in range(len(units), 0, -1):
        found = [c for c in combinations(range(len(units)), size) if consistent([units[i] for i in c], k)]
        if len(found) > 1:
            x = [chi2([units[i] for i in c]) for c in found]
            order = np.argsort(x, kind="stable")
            if x[order[1]] - x[order[0]] >= TIE_CHI2:
                return [found[order[0]]]
            found = [found[i] for i in order]
            nk = [sum(units[i].prior.known for i in c) for c in found]
            return [c for c, v in zip(found, nk) if v == max(nk)]
        if found:
            return found
    return []


def _posterior(units):
    """Grid posterior of theta from the given categories -> (theta_map, lo, hi) in log space."""
    theta0, var = pool(units)
    half = float(np.clip(12 * math.sqrt(var), 0.02, 1.5))
    grid = theta0 + np.linspace(-half, half, GRID_N)
    dx = grid[1] - grid[0]
    logp = np.zeros(GRID_N)
    for u, w in zip(units, _weights(units)):
        logp += w * np.log(t_gauss_pdf(grid[0] - u.a, dx, GRID_N, u.prior.lam, u.prior.nu, u.s))
    logp -= logp.max()
    cdf = np.cumsum(np.exp(logp))
    cdf /= cdf[-1]
    lo, hi = np.interp([0.025, 0.975], cdf, grid)
    k = int(np.argmax(logp))
    a, b = max(k - 8, 0), min(k + 9, GRID_N)
    if b - a < 4:
        return float(grid[k]), float(lo), float(hi)
    spl = CubicSpline(grid[a:b], logp[a:b])
    return _golden_max(spl, grid[max(k - 1, 0)], grid[min(k + 1, GRID_N - 1)]), float(lo), float(hi)


def _golden_max(f, a, b, tol=1e-9):
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return float((a + b) / 2)


def _names(units):
    return ", ".join(u.cat for u in units)


def estimate_scale(rulers, catalogue: dict) -> ScaleEstimate:
    """rulers: iterable of objects with .category and .length_px."""
    rulers = list(rulers)
    if not rulers:
        return ScaleEstimate(None, reason=f"no rulers: {FIX_HINT}")
    defaults = catalogue.get("known_defaults", {})
    lengths, priors, skipped = {}, {}, 0
    for x in rulers:
        cat, y = getattr(x, "category", None), valid_length(getattr(x, "length_px", None))
        entry = catalogue["rulers"].get(cat) if isinstance(cat, str) else None
        if entry is None or y is None:
            skipped += 1
            continue
        if cat not in priors:
            priors[cat] = ruler_prior(entry, defaults)
        if priors[cat] is None:
            skipped += 1
            continue
        lengths.setdefault(cat, []).append(y)
    skip = f"; skipped {skipped} ruler(s) with an unknown category or invalid length" if skipped else ""
    if not lengths:
        return ScaleEstimate(None, reason=f"no usable rulers{skip}: {FIX_HINT}")

    units = [make_unit(c, priors[c], v) for c, v in lengths.items()]
    best = consensus(units)
    if len(best) > 1:
        a, b = set(best[0]), set(best[1])
        return ScaleEstimate(None, reason=f"rulers disagree ({_names([units[i] for i in sorted(a - b)])} vs "
                                          f"{_names([units[i] for i in sorted(b - a)])}): cannot tell which "
                                          "is wrong; remove or re-measure them")
    kept = [units[i] for i in best[0]]
    dropped = [u for i, u in enumerate(units) if i not in best[0]]
    has_known = any(u.prior.known for u in units)
    if has_known and not any(u.prior.known for u in kept):
        return ScaleEstimate(None, reason=f"manufactured rulers ({_names([u for u in dropped if u.prior.known])})"
                                          f" disagree with the looked-up sizes ({_names(kept)}): check them; "
                                          f"{FIX_HINT}")
    if not has_known and len(kept) < 2:
        u = kept[0]
        spread = math.exp(1.96 * math.sqrt(u.prior.var)) - 1
        return ScaleEstimate(None, reason=f"only one looked-up size ({u.cat}, real sizes vary about "
                                          f"+-{spread:.0%}): {FIX_HINT}")

    theta, lo, hi = _posterior(kept)
    s = math.exp(theta)
    ci = (math.exp(lo), math.exp(hi))
    half = max(ci[1] / s - 1, 1 - ci[0] / s)
    n_used = sum(u.n for u in kept)
    notes = []
    if dropped:
        notes.append(f"dropped {_names(dropped)} (disagrees with the rest)")
    n_minor = sum(u.n_dropped for u in kept)
    if n_minor:
        notes.append(f"dropped {n_minor} ruler(s) that disagree with their own category")
    split = [u.cat for u in kept if u.split]
    if split:
        notes.append(f"{', '.join(split)} instances disagree (widened)")
    note = "".join(f"; {t}" for t in notes) + skip
    if half > MAX_HALF_WIDTH and (has_known or STRICT_D013):
        return ScaleEstimate(None, reason=f"95% interval +-{half:.1%} is wider than +-{MAX_HALF_WIDTH:.0%}"
                                          f" ({_names(kept)}{note}): {FIX_HINT}")
    if not has_known:
        return ScaleEstimate(s, ci, n_used, approximate=True,
                             reason=f"approximate: only looked-up sizes ({_names(kept)}), which may all be off "
                                    f"the same way; 95% interval +-{half:.0%}{note}; {FIX_HINT} for a precise "
                                    "scale")
    return ScaleEstimate(s, ci, n_used, reason=f"MAP of {n_used} rulers ({_names(kept)}), "
                                               f"95% interval +-{half:.1%}{note}")
