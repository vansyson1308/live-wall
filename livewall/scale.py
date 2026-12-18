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
  ~1 px per endpoint, independent per instance.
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
- RANSAC (one-ruler hypotheses + local refit) drops misidentified / truncated rulers. If the
  manufactured rulers split into two groups of equal support, the data cannot say which is wrong:
  refuse.

Refusal (None + reason): no rulers; one looked-up category only (its spread is the answer's spread);
manufactured rulers that disagree; and D-013's rule "the 95% interval is wider than +-5%". The width
rule is applied to every scene that contains a manufactured ruler. Scenes made only of looked-up sizes
from >= 2 categories get the MAP with an honest (wide) interval and a reason that says the scale is
approximate and how to fix it, unless STRICT_D013 is True (then they are refused on width as well;
see docs/QUESTIONS.md Q-3 for why that is not the default yet).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import CubicSpline
from scipy.signal import fftconvolve

CATALOGUE_PATH = Path(__file__).resolve().parent / "data" / "ruler_catalogue.yaml"

ENDPOINT_SD_PX = 1.0        # endpoint localisation SD per end (px)
RECTIFY_REL_SD = 0.004      # relative length error left by plane rectification, per ruler
MAX_HALF_WIDTH = 0.05       # D-013: refuse when the 95% interval is wider than +-5%
STRICT_D013 = False         # True = refuse on width for every scene (D-013 as written), see Q-3
OUTLIER_K = 3.0             # RANSAC inlier threshold in standard deviations
GRID_N = 6001               # MAGE: grid of 6001 values + golden-section MAP
FIX_HINT = "put an A4 sheet on the wall"


@dataclass
class ScaleEstimate:
    scale: float | None               # metres per rectified px; None = refused
    ci95: tuple | None = None         # (lo, hi) metres per px
    n_used: int = 0
    reason: str = ""


@dataclass(frozen=True)
class RulerPrior:
    """Student-t prior of a category's true size in log metres."""
    mu: float
    lam: float
    nu: float
    known: bool

    @property
    def var(self) -> float:
        """Variance used for inlier tests (Student-t variance; nu <= 2 -> (3 lambda)^2)."""
        return self.lam ** 2 * self.nu / (self.nu - 2) if self.nu > 2 else (3 * self.lam) ** 2


@dataclass(frozen=True)
class _Obs:
    cat: str
    z: float          # log length_px
    sig: float        # measurement SD of z
    prior: RulerPrior

    @property
    def a(self) -> float:            # one-ruler estimate of theta = log(L / length_px)
        return self.prior.mu - self.z

    @property
    def var(self) -> float:          # variance of that estimate (size prior + measurement)
        return self.prior.var + self.sig ** 2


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


def _categories(obs, idx):
    """Pool the instances of each category in idx: {cat: (prior, m_c, s_c, n)}."""
    out = {}
    for c in dict.fromkeys(obs[i].cat for i in idx):
        mem = [obs[i] for i in idx if obs[i].cat == c]
        w = np.array([1 / o.sig ** 2 for o in mem])
        z = np.array([o.z for o in mem])
        out[c] = (mem[0].prior, float(np.sum(w * z) / w.sum()), float(1 / math.sqrt(w.sum())), len(mem))
    return out


def _weights(cats) -> dict:
    """Evidence weight per category: 1 for manufactured, 1/k for k looked-up categories (shared bias)."""
    k = sum(1 for p, *_ in cats.values() if not p.known)
    return {c: (1.0 if p.known else 1.0 / k) for c, (p, *_) in cats.items()}


def _pool(obs, idx):
    """Gaussian approximation of the posterior from the rulers in idx: (theta, variance)."""
    cats = _categories(obs, idx)
    wt = _weights(cats)
    num = den = 0.0
    for c, (p, m, s, _) in cats.items():
        prec = wt[c] / (p.var + s ** 2)
        num += prec * (p.mu - m)
        den += prec
    return num / den, 1.0 / den


def _consensus(obs, theta, var, k):
    return [i for i, o in enumerate(obs) if abs(o.a - theta) <= k * math.sqrt(o.var + var)]


def ransac(obs, k=None):
    """Best consensus set from one-ruler hypotheses with local refit.
    Score: manufactured inliers, then all inliers, then the truncated (MSAC) cost."""
    k = OUTLIER_K if k is None else k
    best, best_key = [], None
    for j in range(len(obs)):
        theta, var, inl = obs[j].a, obs[j].var, None
        for _ in range(6):
            new = _consensus(obs, theta, var, k)
            if not new or new == inl:
                break
            inl = new
            theta, var = _pool(obs, inl)
        if not inl:
            continue
        cost = sum(min((o.a - theta) ** 2 / (o.var + var), k * k) for o in obs)
        key = (sum(obs[i].prior.known for i in inl), len(inl), -cost)
        if best_key is None or key > best_key:
            best, best_key = inl, key
    return best


def _posterior(obs, idx):
    """Grid posterior of theta from the rulers in idx -> (theta_map, lo, hi) in log space."""
    cats = _categories(obs, idx)
    wt = _weights(cats)
    theta0, var = _pool(obs, idx)
    half = float(np.clip(12 * math.sqrt(var), 0.02, 1.5))
    grid = theta0 + np.linspace(-half, half, GRID_N)
    dx = grid[1] - grid[0]
    logp = np.zeros(GRID_N)
    for c, (p, m, s, _) in cats.items():
        logp += wt[c] * np.log(t_gauss_pdf(grid[0] - (p.mu - m), dx, GRID_N, p.lam, p.nu, s))
    logp -= logp.max()
    post = np.exp(logp)
    cdf = np.cumsum(post)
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


def _names(obs, idx):
    return ", ".join(dict.fromkeys(obs[i].cat for i in idx))


def estimate_scale(rulers, catalogue: dict) -> ScaleEstimate:
    """rulers: iterable of objects with .category and .length_px."""
    rulers = list(rulers)
    if not rulers:
        return ScaleEstimate(None, reason=f"no rulers: {FIX_HINT}")
    defaults = catalogue.get("known_defaults", {})
    priors = {}
    obs = []
    for x in rulers:
        entry = catalogue["rulers"].get(x.category)
        y = float(x.length_px)
        if entry is None or not np.isfinite(y) or y <= 1.0:
            continue
        if x.category not in priors:
            priors[x.category] = ruler_prior(entry, defaults)
        if priors[x.category] is not None:
            obs.append(_Obs(x.category, math.log(y), measurement_sd(y), priors[x.category]))
    if not obs:
        return ScaleEstimate(None, reason=f"no usable rulers (unknown categories or bad lengths): {FIX_HINT}")

    inl = ransac(obs)
    n_known = sum(obs[i].prior.known for i in inl)
    out_known = [i for i, o in enumerate(obs) if o.prior.known and i not in inl]
    if out_known:
        sub = [obs[i] for i in out_known]
        alt = ransac(sub)
        if len(alt) >= n_known:
            grp = [out_known[i] for i in alt]
            return ScaleEstimate(None, reason=f"manufactured rulers disagree ({_names(obs, inl)} vs "
                                              f"{_names(obs, grp)}): cannot tell which is wrong; "
                                              "remove or re-measure them")
    cats = _categories(obs, inl)
    has_known = any(o.prior.known for o in obs)
    if not has_known and len(cats) < 2:
        c = next(iter(cats))
        spread = math.exp(1.96 * math.sqrt(cats[c][0].var)) - 1
        return ScaleEstimate(None, reason=f"only one looked-up size ({c}, real sizes vary about "
                                          f"+-{spread:.0%}): {FIX_HINT}")

    theta, lo, hi = _posterior(obs, inl)
    s = math.exp(theta)
    ci = (math.exp(lo), math.exp(hi))
    half = max(ci[1] / s - 1, 1 - ci[0] / s)
    dropped = len(obs) - len(inl)
    note = f"; dropped {dropped} outlier ruler(s)" if dropped else ""
    if half > MAX_HALF_WIDTH and (has_known or STRICT_D013):
        return ScaleEstimate(None, reason=f"95% interval +-{half:.1%} is wider than +-{MAX_HALF_WIDTH:.0%}"
                                          f" ({_names(obs, inl)}{note}): {FIX_HINT}")
    if not has_known:
        return ScaleEstimate(s, ci, len(inl), reason=f"approximate: only looked-up sizes ({_names(obs, inl)}), "
                                                     f"which may all be off the same way; 95% interval "
                                                     f"+-{half:.0%}{note}; {FIX_HINT} for a precise scale")
    return ScaleEstimate(s, ci, len(inl), reason=f"MAP of {len(inl)} rulers ({_names(obs, inl)}), "
                                                 f"95% interval +-{half:.1%}{note}")
