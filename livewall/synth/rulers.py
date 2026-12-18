"""Synthetic accidental-ruler scenes for wall/floor auto-scale (MAGE, arXiv 2612.17342). PROTECTED.

A scene = a plane already rectified up to one unknown scale s_true (metres per rectified pixel), plus
rulers: (category, measured length in rectified px). The system must recover s with an honest 95%
interval, or refuse. Truth is drawn from the protected catalogue; the system reads the same priors.

World model (what makes this harder than independent rulers):
- all instances of a category in one room share ONE true size (same desks, same doors) -> rulers of a
  category are correlated, so stacking them must not shrink the uncertainty like 1/sqrt(n);
- manufactured items (kind: known) vary only within tolerance;
- endpoints are found to ~1 px per end, so short rulers are noisy;
- R2 adds misidentified (A3/A5 taken for A4, 30 cm tile for 60 cm) and truncated (occluded) rulers;
- R3 reproduces MAGE's KITTI failure: every category in the room sits at the same extreme of its
  distribution, so the data cannot reveal the bias; only an honest interval (or a refusal) is right;
- R4 cannot be solved: no rulers, one wide-prior ruler, or two exact rulers that disagree.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

CATALOGUE_PATH = Path(__file__).resolve().parents[1] / "data" / "ruler_catalogue.yaml"
ENDPOINT_SD_PX = 1.0
RECTIFY_RESIDUAL = 0.004      # relative length error left by plane rectification
SCALE_SUITES = ("R1_clean", "R2_outliers", "R3_correlated_bias", "R4_unsolvable")


def load_catalogue(path=CATALOGUE_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


@dataclass
class RulerObs:
    category: str
    length_px: float
    # diagnostics, never given to the system:
    true_m: float = field(default=0.0, repr=False)
    outlier: str = field(default="", repr=False)


@dataclass
class ScaleScene:
    suite: str
    seed: int
    s_true: float                  # metres per rectified px
    rulers: list
    solvable: bool


def _true_sizes(cat, names, rng, extreme=0):
    """One true size per category. extreme=+1/-1 pushes sample categories to their max/min."""
    out = {}
    lam0 = cat["known_defaults"]["lambda0"]
    for n in names:
        c = cat["rulers"][n]
        if c["kind"] == "known":
            out[n] = c["L0"] * float(np.exp(rng.normal(0, 0.5 * c.get("lambda0", lam0))))
        else:
            v = np.asarray(c["values"], float)
            out[n] = float(v.max() if extreme > 0 else v.min() if extreme < 0 else rng.choice(v))
    return out


def _measure(L, s, rng):
    y = L / s
    y = y * float(np.exp(rng.normal(0, RECTIFY_RESIDUAL)))
    return float(max(1.0, y + rng.normal(0, np.sqrt(2) * ENDPOINT_SD_PX)))


MIN_KNOWN_PX = 150.0   # R1/R2 are solvable by construction: manufactured rulers span >= this in total


def make_scene(suite: str, seed: int, cat=None) -> ScaleScene:
    cat = cat or load_catalogue()
    rng = np.random.default_rng([zlib.crc32(suite.encode()), int(seed)])   # str hash() is salted per process
    for _ in range(100):
        sc = _draw(suite, seed, cat, rng)
        if suite not in ("R1_clean", "R2_outliers"):
            return sc
        span = sum(r.length_px for r in sc.rulers
                   if not r.outlier and cat["rulers"][r.category]["kind"] == "known")
        if span >= MIN_KNOWN_PX:
            return sc
    return sc


def _draw(suite, seed, cat, rng) -> ScaleScene:
    s = float(np.exp(rng.uniform(np.log(0.002), np.log(0.008))))
    known = [k for k, v in cat["rulers"].items() if v["kind"] == "known"]
    samples = [k for k, v in cat["rulers"].items() if v["kind"] == "samples"]
    rulers, solvable = [], True

    def add(names, counts, sizes, p_out=0.0):
        for n, c in zip(names, counts):
            for _ in range(c):
                L, tag = sizes[n], ""
                if rng.random() < p_out:
                    if rng.random() < 0.5:
                        f = {"a4_long": 1.414, "a4_short": 1.414, "tile_60": 0.5}.get(n, float(rng.choice([0.707, 1.414])))
                        L, tag = L * f, "misidentified"
                    else:
                        L, tag = L * float(rng.uniform(0.55, 0.9)), "truncated"
                rulers.append(RulerObs(str(n), _measure(L, s, rng), L, tag))

    if suite in ("R1_clean", "R2_outliers"):
        k = int(rng.integers(1, 3))
        m = int(rng.integers(1, 3))
        names = list(rng.choice(known, k, replace=False)) + list(rng.choice(samples, m, replace=False))
        counts = [int(rng.integers(1, 4)) for _ in names]
        add(names, counts, _true_sizes(cat, names, rng), p_out=0.25 if suite == "R2_outliers" else 0.0)
        if suite == "R2_outliers":       # keep at least two clean known rulers so the scene is solvable
            n0 = names[0]
            add([n0, n0], [1, 1], _true_sizes(cat, [n0], rng))
    elif suite == "R3_correlated_bias":
        names = list(rng.choice(samples, int(rng.integers(2, 4)), replace=False))
        counts = [int(rng.integers(2, 5)) for _ in names]
        add(names, counts, _true_sizes(cat, names, rng, extreme=int(rng.choice([-1, 1]))))
    elif suite == "R4_unsolvable":
        solvable = False
        case = int(rng.integers(0, 3))
        if case == 1:
            n = str(rng.choice(samples))
            add([n], [1], _true_sizes(cat, [n], rng))
        elif case == 2:
            a, b = rng.choice(known, 2, replace=False)
            sz = _true_sizes(cat, [a, b], rng)
            sz[b] *= float(rng.choice([0.6, 1.6]))
            add([a, b], [1, 1], sz)
    else:
        raise KeyError(suite)
    rng.shuffle(rulers)
    return ScaleScene(suite, seed, s, rulers, solvable)


def iter_scale_suite(suite: str, seeds=range(200)):
    cat = load_catalogue()
    for sd in seeds:
        yield make_scene(suite, sd, cat)
