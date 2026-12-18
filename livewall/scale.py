"""Auto-scale from accidental rulers (MAGE, arXiv 2612.17342). Agent-owned (system side).

Given rulers measured on a plane rectified up to one scale, return metres per rectified pixel with an
honest 95% interval, or refuse (None + reason). Gates AC-2.9..2.14 (docs/ACCEPTANCE.md §2b).

Baseline: median of (nominal size / measured length). No outlier handling, no interval, no
correlation model -> it fails coverage, R2 and refusal. MAGE's recipe (log-space Student-t per
ruler, uniform prior, RANSAC, grid + golden-section MAP) plus a per-category shared size is the
direction; see docs/SPEC.md §5.5.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

CATALOGUE_PATH = Path(__file__).resolve().parent / "data" / "ruler_catalogue.yaml"


@dataclass
class ScaleEstimate:
    scale: float | None               # metres per rectified px; None = refused
    ci95: tuple | None = None         # (lo, hi) metres per px
    n_used: int = 0
    reason: str = ""


def load_catalogue(path=CATALOGUE_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


def nominal_size(entry: dict) -> float:
    return float(entry["L0"]) if entry["kind"] == "known" else float(np.exp(np.mean(np.log(entry["values"]))))


def estimate_scale(rulers, catalogue: dict) -> ScaleEstimate:
    """rulers: iterable of objects with .category and .length_px."""
    r = [x for x in rulers if x.category in catalogue["rulers"]]
    if not r:
        return ScaleEstimate(None, reason="no rulers")
    s = [nominal_size(catalogue["rulers"][x.category]) / x.length_px for x in r]
    m = float(np.median(s))
    return ScaleEstimate(m, (m, m), len(r))
