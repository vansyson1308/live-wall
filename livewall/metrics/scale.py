"""Auto-scale metrics. PROTECTED. Definitions: docs/ACCEPTANCE.md §2b."""
from __future__ import annotations

import numpy as np

INF = float("inf")


def scale_metrics(pairs) -> dict:
    """pairs: list of (ScaleScene, ScaleEstimate).
    rel_err = |s_hat / s_true - 1| (refusal on a solvable scene = inf).
    p95_rel_err_accepted = the same over scenes it did not refuse (refusals are gated separately).
    covered = s_true inside the reported 95% interval (no interval = not covered).
    honest  = refused, or covered (what matters when the data cannot reveal a bias)."""
    errs, cov, refused, honest = [], [], [], []
    for sc, est in pairs:
        ref = est is None or est.scale is None
        refused.append(ref)
        if ref:
            errs.append(INF)
            cov.append(False)
            honest.append(True)
            continue
        errs.append(abs(est.scale / sc.s_true - 1))
        ok = est.ci95 is not None and est.ci95[0] <= sc.s_true <= est.ci95[1]
        cov.append(bool(ok))
        honest.append(bool(ok))
    e = np.array(errs)
    acc = ~np.array(refused)
    ea = e[acc]
    return {"median_rel_err": float(np.median(e)),
            "p95_rel_err": float(np.percentile(e, 95, method="higher")),
            "p95_rel_err_accepted": float(np.percentile(ea, 95, method="higher")) if acc.any() else float("nan"),
            "coverage95": float(np.mean(np.array(cov)[acc])) if acc.any() else float("nan"),
            "refuse_rate": float(np.mean(refused)),
            "honest_rate": float(np.mean(honest)),
            "n": len(pairs)}
