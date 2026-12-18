"""Sketch -> template metrics. PROTECTED. Definitions: docs/ACCEPTANCE.md §4."""
from __future__ import annotations

import numpy as np


def sketch_metrics(rows) -> dict:
    """rows: list of (Sketch, SketchResult, seconds)."""
    sup = [(s, r) for s, r, _ in rows if s.template is not None]
    uns = [(s, r) for s, r, _ in rows if s.template is None]
    correct = [(s, r) for s, r in sup if r is not None and r.template == s.template]
    ang, ln = [], []
    for s, r in correct:
        if "angle_deg" in s.params:
            a = (r.params or {}).get("angle_deg")
            ang.append(90.0 if a is None or not np.isfinite(a) else abs(float(a) - s.params["angle_deg"]))
        if "length" in s.params:
            L = (r.params or {}).get("length")
            ln.append(1.0 if L is None or not np.isfinite(L) else abs(float(L) / s.params["length"] - 1))
    lat = [dt for _, _, dt in rows]
    return {"template_acc": len(correct) / len(sup) if sup else float("nan"),
            "angle_mae_deg": float(np.mean(ang)) if ang else float("nan"),
            "length_rel_mae": float(np.mean(ln)) if ln else float("nan"),
            "unsupported_reject_rate": float(np.mean([r is None or r.template is None for _, r in uns])) if uns else float("nan"),
            "false_reject_rate": float(np.mean([r is None or r.template is None for _, r in sup])) if sup else float("nan"),
            "p95_latency_s": float(np.percentile(lat, 95)) if lat else float("nan"),
            "n_supported": len(sup), "n_unsupported": len(uns)}
