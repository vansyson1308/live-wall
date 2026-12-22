"""Acceptance gates (acceptance.yaml). Slow: run with `pytest -m acceptance`. PROTECTED.

Gates of milestones <= the current milestone (file MILESTONE) must PASS; later milestones
are reported, not enforced, so the bench is useful from day one without lying about status.
"""
from pathlib import Path

import json

import pytest

from livewall.bench import check_gates, main

ROOT = Path(__file__).resolve().parents[1]


def _ms(m: str) -> int:
    return int(m.lstrip("M"))


@pytest.mark.acceptance
def test_gates():
    current = _ms((ROOT / "MILESTONE").read_text().strip())
    report, rows = main(quiet=True)
    enforced = [(g, v, r) for g, v, r in rows if r != "PENDING_HW" and not r.startswith("SKIP_MACHINE") and _ms(g["milestone"]) <= current]
    bad = [f"{g['id']} {g['metric']}={v} ({r}, target {g['op']} {g['value']})" for g, v, r in enforced if r != "PASS"]
    assert not bad, "acceptance gates failing:\n" + "\n".join(bad)


@pytest.mark.acceptance
def test_no_regression_against_ratchet():
    """reports/RATCHET.json lists gates that passed at the last QC sign-off; none may fail now."""
    ratchet = json.loads((ROOT / "reports" / "RATCHET.json").read_text())["passing"]
    _, rows = main(quiet=True, write=False)
    res = {g["id"]: r for g, _, r in rows}
    lost = [gid for gid in ratchet if not res.get(gid, "").replace("SKIP_MACHINE(PASS)", "PASS") == "PASS"]
    assert not lost, f"previously passing gates now fail: {lost}"
