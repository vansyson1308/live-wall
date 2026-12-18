"""Acceptance gates (acceptance.yaml). Slow: run with `pytest -m acceptance`.

Gates of milestones <= the current milestone (file MILESTONE) must PASS; later milestones
are reported, not enforced, so the bench is useful from day one without lying about status.
"""
from pathlib import Path

import pytest

from livewall.bench import check_gates, main

ROOT = Path(__file__).resolve().parents[1]


def _ms(m: str) -> int:
    return int(m.lstrip("M"))


@pytest.mark.acceptance
def test_gates():
    current = _ms((ROOT / "MILESTONE").read_text().strip())
    report, rows = main(quiet=True)
    enforced = [(g, v, r) for g, v, r in rows if r != "PENDING_HW" and _ms(g["milestone"]) <= current]
    bad = [f"{g['id']} {g['metric']}={v} ({r}, target {g['op']} {g['value']})" for g, v, r in enforced if r != "PASS"]
    assert not bad, "acceptance gates failing:\n" + "\n".join(bad)
