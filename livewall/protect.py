"""Owner/QC only: (re)write PROTECTED.sha256 after an approved change to the referee."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ["livewall/synth/**/*.py", "livewall/metrics/**/*.py", "livewall/bench.py", "livewall/feasibility.py",
            "livewall/geometry.py", "livewall/protect.py", "tests/test_acceptance.py", "tests/test_harness.py",
            "livewall/data/*.yaml", "acceptance.yaml", "MILESTONE", "reports/RATCHET.json"]


def files():
    out = set()
    for p in PATTERNS:
        out |= {f for f in ROOT.glob(p) if f.is_file() and "__pycache__" not in f.parts}
    return sorted(out)


def main():
    lines = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT).as_posix()}" for f in files()]
    (ROOT / "PROTECTED.sha256").write_text("\n".join(lines) + "\n")
    print(f"PROTECTED.sha256: {len(lines)} files")
