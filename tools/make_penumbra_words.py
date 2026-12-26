"""Draws the words of the field scene for integrations/penumbra/studio: project/words.png. Agent-owned.

    python tools/make_penumbra_words.py [--check]

One row for each of livewall.studio.penumbra.rows(), in the studio's own letters, each in the middle of its row. --check writes
nothing and says whether the file is up to date: after a change of a sentence, run it without. The sizes are repeated in
wall.wgsl; tests/test_studio_penumbra.py compares them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livewall.studio import penumbra, text  # noqa: E402

SHEET = Path(__file__).resolve().parents[1] / "integrations" / "penumbra" / "studio" / "project" / "words.png"
CAP, WIDTH, ROW, FOOT = 40, 1856, 92, 66                      # px: an H, the sheet, a row, from its top to the foot of an H


def draw() -> np.ndarray:
    names = penumbra.rows()
    out = np.zeros((len(names) * ROW, WIDTH), np.uint8)
    for i, name in enumerate(names):
        if name:
            ink, down = text.line(name, CAP)
            x, y = (WIDTH - round(text.width(name, CAP))) // 2, i * ROW + FOOT - (ink.shape[0] - down)
            if x < 0:
                raise ValueError(f"too long for a row: {name!r}")
            used = np.flatnonzero(ink.max(1))
            if y + used[0] <= i * ROW or y + used[-1] >= (i + 1) * ROW - 1:
                raise ValueError(f"too high for a row: {name!r}")
            part = ink[used[0]:used[-1] + 1]
            part = part[:, :WIDTH - x]
            out[y + used[0]:y + used[-1] + 1, x:x + part.shape[1]] = part
    return out


def main() -> int:
    sheet = draw()
    if "--check" in sys.argv[1:]:
        old = cv2.imdecode(np.frombuffer(SHEET.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED) if SHEET.exists() else None
        same = old is not None and old.shape == sheet.shape and bool((old == sheet).all())
        print("words.png is up to date" if same else "words.png is old: run tools/make_penumbra_words.py")
        return 0 if same else 1
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    SHEET.write_bytes(cv2.imencode(".png", sheet, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tobytes())
    print(f"{SHEET.name}: {len(penumbra.rows())} rows, {sheet.shape[1]} x {sheet.shape[0]} px, {SHEET.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
