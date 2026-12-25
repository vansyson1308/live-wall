"""Vietnamese letters for the wall and for the laptop's panel. Agent-owned (system side).

    line("Ở chính giữa", 40)    (letters 0..255, height of the line above their lower edge), 40 px to the top of an H
    width("Ở chính giữa", 40)   px

The letters are drawn beforehand, as in livewall/replay/glyphs.py, by the same tool (tools/make_glyphs.py). The font here is
Be Vietnam Pro SemiBold, made for Vietnamese: open shapes, and accents that stay apart at the back of a room. Its licence is
font/OFL.txt. It has no arrows: they are drawn as shapes. A letter that is not there would be a box: `missing` finds them,
and a test asks it about every text of the studio.
"""
from __future__ import annotations

import json
import unicodedata
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

FONT = Path(__file__).resolve().parent / "font"


@lru_cache(maxsize=1)
def _atlas():
    sheet = cv2.imdecode(np.frombuffer((FONT / "atlas.png").read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    text = json.loads((FONT / "atlas.json").read_text(encoding="utf-8"))
    boxes = text["glyphs"].values()
    return sheet, text["glyphs"], text["cap"], -min(g[5] for g in boxes), max(g[5] + g[3] for g in boxes)


def missing(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFC", text) if c not in _atlas()[1])


@lru_cache(maxsize=512)
def line(text: str, cap_px: float) -> tuple[np.ndarray, int]:
    sheet, glyphs, cap, up, down = _atlas()
    row = [glyphs.get(c, glyphs[""]) for c in unicodedata.normalize("NFC", text)]
    img = np.zeros((up + down, max(sum(g[6] for g in row), 1) + cap // 4), np.uint8)
    pen = 0
    for x, y, w, h, left, top, step in row:
        at = max(pen + left, 0)
        part = img[up + top:up + top + h, at:at + w]
        np.maximum(part, sheet[y:y + h, x:x + part.shape[1]], out=part)
        pen += step
    s = cap_px / cap
    size = max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))
    out = cv2.resize(img, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    out.setflags(write=False)
    return out, round(down * s)


def width(text: str, cap_px: float) -> float:
    _, glyphs, cap, *_ = _atlas()
    return sum(glyphs.get(c, glyphs[""])[6] for c in unicodedata.normalize("NFC", text)) * cap_px / cap


def put(img: np.ndarray, text: str, at, cap_px: float, bgr, alpha: float = 1.0) -> None:
    """Write into a uint8 BGR picture. at: where the line starts, the lower left corner of an H. What is outside is cut."""
    ink, down = line(text, cap_px)
    x, y = round(at[0]), round(at[1]) - (ink.shape[0] - down)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + ink.shape[1], img.shape[1]), min(y + ink.shape[0], img.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    a = ink[y0 - y:y1 - y, x0 - x:x1 - x, None].astype(np.float32) * (alpha / 255)
    under = img[y0:y1, x0:x1]
    under[:] = np.rint(under * (1 - a) + np.float32(bgr) * a)
