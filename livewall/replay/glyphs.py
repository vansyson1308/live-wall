"""Vietnamese text in a picture. Agent-owned (system side).

    put(img, "Sơ đồ", (60, 80), 46, (255, 255, 255))       46 px from the line to the top of an H
    width("Sơ đồ", 46)                                      how many px it takes

cv2.putText knows only ASCII, and a font of the computer may not have our letters or may not be there. So the letters
are drawn beforehand (tools/make_glyphs.py) into font/atlas.png, from DejaVu Sans Bold; font/LICENSE is its licence.
atlas.json has for each letter [x, y, w, h] in the atlas, its top left corner from the pen on the line, and how far the
pen goes on. Letters may come composed or decomposed (NFC, NFD): both look the same. A letter that the atlas does not
have is a box, as in the font itself.
"""
from __future__ import annotations

import json
import unicodedata
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

FONT = Path(__file__).resolve().parent / "font"
HALO = 0.25                  # dark edge round the letters, in letter heights: they stay legible on a line


@lru_cache(maxsize=1)
def _atlas():
    sheet = cv2.imdecode(np.frombuffer((FONT / "atlas.png").read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    text = json.loads((FONT / "atlas.json").read_text(encoding="utf-8"))
    boxes = text["glyphs"].values()
    return sheet, text["glyphs"], text["cap"], -min(g[5] for g in boxes), max(g[5] + g[3] for g in boxes)


def missing(text: str) -> str:
    """The letters of `text` that would be boxes."""
    return "".join(c for c in unicodedata.normalize("NFC", text) if c not in _atlas()[1])


def width(text: str, cap_px: float) -> int:
    return _line(text, cap_px)[0].shape[1]


@lru_cache(maxsize=256)
def _line(text: str, cap_px: float):
    """(letters, letters with their dark edge, height of the line above their lower end), both 0..1."""
    sheet, glyphs, cap, up, down = _atlas()
    row = [glyphs.get(c, glyphs[""]) for c in unicodedata.normalize("NFC", text)]
    edge = round(cap * HALO)
    img = np.zeros((up + down + 2 * edge, sum(g[6] for g in row) + 2 * edge), np.uint8)
    pen = edge
    for x, y, w, h, left, top, step in row:
        at = max(pen + left, 0)
        part = img[edge + up + top:edge + up + top + h, at:at + w]
        np.maximum(part, sheet[y:y + h, x:x + part.shape[1]], out=part)
        pen += step
    dark = cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge + 1,) * 2))
    s = cap_px / cap
    size = max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))
    out = [cv2.resize(a, size, interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255 for a in (img, dark)]
    for a in out:
        a.setflags(write=False)
    return *out, round((edge + up) * s), round(edge * s)


def put(img: np.ndarray, text: str, at, cap_px: float, colour) -> None:
    """Write into `img` (BGR). at: where the line starts, the lower left corner of an H. What is outside is cut."""
    ink, dark, up, edge = _line(text, cap_px)
    x, y = round(at[0]) - edge, round(at[1]) - up
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + ink.shape[1], img.shape[1]), min(y + ink.shape[0], img.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    part = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
    under = img[y0:y1, x0:x1]
    under[:] = np.rint(under * (1 - dark[part]) + np.float32(colour) * ink[part])
