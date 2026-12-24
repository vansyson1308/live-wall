"""Unit tests of the letters of the replay (livewall/replay/glyphs.py and its atlas)."""
import re
import subprocess
import sys
import unicodedata
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from livewall.replay import glyphs
from livewall.scale import CATALOGUE_PATH

ROOT = Path(__file__).resolve().parents[1]
TONES = "", "\u0300", "\u0301", "\u0303", "\u0309", "\u0323"
LOWER = [unicodedata.normalize("NFC", v + t) for v, t in product("aăâeêioôơuưy", TONES)] + list("bcdđghklmnpqrstvx")
ALPHABET = LOWER + [c.upper() for c in LOWER]


def _glyph(c):
    x, y, w, h, *_ = glyphs._atlas()[1][c]
    return glyphs._atlas()[0][y:y + h, x:x + w]


def test_every_vietnamese_letter_is_there_and_looks_like_no_other():
    """The alphabet has 29 letters, 12 of them vowels with 6 tones: 89 forms in each case. The box for a missing letter
    is in the atlas too, so a letter that the font did not have would be found."""
    assert len(set(ALPHABET)) == 2 * 89 and all(len(c) == 1 for c in ALPHABET)
    known = {}
    for c in [*ALPHABET, *"0123456789", *".,:;!?()-+=/%'\"", *"“”‘’–—…·×¼½²°±→"]:
        g = _glyph(c)
        assert g.max() == 255 and (g > 127).sum() > 60, c
        for other, o in known.items():
            assert g.shape != o.shape or (g != o).any(), f"{c} looks like {other}"
        known[c] = g
    box = _glyph("")
    assert box.any() and not any(g.shape == box.shape and (g == box).all() for g in known.values())


def test_tones_and_hats_are_marks_on_the_same_letter():
    """ấ has more ink above an a, ạ below it. (Not i: it loses its dot. Not y: it goes below the line.)"""
    for c in ALPHABET:
        base, *marks = unicodedata.normalize("NFD", c)
        if base in "iyY" or not set(marks) - {"\u031b"}:
            continue
        (_, _, _, h, _, top, _), (_, _, _, h0, _, top0, _) = (glyphs._atlas()[1][k] for k in (c, base))
        assert (top + h > top0 + h0 + 5) == ("\u0323" in marks), c
        assert "\u031b" in marks or (top < top0 - 5) == (marks != ["\u0323"]), c


def test_composed_and_decomposed_letters_look_the_same():
    text = "Ở đỉnh, bóng có dừng lại không? " + "".join(ALPHABET)
    apart = unicodedata.normalize("NFD", text)
    assert apart != text and glyphs.missing(apart) == glyphs.missing(text) == ""
    a, b = (np.zeros((120, 9000, 3), np.uint8) for _ in range(2))
    glyphs.put(a, text, (10, 80), 40, (255, 255, 255))
    glyphs.put(b, apart, (10, 80), 40, (255, 255, 255))
    assert a.any() and (a == b).all() and glyphs.width(text, 40) == glyphs.width(apart, 40)


@pytest.mark.parametrize("cap", [11, 28, 46, 70])
def test_a_letter_is_as_high_as_asked_and_stands_on_the_line(cap):
    img = np.zeros((200, 200, 3), np.uint8)
    glyphs.put(img, "H", (50, 150), cap, (0, 200, 100))
    ys, xs = np.nonzero(img[..., 1] > 100)
    assert abs(ys.max() + 1 - 150) <= 1 and abs(ys.max() + 1 - ys.min() - cap) <= 1
    assert abs(xs.min() - 50) <= 0.15 * cap + 1
    assert not img[..., 0].any() and img[..., 1].max() == 200


def test_text_stays_legible_on_a_line_and_is_cut_at_the_edge():
    img = np.full((60, 200, 3), 200, np.uint8)
    glyphs.put(img, "H", (50, 50), 40, (255, 255, 255))
    u = np.flatnonzero((img[30] == 255).all(axis=1))[0]
    assert not img[30, u - 5:u - 2].any()                              # dark round the letter
    for at in ((-20, 30), (190, 30), (50, 5), (50, 90), (900, 30), (50, -900)):
        glyphs.put(img, "Sơ đồ", at, 40, (255, 255, 255))
    assert img.shape == (60, 200, 3)


def test_an_unknown_letter_is_a_box_and_can_be_asked_for():
    assert glyphs.missing("Sơ đồ 字 1") == "字" and glyphs.width("字", 40) == glyphs.width("\uffff", 40)


def test_everything_the_package_needs_is_in_the_wheel():
    """The patterns of pyproject.toml, held against the files. (An installed wheel was tried by hand: PR text.)"""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    patterns = re.findall(r'"([^"]+)"', re.search(r'^"livewall\.replay" = \[(.*)\]$', text, re.M)[1])
    package = ROOT / "livewall/replay"
    packed = {f for p in patterns for f in package.glob(p)}
    files = {f for f in package.rglob("*") if f.is_file() and f.suffix not in (".py", ".pyc")}
    assert files and files <= packed
    patterns = re.findall(r'"([^"]+)"', re.search(r'^"livewall" = \[(.*)\]$', text, re.M)[1])
    data = {f for f in (ROOT / "livewall/data").rglob("*") if f.is_file()}
    assert CATALOGUE_PATH in data and data <= {f for p in patterns for f in (ROOT / "livewall").glob(p)}
    assert "Bitstream Vera" in (package / "font/LICENSE").read_text(encoding="utf-8")


def test_the_letters_need_no_font_tool():
    subprocess.run([sys.executable, "-c", "import sys; from livewall.replay import glyphs; glyphs.width('Sơ đồ', 40); "
                    "assert 'PIL' not in sys.modules"], check=True, cwd=ROOT)
