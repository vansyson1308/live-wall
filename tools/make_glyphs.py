"""Draws livewall/replay/font/atlas.png and atlas.json, the letters of livewall/replay/glyphs.py. Development only.

    python tools/make_glyphs.py /usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
    python tools/make_glyphs.py BeVietnamPro-SemiBold.ttf livewall/studio/font "Be Vietnam Pro SemiBold"

Needs Pillow, which LiveWall itself does not. The first font is DejaVu Sans Bold 2.37 (Debian package fonts-dejavu-core).
The second one, for the studio, is Be Vietnam Pro from github.com/google/fonts, ofl/bevietnampro. The licence of each is
beside its atlas. The entry "" is the box that the font draws for a letter it does not have.
"""
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

EM, WIDTH, GAP = 96, 2048, 2
VOWELS = "aăâeêioôơuưy"
TONES = ["", "\u0300", "\u0301", "\u0303", "\u0309", "\u0323"]          # none, huyền, sắc, ngã, hỏi, nặng
VIETNAMESE = [unicodedata.normalize("NFC", v + tone) for v in VOWELS for tone in TONES] + list("bcdđghklmnpqrstvx")
SIGNS = "“”‘’–—…·×¼½²°±→"
LETTERS = sorted({c for v in VIETNAMESE for c in (v, v.upper())} | {chr(c) for c in range(0x20, 0x7F)} | set(SIGNS))


def main(font_file: str, out: Path, name: str = "DejaVu Sans Bold 2.37") -> None:
    font = ImageFont.truetype(font_file, EM, layout_engine=ImageFont.Layout.BASIC)
    glyphs, rows, x, y, tall = {}, [], 0, 0, 0
    for c in ["", *(c for c in LETTERS if _has(font, c))]:
        drawn = c or "\uffff"
        left, top, right, bottom = font.getbbox(drawn, anchor="ls")
        w, h = right - left, bottom - top
        if x + w > WIDTH:
            x, y, tall = 0, y + tall + GAP, 0
        glyphs[c] = [x, y, w, h, left, top, round(font.getlength(drawn))]          # left, top: from the pen on the line
        if w and h:
            rows.append((x, y, -left, -top, drawn))
        x, tall = x + w + GAP, max(tall, h)
    atlas = Image.new("L", (WIDTH, y + tall), 0)
    for x, y, dx, dy, c in rows:
        ImageDraw.Draw(atlas).text((x + dx, y + dy), c, fill=255, font=font, anchor="ls")
    atlas = atlas.point([(v + 8) // 17 * 17 for v in range(256)])             # 16 greys are enough, at half the size
    out.mkdir(parents=True, exist_ok=True)
    atlas.save(out / "atlas.png", optimize=True)
    cap = -glyphs["H"][5]
    lines = ",\n".join(f" {json.dumps(c, ensure_ascii=False)}: {json.dumps(g)}" for c, g in glyphs.items())
    head = f'{{"font": "{name}", "em": {EM}, "cap": {cap}, "glyphs": {{'
    (out / "atlas.json").write_text(f"{head}\n{lines}\n}}}}\n", encoding="utf-8", newline="\n")
    print(f"{len(glyphs)} glyphs, {atlas.size[0]}x{atlas.size[1]} px, {(out / 'atlas.png').stat().st_size} bytes, "
          f"{np.count_nonzero(np.asarray(atlas))} px of ink")


def _has(font, c: str) -> bool:
    """Not the box for a letter that is missing."""
    box = "\uffff"
    return c == " " or font.getlength(c) != font.getlength(box) or bytes(font.getmask(c)) != bytes(font.getmask(box))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else
         Path(__file__).resolve().parents[1] / "livewall" / "replay" / "font", *sys.argv[3:4])
