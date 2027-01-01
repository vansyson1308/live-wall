"""The picture with which a projector is looked at before a lesson: are all four corners on the wall, is a circle round, can
the colours be told apart, can the smallest words be read at the back? Agent-owned (system side).
"""
from __future__ import annotations

from functools import lru_cache

from livewall.studio.contract import ASPECT
from livewall.studio.paint import IVORY, MIST, TURQUOISE, Frame

LAMPS = (("đỏ", (1.0, 0.16, 0.12)), ("xanh lá", (0.16, 0.92, 0.22)), ("xanh dương", (0.16, 0.36, 1.0)))
CORNER, IN, ROUND = 0.16, 0.008, 0.28
SMALL = 0.022                                                 # height of an H: no lesson writes smaller (a test looks at all of them)


@lru_cache(maxsize=1)
def frame() -> Frame:
    f = Frame(bloom=0.0)
    for x, y, right, down in ((IN, IN, 1, 1), (ASPECT - IN, IN, -1, 1), (ASPECT - IN, 1 - IN, -1, -1), (IN, 1 - IN, 1, -1)):
        f.line([(x + right * CORNER, y), (x, y), (x, y + down * CORNER)], 0.006, IVORY, over=True)
    for i, (x, y) in enumerate(((0.10, 0.12), (ASPECT - 0.10, 0.12), (ASPECT - 0.10, 0.90), (0.10, 0.90)), 1):
        f.text(str(i), (x, y), 0.05, TURQUOISE)
    middle = ASPECT / 2, 0.52
    f.ring(middle, ROUND, 0.003, MIST, over=True)
    for x, y in ((-1, 0), (1, 0), (0, -1), (0, 1)):           # a mark at each of its four ends: an oval is seen there first
        f.line([(middle[0] + x * (ROUND - 0.02), middle[1] + y * (ROUND - 0.02)), (middle[0] + x * (ROUND + 0.02), middle[1] + y * (ROUND + 0.02))], 0.002, MIST, over=True)
    f.text("Thấy đủ bốn góc 1, 2, 3, 4", (middle[0], 0.10), 0.034)
    f.text("Vòng tròn phải tròn đều", (middle[0], 0.17), 0.034)
    for i, (name, rgb) in enumerate(LAMPS):
        x = middle[0] + (i - 1) * 0.17
        f.disc((x, 0.46), 0.06, rgb, over=True)
        f.text(name, (x, 0.57), SMALL)
    f.text("Chữ nhỏ nhất của bài học", (middle[0], 0.66), SMALL)
    for i in range(6):                                        # the dark end is where a bright room takes the picture away
        v = 0.04 + 0.12 * i
        f.area([(0.24 + i * 0.05, 0.84), (0.29 + i * 0.05, 0.84), (0.29 + i * 0.05, 0.90), (0.24 + i * 0.05, 0.90)], (v, v, v), over=True)
    return f
