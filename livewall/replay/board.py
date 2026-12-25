"""The picture of the lesson "Đoán đỉnh quỹ đạo": on the left the diagram, on the right height against time, both with
the same scale for the height. Agent-owned (system side).

    board(rect, target=(1.5, 1.2))                                            before the throw: the guess
    board(rect, target=..., trial=trial, part=(80, 134), t=1.7, lines=...)    the throw up to source time t

Pure, like draw.py, and with the same rules: "Sơ đồ" is in it, nothing is drawn where nothing was measured, no file
name, no key, no person. lesson.py decides what is said (`lines`) and what is shown when.

Shapes tell the things apart, also without colour. The guess: a dashed circle with a cross. Measured: a solid line, with
a dot at every 0.1 s of the throw, and a ring at the ball. The highest measured point: a filled triangle that points at
it. One horizontal line joins the ball and its height on the right. Calculated (gravity.py): long dashes that begin at
an open square and end at the border of the diagram, with an open diamond at the calculated ball. The guess and the
highest point are not in the picture then, and the measured path and its dots lie on top.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from livewall.replay import draw, glyphs
from livewall.replay.draw import GREY, GUESS, PATH, SIZE, WHITE, Layout, _px, _sub
from livewall.replay.flight import Flight, time_dots
from livewall.replay.gravity import Model
from livewall.replay.timeline import Trial

LEFT = 126, 180, 726, 540    # px of a picture of 1280 x 720: the rectangle of the marks fits in here
PANEL = 0, 104, 852, 612     # ... and this is the whole diagram: a guess can be put here
RIGHT = 890, 1246            # the time axis
TOP, DIM, MODEL = (120, 255, 120), (110, 110, 110), (255, 130, 255)
DASH, SPACE = 30, 16                              # px
ARROW_PX, ARROW_MAX = 60, 200                     # px for 1 m/s
GUESSED, LATER = "Điểm đoán", "Đoán sau khi ném"
MEASURED, HIGHEST, HEIGHT = "Đường bóng đo được", "Điểm cao nhất đo được của đoạn này", "Chiều cao"
CALCULATED, BEGINS = "Mô phỏng", "Mô phỏng bắt đầu từ đây"


def place(rect, size=SIZE) -> Layout:
    s = _scale(size)
    dx, dy = (size[0] - SIZE[0] * s) / 2, (size[1] - SIZE[1] * s) / 2
    l, t, r, b = (v * s for v in LEFT)
    return draw.layout(rect, size, (l + dx, t + dy, r + dx, b + dy))


def clicked(rect, uv, size=SIZE) -> tuple[float, float] | None:
    """The wall position of a click in the picture, None if it is not in the diagram."""
    return place(rect, size).metres(uv) if _inside(uv, size) else None


def shows(rect, xy_m, size=SIZE) -> bool:
    """Is this wall position in the diagram?"""
    return _inside(place(rect, size).px(xy_m)[0], size)


def _scale(size) -> float:
    return min(size[0] / SIZE[0], size[1] / SIZE[1])


def _inside(uv, size) -> bool:
    s = _scale(size)
    u, v = uv[0] / s - (size[0] / s - SIZE[0]) / 2, uv[1] / s - (size[1] / s - SIZE[1]) / 2
    return PANEL[0] <= u < PANEL[2] and PANEL[1] <= v < PANEL[3]


def pieces(trial: Trial, first: int, stop: int) -> list[tuple[int, int]]:
    """The unbroken runs of the rows [first, stop)."""
    return [(max(a, first), min(b, stop)) for a, b in trial.runs if a < stop and b > first]


def board(rect, *, target=None, guessed=GUESSED, places=(), trial: Trial | None = None, part=None, t: float = 0.0,
          whole=False, lines=(), top: Flight | None = None, arrows=(None, None), reach=False,
          model: Model | None = None, origin="", size=SIZE):
    """rect: Trial.rect, or a piece of the wall to be seen larger. target: the guess, in wall metres; guessed: what it
    is called. places: the names of equal parts of the wall, side by side, one of which is the guess. part: the rows
    (first, stop) of the flight, shown up to source time t. whole: for the operator who chooses it: all of the log, with
    the part in front. top: mark its highest measured point. arrows: velocity (x, y) there in m/s, None: no arrow.
    reach: join the guess and the highest point. model: up to t too, instead of target and top. origin: draw.origin."""
    img, s, at = draw.black(size), _scale(size), place(rect, size)
    ox, oy = (size[0] - SIZE[0] * s) / 2, (size[1] - SIZE[1] * s) / 2

    def xy(u, v):
        return ox + u * s, oy + v * s

    def text(words, u, v, cap=26, colour=WHITE, right=False):
        x, y = xy(u, v)
        glyphs.put(img, words, (x - (glyphs.width(words, cap * s) if right else 0), y), cap * s, colour)

    def line(p, q, colour, thick):
        cv2.line(img, _sub(p).tolist(), _sub(q).tolist(), colour, _px(thick * s), cv2.LINE_AA, draw.SUB)

    # the two panels: the rectangle of the marks, and its two heights on the right
    x0, y0, x1, y1 = at.frame
    cv2.rectangle(img, (round(x0), round(y0)), (round(x1), round(y1)), GREY, _px(3 * s), cv2.LINE_AA)
    wide, tall = draw.metres(rect[2]), draw.metres(rect[3])
    glyphs.put(img, wide, ((x0 + x1 - glyphs.width(wide, 24 * s)) / 2, y1 + 38 * s), 24 * s, GREY)
    glyphs.put(img, tall, (x0 - glyphs.width(tall, 24 * s) - 2 * s, (y0 + y1) / 2 + 12 * s), 24 * s, GREY)
    text(draw.TITLE, 24, 147, 25)
    for i, name in enumerate(places):
        middle, edge = x0 + (x1 - x0) * (i + 0.5) / len(places), x0 + (x1 - x0) * i / len(places)
        glyphs.put(img, name, (middle - glyphs.width(name, 30 * s) / 2, y0 + 50 * s), 30 * s, WHITE)
        line((edge, y0), (edge, y1), GREY, 3)
    if trial:
        left, right, floor = xy(RIGHT[0], 0)[0], xy(RIGHT[1], 0)[0], xy(0, 570)[1]
        for v in (y0, y1):
            line((left, v), (right, v), DIM, 2)
        line((left, xy(0, 156)[1]), (left, floor), GREY, 3)
        line((left, floor), (right, floor), GREY, 3)
        text(HEIGHT, RIGHT[0] - 14, 147, 22, GREY)                    # its accents are below the letters of `lines`
        t0, t1 = (trial.start_s, trial.end_s) if whole else (float(trial.t[part[0]]), float(trial.t[part[1] - 1]))
        k = (right - left) / max(t1 - t0, 1e-6)

        def curve(rows):
            return np.c_[left + (trial.t[rows] - t0) * k, at.px(trial.xy[rows])[:, 1]]
        tick = 0.5 if t1 - t0 < 2.5 else 10.0 ** math.ceil(math.log10((t1 - t0) / 5))
        for i in range(int((t1 - t0) / tick) + 1):
            x = left + i * tick * k
            line((x, floor - 8 * s), (x, floor + 8 * s), GREY, 3)
            label = f"{i * tick:g}".replace(".", ",") + (" s" if i == 0 else "")
            glyphs.put(img, label, (x - 8 * s, floor + 36 * s), 20 * s, GREY)

        def path(first, stop, colour, thick):
            for a, b in pieces(trial, first, stop):
                for p in (at.px(trial.xy[a:b]), curve(np.arange(a, b))):
                    cv2.polylines(img, [_sub(p)], False, colour, _px(thick * s), cv2.LINE_AA, draw.SUB)
        now = trial.at(t)
        shown = part[1] if whole else min(part[1], max(part[0], int(np.searchsorted(trial.t, t, "right"))))
        if whole:
            path(0, len(trial.t), DIM, 4)
        if model:
            end = t if now.row is None else float(trial.t[now.row])                 # not ahead of the ring
            end = max(min(end, t1), model.t0)
            ts = np.append(np.arange(model.t0, end, 0.002), end)
            p = at.px(model.at(ts))
            roof = min(xy(0, 150)[1], p[0][1])                                      # words are above it
            out = [i for i, uv in enumerate(p) if uv[1] < roof or not _inside(uv, size)]
            p = p[:out[0] if out else None]                                         # it ends there, for good
            calculated = p, np.c_[left + (ts[:len(p)] - t0) * k, p[:, 1]]
            for c in calculated if len(p) else ():
                _dashes(img, c, s)
                _square(img, c[0], 24 * s, s)                                       # round the ring
                if not out:
                    _square(img, c[-1], 19 * s, s, turned=True)
        path(part[0], shown, PATH, 8)
        step, rows = time_dots(trial, *part)
        for i in [i for i in rows if i < shown]:
            for p in (at.px(trial.xy[i])[0], curve([i])[0]):
                _disc(img, p, 9 * s, (0, 0, 0))
                _disc(img, p, 7 * s, WHITE)

    # what belongs to the guess, to the highest point, and to the ball now
    if target is not None:
        g = at.px(target)[0]
        if reach and top:
            line(g, at.px(trial.xy[top.top])[0], WHITE, 2)
        _guess(img, g, s)
    if trial and not whole and now.row is not None and part[0] <= now.row < part[1]:
        p, q = at.px(now.xy_m)[0], curve([now.row])[0]
        line(p + (24 * s, 0), (max(right, q[0]), p[1]), WHITE, 2)
        line((q[0], xy(0, 150)[1]), (q[0], floor), WHITE, 2)
        for at_ in (p, q):
            _disc(img, at_, 21 * s, (0, 0, 0))
            cv2.circle(img, _sub(at_).tolist(), round(18 * s * 2 ** draw.SUB), WHITE, _px(4 * s), cv2.LINE_AA, draw.SUB)
            _disc(img, at_, 7 * s, WHITE)
        for v, way in zip(arrows, ((1, 0), (0, -1))):
            if v:
                long = np.clip(v * ARROW_PX, -ARROW_MAX, ARROW_MAX) * s
                a = p + np.multiply(way, math.copysign(24 * s, v))
                cv2.arrowedLine(img, _sub(a).tolist(), _sub(a + np.multiply(way, long)).tolist(), WHITE, _px(7 * s),
                                cv2.LINE_AA, draw.SUB, 22 * s / max(abs(long), 1))
    if top:
        for p in (at.px(trial.xy[top.top])[0], curve([top.top])[0]):
            _triangle(img, p, s)

    # words
    if len(lines) == 1:
        text(lines[0], 24, 66, 40)
    elif lines:
        text(lines[0], 24, 46, 30)
        text(lines[1], 24, 97, 30)
    if target is not None:
        _guess(img, xy(60, 646), 0.8 * s)
        text(guessed, 96, 656)
    if trial:
        line(xy(34, 690), xy(86, 690), PATH, 8)
        text(MEASURED, 96, 700)
        _disc(img, xy(590, 646), 7 * s, WHITE)
        text(f"Mỗi {step:g} giây".replace(".", ","), 612, 656)
    if top:
        _triangle(img, xy(590, 724), s)
        text(HIGHEST, 612, 700, 22)
    if model:
        _dashes(img, np.array([xy(24, 646), xy(100, 646)]), s)
        text(CALCULATED, 112, 656)
        _square(img, xy(590, 690), 11 * s, s)
        text(BEGINS, 612, 700)
    text(origin, 1256, 656, right=True)
    return img


def _disc(img, p, r, colour) -> None:
    cv2.circle(img, _sub(p).tolist(), round(r * 2 ** draw.SUB), colour, -1, cv2.LINE_AA, draw.SUB)


def _guess(img, p, s) -> None:
    c, r = _sub(p).tolist(), round(26 * s * 2 ** draw.SUB)
    for a in range(0, 360, 45):
        cv2.ellipse(img, c, (r, r), 0, a, a + 26, GUESS, _px(5 * s), cv2.LINE_AA, draw.SUB)
    for dx in (-1, 1):
        ends = _sub(np.asarray(p) + [[-9 * s * dx, -9 * s], [9 * s * dx, 9 * s]])
        cv2.line(img, ends[0].tolist(), ends[1].tolist(), GUESS, _px(4 * s), cv2.LINE_AA, draw.SUB)


def _dashes(img, p, s) -> None:
    """Along the line, counted from its beginning: they do not run while it grows."""
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    for a in np.arange(0, far[-1], (DASH + SPACE) * s):
        d = np.r_[a, far[(far > a) & (far < a + DASH * s)], min(a + DASH * s, far[-1])]
        cv2.polylines(img, [_sub(np.c_[np.interp(d, far, p[:, 0]), np.interp(d, far, p[:, 1])])], False, MODEL,
                      _px(6 * s), cv2.LINE_AA, draw.SUB)


def _square(img, p, r, s, turned=False) -> None:
    way = ((0, -1), (1, 0), (0, 1), (-1, 0)) if turned else ((-1, -1), (1, -1), (1, 1), (-1, 1))
    cv2.polylines(img, [_sub(np.asarray(p) + np.multiply(way, r))], True, MODEL, _px(4 * s), cv2.LINE_AA, draw.SUB)


def _triangle(img, p, s) -> None:
    """Its tip is above the point."""
    tip = np.asarray(p) + [[0, -24 * s], [-13 * s, -46 * s], [13 * s, -46 * s]]
    for grow, colour in ((8, (0, 0, 0)), (1, TOP)):
        cv2.polylines(img, [_sub(tip)], True, colour, _px(grow * s), cv2.LINE_AA, draw.SUB)
    cv2.fillPoly(img, [_sub(tip)], TOP, cv2.LINE_AA, draw.SUB)
