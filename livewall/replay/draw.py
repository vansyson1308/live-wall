"""The picture for the class: (trial, state) -> BGR image. Agent-owned (system side).

    diagram(trial, trial.at(t))                  the measured throw in the rectangle of the 4 marks
    diagram(trial, trial.at(t), size=at.size, at=at)      ... at its real place on the wall (spatial.on_wall, check.py)
    refusal("Không đo được vị trí nào của bóng") "Chưa đủ dữ liệu" and the reason
    black()                                      nothing

Pure: the same trial, state, options and size give the same pixels. So the speed of the replay is not in the picture,
and no file name, key or other text for the operator (main.py shows them elsewhere).

The diagram is "Sơ đồ" and says so. The rectangle of the tape marks is drawn with one scale in both directions in the
middle of the picture, not where the marks are on the wall. There is room around it, because a ball flies higher than
the marks. A position further out is not drawn and not moved to the edge; the picture says that the ball is outside.

At its real place on the wall the path has no frame, no lengths and no "Sơ đồ" round it. The letters stand in the corner
that is furthest from the path. If the path goes through all four, there are none. The line ends where the projector's
picture ends.

What is measured is a thick unbroken yellow line, with nothing where nothing was measured, and a white ring with a dot
at the measurement that stands now. Predictions of the live marker (Options.marker, for the operator who looks for a
fault) are hollow diamonds without a line. So shape tells them apart, not only colour. Data that was calculated, or that
comes from a film, is called that in every picture. It never gets to a real place on the wall (check.py).

Letters are at least 28 px high in a picture of 720: 8 cm in a projected picture of 3.7 x 2.1 m, 1/70 of a distance of
6 m.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from livewall.projector import PROJ_H, PROJ_W
from livewall.replay import glyphs
from livewall.replay.timeline import State, Trial

SIZE = PROJ_W, PROJ_H
AREA = 0.75, 0.667           # of the picture for the rectangle of the marks: the rest is room for a higher throw
WHITE, GREY, PATH, GUESS = (255, 255, 255), (200, 200, 200), (0, 225, 255), (255, 190, 90)      # BGR
SUB = 4                      # cv2 takes positions in 1/16 px
TITLE, SYNTHETIC, VIDEO = "Sơ đồ", "Dữ liệu mô phỏng", "Dữ liệu từ video"
MEASURED, GUESSED = "Đường bóng đo được", "Dự đoán, không phải số đo"
NOT_YET, LOST, OUTSIDE = "Chưa thấy bóng", "Không đo được bóng", "Bóng ở ngoài hình"
NOT_ENOUGH = "Chưa đủ dữ liệu"
TEXTS = TITLE, SYNTHETIC, VIDEO, MEASURED, GUESSED, NOT_YET, LOST, OUTSIDE, NOT_ENOUGH, "0123456789,- s m"


@dataclass(frozen=True)
class Options:
    marker: bool = False                          # show the recorded marker positions: predictions, for diagnosis


def black(size=SIZE) -> np.ndarray:
    return np.zeros((size[1], size[0], 3), np.uint8)


def diagram(trial: Trial, state: State, options: Options = Options(), size=SIZE, at=None) -> np.ndarray:
    """at: a spatial.OnWall for the real place on the wall, made for the same size. None: the diagram."""
    img, (W, H) = black(size), size
    s = min(W / SIZE[0], H / SIZE[1])
    time = f"{max(state.t - trial.start_s, 0):.2f} s".replace(".", ",")
    if at is not None:
        if at.letters:
            x, y = at.letters
            for text, cap, colour in _lines(trial, options.marker, time, _note(trial, state, at.px, size)):
                glyphs.put(img, text, (x, y + cap * s), cap * s, colour)
                y += (cap + 26) * s
        _path(img, trial, state, options, at.px, s)
        return img

    at = layout(trial.rect, size)
    x0, y0, x1, y1 = at.frame
    cv2.rectangle(img, (round(x0), round(y0)), (round(x1), round(y1)), GREY, _px(4 * s), cv2.LINE_AA)
    small, wide, tall = 28 * s, metres(trial.rect[2]), metres(trial.rect[3])
    glyphs.put(img, wide, ((x0 + x1 - glyphs.width(wide, small)) / 2, y1 + 42 * s), small, GREY)
    glyphs.put(img, tall, (x0 - glyphs.width(tall, small) - 4 * s, (y0 + y1) / 2 + 14 * s), small, GREY)
    _path(img, trial, state, options, at.px, s)
    note = _note(trial, state, at.px, size)
    glyphs.put(img, TITLE, (40 * s, 78 * s), 46 * s, WHITE)
    glyphs.put(img, time, (W - 24 * s - glyphs.width(time, 46 * s), 78 * s), 46 * s, WHITE)
    glyphs.put(img, note, ((W - glyphs.width(note, 34 * s)) / 2, 78 * s), 34 * s, WHITE)
    x, y = 40 * s, H - 24 * s
    cv2.line(img, (round(x), round(y - 13 * s)), (round(x + 60 * s), round(y - 13 * s)), PATH, _px(10 * s), cv2.LINE_AA)
    glyphs.put(img, MEASURED, (x + 80 * s, y), small, WHITE)
    if options.marker:
        x = W / 2
        _diamond(img, (x, y - 14 * s), 11 * s, s)
        glyphs.put(img, GUESSED, (x + 24 * s, y), small, WHITE)
    what = origin(trial)
    glyphs.put(img, what, (W - 24 * s - glyphs.width(what, small), H - 72 * s), small, WHITE)
    return img


def _lines(trial: Trial, marker: bool, time: str, note: str) -> list[tuple[str, int, tuple]]:
    """The words on the wall from top to bottom: (text, height of the letters, colour)."""
    lines = ((time, 46, WHITE), (MEASURED, 28, PATH), (GUESSED if marker else "", 23, GUESS),
             (origin(trial), 28, WHITE), (note, 28, WHITE))
    return [line for line in lines if line[0]]


def letters_room(trial: Trial, marker: bool) -> tuple[int, int]:
    """Width and height that _lines need at most, in a picture of 1280 x 720."""
    return 500 if marker else 480, sum(cap + 26 for _, cap, _ in _lines(trial, marker, "0", LOST)) - 10


def _path(img, trial: Trial, state: State, options: Options, px, s: float) -> None:
    """What was measured up to now. px: wall metres -> pixels, NaN for a point that is not to be drawn."""
    if options.marker:
        for p in px(trial.marker_xy[:state.markers]):
            if np.isfinite(p).all():
                _diamond(img, p, 11 * s, s)
    for a, b in state.trail:
        run = px(trial.xy[a:b])
        there = np.r_[False, np.isfinite(run).all(1), False]
        for i, j in np.flatnonzero(there[1:] != there[:-1]).reshape(-1, 2):               # the line is cut at a NaN
            if j - i > 1:
                cv2.polylines(img, [_sub(run[i:j])], False, PATH, _px(10 * s), cv2.LINE_AA, SUB)
            else:
                cv2.circle(img, _sub(run[i]).tolist(), round(5 * s * 2 ** SUB), PATH, -1, cv2.LINE_AA, SUB)
    if state.xy_m is not None and _inside(p := px([state.xy_m])[0], img.shape[1::-1]):
        for radius, colour, thick in (27, (0, 0, 0), -1), (24, WHITE, 5), (9, WHITE, -1):
            cv2.circle(img, _sub(p).tolist(), round(radius * s * 2 ** SUB), colour,
                       thick if thick < 0 else _px(thick * s), cv2.LINE_AA, SUB)


def _inside(p, size) -> bool:
    return bool(0 <= p[0] < size[0] and 0 <= p[1] < size[1])


def _note(trial: Trial, state: State, px, size) -> str:
    """Why the class sees no ball now, "" if it does or if the throw is over."""
    if state.xy_m is not None:
        return "" if _inside(px([state.xy_m])[0], size) else OUTSIDE
    return "" if state.t >= trial.end_s else NOT_YET if not state.trail else LOST


def origin(trial: Trial) -> str:
    """What the class must know about data that no camera measured at the wall, "" for a real session."""
    return SYNTHETIC if trial.synthetic else VIDEO if trial.video else ""


@dataclass(frozen=True)
class Layout:
    """Where the rectangle of the marks is in a picture, with one scale in both directions."""
    rect: tuple[float, float, float, float]       # Trial.rect
    k: float                                      # pixels per metre
    frame: tuple[float, float, float, float]      # left, top, right, bottom of the rectangle, px

    def px(self, xy) -> np.ndarray:
        """n x 2 wall metres -> n x 2 pixels."""
        return (np.reshape(xy, (-1, 2)) - self.rect[:2]) * (self.k, -self.k) + (self.frame[0], self.frame[3])

    def metres(self, uv) -> tuple[float, float]:
        """The wall position of a pixel."""
        x, y = (np.subtract(uv, (self.frame[0], self.frame[3])) / (self.k, -self.k) + self.rect[:2]).tolist()
        return x, y


def layout(rect, size=SIZE, box=None) -> Layout:
    """The rectangle, as large as it fits in the middle of box (left, top, right, bottom px; None: AREA of the size)."""
    (W, H), (_, _, w, h) = size, rect
    l, t, r, b = box or ((1 - AREA[0]) / 2 * W, (1 - AREA[1]) / 2 * H, (1 + AREA[0]) / 2 * W, (1 + AREA[1]) / 2 * H)
    k = min((r - l) / w, (b - t) / h)
    left, bottom = (l + r - k * w) / 2, (t + b + k * h) / 2
    return Layout(tuple(rect), k, (left, bottom - k * h, left + k * w, bottom))


def refusal(why: str, size=SIZE) -> np.ndarray:
    """The picture when there is nothing to show, with the reason in Vietnamese (NotEnough.vi)."""
    img, (W, H) = black(size), size
    s = min(W / SIZE[0], H / SIZE[1])
    glyphs.put(img, NOT_ENOUGH, ((W - glyphs.width(NOT_ENOUGH, 70 * s)) / 2, 0.45 * H), 70 * s, WHITE)
    lines = [""]
    for word in why.split():
        longer = f"{lines[-1]} {word}".strip()
        lines = lines[:-1] + [longer] if glyphs.width(longer, 34 * s) < 0.85 * W else lines + [word]
    for i, line in enumerate(lines):
        glyphs.put(img, line, ((W - glyphs.width(line, 34 * s)) / 2, 0.45 * H + (100 + 64 * i) * s), 34 * s, PATH)
    return img


def metres(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",") + " m"


def _px(v: float) -> int:
    return max(1, round(v))


def _sub(p) -> np.ndarray:
    return np.rint(np.asarray(p) * 2 ** SUB).astype(np.int32)


def _diamond(img, p, r, s) -> None:
    corners = _sub(np.asarray(p) + [[-r, 0], [0, -r], [r, 0], [0, r]])
    cv2.polylines(img, [corners], True, GUESS, _px(3 * s), cv2.LINE_AA, SUB)
