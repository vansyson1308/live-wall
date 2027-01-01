"""The teacher's side of the laptop window: buttons, and what is going on. Agent-owned (system side).

    boxes = layout(width, height, hidden)       where the preview, the column of buttons and the strip below are
    image, buttons = draw(boxes, view)          view: a View

Everything a key can do is a button here too: a Vietnamese keyboard program can swallow keys, and a window without the focus
gets none. Nothing of it is ever drawn on the wall.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from livewall.studio import keys, text
from livewall.studio.engine import EXPLAIN, EXPLORE, PREDICT, STATE_VI
from livewall.studio.scenes import ORDER

TITLES = {"field": "Vũ điệu lực hút", "waves": "Mặt hồ biết hát", "light": "Xưởng pha ánh sáng", "orbits": "Vườn quỹ đạo",
          "shoal": "Đàn cá dưới trăng", "symmetry": "Gương đối xứng", "garden": "Khu rừng từ nét vẽ"}
STAGE = {"light": "bài 1", "field": "bài 2", "waves": "bài 3"}                               # the first profile, in the order it is taught
TRIAL = "thử nghiệm"                                            # every other scene: not part of what a pilot can sign off
GROUND, PLATE, HOVER, INK, SOFT = (30, 22, 17), (52, 40, 32), (74, 58, 46), (236, 240, 244), (168, 160, 150)      # BGR
MAIN, WARN, STOP, GOOD = (196, 206, 74), (74, 176, 250), (72, 72, 226), (142, 206, 96)
COLUMN, STRIP = 316, 132
BOTTOM = 4 * 31 + 44 + 10                                       # of the column, for what every scene needs: pause to black and quit


@dataclass
class View:
    """What the panel shows."""
    scene: str
    state: str = EXPLORE
    page: int = 0
    pages: int = 1
    answered: bool = False
    options: tuple = ()
    chosen: int | None = None
    actions: tuple = ()
    paused: bool = False
    black: bool = False
    calm: bool = False
    pinned: bool = False
    pinch: bool = False
    mirror: bool | None = None                                # None: this input has none
    playing: bool = False                                     # a trace plays, nobody's hand
    source: str = ""
    good: bool = True
    status: str = ""
    trouble: str = ""                                         # what to do now, if something is wrong
    camera: bool = False                                      # a camera is the input: the mouse is always offered
    retry: str = ""                                           # words of the button that opens a camera, if there is one
    reach: bool = False                                       # how far the hands reach can be set anew
    said: str = ""
    pace: str = ""
    wall: str = ""
    lost_wall: bool = False
    setup: str = ""                                           # the reach setup is running: what to say
    guide: object = field(default=None, compare=False)        # small camera picture, changes all the time
    guide_box: tuple | None = None
    help: bool = False
    over: str | None = None                                   # the button under the pointer
    task: tuple | None = None                                 # (where it is, what to do, ((words, command), ...)): somebody is led
                                                              # through a check, and this is the step


@dataclass
class Boxes:
    width: int
    height: int
    art: tuple[int, int, int, int]                            # x, y, w, h of the preview
    column: tuple[int, int, int, int] | None = None
    strip: tuple[int, int, int, int] | None = None


@dataclass
class Buttons:
    rects: list = field(default_factory=list)                 # (x, y, w, h, command)

    def at(self, x: float, y: float) -> str | None:
        return next((c for bx, by, w, h, c in self.rects if bx <= x < bx + w and by <= y < by + h), None)


def layout(width: int, height: int, hidden: bool = False) -> Boxes:
    room_w, room_h = (width, height) if hidden else (max(width - COLUMN, 160), max(height - STRIP, 90))
    w = min(room_w, round(room_h * 16 / 9))
    h = round(w * 9 / 16)
    art = ((room_w - w) // 2, (room_h - h) // 2, w, h)
    if hidden:
        return Boxes(width, height, art)
    return Boxes(width, height, art, (width - COLUMN, 0, COLUMN, height), (0, height - STRIP, width - COLUMN, STRIP))


def draw(b: Boxes, v: View) -> tuple[np.ndarray, Buttons]:
    """The whole window without the preview: its place stays black."""
    img = np.zeros((b.height, b.width, 3), np.uint8)
    buttons = Buttons()
    if b.column:
        x, y, w, h = b.strip
        img[y:y + h, x:x + w] = GROUND
        _strip(img, b, v, buttons)
        x, y, w, h = b.column
        img[y:y + h, x:x + w] = GROUND
        _column(img, b, v, buttons)
    return img, buttons


def _button(img, buttons: Buttons, box, words: str, command: str, v: View, key: str = "", on: bool = False, colour=None,
            strong: bool = False, tag: str = "") -> None:
    """tag: a small word at the right end."""
    x, y, w, h = box
    fill = colour if (on or strong) and colour else MAIN if on or strong else HOVER if v.over == command else PLATE
    cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), fill, -1)
    if v.over == command:
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), INK, 1)
    ink = (24, 18, 14) if sum(fill) > 330 else INK
    cap, at = 9.0, x + 10
    if key:
        text.put(img, key, (at, y + h / 2 + cap / 2), cap, ink, 0.62)
        at += text.width(key, cap) + 9
    room = x + w - 6 - at
    if tag:
        wide = text.width(tag, 7.0)
        text.put(img, tag, (x + w - 8 - wide, y + h / 2 + 3.5), 7.0, ink, 0.80)
        room -= wide + 10
    cap = min(cap, cap * room / max(text.width(words, cap), 1))
    text.put(img, words, (at, y + h / 2 + cap / 2), cap, ink)
    buttons.rects.append((x, y, w, h, command))


def _column(img, b: Boxes, v: View, buttons: Buttons) -> None:
    x0, _, width, height = b.column
    x, w, y = x0 + 12, width - 24, 12
    tall = 27 if height >= 700 else 23
    for i, key in enumerate(ORDER):
        _button(img, buttons, (x, y, w, tall), TITLES[key], f"scene:{key}", v, str(i + 1), key == v.scene, tag=STAGE.get(key, TRIAL))
        y += tall + 3
    y += 8
    for i, state in enumerate((EXPLORE, PREDICT, EXPLAIN)):   # where the lesson is
        here = state == v.state
        words = STATE_VI[state] + (f" {v.page + 1}/{v.pages}" if here and state == EXPLAIN else "")
        text.put(img, words, (x + i * w // 3, y + 10), 9.0, MAIN if here else SOFT)
        cv2.line(img, (x + i * w // 3, y + 17), (x + (i + 1) * w // 3 - 8, y + 17), MAIN if here else PLATE, 2)
    y += 26
    if v.setup:
        _button(img, buttons, (x, y, w, 38), "Xong, vào chơi", "next", v, "E", strong=True)
        y += 42
        _button(img, buttons, (x, y, w // 2 - 2, 28), "Bỏ qua", "skip", v, "S")
        _button(img, buttons, (x + w // 2 + 2, y, w // 2 - 2, 28), "Làm lại", "reset", v, "R")
        y += 34
    else:
        go = {EXPLORE: "Đóng băng và đặt câu hỏi", PREDICT: "Giải thích",
              EXPLAIN: "Bước tiếp" if v.page + 1 < v.pages else "Về Khám phá, thử lại"}[v.state]
        ready = v.state != PREDICT or v.answered
        _button(img, buttons, (x, y, w, 38), go, "next", v, "E", strong=ready)
        y += 42
        asked = [[(words, f"choose:{i}", "", i == v.chosen)] for i, words in enumerate(v.options)]    # the teacher can choose for the class
        asked = asked + [[("Bỏ qua phần đoán", "skip", "S", False)]] if v.state == PREDICT else []
        own, room = [(a.label, f"act:{a.key}", a.key.upper(), False) for a in v.actions], height - BOTTOM - 10 - y
        if (len(asked) + len(own)) * 24 > room:               # a small window: two of them beside each other
            own = [own[i:i + 2] for i in range(0, len(own), 2)]
        else:
            own = [[a] for a in own]
        step = min(28, room // max(len(asked) + len(own), 1)) # the button that makes the wall dark is never pushed out
        for i, row in enumerate(asked + own):
            top = y + i * step + (4 if i >= len(asked) else 0)
            for k, (words, command, key, on) in enumerate(row):
                each = (w - 4 * (len(row) - 1)) // len(row)
                if text.width(words, 9.0) > each - 36:        # "Đèn đỏ: 100, 50, 20, tắt" in half a row: the lamp, and not letters nobody can read
                    words = words.split(":")[0]
                _button(img, buttons, (x + k * (each + 4), top, each, step - 3), words, command, v, key, on)
        y += (len(asked) + len(own)) * step + 4
    y = max(y + 6, height - BOTTOM)
    half = w // 2 - 2
    rows = [(("Tạm dừng" if not v.paused else "Chạy tiếp", "pause", "Space", v.paused, None),
             ("Làm lại", "reset", "R", False, None)),
            (("Ghim tay" if not v.pinned else "Bỏ ghim", "pin", "P", v.pinned, None), ("Chụm tay", "pinch", "C", v.pinch, None)),
            (("Đổi gương" if v.mirror is not None else "Không có gương", "mirror", "M", False, None),
             ("Chuyển động nhẹ", "calm", "L", v.calm, None)),
            (("Tối hơn", "darker", "–", False, None), ("Sáng hơn", "brighter", "+", False, None))]
    for left, right in rows:
        for k, (words, command, key, on, colour) in enumerate((left, right)):
            _button(img, buttons, (x + k * (half + 4), y, half, 28), words, command, v, key, on, colour)
        y += 31
    _button(img, buttons, (x, y, 2 * w // 3 - 2, 36), "TẮT SÁNG TƯỜNG" if not v.black else "ĐANG TẮT · bấm để mở", "black", v,
            "B", v.black, STOP)
    _button(img, buttons, (x + 2 * w // 3 + 2, y, w - 2 * w // 3 - 2, 36), "Thoát", "quit", v, "Q")


def _strip(img, b: Boxes, v: View, buttons: Buttons) -> None:
    x0, y0, width, height = b.strip
    x, y, right = x0 + 14, y0 + 22, x0 + width - 12
    if v.task:
        _task(img, v, buttons, (x, y, right - x))
        return
    if v.guide is not None:
        h = height - 16
        w = round(h * v.guide.shape[1] / v.guide.shape[0])
        gx, gy = right - w, y0 + 8
        img[gy:gy + h, gx:gx + w] = cv2.resize(v.guide, (w, h), interpolation=cv2.INTER_AREA)
        if v.guide_box:
            l, t, r, d = v.guide_box
            cv2.rectangle(img, (gx + round(max(l, 0) * w), gy + round(max(t, 0) * h)),
                          (gx + round(min(r, 1) * w) - 1, gy + round(min(d, 1) * h) - 1), MAIN, 1)
        right = gx - 12
    room = right - x
    cv2.circle(img, (x + 5, y - 5), 5, GOOD if v.good else STOP, -1, cv2.LINE_AA)
    _line(img, f"{v.source} · {v.status}" if v.status else v.source, (x + 18, y), 10.0, INK, room - 18)
    y += 25
    if v.trouble:
        _line(img, v.trouble, (x, y), 10.0, WARN, room)
    elif v.setup:
        _line(img, v.setup, (x, y), 10.0, MAIN, room)
    elif v.said:
        _line(img, v.said, (x, y), 10.0, MAIN, room)
    elif v.playing:
        _line(img, "CHUYỂN ĐỘNG MẪU: không phải tay ai. Bấm T để tự chơi bằng chuột", (x, y), 10.0, WARN, room)
    y += 13
    row = []
    if v.playing:
        row.append(("Tự chơi bằng chuột", "play", "T"))
    if v.retry:
        row.append((v.retry, "retry", "O"))
    if v.camera:
        row.append(("Dùng chuột", "mouse", "U"))
    if v.reach and not v.lost_wall:
        row.append(("Chỉnh tầm tay", "reach", "K"))
    if v.lost_wall:
        row.append(("Mở lại màn hình tường", "wall", "W"))
    row.append(("Trợ giúp", "help", "H"))
    at, wide = x, [round(text.width(words, 9.0) + text.width(key, 9.0) + 9) + 24 for words, _, key in row]
    less = min((room - 6 * (len(row) - 1)) / sum(wide), 1.0)
    for (words, command, key), w in zip(row, wide):
        _button(img, buttons, (at, y, int(w * less), 26), words, command, v, key, command == "help" and v.help)
        at += int(w * less) + 6
    y += 44
    _line(img, " · ".join(s for s in (v.wall, v.pace) if s), (x, y), 8.5, SOFT, room)


def _task(img, v: View, buttons: Buttons, at) -> None:
    """A step of a check takes the whole strip: nothing else is to be read meanwhile."""
    x, y, room = at
    where, words, choices = v.task
    text.put(img, where, (x, y), 9.0, MAIN)
    for i, line in enumerate(fold(words, 11.0, room)[:2]):
        _line(img, line, (x, y + 24 + 21 * i), 11.0, INK, room)
    for i, (said, command) in enumerate(choices):
        wide = round(text.width(said, 9.0)) + 28
        _button(img, buttons, (x, y + 62, wide, 30), said, command, v, strong=command == "task:good")
        x += wide + 8


def fold(words: str, cap: float, room: float) -> list[str]:
    """Lines not wider than room."""
    out = [""]
    for w in words.split():
        longer = f"{out[-1]} {w}".strip()
        if out[-1] and text.width(longer, cap) > room:
            out.append(w)
        else:
            out[-1] = longer
    return out


def _line(img, words: str, at, cap: float, colour, room: float) -> None:
    text.put(img, words, at, min(cap, cap * room / max(text.width(words, cap), 1)), colour)


def help_sheet(w: int, h: int) -> np.ndarray:
    """BGR, laid over the preview of the laptop while H is on."""
    img = np.full((h, w, 3), 18, np.uint8)
    rows = len(keys.HELP) + 2
    cap = min(max(h / 42, 7.0), h * 0.76 / (rows * 2.35))     # all of it, however long the list is
    text.put(img, "Phím và nút. Mọi phím đều có nút bên phải.", (w * 0.06, h * 0.11), cap * 1.15, MAIN)
    for i, words in enumerate(keys.HELP):
        text.put(img, words, (w * 0.06, h * 0.20 + i * cap * 2.35), cap, INK)
    y = h * 0.20 + len(keys.HELP) * cap * 2.35
    for words in ("Chuột: di chuyển là bàn tay, giữ nút trái là chụm tay, nút phải là ghim.",
                  "Trang này chỉ hiện trên laptop. Bấm H để đóng."):
        text.put(img, words, (w * 0.06, y + cap), cap, SOFT)
        y += cap * 2.35
    return img
