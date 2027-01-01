"""The same two windows with OpenCV, for a computer without OpenGL 3.3. Agent-owned (system side).

The picture comes from render_cpu.py. Slower, coarser light, the same lessons: words and arrows are drawn at full size.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from livewall import app, hardware
from livewall.studio.render_cpu import CPU

LAPTOP, WALL = "LiveWall Studio", "LiveWall Studio: wall"
LEAST = 1000, 600                                             # every button of the panel has its place in it (window_gl.py)
LIGHT = 0.5                                                   # of the picture's width and height: the light at the highest quality
INSTEAD = "without a window: python -m livewall studio --self-test --headless"


def _open(name: str) -> None:
    """A window of livewall/app.py without the menu that OpenCV with Qt opens at the right button: while that menu is there
    nothing goes on, and the wall would stay lit after B."""
    app.require_gui(INSTEAD)
    app._qt_gets_all_events()                                 # before the first window, as there
    try:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    except cv2.error:
        pass                                                  # the next line fails too, and says what to do
    app.open_window(name, instead=INSTEAD)


def _room(size) -> tuple[tuple[int, int], tuple[int, int] | None]:
    """(size of the laptop's window, where it goes): all of it on the main screen, with its title and the bar of Windows."""
    try:
        x, y, w, h = hardware.displays()[0]
    except (ValueError, IndexError):
        return size, None
    wide, high = min(size[0], max(w - 16, LEAST[0])), min(size[1], max(h - 90, LEAST[1]))
    return (wide, high), (x + max((w - wide) // 2 - 8, 0), y + max((h - high) // 2 - 45, 0))


class Windows:
    name, why, hertz = "cpu", "", 60.0

    def __init__(self, title: str, size=(1240, 680), wall=None, picture=(1280, 720), tier=None, visible: bool = True):
        self.renderer = CPU(picture, LIGHT, True)
        if tier is not None:
            self.set_tier(tier)
        self.size, place = _room(size)
        self.wall_box, self.wall = wall, False
        self.mouse, self.buttons, self.gone, self.lost_wall = None, [], False, False
        self.seen, self.panel, self.kept = set(), None, []
        os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")                 # Linux: a window of this size, not of twice as much
        _open(LAPTOP)
        cv2.resizeWindow(LAPTOP, *self.size)
        if place:
            cv2.moveWindow(LAPTOP, *place)                    # wholly on the laptop: what lies on the projector's side covers the wall
        cv2.setMouseCallback(LAPTOP, self._pointer)
        if wall:
            self.open_wall()

    def _pointer(self, event, x, y, flags, _param) -> None:
        self.mouse = (x, y)                                   # OpenCV does not say when the pointer leaves
        for e, button, down in ((cv2.EVENT_LBUTTONDOWN, "left", True), (cv2.EVENT_LBUTTONUP, "left", False),
                                (cv2.EVENT_RBUTTONDOWN, "right", True)):
            if event == e:
                self.buttons.append((button, down))

    def _there(self) -> bool:
        try:
            return tuple(self.wall_box) in hardware.displays()
        except ValueError:
            return False

    def open_wall(self) -> bool:
        if self.wall:
            return True
        if not self._there():
            self.lost_wall = True
            return False
        x, y, w, h = self.wall_box
        _open(WALL)
        cv2.moveWindow(WALL, x + 40, y + 40)                  # full screen fills the screen it is on
        self.whole = np.zeros((h, w, 3), np.uint8)            # one for all pictures; what the picture leaves free stays black
        cv2.imshow(WALL, self.whole)
        self._take(50)                                        # what is pressed meanwhile is not lost
        app.set_fullscreen(WALL, True)
        self.wall, self.lost_wall, self._checked = True, False, 0
        return True

    def wall_window(self) -> tuple[int, int, int, int] | None:
        """(x, y, width, height) of what the wall's window really takes. OpenCV says "full screen" of a small one too."""
        try:
            x, y, w, h = cv2.getWindowImageRect(WALL) if self.wall else (0, 0, 0, 0)
        except cv2.error:
            return None
        return (x, y, w, h) if w > 0 and h > 0 else None      # OpenCV says -1 of a window that is gone

    def close_wall(self) -> None:
        app._close_window(WALL)
        self.seen.discard(WALL)
        self.wall = False

    def _take(self, wait: int) -> bool:
        code = cv2.waitKeyEx(wait)
        if code >= 0:
            self.kept.append("\x1b" if code & 0xFF == 27 else hardware.letter(code))
        return code >= 0

    def poll(self):
        while len(self.kept) < 8 and self._take(1):           # every key that OpenCV still has. With Qt, on Linux, that is
            pass                                              # one: of two keys within one picture the first is lost there
        struck, self.kept = self.kept, []
        if hardware.closed(self.seen, (LAPTOP, WALL) if self.wall else (LAPTOP,)):
            self.gone = True
        if self.wall:
            self._checked += 1
            if self._checked % 30 == 0 and not self._there():
                self.close_wall()
                self.lost_wall = True
        buttons, self.buttons = self.buttons, []
        return [k for k in struck if k], self.mouse, buttons

    def present(self, frame, panel, art_box, sheet=None) -> None:
        self.renderer.draw(frame)
        picture = self.renderer.read()
        if panel is not None:
            self.panel = panel.copy()
        x, y, w, h = art_box
        if sheet is None:                                     # above half the size both look the same, and this one costs a fifth
            sheet = cv2.resize(picture, (w, h), interpolation=cv2.INTER_LINEAR if 2 * w >= picture.shape[1] else cv2.INTER_AREA)
        self.panel[y:y + h, x:x + w] = sheet
        if self.gone:                                         # imshow would open a closed window again
            return
        cv2.imshow(LAPTOP, self.panel)
        if self.wall:
            _, _, ww, wh = self.wall_box
            s = min(ww / 16, wh / 9)
            pw, ph = round(16 * s), round(9 * s)
            left, top = (ww - pw) // 2, (wh - ph) // 2
            free = self.whole[top:top + ph, left:left + pw]
            if (pw, ph) == self.renderer.size:
                free[:] = picture
            else:
                cv2.resize(picture, (pw, ph), dst=free, interpolation=cv2.INTER_LINEAR)
            cv2.imshow(WALL, self.whole)

    def set_tier(self, tier) -> None:
        self.renderer.bloom = tier.bloom
        if self.renderer.scale != LIGHT * tier.scale:         # words and arrows stay as sharp as they were
            self.renderer.resize(self.renderer.size, LIGHT * tier.scale)

    def about(self) -> dict:
        """For the note of a report: what draws, and on which screens."""
        try:
            found = [f"{w}x{h}" for _, _, w, h in hardware.displays()]
        except ValueError:
            found = None
        return {"card": None, "drawn by the processor": True, "windows by": cv2.currentUIFramework(), "picture": "{}x{}".format(*self.renderer.size),
                "laptop window": "{}x{}".format(*self.size), "screens": found, "wall's screen": "{2}x{3}".format(*self.wall_box) if self.wall_box else None,
                "wall's window": "{2}x{3} at {0},{1}".format(*real) if (real := self.wall_window()) else None,
                "not known": {"hertz, scale": "OpenCV does not say"}}

    def close(self) -> None:
        self.close_wall()
        app._close_window(LAPTOP)
        self.renderer.release()
