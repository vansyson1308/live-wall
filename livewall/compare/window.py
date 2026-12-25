"""The window in which the film is clicked. It knows the film, the calibration's four marks and what was clicked so far.

It has no way to the log: `annotate` is not given its name, and nothing in here or in what it uses reads one (a test
watches every file that is opened). So neither the choice of the frames nor a click can lean on what the log says.

Work holds the whole state and does what a key or the mouse asks for; `annotate` is the loop round it. Four stages follow
from the events of clicks.py: the marks (beginning, end), the visible parts, the ball in every chosen frame, sealing. Every
event is on the disk before the next picture is drawn. q, a closed window or a crash lose nothing: the same command goes on.

A click is a place in the window. View turns it into a place in the film, also when zoomed: zooming changes how
exactly one can click and nothing else. It is worth it: where the window has not its full size, OpenCV rounds the place
of the mouse down to a whole pixel, so a click is on average half a pixel too far to the left and up (measured with
OpenCV 5.1 and Qt: 0.5 at 92 % of the size, 0.6 at 78 %, 0 at 100 %). At zoom 4 that is a quarter of it in the film.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import cv2
import numpy as np

from livewall import app
from livewall.compare import clicks as ck
from livewall.compare import marks as mk
from livewall.compare import selection
from livewall.compare.film import Reader, scan
from livewall.depth import BALL_RADIUS_M
from livewall.geometry import apply_h
from livewall.hardware import MARKS, Refused, closed, number_row

WINDOW = "LiveWall film"
SIZE = 1280, 720
TEXT_PX = 100                # the strip below the picture
JUMP, PLAY = 60, 4           # frames: a quarter of a second at 240 fps; a film played at about half speed
MAX_ZOOM = 16
ZOOM_KEYS = "+/- or wheel zoom  0 all of the picture"
MOVE_KEYS = "a/d one frame back/on  s/w a quarter second back/on  space plays  " + ZOOM_KEYS
CODES = {10: "\r", 81: "a", 82: "w", 83: "d", 84: "s"}         # Enter; the arrow keys of some desktops, else Q R S T
REASON_KEYS = "1234", "jklm"  # for selection.WHY. Not every keyboard types digits; no key of the stages is a reason


class View:
    """Which part of the film's picture the window shows."""

    def __init__(self, film_size):
        self.size, self.zoom = np.array(film_size, float), 1.0
        self.centre = (self.size - 1) / 2

    @property
    def scale(self) -> float:
        """Pixels of the window for one of the film."""
        return float(min(np.array(SIZE) / self.size) * self.zoom)

    def to_window(self, px) -> np.ndarray:
        return (np.asarray(px, float) - self.centre) * self.scale + (np.array(SIZE) - 1) / 2

    def to_film(self, xy) -> np.ndarray:
        return (np.asarray(xy, float) - (np.array(SIZE) - 1) / 2) / self.scale + self.centre

    def zoom_at(self, xy, factor: float) -> None:
        """The place under the mouse stays under the mouse, as long as no empty border has to be shown."""
        held = self.to_film(xy)
        self.zoom = float(np.clip(self.zoom * factor, 1, MAX_ZOOM))
        shown = np.array(SIZE) / self.scale / 2
        centre = held - (np.asarray(xy, float) - (np.array(SIZE) - 1) / 2) / self.scale
        low, high = shown - 0.5, np.maximum(self.size - shown, shown) - 0.5
        self.centre = np.where(2 * shown >= self.size, (self.size - 1) / 2, np.clip(centre, low, high))

    def draw(self, picture) -> np.ndarray:
        shift = self.to_window((0, 0))
        return cv2.warpAffine(picture, np.float64([[self.scale, 0, shift[0]], [0, self.scale, shift[1]]]), SIZE)


class Work:
    """What the operator has done and sees. save(events) is called after every event."""

    def __init__(self, film, head: dict, events: list, save, picture):
        self.film, self.head, self.events, self._save, self._picture = film, head, events, save, picture
        self.view, self.i, self.playing, self.sealing = View(film.size), 0, False, False
        self.points, self.ring, self.begun, self.asking = [], None, None, False
        self.message, self.mouse_at = "", (SIZE[0] / 2, SIZE[1] / 2)
        self._then = None
        self.state = ck.state(events)
        self.go_on()

    # -- where are we
    @property
    def stage(self) -> str:
        s = self.state
        return "marks" if set(s.marks) != set(ck.ENDS) else "visible" if not s.frozen else "ball"

    @property
    def end(self) -> str:
        return "last" if "first" in self.state.marks else "first"

    def frames(self) -> list[int]:
        return sorted(selection.asked(*selection.choose(self.state.visible), self.state.unusable))

    def go_on(self) -> None:
        """To the next thing to do."""
        self.points, self.ring, self.begun, self.asking, self.playing = [], None, None, False, False
        if self.stage == "marks":
            self.i = 0 if self.end == "first" else len(self.film.t) - 1
        elif self.stage == "visible":
            self.i = self.state.visible[-1][1] if self.state.visible else 0
        else:
            left = [f for f in self.frames() if f not in self.state.clicks]
            self.i = left[0] if left else self.frames()[-1]

    @property
    def complete(self) -> bool:
        return self.stage == "ball" and all(f in self.state.clicks for f in self.frames())

    def do(self, **event) -> None:
        self.events.append(event)
        self.state = ck.state(self.events)
        self._save(self.events)

    # -- what the operator does
    def mouse(self, event, x, y, flags=0, *_) -> None:
        self.mouse_at = x, min(y, SIZE[1] - 1)
        if event == cv2.EVENT_MOUSEWHEEL:
            self.view.zoom_at(self.mouse_at, 1.25 if flags > 0 else 0.8)
        elif y < SIZE[1] and event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            self._then, self.message = None, ""               # a y now would seal without this click
            px = [float(v) for v in self.view.to_film((x, y))]
            if not (0 <= px[0] <= self.film.size[0] - 1 and 0 <= px[1] <= self.film.size[1] - 1):
                return
            if self.stage == "marks" and event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 4:
                self.points.append(px)
            elif self.stage == "ball" and event == cv2.EVENT_LBUTTONDOWN:
                self.points = [px]
            elif self.stage == "ball":
                self.ring = px

    def key(self, k: str) -> None:
        """One key; "\\r" is Enter, "" none. What cannot be done is said in `message`."""
        if not k:
            if self.playing:
                self.move(PLAY)
            return
        self.message, then, self._then = "", self._then, None
        try:
            if k == "y" and then:
                then()
            elif k == "0":
                self.view = View(self.film.size)
            elif k in "+=-":
                self.view.zoom_at(self.mouse_at, 0.8 if k == "-" else 1.25)
            elif self.asking:
                self.asking = False
                for why, keys in zip(selection.WHY, zip(*REASON_KEYS)):
                    if k in keys:
                        self.do(do="unusable", frame=self.i, why=why)
                        self.go_on()
            elif k == "u" and not (self.stage == "marks" and self.points):
                self.take_back()
            else:
                getattr(self, "_" + self.stage)(k)
        except Refused as e:
            self.message = str(e)

    def _sure(self, what: str, then) -> None:
        """For what cannot be taken back: only y, as the next key, does it. Not Enter: that repeats when it is held down."""
        self._then, self.message = then, what + ". Press y if that is right"

    def _freeze(self) -> None:
        self.do(do="freeze")
        self.go_on()

    def _seal(self) -> None:
        self.sealing = True

    def take_back(self) -> None:
        if self.begun is not None:
            self.begun = None
        elif ck.live(self.events)[-1:] not in ([], [{"do": "freeze"}]):
            self.do(do="undo")
            self.go_on()

    def move(self, by: int) -> None:
        n = len(self.film.t)
        low, high = 0, n - 1
        if self.stage == "marks":                             # near the beginning, or near the end
            near = int((1 - mk.MARKS_APART) / 2 * n)
            low, high = (0, near) if self.end == "first" else (n - 1 - near, n - 1)
        self.i = min(max(self.i + by, low), high)
        self.playing = self.playing and self.i < high

    def _step(self, k: str) -> None:
        if k == " ":
            self.playing = not self.playing
        elif k in "adsw":
            self.playing = False
            self.move({"a": -1, "d": 1, "s": -JUMP, "w": JUMP}[k])

    def _marks(self, k: str) -> None:
        if k == "u":
            self.points.pop()
        elif k == "\r" and len(self.points) == 4:
            px, marks_m = np.array(self.points), self.head["calibration"]["marks_m"]
            if self.end == "first":
                mk.film_to_wall(px, marks_m)
            else:
                try:
                    ck.moved_or_refused(mk.film_to_wall(self.state.marks["first"][1], marks_m), px, marks_m)
                except Refused:
                    self.do(do="undo")                        # which of the two sets is wrong nobody knows: both again
                    self.go_on()
                    raise
            self.do(do="marks", end=self.end, frame=self.i, px=self.points)
            self.go_on()
        else:
            self._step(k)

    def _visible(self, k: str) -> None:
        if k == "v" and self.begun is None:
            self.begun = self.i
        elif k == "v":
            self.do(do="visible", first=min(self.begun, self.i), last=max(self.begun, self.i))
            self.begun = None
        elif k == "\r":
            if self.begun is not None:
                raise Refused("press v at the last frame of the visible part first")
            selection.choose(self.state.visible)
            self._sure("the ball is visible in the green parts and nowhere else in the film. After this they cannot be "
                       "changed", self._freeze)
        else:
            self._step(k)

    def _ball(self, k: str) -> None:
        frames = self.frames()
        at = frames.index(self.i)
        if k in "\r " and (self.points or self.ring):
            if self.points:
                self.do(do="click", frame=self.i, px=self.points[0])
            if self.ring:
                self.do(do="ring", frame=self.i, px=self.ring)
            self.go_on()
        elif k == "\r" and self.complete:
            self._sure("all frames are clicked and will be sealed. After this no click can be changed", self._seal)
        elif k in "\r " and self.i in self.state.clicks:
            self.go_on()
        elif k == "x":
            self.asking = True
        elif k in "bn":
            self.points, self.ring = [], None
            self.i = frames[min(max(at + (1 if k == "n" else -1), 0), len(frames) - 1)]

    # -- what the operator sees
    def text(self) -> list[str]:
        n, s = len(self.film.t), self.state
        where = f"frame {self.i} of {n}, {self.film.t[self.i]:.3f} s. "
        if self.asking:
            reasons = "  ".join(f"{n}/{k} {w}" for n, k, w in zip(*REASON_KEYS, selection.WHY))
            return ["why can the ball's centre not be clicked here?  (any other key: it can)", reasons]
        if self.stage == "marks":
            k = len(self.points)
            what = f"zoom in (+ or wheel) and click the centre of the {MARKS[k]} mark" if k < 4 else "Enter: accept"
            return [f"the marks at the {'beginning' if self.end == 'first' else 'end'} of the film: {what}", where + MOVE_KEYS,
                    "u take the last click back  q stop (all is saved)"]
        if self.stage == "visible":
            total = len(selection.visible_frames(s.visible))
            return ["in which frames can the ball be seen? v at the first one, v again at the last one"
                    + (f"  (begun at {self.begun})" if self.begun is not None else ""), where + MOVE_KEYS,
                    f"{len(s.visible)} parts, {total} frames  u take the last part back  Enter: these are all  q stop"]
        frames = self.frames()
        done = sum(f in s.clicks for f in frames)
        if self.complete and not (self.points or self.ring):
            return [f"all {done} frames are clicked. Enter: seal them, then the log is read",
                    where + "b/n look at them again, a new click replaces the old one"]
        return [f"{done} of {len(frames)} done. Zoom in (+ or wheel) and click the ball's centre: the circle must fit "
                "round the ball. Then Enter or space",
                where + "x it cannot be clicked  b/n the frame before/after  u undo  " + ZOOM_KEYS + "  q stop",
                "right button: the centre of the green ring, if there is one (optional)"]

    def draw(self) -> np.ndarray:
        img = cv2.copyMakeBorder(self.view.draw(self._picture(self.i)), 0, TEXT_PX, 0, 0, cv2.BORDER_CONSTANT)
        s, clicked = self.state, self.points
        if self.stage == "marks":
            for p, name in zip(self.points, MARKS):
                self._cross(img, p, (0, 0, 255))
                x, y = (int(v) for v in self.view.to_window(p))
                app.label(img, name, (min(x + 10, SIZE[0] - 110), y - 10))
        elif self.stage == "ball":
            old = [s.clicks[self.i]] if self.i in s.clicks and not clicked else []
            for p, colour in [(p, (0, 0, 255)) for p in clicked] + [(p, (0, 200, 0)) for p in old]:
                self._cross(img, p, colour)
                outline = np.round(self.view.to_window(self._ball_at(p))).astype(np.int32)
                cv2.polylines(img, [outline], True, colour, 1, cv2.LINE_AA)
            for p in [self.ring or s.rings.get(self.i)]:
                if p is not None:
                    self._cross(img, p, (255, 255, 0))
        n = len(self.film.t)
        for a, b in s.visible:                                # a time line
            cv2.rectangle(img, (int(a / n * SIZE[0]), SIZE[1]), (int(b / n * SIZE[0]), SIZE[1] + 5), (0, 200, 0), -1)
        cv2.line(img, (int(self.i / n * SIZE[0]), SIZE[1]), (int(self.i / n * SIZE[0]), SIZE[1] + 9), (255, 255, 255), 2)
        app.draw_hud(img, textwrap.wrap(self.message, 135) + self.text() if self.message else self.text())
        return img

    def _cross(self, img, px, colour) -> None:
        x, y = (int(round(v)) for v in self.view.to_window(px))
        cv2.drawMarker(img, (x, y), colour, cv2.MARKER_CROSS, 16, 1)

    def _ball_at(self, px) -> np.ndarray:
        """The ball's outline in the film if its centre is at px, on the wall."""
        H = mk.film_to_wall(self.state.marks["first"][1], self.head["calibration"]["marks_m"])
        a = np.linspace(0, 2 * np.pi, 33)[:-1]
        return apply_h(np.linalg.inv(H), apply_h(H, [px]) + BALL_RADIUS_M * np.c_[np.cos(a), np.sin(a)])


def annotate(film_path, room: dict, room_path, sealed_path, capture_fps: float | None = None) -> Path:
    """Let the operator click the film and write the sealed file. Refused if the work is stopped; it is then in the
    unfinished file, and the same call goes on with it."""
    app.require_gui("")
    unfinished = unfinished_path(sealed_path)
    print("reading the times of all frames of the film (this can take a minute) ...")
    film = scan(film_path, capture_fps)
    head = ck.head_of(film, room, room_path)
    events = ck.resume(unfinished, head) if unfinished.exists() else []
    if events:
        print(f"going on with {unfinished}")
    reader = Reader(film)
    try:
        app.open_window(WINDOW, instead="")
        cv2.resizeWindow(WINDOW, SIZE[0], SIZE[1] + TEXT_PX)
        work, seen = Work(film, head, events, lambda e: ck.save(unfinished, head, e), reader.picture), set()
        cv2.setMouseCallback(WINDOW, work.mouse)
        while not work.sealing:
            cv2.imshow(WINDOW, work.draw())
            code = cv2.waitKeyEx(20)
            digit, k = number_row(code), code & 0xFF
            if closed(seen, (WINDOW,)) or k in (ord("q"), 27):
                raise Refused(f"stopped before all frames were clicked. All is kept in {unfinished}: the same command goes on"
                              if work.events else "stopped before anything was clicked")
            work.key(digit or ("" if k == 255 else CODES.get(k, chr(k).lower())))
        ck.seal(sealed_path, head, work.events, film)
    finally:
        reader.close()
        app._close_window(WINDOW)
    unfinished.unlink(missing_ok=True)                        # every event is in the sealed file
    return Path(sealed_path)


def unfinished_path(sealed_path) -> Path:
    p = Path(sealed_path)
    return p.with_name(f"{p.stem}.unfinished{p.suffix}")
