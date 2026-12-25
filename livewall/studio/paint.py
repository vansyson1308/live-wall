"""What one picture consists of, said without a graphics card. Agent-owned (system side).

A scene fills a Frame. render_gl.py and render_cpu.py both know how to draw one, so a scene is written once, a test can look
into a Frame without drawing it, and a laptop without a graphics card gets the same lesson.

`art` is light: linear RGB, no upper limit, added or laid over each other in this order, then bloom and a film curve. `over`
is what is read: display colours (sRGB 0..1) laid over the finished picture as they are, without bloom and curve. All places
and sizes are canvas units (contract.py), arrays are float32.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from livewall.studio.contract import ASPECT

F = np.float32

# display colours for `over`: the studio has one voice in all scenes
IVORY, TURQUOISE, CORAL, MIST = (1.0, 0.93, 0.80), (0.38, 0.93, 0.87), (1.0, 0.55, 0.42), (0.72, 0.78, 0.88)
NIGHT = (0.015, 0.02, 0.05)


@dataclass
class Backdrop:
    """A still picture behind everything. make(width, height) -> float32 (h, w, 3), linear RGB, called once per size."""
    key: str
    make: Callable[[int, int], np.ndarray]
    gain: float = 1.0


@dataclass
class Shade:
    """A layer with its own way of being computed. glsl: `vec3 shade(vec2 p)` with p in canvas units, that may read
    `uniform`s named like `values` and textures named like `maps` (uv = p / vec2(ASPECT, 1)). cpu(width, height) gives the
    same picture for the processor, as small as it wants: it is enlarged. add: added to what is there, else over it."""
    key: str
    glsl: str
    values: dict[str, object]
    maps: dict[str, np.ndarray]
    cpu: Callable[[int, int], np.ndarray]
    add: bool = False


@dataclass
class Dots:
    """Soft round lights, added. xy (n, 2), r (n,) or one number, rgb (n, 3) or one colour."""
    xy: np.ndarray
    r: np.ndarray | float
    rgb: np.ndarray


@dataclass
class Trails:
    """Lines that stay and fade: a long exposure. Each picture adds the pieces a -> b to the layer `key`, whose light halves
    in half_life seconds of `elapsed`. elapsed 0: the layer stands still. fresh: it is emptied first."""
    key: str
    a: np.ndarray
    b: np.ndarray
    rgb: np.ndarray
    r: float
    half_life: float
    elapsed: float
    fresh: bool = False
    gain: float = 1.0                             # how bright the layer is shown; it keeps its light


@dataclass
class Strokes:
    """Smooth lines with their own width and colour at every point. first: where in xy each line begins."""
    xy: np.ndarray
    r: np.ndarray
    rgba: np.ndarray
    first: np.ndarray
    add: bool = False


@dataclass
class Mesh:
    """Triangles with a colour at every corner."""
    xy: np.ndarray
    rgba: np.ndarray
    tri: np.ndarray
    add: bool = False


@dataclass
class Text:
    """at: the middle of the line's foot, or its start or end, by align."""
    text: str
    at: tuple[float, float]
    cap: float                                    # height of an H
    rgb: tuple[float, float, float] = IVORY
    alpha: float = 1.0
    align: str = "middle"                         # start, middle, end


@dataclass
class Frame:
    art: list = field(default_factory=list)
    over: list = field(default_factory=list)
    bloom: float = 0.6
    exposure: float = 1.0
    dark: bool = False                            # black, whatever is in it

    # ------------------------------------------------ light
    def dots(self, xy, r, rgb) -> None:
        xy = np.asarray(xy, F).reshape(-1, 2)
        if len(xy):
            self.art.append(Dots(xy, _each(r, len(xy)), _colours(rgb, len(xy), 3)))

    def glow(self, at, r: float, rgb) -> None:
        self.dots([at], r, [rgb])

    # ------------------------------------------------ lines and areas: into `art` or `over`
    def line(self, xy, r, rgb, alpha=1.0, over: bool = False, add: bool = False) -> None:
        """One smooth line through the points. r: half its width."""
        xy = np.asarray(xy, F).reshape(-1, 2)
        if len(xy) > 1:
            (self.over if over else self.art).append(
                Strokes(xy, _each(r, len(xy)), _colours(rgb, len(xy), 4, alpha), np.zeros(1, np.int32), add))

    def lines(self, xy, r, rgba, first, over: bool = False, add: bool = False) -> None:
        xy = np.asarray(xy, F).reshape(-1, 2)
        if len(xy) > 1:
            (self.over if over else self.art).append(
                Strokes(xy, _each(r, len(xy)), _colours(rgba, len(xy), 4), np.asarray(first, np.int32), add))

    def mesh(self, xy, rgba, tri, over: bool = False, add: bool = False) -> None:
        xy = np.asarray(xy, F).reshape(-1, 2)
        if len(xy) > 2:
            (self.over if over else self.art).append(
                Mesh(xy, _colours(rgba, len(xy), 4), np.asarray(tri, np.int32).reshape(-1, 3), add))

    def area(self, outline, rgb, alpha: float = 1.0, over: bool = False) -> None:
        """A filled shape that its first point can see all of (convex, or a fan)."""
        n = len(outline)
        self.mesh(outline, _colours(rgb, n, 4, alpha), [(0, i, i + 1) for i in range(1, n - 1)], over)

    def ring(self, at, radius: float, r: float, rgb, alpha: float = 1.0, over: bool = False, add: bool = False,
             part: float = 1.0, start: float = -math.pi / 2) -> None:
        """A circle line, or the first `part` of it, clockwise from the top."""
        a = start + np.linspace(0, 2 * math.pi * part, max(int(72 * part), 3))
        self.line(np.stack([at[0] + radius * np.cos(a), at[1] + radius * np.sin(a)], 1), r, rgb, alpha, over, add)

    def disc(self, at, radius: float, rgb, alpha: float = 1.0, over: bool = False) -> None:
        a = np.linspace(0, 2 * math.pi, 40, endpoint=False)
        self.area(np.stack([at[0] + radius * np.cos(a), at[1] + radius * np.sin(a)], 1), rgb, alpha, over)

    def plate(self, box, rgb, alpha: float, corner: float = 0.018, edge=None, r: float = 0.0016) -> None:
        """A plate with round corners under words. box: x, y, width, height."""
        x, y, w, h = box
        c = min(corner, w / 2, h / 2)
        a = np.linspace(0, math.pi / 2, 7)
        xy = np.concatenate([np.stack([px + c * np.cos(a + k * math.pi / 2), py + c * np.sin(a + k * math.pi / 2)], 1)
                             for k, (px, py) in enumerate(((x + w - c, y + h - c), (x + c, y + h - c), (x + c, y + c),
                                                           (x + w - c, y + c)))])
        if alpha > 0:
            self.area(xy, rgb, alpha, over=True)
        if edge is not None:
            self.line(np.concatenate([xy, xy[:2]]), r, edge, over=True)

    def shape(self, name: str, at, radius: float, rgb, alpha: float = 1.0, r: float | None = None) -> None:
        """A mark in `over`: circle, square, triangle or diamond, filled, or only its edge with half width r."""
        if name == "circle":
            self.ring(at, radius, r, rgb, alpha, over=True) if r else self.disc(at, radius, rgb, alpha, over=True)
            return
        corners = {"square": (4, math.pi / 4, 1.2), "diamond": (4, 0.0, 1.25), "triangle": (3, -math.pi / 2, 1.3)}
        n, turn, big = corners[name]
        a = turn + np.arange(n + 1) * 2 * math.pi / n
        xy = np.stack([at[0] + big * radius * np.cos(a), at[1] + big * radius * np.sin(a)], 1)
        self.line(xy, r, rgb, alpha, over=True) if r else self.area(xy[:-1], rgb, alpha, over=True)

    def arrow(self, a, b, r: float, rgb, alpha: float = 1.0, over: bool = True) -> None:
        """From a to b. One that is too short for its head is a dot: no direction is shown that is not there."""
        (ax, ay), (bx, by) = a, b
        size = math.hypot(bx - ax, by - ay)
        if size < 2.5 * r:
            self.disc(a, 1.6 * r, rgb, alpha, over)
            return
        ux, uy = (bx - ax) / size, (by - ay) / size
        head = min(6.5 * r, 0.6 * size)
        cx, cy = bx - ux * head, by - uy * head
        self.line([a, (cx + ux * r, cy + uy * r)], r, rgb, alpha, over)
        self.area([b, (cx - uy * 0.55 * head, cy + ux * 0.55 * head), (cx + uy * 0.55 * head, cy - ux * 0.55 * head)], rgb,
                  alpha, over)

    # ------------------------------------------------ words
    def text(self, text: str, at, cap: float, rgb=IVORY, alpha: float = 1.0, align: str = "middle") -> None:
        if text and alpha > 0.004:
            self.over.append(Text(text, (float(at[0]), float(at[1])), cap, tuple(rgb), alpha, align))


def _each(v, n: int) -> np.ndarray:
    return np.broadcast_to(np.asarray(v, F), (n,))


def _colours(rgb, n: int, channels: int, alpha=None) -> np.ndarray:
    """(n, channels) from one colour or n of them. alpha: a number or n of them, for colours that have none."""
    c = np.asarray(rgb, F)
    c = np.broadcast_to(c, (n, c.shape[-1]))
    if channels == 4 and c.shape[1] == 3:
        c = np.concatenate([c, np.broadcast_to(np.asarray(1.0 if alpha is None else alpha, F), (n,))[:, None]], 1)
    return c[:, :channels]


def ribbon(s: Strokes, soft: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The lines as triangles: xy, rgba, side (-1..1 across, where 1 is `soft` outside the edge), and tri. Each line is a
    band whose sides meet at the corners."""
    xy, n = s.xy, len(s.xy)
    last = np.zeros(n, bool)
    start = np.zeros(n, bool)
    start[s.first] = True
    last[:-1] = start[1:]
    last[-1] = True
    d = np.zeros_like(xy)
    d[:-1] = xy[1:] - xy[:-1]
    d[last] = 0
    size = np.hypot(d[:, 0], d[:, 1])
    d /= np.maximum(size, 1e-9)[:, None]
    before = np.zeros_like(d)
    before[1:] = d[:-1]
    t = d + before                                            # the mean of both directions at a corner
    norm = np.hypot(t[:, 0], t[:, 1])
    flat = norm < 1e-6
    t[flat], norm[flat] = (1.0, 0.0), 1.0
    t /= norm[:, None]
    ends = start | last
    wide = np.where(ends, 1.0, np.minimum(2.0 / np.maximum(norm, 1e-6), 1.6))         # a corner is wider, not a spike
    half = np.maximum(s.r * wide + soft, 1e-5)[:, None].astype(F)
    normal = np.stack([-t[:, 1], t[:, 0]], 1)
    points = np.empty((2 * n, 2), F)
    points[0::2], points[1::2] = xy + normal * half, xy - normal * half
    side = np.tile(np.array([1, -1], F), n)
    i = 2 * np.flatnonzero(~last).astype(np.int32)
    tri = np.concatenate([np.stack([i, i + 1, i + 2], 1), np.stack([i + 1, i + 3, i + 2], 1)])
    return points, np.repeat(s.rgba, 2, 0), side, tri


# ------------------------------------------------ colours
def srgb(linear):
    """Linear light 0..1 -> what the display is given."""
    v = np.clip(linear, 0, 1)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(np.maximum(v, 1e-9), 1 / 2.4) - 0.055)


def linear(display):
    v = np.clip(display, 0, 1)
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))


def grid(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Canvas units of the middle of every pixel."""
    x = (np.arange(width, dtype=F) + F(0.5)) * F(ASPECT / width)
    y = (np.arange(height, dtype=F) + F(0.5)) * F(1 / height)
    return np.meshgrid(x, y)
