"""Draws a paint.Frame with numpy and OpenCV: for a computer without OpenGL 3.3, and for the tests. Agent-owned.

    r = CPU((1280, 720))
    r.draw(frame)
    r.read()                        uint8 BGR, top line first

The same lists, order, film curve and bloom as render_gl.py. The light is drawn at 640 x 360 (scale 0.5) and enlarged, words
and arrows at full size, so the lesson stays readable on the slow way.
"""
from __future__ import annotations

import cv2
import numpy as np

from livewall.studio import paint, text
from livewall.studio.contract import ASPECT
from livewall.studio.paint import F

SHIFT = 4                                                     # sixteenths of a pixel for OpenCV's shapes


class CPU:
    name = "cpu"

    def __init__(self, size=(1280, 720), scale: float = 0.5, bloom: bool = True):
        self.bloom = bloom
        self._layers: dict[str, np.ndarray] = {}
        self._backs: dict[str, np.ndarray] = {}
        self.resize(size, scale)

    def resize(self, size, scale: float = 0.5) -> None:
        self.size, self.scale = tuple(size), scale
        self.art_size = max(round(size[0] * scale), 16), max(round(size[1] * scale), 9)
        self._layers.clear()
        self._backs.clear()
        self._picture = np.zeros((self.size[1], self.size[0], 3), np.uint8)
        steps = np.linspace(0, 1, 4096)
        self._curve = np.rint(255 * paint.srgb(1 - np.exp(-8 * steps))).astype(np.uint8)       # light 0..8

    def release(self) -> None:
        self._layers.clear()
        self._backs.clear()

    def read(self) -> np.ndarray:
        return self._picture.copy()

    # ------------------------------------------------ one picture
    def draw(self, frame: paint.Frame) -> None:
        if frame.dark:
            self._picture[:] = 0
            return
        w, h = self.art_size
        art = np.zeros((h, w, 3), F)
        for op in frame.art:
            art = self._light(op, art)
        if self.bloom and frame.bloom:
            small = cv2.resize(art, (max(w // 4, 1), max(h // 4, 1)), interpolation=cv2.INTER_AREA)
            top = small.max(2, keepdims=True)
            t = np.clip((top - 0.35) / 0.85, 0, 1)
            small = np.minimum(small * t * t * (3 - 2 * t), 8)
            wide = cv2.GaussianBlur(small, (0, 0), 6 * h / 720 + 0.5)
            art += frame.bloom * cv2.resize(0.55 * cv2.GaussianBlur(small, (0, 0), 2 * h / 720 + 0.5) + 0.45 * wide,
                                            (w, h), interpolation=cv2.INTER_LINEAR)
        at = np.clip(art * (frame.exposure * 4095 / 8), 0, 4095).astype(np.uint16)
        shown = self._curve[at][:, :, ::-1]
        self._picture = (np.ascontiguousarray(shown) if self.size == self.art_size else
                         cv2.resize(np.ascontiguousarray(shown), self.size, interpolation=cv2.INTER_LINEAR))
        for op in frame.over:
            self._read(op)

    def _light(self, op, art: np.ndarray) -> np.ndarray:
        w, h = self.art_size
        if isinstance(op, paint.Backdrop):
            if op.key not in self._backs:
                self._backs[op.key] = np.asarray(op.make(w, h), F)
            return art + self._backs[op.key] * F(op.gain)
        if isinstance(op, paint.Shade):
            made = np.asarray(op.cpu(w, h), F)
            if made.shape[:2] != (h, w):
                made = cv2.resize(made, (w, h), interpolation=cv2.INTER_LINEAR)
            return art + made if op.add else made.copy()
        if isinstance(op, paint.Dots):
            _splat(art, op.xy * h, op.r * h, op.rgb)
            return art
        if isinstance(op, paint.Trails):
            layer = self._layers.get(op.key)
            if layer is None or op.fresh:
                layer = self._layers[op.key] = np.zeros((h, w, 3), F)
            if op.elapsed > 0:
                layer *= F(0.5 ** (op.elapsed / op.half_life))
            _pieces(layer, op.a * h, op.b * h, max(op.r * h, 0.75), op.rgb, op.r * h)
            return art + layer * F(op.gain)
        if isinstance(op, (paint.Strokes, paint.Mesh)):
            for colour, a in self._cover(op, w, h):
                if op.add:
                    art += colour * a
                else:
                    art *= 1 - a
                    art += colour * a
            return art
        raise TypeError(f"no way to draw {type(op).__name__}")

    def _read(self, op) -> None:
        w, h = self.size
        if isinstance(op, paint.Text):
            x = op.at[0] * h - {"start": 0.0, "middle": 0.5, "end": 1.0}[op.align] * text.width(op.text, op.cap * h)
            text.put(self._picture, op.text, (x, op.at[1] * h), round(op.cap * h * 2) / 2, _bgr(op.rgb), op.alpha)
            return
        if not isinstance(op, (paint.Strokes, paint.Mesh)):
            raise TypeError(f"{type(op).__name__} does not go over a finished picture")
        for poly, rgba in _faces(op, 0.0):
            _fill(self._picture, poly * h, rgba)

    def _cover(self, op, w: int, h: int):
        """(colour, share 0..1) of the picture that the shapes of op cover, all with their own colour, in one go."""
        ink = np.zeros((h, w, 4), np.uint8)
        light = max(float(op.rgba[:, :3].max(initial=0)), 1e-6)
        for poly, rgba in _faces(op, 0.0):
            c = [*np.clip(rgba[:3] / light * 255, 0, 255).tolist(), 255 * float(np.clip(rgba[3], 0, 1))]
            cv2.fillConvexPoly(ink, np.rint(poly * h * (1 << SHIFT)).astype(np.int32), c, cv2.LINE_AA, SHIFT)
        a = ink[:, :, 3:].astype(F) / 255
        seen = ink.any(2, keepdims=True)
        if seen.any():
            yield ink[:, :, :3].astype(F) * F(light / 255), a


def _bgr(rgb) -> tuple[float, float, float]:
    return tuple(255 * float(np.clip(v, 0, 1)) for v in rgb[2::-1])


def _faces(op, soft: float):
    """(corners in canvas units, one colour) of every triangle, or of every piece of a line."""
    if isinstance(op, paint.Mesh):
        flat = len(op.xy) and np.ptp(op.rgba, 0).max() < 1e-6
        if flat and len(op.tri) == len(op.xy) - 2 and (op.tri[:, 0] == 0).all():              # Frame.area: one shape
            yield op.xy, op.rgba[0]
            return
        for t in op.tri:
            yield op.xy[t], op.rgba[t].mean(0)
        return
    xy, rgba, _, tri = paint.ribbon(op, soft)
    n = len(tri) // 2
    for (a, b, c), (_, d, _) in zip(tri[:n], tri[n:]):
        yield xy[[a, b, d, c]], (rgba[a] + rgba[c]) / 2


def _fill(img: np.ndarray, poly: np.ndarray, rgba) -> None:
    """One shape with its own alpha into a uint8 BGR picture; only the part that it touches is computed."""
    h, w = img.shape[:2]
    x0, y0 = np.maximum(np.floor(poly.min(0)).astype(int) - 1, 0)
    x1, y1 = np.minimum(np.ceil(poly.max(0)).astype(int) + 2, (w, h))
    if x0 >= x1 or y0 >= y1:
        return
    part = img[y0:y1, x0:x1]
    at = np.rint((poly - (x0, y0)) * (1 << SHIFT)).astype(np.int32)
    a = float(np.clip(rgba[3], 0, 1))
    if a > 0.995:
        whole = np.ascontiguousarray(part)
        cv2.fillConvexPoly(whole, at, _bgr(rgba), cv2.LINE_AA, SHIFT)
        part[:] = whole
        return
    mask = np.zeros(part.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, at, 255, cv2.LINE_AA, SHIFT)
    m = mask[:, :, None].astype(F) * F(a / 255)
    part[:] = np.rint(part * (1 - m) + np.asarray(_bgr(rgba), F) * m)


def _splat(img: np.ndarray, xy: np.ndarray, r: np.ndarray, rgb: np.ndarray) -> None:
    """Add soft round lights. Thousands of small ones in one go, big ones each by itself."""
    big = np.maximum(r, 0.75)
    rgb = rgb * ((r / big) ** 2)[:, None]
    small = big <= 2.0
    if small.any():
        _small(img, xy[small], big[small], rgb[small])
    h, w = img.shape[:2]
    for (x, y), s, c in zip(xy[~small], big[~small], rgb[~small]):
        reach = 2.3 * s
        x0, x1 = max(int(x - reach), 0), min(int(x + reach) + 1, w)
        y0, y1 = max(int(y - reach), 0), min(int(y + reach) + 1, h)
        if x0 < x1 and y0 < y1:
            gx = np.exp(-((np.arange(x0, x1) + 0.5 - x) / s) ** 2)
            gy = np.exp(-((np.arange(y0, y1) + 0.5 - y) / s) ** 2)
            img[y0:y1, x0:x1] += (np.outer(gy, gx)[:, :, None] * c).astype(F)


def _small(img: np.ndarray, xy: np.ndarray, r: np.ndarray, rgb: np.ndarray) -> None:
    h, w = img.shape[:2]
    reach = int(np.ceil(2.0 * float(r.max())))
    base = np.floor(xy).astype(np.int64)
    total = [np.zeros(h * w) for _ in range(3)]
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            px = base + (dx, dy)
            keep = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
            d = ((px + 0.5 - xy) ** 2).sum(1) / (r * r)
            keep &= d < 5.3
            if keep.any():
                at, g = px[keep, 1] * w + px[keep, 0], np.exp(-d[keep])
                for k in range(3):
                    total[k] += np.bincount(at, g * rgb[keep, k], h * w)
    img += np.stack(total, 1).reshape(h, w, 3).astype(F)


def _pieces(img: np.ndarray, a: np.ndarray, b: np.ndarray, r: float, rgb: np.ndarray, real: float) -> None:
    """Add short soft lines: dots so close together that they make one line of the same light as on the card."""
    if not len(a):
        return
    size = np.hypot(*(b - a).T)
    a, b, rgb, size = a[size > 1e-4], b[size > 1e-4], np.broadcast_to(rgb, (len(size), 3))[size > 1e-4], size[size > 1e-4]
    if not len(a):
        return
    n = np.maximum(np.ceil(size / r).astype(int), 1)
    who = np.repeat(np.arange(len(a)), n)
    k = np.arange(len(who)) - np.repeat(np.cumsum(n) - n, n)
    part = ((k + 0.5) / n[who])[:, None]
    gap = (size / n)[who] / (r * np.sqrt(np.pi))              # so many of these dots overlap at one place of the line
    _small(img, a[who] * (1 - part) + b[who] * part, np.full(len(who), r), rgb[who] * (gap * real / r)[:, None])
