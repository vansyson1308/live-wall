"""Draws a paint.Frame with numpy and OpenCV: for a computer without OpenGL 3.3, and for the tests. Agent-owned.

    r = CPU((1280, 720))
    r.draw(frame)
    r.read()                        uint8 BGR, top line first

The same lists, order, film curve and bloom as render_gl.py. The light is drawn at scale times the size (640 x 360 with 0.5) and
enlarged, words and arrows at full size, so the lesson stays readable on the slow way.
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
        self._stamps: dict[tuple, tuple | None] = {}          # of the shapes and lines over the last picture
        self.resize(size, scale)

    def resize(self, size, scale: float = 0.5) -> None:
        self.size, self.scale = tuple(size), scale
        self.art_size = max(round(size[0] * scale), 16), max(round(size[1] * scale), 9)
        self.release()
        self._picture = np.zeros((self.size[1], self.size[0], 3), np.uint8)
        steps = np.linspace(0, 1, 4096)
        self._curve = np.rint(255 * paint.srgb(1 - np.exp(-8 * steps))).astype(np.uint8)       # light 0..8

    def release(self) -> None:
        self._layers.clear()
        self._backs.clear()
        self._stamps.clear()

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
        before, self._stamps = self._stamps, {}
        for op in frame.over:
            self._read(op, before)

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
            for where, colour, a in self._cover(op, w, h):
                part, a = art[where], a[:, :, None]
                if not op.add:
                    part *= 1 - a
                part += colour * a
            return art
        raise TypeError(f"no way to draw {type(op).__name__}")

    def _read(self, op, before: dict) -> None:
        h = self.size[1]
        if isinstance(op, paint.Text):
            cap = round(op.cap * h * 2) / 2
            x = op.at[0] * h - {"start": 0.0, "middle": 0.5, "end": 1.0}[op.align] * text.width(op.text, cap)
            text.put(self._picture, op.text, (x, op.at[1] * h), cap, _bgr(op.rgb), op.alpha)
            return
        if not isinstance(op, (paint.Strokes, paint.Mesh)):
            raise TypeError(f"{type(op).__name__} does not go over a finished picture")
        key = type(op), *(v.tobytes() for v in vars(op).values() if isinstance(v, np.ndarray))
        stamp = self._stamps.get(key) or before.get(key)
        if stamp is None and key in before:                   # it stands still: from now on it is not computed again
            stamp = self._stamp(op)
        self._stamps[key] = stamp                             # for as long as every picture has it
        if stamp is None and isinstance(op, paint.Mesh) and len(op.tri) > 2:
            stamp = self._plate(op)
        if stamp is not None:
            self._press(*stamp)
        else:
            for poly, rgba in zip(*_faces(op, h)):
                _fill(self._picture, poly * h, rgba)

    def _press(self, where=None, keep=None, add=None) -> None:
        """keep: how much is left of the picture below, add: what comes on it, both for every value of the part. Nothing: outside."""
        if where is None:
            return
        if isinstance(where, np.ndarray):                     # single pixels
            part = self._picture.reshape(-1, 3)
        else:
            part = self._picture
        part[where] = cv2.add(cv2.multiply(part[where], keep, dtype=cv2.CV_32F), add, dtype=cv2.CV_8U)       # never above 255

    def _plate(self, op) -> tuple:
        """Many faces as one thing: those that touch must not add up to a line."""
        for where, colour, a in self._cover(op, *self.size):
            a = cv2.merge([a, a, a])
            return where, 1 - a, 255 * colour[:, :, ::-1] * a
        return ()

    def _stamp(self, op) -> tuple:
        """What op does to any picture, for _press."""
        w, h = self.size
        if isinstance(op, paint.Mesh) and len(op.tri) > 2:
            made = self._plate(op)
            if not made:
                return made
            where, keep, add = made
        else:
            polys, rgba = _faces(op, h)
            polys = polys * h
            box = _box(polys.reshape(-1, 2), w, h) if polys.size else None
            if box is None:
                return ()
            x0, y0, x1, y1 = box
            black = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
            white = ~black
            for img in (black, white):                        # what it makes of these two says what it makes of all others
                for poly, c in zip(polys, rgba):
                    _fill(img, poly - (x0, y0), c)
            add = black.astype(F)
            where, keep = (slice(y0, y1), slice(x0, x1)), (white - add) / F(255)
        y, x = np.nonzero((keep < 1).any(2))
        if not len(y):                                        # a line that is quite transparent
            return ()
        if 8 * len(y) > keep.size // 3:
            return where, keep, np.ascontiguousarray(add)
        return (y + where[0].start) * w + x + where[1].start, keep[y, x], add[y, x]

    def _cover(self, op, w: int, h: int):
        """(where, colour, share 0..1) of the part that the shapes of op cover, all with their own colour, in one go."""
        light, thin = max(float(op.rgba[:, :3].max(initial=0)), 1e-6), isinstance(op, paint.Strokes) and float(op.r.max()) * h < 1.6
        polys, rgba = (op.xy, None) if thin else _faces(op, h)
        if not polys.size:
            return
        at = np.rint(polys * (h * (1 << SHIFT))).astype(np.int32)
        box = _box(at.reshape(-1, 2) / (1 << SHIFT), w, h)
        if box is None:
            return
        x0, y0, x1, y1 = box
        ink = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
        at -= np.int32((x0 << SHIFT, y0 << SHIFT))
        if thin:
            _threads(ink, op, at, h, light)
        else:
            for poly, c in zip(at, _ink(rgba, light)):
                cv2.fillConvexPoly(ink, poly, c, cv2.LINE_AA, SHIFT)
        share = cv2.extractChannel(ink, 3)
        x, y, wide, tall = cv2.boundingRect(share)
        if wide:                                              # only the part that something is in
            here = slice(y, y + tall), slice(x, x + wide)
            yield (slice(y0 + y, y0 + y + tall), slice(x0 + x, x0 + x + wide)), ink[here][:, :, :3].astype(F) * F(light / 255), \
                share[here].astype(F) / 255


def _box(xy: np.ndarray, w: int, h: int) -> tuple[int, int, int, int] | None:
    """Left, top, right, bottom of the pixels that these corners reach, soft edges with them. None: outside the picture."""
    x0, y0 = np.maximum(np.floor(xy.min(0)).astype(int) - 3, 0).tolist()
    x1, y1 = np.minimum(np.ceil(xy.max(0)).astype(int) + 4, (w, h)).tolist()
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def _ink(rgba: np.ndarray, light: float) -> list[list[float]]:
    """Colours as OpenCV takes them, 0..255; light: the brightest value that has to fit."""
    c = np.clip(rgba * (255 / light, 255 / light, 255 / light, 255), 0, 255)
    return c.tolist()


def _threads(ink: np.ndarray, op, at: np.ndarray, h: int, light: float) -> None:
    """Lines thinner than three pixels: as many pieces as they have colours, no shape for each. at: op.xy in the pixels of ink."""
    n = len(op.xy)
    cuts = np.concatenate([np.arange(i, j - 1, 6) for i, j in zip(op.first, np.append(op.first[1:], n))])
    ends = np.minimum(cuts + 7, np.append(op.first[1:], n)[np.searchsorted(op.first, cuts, "right") - 1])
    middle = (cuts + ends) // 2
    r, rgba = op.r[middle] * h, op.rgba[middle].copy()
    thick = np.maximum(np.rint(2 * r), 1)
    rgba[:, 3] *= np.minimum(2 * r / thick, 1.0)
    for i, j, c, t in zip(cuts.tolist(), ends.tolist(), _ink(rgba, light), thick.astype(int).tolist()):
        if c[3] >= 1:
            cv2.polylines(ink, [at[i:j]], False, c, t, cv2.LINE_AA, SHIFT)


def _bgr(rgb) -> tuple[float, float, float]:
    return tuple(255 * float(np.clip(v, 0, 1)) for v in rgb[2::-1])


def _faces(op, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Corners in canvas units (k, 3 or more, 2) and one colour (k, 4) of every triangle, or of every piece of a line."""
    if isinstance(op, paint.Mesh):
        flat = len(op.xy) and np.ptp(op.rgba, 0).max() < 1e-6
        if flat and len(op.tri) == len(op.xy) - 2 and (op.tri[:, 0] == 0).all():              # Frame.area: one shape
            return op.xy[None], op.rgba[:1]
        return op.xy[op.tri], op.rgba[op.tri].mean(1)
    grown = 0.75 / h                                          # OpenCV's soft edge makes a shape so much wider on every side
    xy, rgba, _, tri = paint.ribbon(op, -grown)
    rgba = rgba * (1, 1, 1, min(max(2 * float(op.r.max()) * h / 1.7, 0.25), 1.0))
    n = len(tri) // 2
    a, b, c, d = tri[:n, 0], tri[:n, 1], tri[:n, 2], tri[n:, 1]
    return xy[np.stack([a, b, d, c], 1)], (rgba[a] + rgba[c]) / 2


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
    """All dots at once: one long list of (pixel, light), added up in one go for each colour."""
    h, w = img.shape[:2]
    reach = int(np.ceil(2.0 * float(r.max())))
    dx, dy = (g.ravel() for g in np.meshgrid(*[np.arange(-reach, reach + 1)] * 2))
    near = dx * dx + dy * dy <= (2.0 * float(r.max()) + 0.8) ** 2
    dx, dy = dx[near], dy[near]
    base = np.floor(xy).astype(np.int32)
    px, py = base[:, :1] + dx, base[:, 1:] + dy
    d = ((px + F(0.5) - xy[:, :1]) ** 2 + (py + F(0.5) - xy[:, 1:]) ** 2) / (r * r)[:, None]
    keep = (px >= 0) & (px < w) & (py >= 0) & (py < h) & (d < 5.3)
    who, which = np.nonzero(keep)
    at, g = py[who, which] * w + px[who, which], np.exp(-d[who, which])
    first, last = int(at.min(initial=h * w)) // w, int(at.max(initial=0)) // w + 1
    if first >= last:
        return
    at -= first * w                                           # only the rows that something is in
    flat = img[first:last].reshape(-1, 3)
    for k in range(3):
        flat[:, k] += np.bincount(at, g * rgb[who, k], (last - first) * w)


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
