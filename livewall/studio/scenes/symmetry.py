"""6 · "Gương đối xứng": a figure of luminous ink, what it paints, and the image of both. Agent-owned (system side).

What is taught (`foot`, `reflect`, `half_turn`, `fold`): the reflection across a straight line in canvas units, where a
length is the same number in every direction. The axis is (x, y, angle): a point of it, and how far its upper end leans to
the right from upright, in radians. The image on the wall, the right answer, the perpendicular, the equal halves, the arc of
page 1 and the half turn of page 2 all come from these functions and the frozen point. This has nothing to do with the
mirrored camera picture (key M): that decides where a hand is, once, before a scene knows about it.

What is shown: threads of ink round the joints that were really seen, a brush whose width follows the speed of the hand, a
splash where it begins, dashes for the image, a wing of threads while nobody is there. That layer is art. A joint that is
missing is not drawn and nothing leads to it: the last joint before it ends in a broken ring. Nobody's body is measured or
judged: its size only decides how thick the threads lie.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from livewall.studio.contract import ASPECT, Controls, Option, Question
from livewall.studio.inputs.script import Move, Script
from livewall.studio.paint import IVORY, MIST, NIGHT, TURQUOISE, Backdrop, F, Frame, Shade, grid
from livewall.studio.scenes.base import DT, Action, Scene

LIFE = 12.0                      # seconds a painted trace stays
EVERY = 1 / 60                   # seconds between two points of a trace, at least
STEP = 0.008                     # canvas units between two points of a line as it is drawn
MANY = 700                       # points of one line, at most
TILT = math.radians(18)
ANGLES = tuple(math.radians(d) for d in (0, 25, 50, 90, 130, 155))                # upright again after half a turn
PLACES = (ASPECT / 2, 0.62, ASPECT - 0.62)
AREA = (0.07, 0.215), (ASPECT - 0.10, 0.80)                   # where the points of the lesson may lie: clear of the words
ROOM = (0.06, 0.24), (ASPECT - 0.06, 0.92)                    # later pages have no plates below
WALL = (0.02, 0.02), (ASPECT - 0.02, 0.98)
SHAPES = "circle", "triangle", "square"
CHAINS = tuple(tuple(f"{side}_{j}" for j in chain) for side in ("left", "right")
               for chain in (("shoulder", "elbow", "wrist"), ("hip", "knee", "ankle")))
INK, EMBER, COOL = np.float32([1.0, 0.86, 0.66]), np.float32([1.0, 0.27, 0.20]), np.float32([0.42, 0.50, 1.0])
ROSE, GREEN = np.float32([0.95, 0.10, 0.30]), np.float32([0.10, 0.75, 0.62])


# ------------------------------------------------ the geometry that is taught
def along(angle: float) -> np.ndarray:
    """The direction of an axis: one unit long, up when angle is 0."""
    return np.array([math.sin(angle), -math.cos(angle)])


def foot(p, axis) -> np.ndarray:
    """Where the perpendicular from p meets the axis. p: (2,) or (n, 2)."""
    p, c, u = np.asarray(p, float), np.array(axis[:2], float), along(axis[2])
    return c + ((p - c) @ u)[..., None] * u


def reflect(p, axis) -> np.ndarray:
    return 2 * foot(p, axis) - p


def half_turn(p, axis) -> np.ndarray:
    """Round the point (x, y) of the axis."""
    return 2 * np.array(axis[:2], float) - p


def fold(p, axis, part: float) -> np.ndarray:
    """The paper is folded along the axis and seen from the front. part 0: flat, 1: folded over, onto the other side."""
    f = foot(p, axis)
    return f + math.cos(math.pi * part) * (np.asarray(p, float) - f)


def turn(p, axis, part: float) -> np.ndarray:
    """On the way of a half turn: part 1 is half_turn."""
    a, c = math.pi * part, np.array(axis[:2], float)
    (x, y), m = (np.asarray(p, float) - c).T, (math.cos(a), math.sin(a))
    return c + np.stack([m[0] * x - m[1] * y, m[1] * x + m[0] * y], -1)


# ------------------------------------------------ ink
@dataclass
class Lines:
    """Many threads. light: 0..1, tone: 0 ivory to 1 ember, s: length along the thread, first: where each one begins."""
    xy: np.ndarray
    r: np.ndarray
    light: np.ndarray
    tone: np.ndarray
    s: np.ndarray
    first: np.ndarray

    @staticmethod
    def join(parts: list["Lines"]) -> "Lines":
        parts = [p for p in parts if len(p.xy)]
        if not parts:
            return Lines(np.zeros((0, 2)), *(np.zeros(0) for _ in range(4)), np.zeros(0, int))
        starts = np.cumsum([0] + [len(p.xy) for p in parts[:-1]])
        return Lines(*(np.concatenate([getattr(p, k) for p in parts]) for k in ("xy", "r", "light", "tone", "s")),
                     np.concatenate([p.first + n for p, n in zip(parts, starts)]))

    @staticmethod
    def of(xy: np.ndarray, r, light, tone) -> "Lines":
        """From (k, n, 2): k threads with n points each."""
        k, n, _ = xy.shape
        step = np.hypot(*np.diff(xy, axis=1).transpose(2, 0, 1))
        s = np.concatenate([np.zeros((k, 1)), np.cumsum(step, 1)], 1)
        return Lines(xy.reshape(-1, 2), *(np.broadcast_to(v, (k, n)).ravel() for v in (r, light, tone)), s.ravel(),
                     np.arange(k) * n)


class Stroke:
    """What one hand painted without a break."""

    def __init__(self, id: int):
        self.id, self.open = id, True
        self.xy, self.t, self.r, self.s = [], [], [], []

    def add(self, xy, t: float, r: float) -> None:
        self.s.append(self.s[-1] + math.dist(self.xy[-1], xy) if self.s else 0.0)
        self.xy.append(tuple(xy))
        self.t.append(t)
        self.r.append(r)

    def forget(self, before: float) -> None:
        n = next((i for i, t in enumerate(self.t) if t >= before), len(self.t))
        if n:
            for row in (self.xy, self.t, self.r, self.s):
                del row[:n]

    def way(self) -> tuple[np.ndarray, ...]:
        """xy, time, width and length at equal steps. The steps are counted from where the stroke began, so nothing on it
        slides when its end grows or its beginning fades."""
        s, step = np.array(self.s), STEP
        while (s[-1] - s[0]) / step > MANY - 3:
            step *= 2
        at = np.arange(math.floor(s[0] / step) + 1, math.ceil(s[-1] / step)) * step
        at = np.concatenate([[s[0]], at, [s[-1]]])
        x, y = np.array(self.xy).T
        x, y, t, r = (np.interp(at, s, v) for v in (x, y, self.t, self.r))
        xy = np.stack([x, y], 1)
        for _ in range(3):                                    # a mouse moves in corners; both ends stay where they are
            xy[1:-1] = (xy[:-2] + 2 * xy[1:-1] + xy[2:]) / 4
        return xy, t, r, at


class Symmetry(Scene):
    key, title, invite = "symmetry", "Gương đối xứng", "Đứng một bên gương, giơ tay vẽ vào không khí"
    needs = "pose"
    pages = 4
    actions = (Action("a", "Xoay trục gương"), Action("n", "Dời trục gương"), Action("f", "Gấp hai nửa / mở ra"),
               Action("v", "Soi gương / quay nửa vòng"))

    def reset(self) -> None:
        rng = np.random.default_rng([self.seed, 6])
        self.time = 0.0
        self.axis, self.goal = [ASPECT / 2, 0.5, 0.0], [ASPECT / 2, 0.5, 0.0]
        self.turned, self.spin = 0, 0.0                       # presses of `a`; the image is 0: a reflection, 1: a half turn
        self.half = self.folded = False
        self.shut = 0.0                                       # how far the paper is folded
        self.strokes: list[Stroke] = []
        self.pens: dict[int, dict] = {}
        self.splashes: list[tuple] = []
        self.joints: dict[str, tuple] = {}
        self.missing: tuple[str, ...] = ()
        self.size, self.there = 0.26, 0.0                     # of the figure: for the thickness, and how much it is lit
        self.whole = False                                    # was somebody there one step ago? Else it is another person
        self.alone, self.grown, self.cleared = 9.0, 0.35, None
        self.hair = rng.uniform(0, 2 * math.pi, 64)
        self.wing = _wing(rng)
        self.lesson = self.ink = None

    # ------------------------------------------------ explore
    def step(self, c: Controls) -> None:
        self.time += DT
        self._move_axis()
        self._body(c)
        self._pens(c)
        busy = bool(self.pens) or bool(self.joints)
        self.alone = 0.0 if busy else self.alone + DT
        if busy and self.cleared is None:                     # the wing opens round the place where someone came in
            at = next(iter(self.pens.values()))["xy"] if self.pens else next(iter(self.joints.values()))
            self.cleared = [*at, 0.0]
        if self.cleared:
            self.cleared[2] += 1.3 * DT
            if self.alone > 3.0 and not self.strokes:
                self.cleared, self.grown = None, 0.0
        else:
            self.grown = min(self.grown + DT / 2.5, 1.0)

    def _move_axis(self) -> None:
        k = 1 - math.exp(-DT / 0.22)
        for i in range(3):
            self.axis[i] += (self.goal[i] - self.axis[i]) * k
        self.spin += (float(self.half) - self.spin) * k
        self.shut = min(max(self.shut + (DT if self.folded else -DT) / 1.5, 0.0), 1.0)

    def _body(self, c: Controls) -> None:
        if c.body:
            k, new = 1 - math.exp(-DT / 0.030), {}
            for name, at in c.body.joints.items():            # one that comes back begins where it is seen, not where it was
                x, y = self.joints.get(name, at) if self.whole else at
                new[name] = x + (at[0] - x) * k, y + (at[1] - y) * k
            for h in c.hands:                                 # a followed hand is steadier than the joint of the detector
                near = min(("left_wrist", "right_wrist"), key=lambda w: math.dist(new.get(w, (9, 9)), h.xy))
                if near in new and h.seen and not h.pinned and math.dist(new[near], h.xy) < 0.10:
                    new[near] = h.xy
            self.joints, self.missing = new, c.body.missing
            self.size += (_size(new, self.size) - self.size) * (1 if self.there <= 0 else 1 - math.exp(-DT / 0.4))
            self.there = min(self.there + DT / 0.35, 1.0)
            self.whole = True
        elif self.there > 0:                                  # nobody is seen: what was drawn last goes out
            self.there, self.whole = max(self.there - DT / 0.45, 0.0), False
            if self.there == 0:
                self.joints, self.missing = {}, ()

    def _pens(self, c: Controls) -> None:
        now = {h.id: h for h in c.hands if h.seen and h.sure and not h.pinned}            # in doubt which hand it is: no ink
        for id in [id for id in self.pens if id not in now or id in c.began | c.broken]:  # lifted, and never joined again
            for s in self.strokes:
                s.open = s.open and s.id != id
            del self.pens[id]
        for id, h in now.items():
            pen = self.pens.get(id)
            if pen is None:
                pen = self.pens[id] = {"r": 0.007, "at": -1.0, "since": self.time}
                self.strokes.append(Stroke(id))
                self.splashes = [*self.splashes[-5:], (h.xy, self.time, id % 7)]
            want = max(0.0165 - 0.0125 * math.hypot(*h.v), 0.0030) * (1.9 if h.pinch else 1.0)
            pen["r"] += (want - pen["r"]) * (1 - math.exp(-DT / 0.10))
            pen["xy"] = tuple(h.xy)
            stroke = next(s for s in reversed(self.strokes) if s.id == id and s.open)
            if not stroke.xy or (self.time - pen["at"] > EVERY - 1e-9 and math.dist(stroke.xy[-1], h.xy) > 0.004):
                stroke.add(h.xy, self.time, pen["r"])
                pen["at"] = self.time
        for s in self.strokes:
            s.forget(self.time - LIFE)
        self.strokes = [s for s in self.strokes if s.xy or s.open][-24:]
        self.splashes = [s for s in self.splashes if self.time - s[1] < 1.4]

    def _name(self, at) -> str:
        near = any(math.dist(self.joints[w], at) < 0.10 for w in ("left_wrist", "right_wrist") if w in self.joints)
        return "cổ tay" if near else "bàn tay"

    # ------------------------------------------------ buttons
    def act(self, key: str) -> str | None:
        if key == "f":
            if self.lesson and self.lesson["page"] != 0:      # there the fold is what the sentence says, later it would be false
                return "Gấp được lúc Khám phá, hoặc ở trang đầu của Giải thích"
            self.folded = not self.folded
            return "Gấp theo trục: hai nửa chồng lên nhau" if self.folded else "Đã mở ra"
        if self.lesson:
            if key == "a" and self.lesson["page"] in (1, 3):
                self._lean(self.lesson, self._next_angle(self.lesson))
                return "Trục nghiêng thêm: chỉ trục thay đổi"
            return "Nút này dùng ở Khám phá"
        if key == "a":
            self.turned += 1
            n = len(ANGLES)
            self.goal[2] = ANGLES[self.turned % n] + math.pi * (self.turned // n)
            return f"Trục nghiêng {round(math.degrees(ANGLES[self.turned % n]))}° so với phương thẳng đứng"
        if key == "n":
            self.goal[0] = PLACES[(min(range(3), key=lambda i: abs(PLACES[i] - self.goal[0])) + 1) % 3]
            return "Đã dời trục gương"
        if key == "v":
            self.half = not self.half
            return "Bên kia là hình quay nửa vòng quanh tâm" if self.half else "Bên kia là ảnh soi gương"
        return None

    # ------------------------------------------------ the lesson
    def ask(self) -> Question:
        """The point is a hand that is there, or an elbow, or a place on what was painted; without anybody, a tip of the wing.
        The axis is tilted from where the class has it. The first point that fits on the wall with its image and two wrong
        places is taken; if none does, the nearest place that does, and the snapshot says so."""
        self.folded, self.shut = False, 0.0
        old = (self.goal[0], self.goal[1], self.goal[2])
        points = sorted(((self._name(p["xy"]), p["xy"]) for p in self.pens.values()), key=lambda p: abs(_far(p[1], old) - 0.35))
        if self.there > 0:
            points += [("khuỷu tay", self.joints[j]) for j in ("left_elbow", "right_elbow") if j in self.joints]
        points += [("nét vẽ", at) for k in reversed(self.strokes) for at in k.xy[::-12]]
        if not points:
            points = [("đầu cánh", tuple(map(float, p))) for p in self._feather()[0][[20, 24, 28, 74, 34, 68], -1]]
        found = self._fitting(points, old)
        moved = found is None
        if moved:
            a = np.linspace(0, 2 * math.pi, 16, endpoint=False)
            round_ = np.stack([np.cos(a), np.sin(a)], 1)
            found = self._fitting([("điểm thử", tuple(map(float, points[0][1] + r * d))) for r in np.arange(0.05, 1.5, 0.05)
                                   for d in round_], old)
        (name, point), axis, places = found
        self.axis = list(old)
        self.lesson = {"point": tuple(point), "name": name, "axis": axis, "before": old, "moved": moved, "page": None, "t": 0.0,
                       "places": places, "turn": 0.0, "from": axis[2], "to": axis[2]}
        self.ink = *self._lines(), self._shape()
        right = min(range(3), key=lambda i: math.dist(places[i], reflect(point, axis)))
        return Question("Nếu nghiêng trục gương, điểm đối xứng sẽ ở đâu?",
                        tuple(Option(f"Điểm {'ABC'[i]}", places[i], SHAPES[i]) for i in range(3)), right, None,
                        "Đường nối hai điểm vuông góc với trục và bị trục chia đôi.", dict(self.lesson), "",
                        "chọn một điểm thử vừa hình" if moved else "")

    def _fitting(self, points, old):
        for name, p in points:
            for tilt in TILT * np.array([1, -1, 1.5, -1.5, 0.6, -0.6]):
                axis = old[0], old[1], old[2] + float(tilt)
                places = _places(np.array(p, float), axis, old)
                if places:
                    return (name, p), axis, places
        return None

    @staticmethod
    def _next_angle(w: dict) -> float:
        """The next angle, turning on, at which the image is on the wall and clearly beside the axis."""
        for k in range(2, 41):
            axis = (*w["axis"][:2], w["to"] + k * math.radians(9))
            if _inside(reflect(w["point"], axis), ROOM) and _far(w["point"], axis) > 0.10:
                return axis[2]
        return w["to"]

    @staticmethod
    def _other_angle(w: dict) -> float:
        """For page 1: as much as the wall allows, but not back to where the axis was before the question."""
        a = w["axis"][2]
        for degrees in (30, 24, 40, 18, 50, 14, 60, 75, 90, 10, 6):
            for to in (a + math.radians(degrees), a - math.radians(degrees)):
                axis = (*w["axis"][:2], to)
                if (abs(math.sin(to - w["before"][2])) > 0.09 and _far(w["point"], axis) > 0.12
                        and _inside(reflect(w["point"], axis), ROOM)):
                    return to
        return a + math.radians(3)

    def _lean(self, w: dict, angle: float) -> None:
        w.update({"from": w["axis"][2], "to": angle, "t": 0.0})

    def explain(self, page: int) -> str:
        w = self.lesson
        first = self.lesson["axis"] if w["page"] is None else w["first"]
        self.folded, self.shut = False, 0.0
        w.update(page=page, t=0.0, turn=0.0, first=first)
        if page == 0:
            w.update({"axis": first, "from": first[2], "to": first[2]})
            return "Nối điểm với ảnh: đường nối vuông góc với trục, và trục chia đôi nó."
        if page == 1:
            w["axis"] = first
            self._lean(w, self._other_angle(w))
            return "Chỉ đổi một điều: góc nghiêng của trục. Ảnh dời đi, vẫn vuông góc, vẫn cách đều."
        w["axis"] = (*w["axis"][:2], w["to"])
        w["from"] = w["to"]
        if page == 2:
            return "Chỉ đổi cách tạo hình: quay nửa vòng quanh tâm. Hình xoay đi, không bị lật như trong gương."
        return "Trở lại soi gương. Đưa tay dời điểm: ở đâu điểm trùng với ảnh của nó?"

    def explain_step(self, c: Controls) -> None:
        w = self.lesson
        w["t"] += DT
        self.shut = min(max(self.shut + (DT if self.folded else -DT) / 1.5, 0.0), 1.0)
        a = w["from"] + (w["to"] - w["from"]) * _ease((w["t"] - 0.5) / 1.8)
        w["axis"] = (*w["axis"][:2], a)
        if w["page"] == 2:
            w["turn"] = _ease((w["t"] - 0.6) / 1.8)
        hand = next((h for h in c.hands if h.seen and not h.pinned), None)
        if w["page"] == 3 and hand:
            at, k = np.array(w["point"]), 1 - math.exp(-DT / 0.07)
            w["point"] = tuple(at + (np.clip(hand.point, (0.05, 0.17), (ASPECT - 0.05, 0.95)) - at) * k)

    def measure(self) -> dict:
        """What the picture shows of the point: everything from the frozen point and the axis of this page."""
        w = self.lesson
        p, axis = np.array(w["point"]), w["axis"]
        f, q = foot(p, axis), reflect(p, axis)
        return {"point": tuple(p), "foot": tuple(f), "image": tuple(q), "here": math.dist(p, f), "there": math.dist(f, q),
                "slant": float((q - p) @ along(axis[2])), "turned": tuple(half_turn(p, axis))}

    def resume(self) -> None:
        a = self.lesson["axis"][2]
        while a - self.goal[2] > math.pi / 2:                 # the shorter way back: an axis is the same after half a turn
            a -= math.pi
        self.axis[2] = a
        self.lesson = self.ink = None
        self.folded = False

    # ------------------------------------------------ the ink of now
    def _shape(self) -> tuple:
        return *silhouette(self.joints, self.size), self.size, self.time * (not self.calm), self.there

    def _lines(self) -> tuple[Lines, Lines]:
        """What is painted, and the thinner drawing of it that is reflected."""
        full, thin = [], []
        for s in self.strokes:
            pen = self.pens.get(s.id) if s.open else None
            if pen and s.xy and math.dist(s.xy[-1], pen["xy"]) > 1e-4:
                s.add(pen["xy"], self.time, pen["r"])         # to the hand, not only to the last point that is kept
                full_way = s.way()
                for row in (s.xy, s.t, s.r, s.s):
                    row.pop()
            elif len(s.xy) > 1:
                full_way = s.way()
            else:
                continue
            brush, line = self._brush(*full_way, 5 + round(9 * self.amount))
            full.append(brush)
            thin.append(line)
        if self.cleared is None or self.cleared[2] < 2.2:
            wing, light = self._feather()
            full.append(Lines.of(wing, 0.0011 + 0.0007 * self.wing[2], light, self.wing[3]))
            thin.append(Lines.of(wing[::2], 0.0015, 0.8 * light[::2], 0.0))
        return Lines.join(full), Lines.join(thin)

    def _brush(self, xy, t, r, s, k: int) -> tuple[Lines, Lines]:
        """A wet stroke in the middle, and a veil of k threads beside it. They hang on a broad nib that turns slowly in the
        hand, so the veil opens, closes and crosses itself. The image has the middle and four of the threads."""
        age = self.time - t
        light = np.clip((LIFE - age) / 4.0, 0, 1) * (0.55 + 0.45 * np.exp(-age / 1.2))
        d = np.gradient(xy, axis=0)
        d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        side = np.stack([-d[:, 1], d[:, 0]], 1)
        ends = np.clip(np.minimum((s - s[0]) / 0.07, (s[-1] - s) / 0.03 + 0.5), 0.02, 1) ** 0.6
        wide = r * ends
        one = np.zeros(1, int)
        o, phase = np.linspace(-1, 1, 5)[:, None], self.hair[:5][:, None]
        dry = 0.55 * np.clip(r / 0.010, 0.2, 1.2) + 0.85 * np.sin(17 * s + phase) * np.sin(7.3 * s + 2 * phase)
        dry = np.clip(dry, 0.05, 1)
        hairs = Lines.of(xy + (o * 0.62 * wide)[:, :, None] * side, 0.16 * wide + 0.0008, light * dry * (1 - 0.45 * np.abs(o)),
                         0.6 * np.abs(o))
        core = Lines(xy, 0.62 * wide, 0.26 * light, 1.0 + 0 * s, s, one)
        nib = 0.75 + 0.75 * np.sin(0.55 * t)
        nib = np.stack([np.cos(nib), -np.sin(nib)], 1)
        o, phase = np.linspace(-1, 1, k)[:, None], self.hair[8:8 + k][:, None]
        reach = (4.0 * r + 0.012) * np.clip((s - s[0]) / 0.16, 0, 1) * (0.75 + 0.25 * np.sin(2.1 * s + 1.0))
        veil = Lines.of(xy + ((o + 0.05 * np.sin(6 * s + phase)) * reach)[:, :, None] * nib, 0.0010,
                        light * (0.20 + 0.34 * np.sin(4 * s + phase) ** 2) * (0.5 + 0.5 * np.abs(o)), 0.25 + 0.75 * np.abs(o))
        few = Lines.of(xy + (np.array([[-1.0], [-0.45], [0.55], [1.0]]) * reach)[:, :, None] * nib, 0.0012, 0.42 * light, 0.0)
        few.s = np.tile(s, 4) + np.repeat(np.arange(4) * 0.011, len(s))
        return Lines.join([core, veil, hairs]), Lines.join([Lines(xy, 0.0024 + 0 * s, 0.95 * light, 0 * s, s, one), few])

    def _feather(self) -> tuple[np.ndarray, np.ndarray]:
        """The threads of the wing beside the axis as it stands now, and their light."""
        across, up, _, _ = self.wing
        breath = 0.0 if self.calm else 0.014 * math.sin(0.7 * self.time)
        u, n = along(self.goal[2]), along(self.goal[2] - math.pi / 2)
        far = np.linspace(0, 1, across.shape[1])
        xy = (np.array(self.goal[:2]) + ((1 + breath * far) * across)[:, :, None] * n
              + ((up + breath * far * across)[:, :, None] * u))
        light = np.clip((1.25 * self.grown - far) / 0.25, 0, 1) * np.clip(far / 0.16, 0.05, 1) * (0.20 + 0.55 * far ** 2)
        glint = 0.0 if self.calm else np.sin(1.1 * self.time + 7 * far + 0.21 * np.arange(len(xy))[:, None])
        light = np.broadcast_to(light * (0.80 + 0.20 * glint), xy.shape[:2])
        if self.cleared:
            x, y, front = self.cleared
            light = light * np.clip((np.hypot(xy[:, :, 0] - x, xy[:, :, 1] - y) - front) / 0.16, 0, 1) * max(1 - front / 2.2, 0)
        return xy, light

    # ------------------------------------------------ the picture
    def draw(self, f: Frame, part: float = 1.0) -> None:
        f.bloom = 0.40
        f.art.append(Backdrop("symmetry", _marble, 1.0 if not self.lesson else 0.6))
        w = self.lesson
        if w is None:
            full, thin = self._lines()
            body = self._shape()
            axis, shut = tuple(self.axis), _ease(self.shut)
            self._image(f, body, thin, axis, 0.0, shut, 1 - self.spin)
            self._image(f, body, thin, axis, 1.0, shut, self.spin)
            self._axis(f, axis, 1.0)
            if self.spin > 0.02:
                f.ring(axis[:2], 0.016, 0.0020, 1.3 * INK, 0.9 * self.spin, add=True)
            self._figure(f, body, 1.0)
            self._paint(f, full, 1.0)
            self._pens_shown(f, axis, body)
            return
        full, thin, body = self.ink
        t, axis, shut = w["t"], w["axis"], _ease(self.shut)
        self._figure(f, body, 0.50)
        self._paint(f, full, 0.42)
        if w["page"] is None or w["page"] == 0:               # the image as the class had it goes, the new one comes
            old = 0.30 if w["page"] is None else 0.30 * (1 - _ease(t / 0.8))
            self._image(f, body, thin, w["before"], 0.0, 0.0, old)
            self._axis(f, w["before"], 0.35 if w["page"] is None else 0.35 * (1 - _ease(t / 0.8)))
        shown = {None: 0.0, 0: _ease((t - 1.7) / 0.9), 2: 0.45}.get(w["page"], 1.0)
        self._image(f, body, thin, axis, 0.0, shut, 0.75 * shown)
        if w["page"] == 2:
            self._image(f, body, thin, axis, w["turn"], shut, 0.95, True)
        self._axis(f, axis, 1.0)

    def _figure(self, f: Frame, body, dim: float) -> None:
        limbs, ends, size, time, there = body
        if len(limbs) and there > 0:
            f.art.append(_figure_shade(limbs, ends, size, time, dim * there))

    def _image(self, f: Frame, body, thin: Lines, axis, half: float, shut: float, dim: float, turning: bool = False) -> None:
        """What is on the other side of the axis. half: 0 the reflection, 1 the half turn; turning: on the way there."""
        if dim < 0.01:
            return
        spin = half > 0 or turning
        move = (lambda p: turn(p, axis, half)) if spin else (lambda p: reflect(p, axis))
        colour, dash = (GREEN, 0.052) if spin else (COOL, 0.034)
        self._copy(f, thin, fold(move(thin.xy), axis, shut), colour, dim, dash)
        limbs, ends, size, time, there = body
        if len(limbs) and there > 0:
            c, u = np.array(axis[:2]), along(axis[2])
            if abs(math.cos(math.pi * shut)) < 0.04:          # seen from its edge the paper has no way back
                shut = math.acos(0.04) / math.pi
            ways = np.array([fold(move(c + e), axis, shut) - c for e in np.eye(2)]).T      # the map as a matrix
            n = np.array([-u[1], u[0]])
            # hatched across the axis, from each point to its image; the half turn along the axis
            rule = (n if spin else u) / 0.0145
            f.art.append(_figure_shade(limbs, ends, size, time, dim * there, (np.linalg.inv(ways), c, rule, colour)))

    def _paint(self, f: Frame, a: Lines, dim: float) -> None:
        if len(a.xy) < 2:
            return
        rgb = INK * (1 - a.tone[:, None]) + EMBER * a.tone[:, None]
        rgba = np.concatenate([1.5 * rgb, (dim * a.light)[:, None]], 1)
        f.lines(a.xy, a.r, rgba, a.first, add=True)

    def _copy(self, f: Frame, a: Lines, xy: np.ndarray, colour, dim: float, dash: float = 0.034) -> None:
        """The same threads at other places: thin, cool and dashed, so that nobody takes the image for the original."""
        if len(xy) < 2 or dim < 0.01:
            return
        on = np.clip((0.5 + 0.5 * np.cos(2 * math.pi * a.s / dash) - 0.38) / 0.22, 0, 1)
        rgba = np.concatenate([np.broadcast_to(1.15 * colour, (len(xy), 3)), (dim * a.light * (0.06 + 0.94 * on))[:, None]], 1)
        f.lines(xy, a.r, rgba, a.first, add=True)

    def _axis(self, f: Frame, axis, alpha: float) -> None:
        c, u = np.array(axis[:2]), along(axis[2])
        reach = [(v - c[i]) / u[i] for i in (0, 1) for v in ((-0.02, (ASPECT, 1.0)[i] + 0.02)) if abs(u[i]) > 1e-6]
        a, b = max(k for k in reach if k <= 0), min(k for k in reach if k > 0)
        k = np.linspace(a, b, 80)[:, None]
        fade = 0.55 + 0.45 * np.exp(-(k[:, 0] / 0.35) ** 2)
        if not self.lesson and self.alone > 0:                # the invitation is written across it
            fade = fade * (1 - 0.85 * np.clip((0.075 - np.abs((c + k * u)[:, 1] - 0.88)) / 0.02, 0, 1))
        f.line(c + k * u, 0.0065, 0.35 * COOL + 0.05, 0.20 * alpha * fade, add=True)
        f.line(c + k * u, 0.0012, (1.0, 0.95, 0.90), 0.85 * alpha * fade, add=True)

    def _pens_shown(self, f: Frame, axis, body) -> None:
        image = lambda p: fold(half_turn(p, axis) if self.spin > 0.5 else reflect(p, axis), axis, _ease(self.shut))
        cool = GREEN if self.spin > 0.5 else COOL
        for at, since, kind in self.splashes:                 # a drop of ink that falls on water
            t = self.time - since
            n = 26
            a = 2 * math.pi * np.arange(n) / n + self.hair[kind]
            far = 0.030 + 0.050 * np.abs(np.sin(2.3 * a + self.hair[kind + 8]) * np.sin(5.1 * a))
            u = np.linspace(0.25, 1, 5)
            out = 1 - math.exp(-t / 0.09)
            xy = np.array(at) + (far[:, None] * u * out)[:, :, None] * np.stack([np.cos(a), np.sin(a)], 1)[:, None]
            light = np.broadcast_to(1.2 * math.exp(-t / 0.55) * (1.1 - u), (n, 5))
            drop = Lines.of(xy, 0.0030 * (1.2 - u), light, 0.8 * u)
            self._paint(f, drop, 1.0)
            self._copy(f, drop, image(drop.xy), cool, 0.9, 0.02)
        for id, pen in self.pens.items():
            at, r = pen["xy"], pen["r"]
            f.dots([at], 2.2 * r, [0.30 * EMBER])
            f.dots([at], 0.9 * r, [1.9 * INK])
            f.ring(image(np.array(at)), 1.2 * r + 0.003, 0.0018, 1.3 * cool, 0.9, add=True)
            if not self.calm:                                 # ink that sinks in: a hand that rests is still at work, on both sides
                k = (self.time - pen["since"]) / 1.8 % 1.0
                for p, colour in ((at, EMBER), (image(np.array(at)), cool)):
                    f.ring(p, 0.012 + 0.060 * k, 0.0014, colour, 0.75 * (1 - k) ** 1.5, add=True)
        if self.there > 0:
            self._open(f, body[1], self.there)

    def _open(self, f: Frame, ends, light: float) -> None:
        """The next joint is not seen: the ink ends here, in a ring with gaps."""
        a = (0.3 + np.arange(5)[:, None] * 2 * math.pi / 5 + np.linspace(0, 0.72, 8)).ravel()
        ring = (0.085 * self.size + 0.006) * np.stack([np.cos(a), np.sin(a)], 1)
        if ends:
            f.lines(np.concatenate([np.array(at) + ring for at in ends]), 0.0019, (*(1.4 * EMBER + 0.1), 0.95 * light),
                    8 * np.arange(5 * len(ends)), add=True)

    # ------------------------------------------------ over the picture
    def draw_question(self, f: Frame) -> None:
        w = self.lesson
        c, r = np.array(w["axis"][:2]), 0.20
        a = np.linspace(w["before"][2], w["axis"][2], 16)     # so far it was tilted
        f.line(c + r * np.stack([np.sin(a), -np.cos(a)], 1), 0.0018, IVORY, 0.75, over=True)
        head = c + r * along(a[-1])
        f.disc(head, 0.0055, IVORY, over=True)
        self._letters(f, 1.0)
        self._point(f, w["point"], w["name"])

    def _letters(self, f: Frame, alpha: float) -> None:
        for i, at in enumerate(self.lesson["places"]):
            f.disc(at, 0.026, (0.03, 0.015, 0.05), 0.70 * alpha, over=True)
            f.shape(SHAPES[i], at, 0.0175, IVORY, alpha, r=0.0028)
            f.text("ABC"[i], (at[0] + 0.034, at[1] + 0.015), 0.030, IVORY, alpha, "start")

    def _point(self, f: Frame, at, name: str = "") -> None:
        f.disc(at, 0.0175, (0.03, 0.015, 0.05), 0.85, over=True)
        f.disc(at, 0.0110, IVORY, over=True)
        f.ring(at, 0.0185, 0.0022, IVORY, over=True)
        if name:
            _label(f, name, (at[0], at[1] - 0.038), IVORY)

    def draw_page(self, f: Frame, page: int, seconds: float) -> None:
        w, m = self.lesson, self.measure()
        p, foot_, q = (np.array(m[k]) for k in ("point", "foot", "image"))
        axis, u = w["axis"], along(w["axis"][2])
        if page == 0:
            self._letters(f, 0.55)
        if page == 1:                                         # the way of the image: a circle round the middle of the axis
            a = np.linspace(w["from"], axis[2], 40)
            way = np.array([reflect(p, (*axis[:2], b)) for b in a])
            f.line(way, 0.0018, MIST, 0.8, over=True)
            f.ring(way[0], 0.012, 0.0018, MIST, 0.7, over=True)
        if page == 2:
            self._half(f, p, axis)
        first = 1.0 if page else _ease((seconds - 0.3) / 0.6)
        second = 1.0 if page else _ease((seconds - 0.9) / 0.8)
        faint = 0.45 if page == 2 else 1.0
        shut = _ease(self.shut)
        q = fold(q, axis, shut)
        f.line([p, p + (foot_ - p) * first], 0.0026, IVORY, faint, over=True)
        if second > 0:                                        # the second half swings out of the first
            f.line([foot_, fold(foot_ + (q - foot_), axis, 1 - second) if shut == 0 else q], 0.0026, MIST, faint, over=True)
        if first > 0.98 and m["here"] > 0.035:
            self._right_angle(f, foot_, u, p, faint)
        if second > 0.98 and shut == 0:
            for a, b, colour in ((p, foot_, IVORY), (foot_, q, MIST)):
                self._equal(f, a, b, colour, faint)
        same = m["here"] < 0.012
        if second > 0.6:
            f.ring(q, 0.0165, 0.0034, MIST, faint, over=True)
            f.disc(q, 0.0050, MIST, faint, over=True)
        self._point(f, p, w["name"] if page < 2 else "")
        if page == 3 and same:
            f.ring(p, 0.040 + 0.004 * math.sin(4 * w["t"]) * (not self.calm), 0.0030, TURQUOISE, over=True)
            _label(f, "nằm trên trục", (p[0], p[1] - 0.060), IVORY)
        elif second > 0.98 and page != 2 and shut == 0 and _inside(q, WALL):
            _label(f, "ảnh", (q[0], max(q[1] + 0.060, 0.225)), MIST)           # not into the sentence
        if page == 2:
            for move, colour in ((lambda a: a, IVORY), (lambda a: reflect(a, axis), MIST),
                                 (lambda a: turn(a, axis, w["turn"]), TURQUOISE)):
                self._sense(f, p, move, colour)

    def _half(self, f: Frame, p: np.ndarray, axis) -> None:
        c, now = np.array(axis[:2]), turn(p, axis, self.lesson["turn"])
        a = np.linspace(0, self.lesson["turn"], 48)
        way = np.array([turn(p, axis, b) for b in a])
        for i in range(0, len(way) - 2, 3):                   # its way: half a circle, dotted
            f.line(way[i:i + 2], 0.0018, TURQUOISE, 0.75, over=True)
        f.line([p, c], 0.0020, TURQUOISE, 0.8, over=True)
        f.line([c, now], 0.0020, TURQUOISE, 0.8, over=True)
        f.shape("diamond", c, 0.010, TURQUOISE)
        f.shape("diamond", now, 0.014, TURQUOISE)

    @staticmethod
    def _sense(f: Frame, p: np.ndarray, move, colour) -> None:
        """A small arrow round the point, moved with it: a mirror turns its sense, half a turn does not."""
        a = np.linspace(-0.4, 4.0, 24)
        xy = move(p + 0.047 * np.stack([np.cos(a), np.sin(a)], 1))
        f.line(xy[:-2], 0.0024, colour, 0.95, over=True)
        f.arrow(xy[-5], xy[-1] + (xy[-1] - xy[-3]) * 0.4, 0.0030, colour, 0.95)

    @staticmethod
    def _right_angle(f: Frame, at, u, p, alpha: float) -> None:
        v = (p - at) / max(math.dist(p, at), 1e-9)
        k = 0.021
        f.line([at + u * k, at + (u + v) * k, at + v * k], 0.0019, IVORY, alpha, over=True)

    @staticmethod
    def _equal(f: Frame, a, b, colour, alpha: float) -> None:
        """Two short strokes across a line, as in a geometry book: lines that carry the same sign are equally long."""
        size = math.dist(a, b)
        if size < 0.05:
            return
        d = (b - a) / size
        n = np.array([-d[1], d[0]])
        for k in (-0.0055, 0.0055):
            m = (a + b) / 2 + d * k
            f.line([m - n * 0.014, m + n * 0.014], 0.0021, colour, alpha, over=True)

    @staticmethod
    def rehearsal() -> Script:
        """Someone on the left paints with both arms; the paper is folded and opened; the question; the axis tilts."""
        times = np.arange(1.2, 9.61, 0.1)
        moves = [Move(1.2, 9.6, tuple(_dancer(t)[wrist] for t in times), hand=i)
                 for i, wrist in enumerate(("left_wrist", "right_wrist"))]
        cues = [(6.3, "act:f"), (7.9, "act:f"), (9.5, "next"), (11.2, "choose:1"), (12.0, "next"), (16.0, "next")]
        return Script(moves, cues, 20.0, body=lambda t: _dancer(t) if 1.2 <= t < 9.6 else None)

    def facts(self) -> dict:
        out = {"strokes": len(self.strokes), "points": sum(len(s.xy) for s in self.strokes), "joints": len(self.joints),
               "missing": len(self.missing), "axis": tuple(self.axis), "folded": self.shut, "pens": len(self.pens)}
        return {**out, **({k: tuple(map(float, np.atleast_1d(v))) for k, v in self.measure().items()} if self.lesson else {})}


SCENE = Symmetry


# ------------------------------------------------ the places of the question
def _inside(p, area=AREA) -> bool:
    return bool((np.asarray(p) >= area[0]).all() and (np.asarray(p) <= area[1]).all())


def _far(p, axis) -> float:
    return math.dist(p, foot(p, axis))


def _places(p: np.ndarray, axis, old):
    """The image of p and two places that a class may take for it, from left to right. None: they do not fit on the wall."""
    right, f = reflect(p, axis), foot(p, axis)
    if not (_inside(p) and _inside(right) and _inside(half_turn(p, axis), WALL) and _far(p, axis) > 0.09):
        return None
    level = []
    if abs(math.cos(axis[2])) > 0.3:                          # as far on the other side, but on the same height
        x = axis[0] - (p[1] - axis[1]) * math.tan(axis[2])
        level = [np.array([2 * x - p[0], p[1]])]
    out = [right]
    # where it was before the axis was tilted; on the same height; the half turn; not far enough
    for q in (reflect(p, old), *level, half_turn(p, axis), f + 0.35 * (right - f)):
        if len(out) < 3 and _inside(q) and all(math.dist(q, o) > 0.125 for o in (*out, p)):
            out.append(q)
    return tuple(tuple(map(float, q)) for q in sorted(out, key=lambda q: (q[0], q[1]))) if len(out) == 3 else None


# ------------------------------------------------ the figure
def _size(joints: dict, before: float) -> float:
    """How wide its shoulders are, from every pair of joints that is there. Seen from the side they only look shorter."""
    pairs = [("left_shoulder", "right_shoulder", 1.0)]
    for s in ("left", "right"):
        pairs += [(f"{s}_shoulder", f"{s}_elbow", 0.85), (f"{s}_elbow", f"{s}_wrist", 0.78), (f"{s}_shoulder", f"{s}_hip", 1.4)]
    seen = [math.dist(joints[a], joints[b]) / k for a, b, k in pairs if a in joints and b in joints]
    return min(max(max(seen), 0.06), 0.42) if seen else before


def silhouette(joints: dict, size: float) -> tuple[np.ndarray, list]:
    """(limbs, joints where the figure is open). A limb is x, y, x, y, half width, half width: from one joint to the next.
    Only joints that are there are used; next to one that is missing the light goes out."""
    j = {k: np.array(v, float) for k, v in joints.items()}
    out, ends = [], []                                        # half widths in shoulder widths
    ls, rs, lh, rh = (j.get(k) for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
    neck = (ls + rs) / 2 if ls is not None and rs is not None else None
    for chain in CHAINS:
        wide = (0.135, 0.092, 0.050) if "wrist" in chain[2] else (0.20, 0.13, 0.075)
        for i, name in enumerate(chain):
            if name in j and any(0 <= k < 3 and chain[k] not in j for k in (i - 1, i + 1)):
                ends.append(tuple(j[name]))
            if i and name in j and chain[i - 1] in j:
                out.append((*j[chain[i - 1]], *j[name], wide[i - 1], wide[i]))
    if neck is not None:
        out.append((*ls, *rs, 0.125, 0.125))
        if lh is not None and rh is not None:
            low = (lh + rh) / 2
            for a, b in ((ls, lh), (rs, rh)):
                out.append((*(0.90 * a + 0.10 * neck), *(0.10 * a + 0.80 * b + 0.10 * low), 0.17, 0.17))
            out.append((*(0.92 * neck + 0.08 * low), *(0.21 * neck + 0.79 * low), 0.30, 0.30))
    if "nose" in j:
        up = j["nose"] - neck if neck is not None else np.array([0.0, -1.0])
        up = up / max(np.hypot(*up), 1e-9) * size
        out.append((*(j["nose"] - 0.10 * up), *(j["nose"] + 0.15 * up), 0.215, 0.262))
        if neck is not None:
            out.append((*neck, *(j["nose"] - 0.12 * up), 0.125, 0.105))
    elif neck is not None:
        ends.append(tuple(neck))
    limbs = np.array(out, float).reshape(-1, 6)
    limbs[:, 4:] *= size
    return limbs, ends


# One shape out of all limbs, twice: for the card and for the processor. `body`: how far a place is outside its edge.
BODY = """
uniform vec4 limbs[16]; uniform vec2 wide[16]; uniform vec2 ends[8]; uniform int count; uniform int open_; uniform float broad;
uniform float time; uniform float dim; uniform mat2 back; uniform vec2 middle; uniform vec2 rule; uniform vec3 colour;
uniform vec4 box; uniform float px;
float body(vec2 p) {
    float sum = 0.0, k = 0.050 * broad;
    for (int i = 0; i < count; i++) {
        vec2 a = limbs[i].xy, ab = limbs[i].zw - a;
        float h = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-9), 0.0, 1.0);
        sum += exp(-(length(p - a - ab * h) - mix(wide[i].x, wide[i].y, h)) / k);
    }
    return -k * log(max(sum, 1e-30));
}
float closed(vec2 p) {                                       // 0 at a joint after which nothing is seen
    float c = 1.0;
    for (int i = 0; i < open_; i++) { vec2 d = (p - ends[i]) / (0.33 * broad); c *= 1.0 - exp(-dot(d, d)); }
    return c;
}
bool outside(vec2 p) { return any(lessThan(p, box.xy)) || any(greaterThan(p, box.zw)); }
"""
FIGURE = BODY + """
vec3 shade(vec2 p) {
    if (outside(p)) return vec3(0);
    float d = body(p), w = max(0.0019, 0.8 * px);
    vec2 q = p / broad;
    float warp = 0.55 * sin(5.1 * q.x + 1.3 * sin(3.7 * q.y - 0.5 * time))
               + 0.45 * sin(4.3 * q.y + 0.7 * time + 1.1 * sin(6.1 * q.x));
    float deep = clamp(-d / (0.26 * broad), 0.0, 1.0), in_ = smoothstep(w, -w, d);
    float thread = pow(0.5 + 0.5 * cos(6.2832 * (d / (0.060 * broad) + 1.15 * warp)), 9.0);
    float rim = exp(-d * d / (w * w)) + 0.35 * exp(-d * d / (16.0 * w * w));
    vec3 ivory = vec3(1.0, 0.86, 0.66), ember = vec3(1.0, 0.27, 0.20), rose = vec3(0.95, 0.10, 0.30);
    vec3 c = ivory * rim * 0.95 + in_ * (rose * (0.018 + 0.20 * pow(1.0 - deep, 4.0))
             + mix(rose, ivory, 0.15 + 0.70 * deep) * thread * (0.42 - 0.20 * deep) * (0.62 + 0.55 * warp));
    c += ember * 0.09 * exp(-max(d, 0.0) / (0.055 * broad)) * (1.0 - in_);
    return c * dim * closed(p);
}"""
IMAGE = BODY + """
vec3 shade(vec2 p) {
    vec2 q = middle + back * (p - middle);
    if (outside(q)) return vec3(0);
    float d = body(q), w = max(0.0017, 0.8 * px);
    float line = pow(0.5 + 0.5 * cos(6.2832 * dot(p - middle, rule)), 5.0);
    float hatch = smoothstep(w, -w, d) * line * (0.16 + 0.30 * exp(d / (0.10 * broad)));
    return colour * dim * closed(q) * (1.05 * exp(-d * d / (w * w)) + hatch);
}"""


def _open_places(ends: list) -> list:
    """Where the light goes out: at the open joints, and between two that belong together (both hips), not only at them."""
    pairs = [(a, b) for i, a in enumerate(ends) for b in ends[i + 1:] if abs(a[1] - b[1]) < 0.5 * abs(a[0] - b[0]) < 0.12]
    return ends + [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in pairs]


def _figure_shade(limbs, ends, size: float, time: float, dim: float, image=None) -> Shade:
    """The figure itself, or with image = (2 x 2 matrix back to the figure, middle, hatching, colour) one of its images."""
    ends = _open_places(ends)
    n, m = min(len(limbs), 16), min(len(ends), 8)
    a, b, e = np.zeros((16, 4), F), np.zeros((16, 2), F), np.zeros((8, 2), F)
    a[:n], b[:n], e[:m] = limbs[:n, :4], limbs[:n, 4:], np.reshape(ends[:m], (m, 2))
    room = 0.60 * size
    low, high = np.minimum(a[:n, :2], a[:n, 2:]).min(0) - room, np.maximum(a[:n, :2], a[:n, 2:]).max(0) + room
    back, middle, rule, colour = image or (np.eye(2), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0, 0.0))
    values = {"limbs": a, "wide": b, "ends": e, "count": n, "open_": m,
              "broad": float(size), "time": float(time), "dim": float(dim),
              "back": tuple(map(float, np.asarray(back).T.ravel())), "middle": tuple(map(float, middle)),
              "rule": tuple(map(float, rule)), "colour": tuple(map(float, colour)), "box": tuple(map(float, (*low, *high)))}

    def cpu(width: int, height: int) -> np.ndarray:
        return _figure_cpu(width, height, a[:n], b[:n], e[:m], size, time, dim, image, low, high)

    return Shade("symmetry image" if image else "symmetry figure", IMAGE if image else FIGURE, values, {}, cpu, True)


def _figure_cpu(width, height, a, b, e, size, time, dim, image, low, high) -> np.ndarray:
    """The two shaders again, on a quarter of the pixels and only where the figure is."""
    width, height = max(width // 2, 1), max(height // 2, 1)
    out, px = np.zeros((height, width, 3), F), 1 / height
    if image is not None:                                     # the corners of the box, on the other side
        there = np.array([(x, y) for x in (low[0], high[0]) for y in (low[1], high[1])]) - image[1]
        there = np.asarray(image[1]) + there @ np.linalg.inv(image[0]).T
        low, high = there.min(0), there.max(0)
    x0, y0 = (max(int(v / px), 0) for v in low)
    x1, y1 = min(int(high[0] / px) + 1, width), min(int(high[1] / px) + 1, height)
    if x0 >= x1 or y0 >= y1:
        return out
    x, y = np.meshgrid((np.arange(x0, x1, dtype=F) + F(0.5)) * F(ASPECT / width), (np.arange(y0, y1, dtype=F) + F(0.5)) * F(px))
    if image is not None:
        (cx, cy), m = map(F, image[1]), np.asarray(image[0], F)
        rule = np.array(image[2]) * min(1.0, 1 / (4.5 * px * math.hypot(*image[2])))      # no finer than the pixels can show
        line = (0.5 + 0.5 * np.cos(F(2 * math.pi * rule[0]) * (x - cx) + F(2 * math.pi * rule[1]) * (y - cy))) ** 3
        x, y = cx + m[0, 0] * (x - cx) + m[0, 1] * (y - cy), cy + m[1, 0] * (x - cx) + m[1, 1] * (y - cy)
    k, total, closed = F(0.050 * size), np.zeros_like(x), np.ones_like(x)
    for (ax, ay, bx, by), (r, s) in zip(a, b):
        ux, uy, dx, dy = bx - ax, by - ay, x - ax, y - ay
        h = np.clip((dx * ux + dy * uy) / max(ux * ux + uy * uy, F(1e-9)), 0, 1)
        total += np.exp((r + (s - r) * h - np.hypot(dx - ux * h, dy - uy * h)) / k)
    d = -k * np.log(np.maximum(total, F(1e-30)))
    for ex, ey in e:
        closed *= 1 - np.exp(-((x - ex) ** 2 + (y - ey) ** 2) / F((0.33 * size) ** 2))
    where = slice(y0, y1), slice(x0, x1)
    if image is not None:
        w = F(max(0.0017, 0.8 * px))
        light = (1.05 * np.exp(-(d / w) ** 2)
                 + np.clip((w - d) / (2 * w), 0, 1) * line * (0.16 + 0.30 * np.exp(np.minimum(d, 0) / F(0.10 * size))))
        out[where] = (light * dim * closed)[:, :, None] * np.asarray(image[3], F)
        return out
    w, u, v = F(max(0.0019, 0.8 * px)), x / F(size), y / F(size)
    warp = (0.55 * np.sin(5.1 * u + 1.3 * np.sin(3.7 * v - 0.5 * time))
            + 0.45 * np.sin(4.3 * v + 0.7 * time + 1.1 * np.sin(6.1 * u)))
    deep, inside = np.clip(-d / F(0.26 * size), 0, 1), np.clip((w - d) / (2 * w), 0, 1)
    thread = (0.5 + 0.5 * np.cos(2 * math.pi * (d / F(0.060 * size) + 1.15 * warp))) ** 9
    rim = np.exp(-(d / w) ** 2) + 0.35 * np.exp(-(d / F(max(0.0076, px))) ** 2)
    lit, mix = min(0.012 * size / px, 1.0) * inside * thread * (0.42 - 0.20 * deep) * (0.62 + 0.55 * warp), 0.15 + 0.70 * deep
    c = (INK * (0.95 * rim + lit * mix)[:, :, None]
         + ROSE * (inside * (0.018 + 0.20 * (1 - deep) ** 4) + lit * (1 - mix))[:, :, None]
         + EMBER * (0.09 * np.exp(-np.maximum(d, 0) / F(0.055 * size)) * (1 - inside))[:, :, None])
    out[where] = c * (dim * closed)[:, :, None]
    return out


def _dancer(t: float) -> dict:
    """Head, arms and hips of somebody who paints with both hands, for the rehearsal."""
    sway = 0.012 * math.sin(1.1 * t)
    x, y = 0.47 + sway, 0.545
    out = {"nose": (x + 0.5 * sway, y - 0.155),
           "left_shoulder": (x - 0.115, y), "right_shoulder": (x + 0.115, y + 0.004 * math.sin(t)),
           "left_hip": (x - 0.078 - 0.4 * sway, y + 0.33), "right_hip": (x + 0.078 - 0.4 * sway, y + 0.33)}
    s = t - 1.2
    # angles from straight down, outwards: upper arm, then forearm
    left = 1.45 + 0.95 * math.sin(0.95 * s - 0.03), 2.00 + 0.90 * math.sin(1.35 * s + 2.93)
    right = 1.10 + 0.55 * math.sin(1.15 * s + 1.0), 1.90 + 0.90 * math.sin(1.7 * s + 0.4)
    for name, sign, (a, b) in (("left", -1, left), ("right", 1, right)):
        sx, sy = out[f"{name}_shoulder"]
        ex, ey = sx + sign * 0.160 * math.sin(a), sy + 0.160 * math.cos(a)
        out[f"{name}_elbow"] = ex, ey
        out[f"{name}_wrist"] = ex + sign * 0.145 * math.sin(b), ey + 0.145 * math.cos(b)
    return out


# ------------------------------------------------ at rest
def _wing(rng) -> tuple[np.ndarray, ...]:
    """Threads that leave the axis like the veins of a moth's wing: how far across and up each point is, how far along its
    thread, and its tone."""
    k, n = 96, 34
    q, t = np.linspace(0, 1, k), np.linspace(0, 1, n)
    angle = np.radians(66 - 142 * q)
    size = 0.20 + 0.40 * np.exp(-((q - 0.25) / 0.17) ** 2) + 0.23 * np.exp(-((q - 0.77) / 0.10) ** 2)
    size *= 1 + 0.035 * np.sin(38 * q) + rng.normal(0, 0.010, k)
    size[1::2] *= 0.80 + 0.10 * np.sin(17 * q[1::2])          # every other thread is shorter: two layers
    curl = 0.62 * np.cos(math.pi * q * 1.15) + 0.06
    way = angle[:, None] + curl[:, None] * (t ** 1.6 - 0.35)
    step = size[:, None] / (n - 1)
    across = np.cumsum(np.cos(way) * step, 1) + 0.010
    up = np.cumsum(np.sin(way) * step, 1) + (0.035 - 0.075 * q)[:, None]
    tone = np.clip(1.0 * t ** 1.8 + 0.35 * (np.arange(k) % 2)[:, None], 0, 1)
    return across, up, np.broadcast_to(t, (k, n)), tone


def _marble(w: int, h: int) -> np.ndarray:
    """Dark plum paper with the lines of ink that floated on water: rings that were combed and blown at."""
    x, y = grid(w, h)
    rng = np.random.default_rng(66)
    u, v = x.copy(), y.copy()
    for k in range(1, 6):
        a, b, c = rng.uniform(0, 2 * math.pi, 3)
        u, v = (u + 0.115 / k * np.sin(2.1 * k * v + a) + 0.03 / k * np.sin(4.7 * k * u + c),
                v + 0.105 / k * np.sin(1.9 * k * u + b))
    r = np.hypot(u - 0.35, 1.2 * (v - 0.80))
    r2 = np.hypot(u - 1.55, v - 0.12)
    field = -np.log(np.exp(-9 * r) + np.exp(-9 * r2)) / 9     # both sets of rings flow into each other
    line = np.abs(np.sin(field * 46)) ** 14
    cloud = 0.5 + 0.5 * np.sin(3.0 * u + 1.2) * np.sin(2.6 * v)
    edge = 1 - 0.62 * np.clip(((x / ASPECT - 0.5) ** 2 + (y - 0.5) ** 2) * 2.2, 0, 1)
    tone = np.stack([0.0085 + 0.0110 * cloud + 0.0170 * line * cloud, 0.0022 + 0.0030 * cloud + 0.0045 * line * cloud,
                     0.0100 + 0.0130 * cloud + 0.0160 * line * cloud], 2)
    return (tone * edge[:, :, None]).astype(F)


def _label(f: Frame, words: str, at, colour, cap: float = 0.027) -> None:
    """Words at a point, dark behind them: they lie on lines and light."""
    half = 0.36 * cap * len(words) + 0.012
    x, y = min(max(at[0], half + 0.04), ASPECT - half - 0.04), min(max(at[1], 0.07), 0.955)
    f.plate((x - half, y - 1.35 * cap, 2 * half, 1.85 * cap), NIGHT, 0.62, corner=0.012)
    f.text(words, (x, y), cap, colour)


def _ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)
