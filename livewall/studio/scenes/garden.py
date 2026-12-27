"""7 · "Khu rừng từ nét vẽ": a line in the air becomes a trunk, an open hand is the sun. Agent-owned (system side).

What is taught, and the only place where it is computed (`toward`, `drink`):

    a tip that grows a small piece turns towards the light by  strength · sin(angle to the light) · piece / BEND
    it grows at a speed proportional to the water that is left, and uses the water up: SPEED, REACH

So the way of a tip follows from light and water, and wood that has grown keeps its place: knots are only ever added. The
answer of the question, the trees of every page, the dotted lines and the marks on the stems come from these two functions
and the frozen seed. Time runs fast: a second here is no second, day or year of a real plant, and REACH is no measured number.

What is art: where a branch or a leaf sits, its angle, its small bends, how thick the wood is, the roots, mist and forest.
Branches come from the seed of the tree. While they grow they turn by the same rule, at half strength.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from livewall.studio.contract import ASPECT, Controls, Option, Question
from livewall.studio.inputs.script import Move, Script
from livewall.studio.paint import IVORY, MIST, NIGHT, TURQUOISE, F, Frame, Shade, grid
from livewall.studio.scenes.base import DT, Action, Scene

SOIL = 0.815                     # height of the ground
STEP = 0.012                     # between two knots of a stem
KNOTS, SHORT = 100, 25           # of a stem and of a branch, at most
BEND = 0.15                      # a tip that grows this far in light from the side turns by about 50 degrees
SPEED, REACH = 0.21, 0.33        # units a second with full water; units that one filling of water is enough for
NEAR = 0.05                      # closer to the sun than this, light comes from everywhere
PLANTS, LONGEST = 6, 0.80        # trees at the same time; length of a drawn trunk
APART, HIGH, BEFORE = 0.42, 0.10, 0.07                        # the two trees of the lesson: from the middle; how high they stand
                                                              # upright, and how far they grew in the first light: their old wood
LEFT, ABOVE, RIGHT = range(3)                                 # where a sun stands, seen from its tree; and the choices in this order
SUNS = np.array([(-0.365, 0.40), (0.0, 0.25), (0.365, 0.40)])                             # x from the tree, and y
SIDES = "bên trái", "ngay phía trên", "bên phải"
GROWS = 4.0                      # seconds of growing until the tip is where the choice is
SHAPES = "triangle", "circle", "square"
WOOD, GOLD = np.float32([0.60, 0.40, 0.27]), np.float32([1.0, 0.66, 0.28])
DEEP, LIME, WATER = np.float32([0.010, 0.085, 0.050]), np.float32([0.52, 0.80, 0.13]), np.float32([0.05, 0.62, 0.60])

# a leaf: base, two corners on one side, the point, two on the other; and how light each is
LEAF = np.array([(0, 0), (0.34, 0.27), (0.70, 0.20), (1.0, 0.0), (0.70, -0.20), (0.34, -0.27)])
LEAF_LIGHT, LEAF_FACES = np.array([0.55, 1.0, 1.0, 1.0, 0.42, 0.42]), np.array([(0, 1, 5), (1, 2, 4), (1, 4, 5), (2, 3, 4)])


# ------------------------------------------------ the model that is taught
def toward(head, light, dose):
    """The direction of a tip after it grew. head, light: angles from upright, to the right; dose: strength · length / BEND.
    This is the solution of  d head / d dose = sin(light - head)  for light from one place, so no step is too large."""
    off = np.remainder(np.asarray(light) - head + math.pi, 2 * math.pi) - math.pi
    return head + off - 2 * np.arctan(np.tan(off / 2) * np.exp(-np.asarray(dose)))


def drink(water: float, seconds: float) -> tuple[float, float]:
    """(length grown, water left). Twice the water: twice the length, at every moment."""
    left = water * math.exp(-SPEED * seconds / REACH)
    return REACH * (water - left), left


class Plant:
    """A stem and what branches from it. Row 0 of every table is the stem; the others wait until their parent has passed."""
    BRANCHES, TWIGS = 13, 4

    def __init__(self, seed: int, trunk: np.ndarray, water: float = 1.0):
        """trunk: points from the soil up, wood that is there already."""
        rng = np.random.default_rng([seed, 7])
        b, t = self.BRANCHES, self.TWIGS
        n = 1 + b + b * t
        xy, tip, length = _knots(trunk)
        m = len(xy)
        self.seed, self.water, self.grown, self.born, self.gone = seed, water, 0.0, length, 0.0
        self.xy, self.way = np.zeros((n, KNOTS + 2, 2)), np.zeros((n, KNOTS + 2))        # knots, and the direction at each
        self.n, self.length = np.zeros(n, int), np.zeros(n)
        self.tip, self.head, self.open = np.zeros((n, 2)), np.zeros(n), np.ones(n, bool)
        self.xy[0, :m], self.n[0], self.length[0], self.tip[0] = xy, m, length, tip
        points = np.concatenate([xy, [tip]])
        d = np.gradient(points, axis=0) if len(points) > 2 else np.tile([0.0, -1.0], (len(points), 1))
        self.way[0, :m] = np.arctan2(d[:m, 0], -d[:m, 1])
        back = points[max(len(points) - 4, 0)]
        self.head[0] = math.atan2(tip[0] - back[0], back[1] - tip[1]) if math.dist(tip, back) > 1e-6 else 0.0
        # the plan of the branches: art, from the seed
        first = max(0.055, 0.38 * length)
        apart = max(0.042, (length + 1.5 * REACH - first) / b)
        at = first + (np.arange(b) + rng.uniform(-0.25, 0.25, b)) * apart
        side = np.where((np.arange(b) + rng.integers(2)) % 2 == 0, 1.0, -1.0)
        k = np.arange(t)
        self.parent = np.concatenate([[0], np.zeros(b, int), np.repeat(1 + np.arange(b), t)])
        self.at = np.concatenate([[0.0], at, (0.038 + 0.052 * k + rng.uniform(-0.01, 0.01, (b, t))).ravel()])
        self.side = np.concatenate([[1.0], side, (side[:, None] * np.where(k % 2 == 0, 1, -1)).ravel()])
        self.angle = np.concatenate([[0.0], rng.uniform(0.62, 0.98, b), rng.uniform(0.55, 0.95, b * t)])
        self.pace = np.concatenate([[1.0], rng.uniform(0.50, 0.78, b), rng.uniform(0.34, 0.52, b * t)])
        self.bends = np.concatenate([np.zeros((1, 3)), np.stack([rng.uniform(1.0, 3.4, n - 1), rng.uniform(25, 45, n - 1),
                                                                 rng.uniform(0, 6.28, n - 1)], 1)])
        old = np.clip((self.at - first) / max(length - first, 1e-6), 0, 1)               # along drawn wood they open in turn
        self.gate = np.where((self.parent == 0) & (self.at < length), 0.004 + 0.085 * old, 0.0)
        self.strength = np.where(np.arange(n) == 0, 1.0, 0.5)
        self.limit = np.concatenate([[KNOTS], rng.integers(14, SHORT, b), rng.integers(6, 13, b * t)])
        # leaves: a strand, a place on it, a side
        s = np.concatenate([np.zeros(12, int), np.repeat(1 + np.arange(b), 9), np.repeat(1 + b + np.arange(b * t), 5)])
        i = np.concatenate([np.arange(12), np.tile(np.arange(9), b), np.tile(np.arange(5), b * t)])
        place = np.where(s == 0, max(0.045, 0.70 * length) + 0.042 * i, 0.026 + np.where(s <= b, 0.030, 0.021) * i)
        order = rng.permutation(len(s))
        self.leaf = {"strand": s[order], "knot": np.rint(place / STEP).astype(int)[order],
                     "turn": (np.where(i % 2 == 0, 1, -1) * rng.uniform(0.45, 1.15, len(s)))[order],
                     "size": (rng.uniform(0.022, 0.036, len(s)) * np.where(s > b, 0.85, 1.0))[order]}
        self.roots = _roots(rng, xy[0], length)
        self._drawn = self._leaved = None

    def grow(self, seconds: float, sun, light: float) -> None:
        piece, self.water = drink(self.water, seconds)
        if piece > 2e-6:                                      # a quarter of a thousandth in a second: it stands still
            self.extend(piece, sun, light)

    def extend(self, piece: float, sun, light: float) -> None:
        """The stem grows by `piece`, in the light of `sun`; branches by a share of it. What has grown is not touched."""
        self.grown += piece
        self._drawn = self._leaved = None
        for i in np.flatnonzero((self.n == 0) & (self.grown >= self.gate) & (self.length[self.parent] >= self.at + 0.018)):
            self._start(i)
        on = np.flatnonzero((self.n > 0) & self.open)
        d, tip, head = piece * self.pace[on], self.tip[on], self.head[on]
        x, y = sun[0] - tip[:, 0], sun[1] - tip[:, 1]
        far = x * x + y * y
        dose = self.strength[on] * light * far / (far + NEAR ** 2) * d / BEND
        size, often, phase = self.bends[on].T
        new = toward(head, np.arctan2(x, -y), dose)
        new -= d * size * (0.35 * self.side[on] + np.sin(often * self.length[on] + phase))              # art; 0 for the stem
        mean = (head + new) / 2
        tip = tip + d[:, None] * np.stack([np.sin(mean), -np.cos(mean)], 1)
        self.tip[on], self.head[on] = tip, new
        self.length[on] += d
        k = self.n[on]
        full = self.length[on] >= k * STEP                    # a new knot; it stays where it is from now on
        i, k = on[full], k[full]
        self.xy[i, k], self.way[i, k] = tip[full], mean[full]
        self.n[i] += 1
        room = (tip[:, 0] > 0.03) & (tip[:, 0] < ASPECT - 0.03) & (tip[:, 1] > 0.045) & (tip[:, 1] < SOIL - 0.006)
        self.open[on] = room & (self.n[on] < self.limit[on])

    def _start(self, i: int) -> None:
        p = self.parent[i]
        k = min(int(self.at[i] / STEP), self.n[p] - 1)
        self.tip[i] = self.xy[i, 0] = self.xy[p, k]
        self.head[i] = self.way[i, 0] = self.way[p, k] + self.side[i] * self.angle[i]
        self.n[i] = 1

    @property
    def stem(self) -> np.ndarray:
        return np.concatenate([self.xy[0, :self.n[0]], self.tip[:1]])

    def strands(self) -> tuple[tuple, tuple]:
        """For the picture: (stem and branches), (twigs), each as xy, half width, colour of young wood 0..1, across, first."""
        if self._drawn is None:
            b = 1 + self.BRANCHES
            self.xy[np.arange(len(self.n)), self.n] = self.tip    # the end: beyond the last knot, until the next one
            self.way[np.arange(len(self.n)), self.n] = self.head
            thick = 0.40 + 0.60 * min(self.grown / 0.09, 1.0)
            k, rest = self._rows(slice(0, 1), KNOTS + 2)
            r = thick * (0.0205 * rest ** 0.95 + 0.0080 * np.exp(-(self.length[0] - rest) / 0.022))
            stem = k[0], r, k[1], np.zeros(1, int)
            k, rest = self._rows(slice(1, b), SHORT + 2)
            wood = tuple(np.concatenate(v) for v in ((stem[0], k[0]), (stem[1], 0.0170 * rest), (np.zeros(len(stem[0])),
                         np.full(len(rest), 0.18)), (stem[2], k[1]), (stem[3], len(stem[0]) + k[2])))
            k, rest = self._rows(slice(b, None), SHORT + 2)
            twigs = k[0], 0.0170 * rest, np.full(len(rest), 0.18), k[1], k[2]
            self._drawn = tuple((xy, 0.0011 + np.minimum(r, 0.021), young, np.stack([np.cos(way), np.sin(way)], 1), first)
                                for xy, r, young, way, first in (wood, twigs))
        return self._drawn

    def _rows(self, which: slice, most: int):
        """(points, directions, first), and how much of its strand lies beyond each point."""
        n, k = self.n[which, None], np.arange(most)
        mask = (k <= n) & (n > 0)
        rest = np.where(k == n, 0, self.length[which, None] - k * STEP)
        size = self.n[which][self.n[which] > 0] + 1
        return (self.xy[which, :most][mask], self.way[which, :most][mask], np.cumsum(size) - size), np.maximum(rest[mask], 0)

    def leaves(self, share: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For the picture: six corners of every leaf (n, 6, 2), its middle, and the direction across it."""
        if self._leaved is None or self._leaved[0] != share:
            q = {k: v[:round(len(v) * share)] for k, v in self.leaf.items()}
            there = q["knot"] < self.n[q["strand"]]
            s, k, turn, size = (q[j][there] for j in ("strand", "knot", "turn", "size"))
            wide = np.clip((self.length[s] - k * STEP) / 0.055, 0.12, 1)      # it opens while the stem goes on
            at = np.concatenate([self.xy[s, k], self.tip[[0, 0]]])            # and two at the tip
            a = np.append(self.way[s, k] + turn, self.head[0] + [-0.55, 0.55])
            size = np.append(size * wide, [0.030, 0.030])[:, None]
            u, v = np.stack([np.sin(a), -np.cos(a)], 1), np.stack([np.cos(a), np.sin(a)], 1)
            xy = at[:, None] + size[:, None] * (LEAF[None, :, :1] * u[:, None] + LEAF[None, :, 1:] * v[:, None])
            self._leaved = share, (xy, at + 0.5 * size * u, v)
        return self._leaved[1]


class Garden(Scene):
    key, title, invite = "garden", "Khu rừng từ nét vẽ", "Xòe tay làm nắng, chụm ngón vẽ một thân cây"
    pages = 3
    actions = (Action("g", "Gieo hạt ở chỗ tay"), Action("n", "Tưới nước"))

    def reset(self) -> None:
        self.time, self.count = 0.0, 0
        self.plants: list[Plant] = []
        self.sun, self.light, self.holder = [ASPECT / 2, 0.40], 0.0, None                 # light 0: it has not risen
        self.known = None                                     # the hand that had the sun last, as long as it is not lost
        self.embers: list[tuple] = []                         # places where a sun went out: (x, y, light, when)
        self.lines: dict[int, list] = {}                      # what is being drawn, by hand
        self.dropped: list[tuple] = []
        self.rain: dict[int, tuple] = {}                      # by hand: where water falls from
        self.showers: list[tuple] = []                        # from the button: (x, y, when)
        self.asleep = True
        self.lesson, self.back = None, 9.0
        self.trial, self.before = 0, ABOVE if self.seed % 3 else None                      # questions so far; what the last one had
        self._sow(_shoot(ASPECT / 2, 0.095))
        rng = np.random.default_rng([self.seed, 7, 1])
        self.motes = rng.uniform(0, 1, (110, 5))
        self.blades = _blades(rng)

    def _sow(self, trunk: np.ndarray) -> None:
        self.count += 1
        self.plants.append(Plant(1000 * self.seed + self.count, trunk))
        for p in self.plants[:-PLANTS]:                       # the oldest makes room
            p.gone = p.gone or 1e-6

    # ------------------------------------------------ explore
    def step(self, c: Controls) -> None:
        self.time += DT
        self.back = min(self.back + DT, 9.0)
        self._sunshine(c)
        self._draw_lines(c)
        self._water(c)
        self.asleep = self.asleep and self.light <= 0
        if not self.asleep:
            for p in self.plants:
                p.grow(DT, self.sun, self.light)
                if p.gone:
                    p.gone += DT
        self.plants = [p for p in self.plants if p.gone < 1.0]
        self.dropped = [d for d in self.dropped if self.time - d[1] < 0.9]
        self.embers = [e for e in self.embers if self.time - e[3] < 0.8]

    def _sunshine(self, c: Controls) -> None:
        hands = {h.id: h for h in c.hands}
        if self.known in c.lost or self.known in c.began or self.known not in hands:
            self.known = None
        if self.holder in c.lost or self.holder in c.began or self.holder not in hands:
            self.holder = None
        pin = next((h.id for h in c.hands if h.pinned), None)
        if pin is not None and self.holder is not None and self.holder != pin:            # put down: the hand is free again
            self.holder = self.known = pin
        if self.holder is None:
            free = [h for h in c.hands if h.seen and not self._draws(h, c)]
            new = min(free, key=lambda h: (not h.pinned, h.id), default=None)
            if new:
                if new.id != self.known:                      # another hand, or one that came back: a new sun, at its place
                    if self.light > 0.05:
                        self.embers = [*self.embers[-3:], (*self.sun, self.light, self.time)]
                    self.sun, self.light = _sky(new.xy), 0.30
                self.holder = self.known = new.id
        h = hands.get(self.holder)
        if h and h.seen:
            busy = self._draws(h, c)                          # the hand that held it draws: it rises over the line
            (x, y), k = (self.sun[0], 0.17) if busy else _sky(h.xy), 1 - math.exp(-DT / (0.35 if busy else 0.045))
            self.sun = [self.sun[0] + (x - self.sun[0]) * k, self.sun[1] + (y - self.sun[1]) * k]
        if self.holder is not None:
            self.light = min(self.light + DT / 0.35, 1.0)
        else:
            self.light = max(self.light - DT / 16.0, 0.0)     # it stays where the hand left it, and slowly goes out

    def _draws(self, h, c: Controls) -> bool:
        """A hand that came in with its fingers together has not begun a line. It is a hand like an open one, or nobody
        would see an answer to it: the camera lost it in the middle of a line, or a student does not know yet."""
        return h.id in self.lines or (h.id in c.pressed and not h.pinned)

    def _draw_lines(self, c: Controls) -> None:
        hands = {h.id: h for h in c.hands}
        for id in list(self.lines):
            h = hands.get(id)
            if h is None or not h.seen or id in c.lost | c.began | c.broken:              # lost, not let go: it ends here
                self.dropped = [*self.dropped[-3:], (self.lines.pop(id), self.time)]
            elif id in c.released or not h.pinch:
                self._sow(_trunk(self.lines.pop(id)))
        for h in c.hands:
            if h.id in c.pressed and h.seen and not h.pinned:
                self.lines[h.id] = [tuple(h.point)]
            line = self.lines.get(h.id)
            if line and math.dist(line[-1], h.point) > 0.004 and len(line) < 600:
                line.append(tuple(h.point))

    def _water(self, c: Controls) -> None:
        self.rain = {h.id: tuple(h.xy) for h in c.hands
                     if h.seen and h.id != self.holder and not self._draws(h, c) and self.holder is not None}
        self.showers = [s for s in self.showers if self.time - s[2] < 1.2]
        falls = [(x, 0.9) for x, _ in self.rain.values()] + [(x, 1.7) for x, _, at in self.showers if self.time - at > 0.35]
        for x, rate in falls:
            for p in self.plants:
                if abs(p.xy[0, 0, 0] - x) < 0.12:
                    p.water = min(p.water + rate * DT, 1.0)

    def act(self, key: str) -> str | None:
        if self.lesson:
            return "Nút này dùng ở Khám phá"
        if key == "n":
            self.showers = [(p.xy[0, 0, 0], max(p.tip[0, 1] - 0.16, 0.05), self.time) for p in self.plants if not p.gone]
            return "Đang tưới cho mọi cây"
        if key == "g":
            x = min(max(self.sun[0] if self.light > 0 else ASPECT / 2 + 0.3 * math.sin(2.4 * self.count), 0.10), ASPECT - 0.10)
            self._sow(_shoot(x, 0.075))
            return "Đã gieo một hạt"
        return None

    # ------------------------------------------------ the lesson
    def asking(self):
        """The newest tree, cut back to young wood, stands there twice: the same seed, the same water, the same first light from
        one side, so the same old wood. Then the sun of the left one goes to the other side, or over it, and that of the right one
        stays. The choices are the three places that the model reaches from this wood with a sun on the left, above, on the
        right; the answer is the one that is nearest to where the left tree grows."""
        mother, turn = self.plants[-1], self.seed + self.trial
        was = RIGHT if turn % 2 else LEFT
        if self.light > 0.05 and abs(self.sun[0] - mother.xy[0, 0, 0]) > 0.10:             # the side the class had it on
            was = RIGHT if self.sun[0] > mother.xy[0, 0, 0] else LEFT
        now = LEFT + RIGHT - was
        if self.before in (None, now):                        # not twice the same answer
            now = ABOVE
        middle = np.array((ASPECT / 2, 0.0))                  # in the picture: a tip at its edge does not grow
        young = Plant(mother.seed, _young(mother) + middle)
        for _ in range(round((HIGH + BEFORE - young.length[0]) / 0.002)):
            young.extend(0.002, SUNS[was] + middle, 1.0)
        places = ASPECT / 2 - APART, ASPECT / 2 + APART
        w = {"seed": mother.seed, "young": young.stem - middle, "places": places, "was": was, "now": now,
             "suns": tuple((places[i] + float(SUNS[k][0]), float(SUNS[k][1])) for i, k in enumerate((now, was))),
             "waters": (1.0, 1.0), "page": None, "t": 0.0, "grown": 0.0, "ways": []}
        for k in (LEFT, ABOVE, RIGHT):
            w["ways"].append(self._way(w, (places[0] + SUNS[k][0], SUNS[k][1])))
            yield
        true = self._tree(w, w["suns"][0], w["waters"][0]).tip[0]
        miss = [math.dist(way[-1], true) for way in w["ways"]]
        options = tuple(Option(words, tuple(map(float, way[-1])), shape)
                        for words, way, shape in zip(("Lệch sang trái", "Lên gần thẳng", "Lệch sang phải"), w["ways"], SHAPES))
        self._plant_pair(w)
        self.lesson, self.trial, self.before = w, self.trial + 1, now
        return Question(f"Hai cây giống hệt nhau, đã mọc với nắng {SIDES[was]}. Giờ nắng của cây 1 "
                        f"{'lên' if now == ABOVE else 'dời sang'} {SIDES[now]}. Ngọn cây 1 sẽ mọc tới đâu?",
                        options, miss.index(min(miss)), None, "Chỉ phần mới mọc cong về phía nắng mới, thân cũ giữ nguyên dáng.",
                        {k: v for k, v in w.items() if k != "pair"}, "Để hỏi, Studio trồng lại cây mới nhất thành hai cây non",
                        "trồng lại cây mới nhất thành hai cây non giống nhau")

    @staticmethod
    def _tree(w: dict, sun, water: float) -> Plant:
        """The left tree of the lesson, when it has grown in this light."""
        p = Plant(w["seed"], w["young"] + (w["places"][0], 0.0), water)
        for _ in range(round(30 * GROWS)):
            p.grow(1 / 30, sun, 1.0)
        return p

    def _way(self, w: dict, sun) -> np.ndarray:
        """Only the new part of its stem."""
        p = self._tree(w, sun, 1.0)
        return np.concatenate([[w["young"][-1] + (w["places"][0], 0.0)], p.stem[len(_knots(w["young"])[0]):]])

    def _plant_pair(self, w: dict) -> None:
        w["pair"] = [Plant(w["seed"], w["young"] + (x, 0.0), water) for x, water in zip(w["places"], w["waters"])]
        w["grown"] = 0.0

    def explain(self, page: int) -> str:
        w = self.lesson
        w.update(page=page, t=0.0, waters=(0.5, 1.0) if page == 1 else (1.0, 1.0))
        self._plant_pair(w)
        if page == 0:
            return "Phần mới mọc cong về phía nắng mới. Phần thân đã mọc thì đứng yên, vẫn giống hệt cây 2."
        if page == 1:
            return "Chỉ đổi một điều: cây 1 được một nửa nước. Nó vẫn cong về phía nắng, nhưng mọc ngắn hơn."
        w.update(sun=[ASPECT / 2, 0.34], rest=0.0)
        return "Giờ hai cây chung một mặt trời, đủ nước như nhau. Đưa tay dời nắng: chỉ phần mới mọc đổi hướng."

    def explain_step(self, c: Controls) -> None:
        w = self.lesson
        w["t"] += DT
        if w["t"] < 0.7:                                      # first everyone sees what is the same
            return
        w["grown"] += DT
        if w["page"] < 2:
            for p, sun in zip(w["pair"], w["suns"]):
                p.grow(DT, sun, 1.0)
            return
        hand = next((h for h in c.hands if h.seen and not h.pinned), None)
        if hand:
            k, (x, y) = 1 - math.exp(-DT / 0.06), _sky(hand.xy)
            w["sun"] = [w["sun"][0] + (x - w["sun"][0]) * k, w["sun"][1] + (y - w["sun"][1]) * k]
        for p in w["pair"]:                                   # here water does not run out: 0.10 units a second
            if p.length[0] < HIGH + BEFORE + 0.51 and p.open[0]:
                p.extend(0.10 * DT, w["sun"], 1.0)
            else:
                w["rest"] += DT / 2
        if w["rest"] > 2.5:                                   # grown up: two young ones again
            self._plant_pair(w)
            w.update(rest=0.0, t=0.0)

    def resume(self) -> None:
        self.lesson, self.back = None, 0.0
        self.lines, self.rain, self.holder, self.known = {}, {}, None, None

    def facts(self) -> dict:
        w = self.lesson
        plants = w["pair"] if w else self.plants
        return {"plants": len(plants), "knots": int(sum(p.n.sum() for p in plants)),
                "strands": int(sum((p.n > 0).sum() for p in plants)), "sun": tuple(map(float, self.sun)), "light": self.light,
                "water": tuple(float(p.water) for p in plants), "tips": tuple(tuple(map(float, p.tip[0])) for p in plants),
                "heads": tuple(float(p.head[0]) for p in plants), "grown": tuple(float(p.length[0] - p.born) for p in plants)}

    # ------------------------------------------------ the picture
    def draw(self, f: Frame, part: float = 1.0) -> None:
        f.bloom = 0.55
        w, t = self.lesson, 0.0 if self.calm else self.time
        if w:
            shared = w["page"] == 2
            suns = [(*w["sun"], 1.0)] if shared else [(*s, 0.92) for s in w["suns"]]
            f.art.append(_air(suns, not shared, t, 0.0))
            items = [(p, suns[0] if shared else suns[i], 1.0) for i, p in enumerate(w["pair"])]
        else:
            suns = [(*self.sun, self.light)] + [(x, y, light * (1 - (self.time - at) / 0.8)) for x, y, light, at in self.embers]
            f.art.append(_air(suns[:2], False, t, 1 - self.light))
            come = _ease(self.back / 0.7)
            items = [(p, suns[0], come * (1 - p.gone)) for p in self.plants]
        self._ground(f, suns, bool(w) and w["page"] != 2)
        self._roots(f, items)
        self._trees(f, items)
        for x, y, light in suns:
            if light > 0.01:
                f.dots([(x, y)] * 2, [0.050, 0.0165], [0.40 * light * GOLD, 2.6 * light * np.float32([1.0, 0.86, 0.60])])
        if not w:
            self._sleeper(f)
            self._drawing(f)
        self._motes(f, suns, t)
        self._falling(f)

    def _ground(self, f: Frame, suns, halves: bool) -> None:
        xy, r, first = self.blades
        light = _lit(xy, suns, halves)
        rgba = np.ones((len(xy), 4), F)
        rgba[:, :3] = (0.10 + 0.9 * light)[:, None] * (0.55 * DEEP + 0.10 * GOLD * light[:, None])
        f.lines(xy, r, rgba, first)

    def _trees(self, f: Frame, items) -> None:
        items = [(p, sun, alpha) for p, sun, alpha in items if alpha > 0]
        if not items:
            return
        for thin in (False, True):
            parts = [p.strands()[thin] for p, _, _ in items]
            xy, r, young, across, first = *(np.concatenate([q[j] for q in parts]) for j in range(4)), _starts(parts)
            if len(xy) < 2:
                continue
            sun, alpha = _each([len(q[0]) for q in parts], items)
            to = sun[:, :2] - xy
            far = np.maximum(np.hypot(to[:, 0], to[:, 1]), 1e-6)
            light = _near(far, sun[:, 2])[:, None]
            rgb = (0.10 + 1.15 * light) * (WOOD + young[:, None] * (LIME - WOOD))
            f.lines(xy, r, np.concatenate([rgb, alpha], 1), first)
            if thin:
                continue
            # round: dark on the side away from the sun, a bright edge on the other
            to = np.clip(2.5 * (to * across).sum(1) / far, -1, 1)
            thick = np.clip((r - 0.0020) / 0.002, 0, 1)[:, None]
            shade = np.concatenate([0.10 * rgb + 0.004, 0.85 * alpha * thick], 1)
            f.lines(xy - (0.50 * r * to)[:, None] * across, 0.52 * r, shade, first)
            if self.amount > 0.3:
                bright = np.concatenate([1.5 * light * (0.45 * GOLD + 0.55 * WOOD), alpha * thick], 1)
                f.lines(xy + (0.74 * r * to)[:, None] * across, 0.22 * r + 0.0004, bright, first)
        share = 0.25 + 0.75 * self.amount
        parts = [p.leaves(share) for p, _, _ in items]
        xy, middle, across = (np.concatenate([q[j] for q in parts]) for j in range(3))
        sun, alpha = _each([len(q[0]) for q in parts], items)
        to = sun[:, :2] - middle
        light = _near(np.hypot(to[:, 0], to[:, 1]), sun[:, 2])[:, None]
        rgb = (0.22 + 1.5 * light) * (DEEP * (1 - light) + LIME * light + 0.10 * GOLD * light ** 3)
        half = np.where(((to * across).sum(1) > 0)[:, None], LEAF_LIGHT, LEAF_LIGHT[[0, 5, 4, 3, 2, 1]])   # turned to the sun
        rgba = np.concatenate([rgb[:, None] * half[:, :, None], np.broadcast_to(0.96 * alpha[:, None], (len(xy), 6, 1))], 2)
        n = 6 * np.arange(len(xy))[:, None, None]
        f.mesh(xy.reshape(-1, 2), rgba.reshape(-1, 4), (n + LEAF_FACES).reshape(-1, 3))

    def _roots(self, f: Frame, items) -> None:
        """How much water is left: how bright the roots are."""
        parts = []
        for p, _, alpha in items:
            xy, r, s, first = p.roots
            out = alpha * np.clip((0.35 + p.grown / 0.12 - s) / 0.2, 0, 1) * (1 - 0.6 * s)
            rgb = np.broadcast_to(0.05 * WOOD + 1.1 * min(p.water, 1.0) * WATER, (len(xy), 3))
            parts.append((xy, r, np.concatenate([rgb, out[:, None]], 1), first))
        f.lines(*(np.concatenate([q[j] for q in parts]) for j in range(3)), _starts(parts), add=True)
        f.dots([(p.xy[0, 0, 0], SOIL + 0.035) for p, _, _ in items], 0.085,
               [0.16 * alpha * min(p.water, 1.0) * WATER for p, _, alpha in items])

    def _sleeper(self, f: Frame) -> None:
        if self.asleep:
            p = self.plants[0]
            k = 1.0 if self.calm else 0.85 + 0.15 * math.sin(1.6 * self.time)
            rgb = 0.10 * LIME, 0.40 * LIME, 1.2 * (LIME + GOLD)
            f.dots([p.tip[0]] * 3, [0.11, 0.030, 0.008], k * np.array(rgb))

    def _drawing(self, f: Frame) -> None:
        for line, since in [(v, None) for v in self.lines.values()] + self.dropped:
            xy = np.array(line)
            fade = 1.0 if since is None else max(1 - (self.time - since) / 0.9, 0) ** 1.5
            if len(xy) > 1:
                for _ in range(2):
                    xy[1:-1] = (xy[:-2] + 2 * xy[1:-1] + xy[2:]) / 4
                s = np.linspace(1.0, 0.45, len(xy))
                f.line(xy, 0.0125 * s, 0.30 * GOLD, 0.35 * fade, add=True)
                f.line(xy, 0.0055 * s, 1.3 * (0.4 * GOLD + 0.6 * np.float32([1, 0.92, 0.75])), 0.95 * fade, add=True)
            if since is None:
                f.dots([xy[-1]] * 2, [0.032, 0.0085], [0.5 * LIME, 2.6 * (0.5 * LIME + 0.5 * GOLD)])
                if SOIL - xy[:, 1].max() > 0.02:              # where the tree will stand
                    x = xy[xy[:, 1].argmax(), 0]
                    f.dots([(x, SOIL)], 0.012, [0.9 * GOLD])

    def _motes(self, f: Frame, suns, t: float) -> None:
        m = self.motes[:round(len(self.motes) * self.amount)]
        x = (m[:, 0] * 1.1 + 0.012 * t * (m[:, 3] - 0.5)) % 1.1 * ASPECT / 1.1
        y = 0.10 + (m[:, 1] * 0.70 - 0.010 * t * (0.3 + m[:, 4])) % 0.70 + 0.012 * np.sin(0.8 * t + 9 * m[:, 2])
        xy = np.stack([x, y], 1)
        light = _lit(xy, suns, False) ** 1.5
        f.dots(xy, 0.0016 + 0.0026 * m[:, 2] ** 3, (0.02 + 0.9 * light)[:, None] * GOLD)

    def _falling(self, f: Frame) -> None:
        falls = [(x, y, 0.0) for x, y in self.rain.values()] + [(x, y, at) for x, y, at in self.showers]
        for x, top, since in falls if not self.lesson else []:
            m = self.motes[:12 if self.calm else 34]          # few and slow: the same water
            fall = m[:, 0] + (self.time - since) * (0.6 if self.calm else 1.5) * (0.8 + 0.4 * m[:, 1])
            on = (fall % 1.0) * (SOIL - top)
            shown = fall < (1e9 if since == 0 else 2.1)
            px = x + 0.13 * (m[:, 2] - 0.5)
            a = np.stack([np.stack([px, top + on], 1), np.stack([px, top + np.minimum(on + 0.028, SOIL - top)], 1)], 1)[shown]
            if len(a):
                f.lines(a.reshape(-1, 2), 0.0015, np.tile([(*1.5 * WATER, 0.0), (*1.9 * WATER, 0.9)], (len(a), 1)),
                        2 * np.arange(len(a)), add=True)
            f.dots([(x, top)], 0.05, [0.35 * WATER])

    # ------------------------------------------------ over the picture
    def draw_question(self, f: Frame) -> None:
        w = self.lesson
        self._wall(f)
        self._moved(f, 1.0)
        for way, shape in zip(w["ways"], SHAPES):
            _dotted(f, way[:-2], IVORY, 0.75)
            f.disc(way[-1], 0.026, (0.02, 0.02, 0.02), 0.6, over=True)
            f.shape(shape, way[-1], 0.0165, IVORY, r=0.0028)
        self._same(f, 1.0)

    def _moved(self, f: Frame, alpha: float) -> None:
        """The names of the trees, where the sun of the first one was, and that the other one has stayed."""
        w = self.lesson
        at = np.array((w["places"][0] + SUNS[w["was"]][0], SUNS[w["was"]][1]))
        f.ring(at, 0.024, 0.0022, GOLD, 0.8 * alpha, over=True)
        f.line([at - 0.017, at + 0.017], 0.0022, GOLD, 0.8 * alpha, over=True)
        for name, x in zip(("cây 1", "cây 2"), w["places"]):
            _label(f, name, (x - 0.095, SOIL - 0.016), IVORY, alpha)
        _label(f, "nắng lúc trước", (at[0], at[1] - 0.045), MIST, alpha)          # over the suns: under them the tips and the clock are
        x, y, away = *w["suns"][1], 0.36 * 0.027 * len("nắng ở yên") + 0.03
        if abs(x - ASPECT / 2) < away:                        # on its own side of the wall between the trees
            x = ASPECT / 2 + math.copysign(away, w["places"][1] - ASPECT / 2)
        _label(f, "nắng ở yên", (x, y - 0.055), MIST, alpha)

    def _wall(self, f: Frame) -> None:
        """Between the two trees, so that each has its own light."""
        f.line([(ASPECT / 2, 0.24), (ASPECT / 2, SOIL)], 0.0042, (0.16, 0.13, 0.12), 1.0, over=True)
        f.line([(ASPECT / 2, 0.24), (ASPECT / 2, SOIL)], 0.0010, MIST, 0.55, over=True)

    def _same(self, f: Frame, alpha: float) -> None:
        """The water of each tree, in drops: two are one filling."""
        for x, water in zip(self.lesson["places"], self.lesson["waters"]):
            n = round(2 * water)
            for i in range(2):
                _drop(f, (x + 0.052 + 0.036 * i, SOIL - 0.024), 0.0135, TURQUOISE, alpha if i < n else 0.45 * alpha, i < n)

    def draw_page(self, f: Frame, page: int, seconds: float) -> None:
        w = self.lesson
        if page < 2:
            self._wall(f)
            self._moved(f, 1.0)
            self._same(f, 1.0)
        come = _ease((seconds - 0.2) / 0.5)
        m = len(_knots(w["young"])[0])
        for i, p in enumerate(w["pair"]):
            stem = p.stem
            old, new = stem[:m], stem[m - 1:]
            sun = w["sun"] if page == 2 else w["suns"][i]
            f.line(new, 0.0030, (0.80, 1.0, 0.45), 0.95, over=True)
            for k in range(m - 1 + 4, len(stem) - 1, 4):      # marks at equal lengths: a ruler on the stem
                _tick(f, stem[k], p.way[0, k], 0.011, IVORY, 0.9)
            _tick(f, old[-1], p.way[0, m - 1], 0.026, IVORY, come, 0.0026)
            u = np.array([math.sin(p.head[0]), -math.cos(p.head[0])])
            f.arrow(stem[-1], stem[-1] + 0.052 * u, 0.0034, (0.80, 1.0, 0.45), come)
            if page == 0 and i == 0:                          # as it would be with the sun where it was
                _dotted(f, w["ways"][w["was"]][:max(len(new), 2)], MIST, 0.8 * come)
            if page == 1 and i == 0:
                _dotted(f, w["ways"][w["now"]], MIST, 0.85 * come)
            if page == 2:
                far = np.array(sun) - stem[-1]
                if np.hypot(*far) > 0.09:
                    _dotted(f, stem[-1] + np.linspace(0.12, 0.90, 24)[:, None] * far, (1.0, 0.80, 0.45), 0.55 * come)
        x, side = w["places"][0], -1 if w["was"] == RIGHT else 1
        if page == 0:
            _label(f, "thân cũ, tới vạch này", (x + 0.205 * side, SOIL - HIGH - BEFORE + 0.012), IVORY, come)
            end = w["ways"][w["was"]][-1]
            _label(f, "nếu nắng ở yên", (end[0] - 0.06 * side, end[1] + 0.17), MIST, _ease((seconds - 2.6) / 0.6))
        if page == 1:
            end = w["ways"][w["now"]][-1]
            beside = (end[0] + 0.20 * side, end[1] + 0.030) if w["now"] == ABOVE else (end[0], end[1] - 0.045)  # not over a sun
            _label(f, "lần trước, đủ nước", beside, MIST, _ease((seconds - 1.6) / 0.6))
        _clock(f, w["grown"] % 4.5 if page == 2 else w["grown"], come)

    @staticmethod
    def rehearsal() -> Script:
        """The sun wakes the first tree and moves to the side; a trunk is drawn; water; the question; half the water."""
        sun = Move(1.2, 9.3, ((1.02, 0.50), (1.10, 0.34), (1.16, 0.28), (1.02, 0.24), (0.70, 0.25), (0.54, 0.26), (0.46, 0.32)))
        way = (1.42, 0.72), (1.42, 0.70), (1.40, 0.58), (1.44, 0.46), (1.41, 0.37), (1.43, 0.33)
        cues = [(7.0, "act:n"), (9.4, "next"), (11.4, "choose:1"), (12.2, "next"), (16.4, "next")]
        return Script([sun, Move(3.0, 5.6, way, ((3.3, 5.2),))], cues, 20.0)


SCENE = Garden


# ------------------------------------------------ wood from a line
def _knots(way) -> tuple[np.ndarray, np.ndarray, float]:
    """(points at every STEP from the start, the end, the length)."""
    p = np.asarray(way, float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    at = np.arange(min(int(s[-1] / STEP + 1e-9) + 1, KNOTS)) * STEP
    return np.stack([np.interp(at, s, p[:, i]) for i in (0, 1)], 1), p[-1].copy(), float(s[-1])


def _shoot(x: float, high: float) -> np.ndarray:
    """A young stem, straight up."""
    return np.array([(x, SOIL), (x, SOIL - high)])


def _trunk(line: list) -> np.ndarray:
    """What a hand drew, as a trunk: from the lower end up, down to the soil, without corners. A dot is a shoot."""
    p = np.array(line, float)
    p = np.clip(p, (0.05, 0.06), (ASPECT - 0.05, SOIL - 0.005))
    p = p[np.concatenate([[True], np.hypot(*np.diff(p, axis=0).T) > 1e-6])]
    if len(p) < 2 or np.hypot(*np.diff(p, axis=0).T).sum() < 0.05:
        return _shoot(float(p[0, 0]), 0.075)
    if p[0, 1] < p[-1, 1] - 0.02:                             # drawn from the top
        p = p[::-1]
    p = np.concatenate([[(p[0, 0], SOIL)], p])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    at = np.linspace(0, min(s[-1], LONGEST), 80)
    p = np.stack([np.interp(at, s, p[:, i]) for i in (0, 1)], 1)
    for _ in range(10):
        p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    return p


def _young(p: Plant) -> np.ndarray:
    """The wood a tree began with, made small, set upright, around x = 0: a stem HIGH units high, before any light."""
    xy = p.xy[0, :max(int(p.born / STEP), 2)] - p.xy[0, 0]
    a = math.atan2(xy[-1, 0], -xy[-1, 1])
    xy = xy @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    high = np.maximum.accumulate(-xy[:, 1])
    at = np.linspace(0, HIGH, 24)
    side = np.interp(at / HIGH, high / max(high[-1], 1e-6), xy[:, 0]) if high[-1] > 1e-6 else np.zeros(24)
    side *= min(HIGH / max(high[-1], 1e-6), 0.012 / max(np.abs(side).max(), 1e-9))
    side *= (1 - (at / HIGH) ** 2) ** 2                       # its tip stands upright: nothing leans before the light comes
    return np.stack([side, SOIL - at], 1)


def _starts(parts: list[tuple]) -> np.ndarray:
    """Lines of several trees in one list: where each begins. The last of each part is its own `first`."""
    before = np.cumsum([0] + [len(q[0]) for q in parts[:-1]])
    return np.concatenate([q[-1] + n for q, n in zip(parts, before)])


def _each(sizes: list[int], items) -> tuple[np.ndarray, np.ndarray]:
    """The sun (x, y, light) and the strength (n, 1) of every point, from those of its tree."""
    return np.repeat([sun for _, sun, _ in items], sizes, 0), np.repeat([alpha for _, _, alpha in items], sizes)[:, None]


def _roots(rng, foot, length: float) -> tuple:
    k, n = 9, 14
    a = np.linspace(-1.25, 1.25, k) + rng.uniform(-0.12, 0.12, k)
    far = rng.uniform(0.045, 0.095, k) * (0.8 + min(length, 0.5))
    t = np.linspace(0, 1, n)
    way = a[:, None] + 0.45 * np.sin(5 * t[None] + rng.uniform(0, 6, k)[:, None]) * t
    step = far[:, None] / n
    x, y = np.cumsum(np.sin(way) * step, 1), np.cumsum(np.cos(way) * step, 1)
    xy = np.stack([foot[0] + x, SOIL + 0.002 + y], 2)
    s = np.broadcast_to(t, (k, n))
    return xy.reshape(-1, 2), (0.0022 * (1 - 0.75 * s) + 0.0004).ravel(), s.ravel(), np.arange(k) * n


def _blades(rng) -> tuple:
    """Grass on the edge of the soil."""
    k, n = 170, 5
    x, high = rng.uniform(-0.02, ASPECT + 0.02, k), 0.012 + 0.040 * rng.random(k) ** 2.2
    t = np.linspace(0, 1, n)
    lean = rng.uniform(-0.6, 0.6, k)
    xy = np.stack([x[:, None] + high[:, None] * lean[:, None] * t ** 2, SOIL + 0.004 - high[:, None] * t], 2)
    return xy.reshape(-1, 2), np.tile(0.0019 * (1.05 - t), k), np.arange(k) * n


# ------------------------------------------------ light, mist and the forest behind
def _sky(at) -> list[float]:
    """A sun stands above the ground: no tip can turn into the soil."""
    return [min(max(at[0], 0.02), ASPECT - 0.02), min(max(at[1], 0.03), SOIL - 0.10)]


def _near(far: np.ndarray, light) -> np.ndarray:
    """How brightly something is lit that is `far` from a sun, 0..1: for the picture, not for growing."""
    return np.minimum(0.10 + light / (1 + far * far / 0.095), 1.0)


def _lit(xy: np.ndarray, suns, halves: bool) -> np.ndarray:
    """The same from all suns. halves: each sun has its own half."""
    out = np.zeros(len(xy))
    for i, (x, y, light) in enumerate(suns):
        one = _near(np.hypot(xy[:, 0] - x, xy[:, 1] - y), light) - 0.10
        out += one * ((xy[:, 0] < ASPECT / 2) == (i == 0)) if halves else one
    return np.minimum(0.10 + out, 1.0)


AIR = """
uniform vec3 suns[2]; uniform float halves; uniform float time; uniform float dawn; uniform sampler2D forest;
vec3 shade(vec2 p) {
    vec3 wood = texture(forest, uv).rgb;
    float ground = 0.815 + 0.0030 * sin(5.0 * p.x + 1.0) + 0.0015 * sin(17.0 * p.x);
    float high = clamp(p.y / 0.815, 0.0, 1.0);
    vec2 m = p - vec2(ASPECT / 2.0, 0.80);
    float band = 0.5 + 0.5 * sin(3.1 * p.x + 7.0 * p.y + 0.10 * time + 1.4 * sin(2.3 * p.x - 0.07 * time));
    vec3 c = mix(vec3(0.0024, 0.0070, 0.0100), vec3(0.0085, 0.0220, 0.0200), high * high) * (0.75 + 0.5 * band * high);
    c += dawn * vec3(0.030, 0.092, 0.076) * exp(-m.x * m.x / 0.40 - m.y * m.y / 0.090);
    vec3 gold = vec3(1.0, 0.45, 0.12);
    float all = 0.0;
    for (int i = 0; i < 2; i++) {
        if (suns[i].z <= 0.0) continue;
        vec2 to = suns[i].xy - p;
        float d = length(to), way = 0.0;
        for (int k = 0; k < 14; k++) {
            vec2 q = p + to * (float(k) + 0.5) / 14.0;
            way += dot(texture(forest, q / vec2(ASPECT, 1.0)).rgb, vec3(0.22, 0.75, 0.9));
        }
        float part = mix(1.0, 0.10 + 0.90 * exp(-0.60 * way), smoothstep(0.02, 0.26, d));      // shafts between the trunks
        float light = 0.62 * exp(-d / 0.060) + 0.34 * exp(-d / 0.25) + 0.050 / (1.0 + d * d / 0.40);
        if (halves > 0.5) light *= smoothstep(-0.004, 0.004, (i == 0 ? 1.0 : -1.0) * (ASPECT / 2.0 - p.x));
        light *= suns[i].z * part * (0.85 + 0.30 * band);
        c += light * mix(gold, vec3(0.30, 0.62, 0.42), smoothstep(0.04, 0.42, d));
        all += light;
    }
    c *= (1.0 - 0.34 * wood.r) * (1.0 - 0.58 * wood.g) * (1.0 - 0.86 * wood.b);
    float under = p.y - ground;
    vec3 earth = vec3(0.0085, 0.0052, 0.0042) * (1.0 + 0.35 * sin(90.0 * under + 3.0 * sin(6.0 * p.x))) * (1.0 - 2.2 * under);
    earth += (0.05 + 0.75 * all) * vec3(0.30, 0.20, 0.09) * exp(-max(under, 0.0) / 0.010);
    return mix(c, earth, smoothstep(-0.0015, 0.0015, under));
}"""


def _air(suns, halves: bool, time: float, dawn: float) -> Shade:
    three = np.zeros((2, 3), F)
    for i, s in enumerate(suns[:2]):
        three[i] = s
    values = {"suns": three, "halves": float(halves), "time": float(time), "dawn": float(dawn)}
    return Shade("garden air", AIR, values, {"forest": _forest()}, lambda w, h: _air_cpu(three, halves, time, dawn, w, h))


@lru_cache(2)
def _small(w: int, h: int):
    """What the processor needs of a place once: the grid, the forest there, a map of it to look things up."""
    forest = _forest()
    x, y = grid(w, h)
    j, i = (np.arange(h) * forest.shape[0]) // h, (np.arange(w) * forest.shape[1]) // w
    wood = forest[j][:, i]
    return x, y, wood, (wood @ np.float32([0.22, 0.75, 0.9])).astype(F)


def _air_cpu(suns, halves, time, dawn, width, height) -> np.ndarray:
    """The shader again, on a coarse grid; the shafts with fewer looks at the forest."""
    w, h = min(width, 256), min(height, 144)
    x, y, wood, thick = _small(w, h)
    ground = 0.815 + 0.0030 * np.sin(5 * x + 1) + 0.0015 * np.sin(17 * x)
    high = np.clip(y / F(0.815), 0, 1)
    band = 0.5 + 0.5 * np.sin(3.1 * x + 7 * y + 0.10 * time + 1.4 * np.sin(2.3 * x - 0.07 * time))
    high2 = (high ** 2)[:, :, None]
    c = np.float32([0.0024, 0.0070, 0.0100]) * (1 - high2) + np.float32([0.0085, 0.0220, 0.0200]) * high2
    c *= (0.75 + 0.5 * band * high)[:, :, None]
    c += dawn * np.float32([0.030, 0.092, 0.076]) * np.exp(-(x - ASPECT / 2) ** 2 / 0.40 - (y - 0.80) ** 2 / 0.090)[:, :, None]
    total = np.zeros_like(x)
    for i, (sx, sy, power) in enumerate(suns):
        if power <= 0:
            continue
        dx, dy = sx - x, sy - y
        d, way = np.hypot(dx, dy), np.zeros_like(x)
        for k in range(5):
            u = (k + 0.5) / 5
            j, i_ = ((y + dy * u) * h).astype(np.int32), ((x + dx * u) * (w / ASPECT)).astype(np.int32)
            way += 2.8 * thick[np.clip(j, 0, h - 1), np.clip(i_, 0, w - 1)]
        s = np.clip((d - 0.02) / 0.24, 0, 1)
        part = 1 + 0.90 * (np.exp(-0.60 * way) - 1) * s * s * (3 - 2 * s)
        light = 0.62 * np.exp(-d / 0.060) + 0.34 * np.exp(-d / 0.25) + 0.050 / (1 + d * d / 0.40)
        light *= part * (0.85 + 0.30 * band) * power
        if halves:
            light *= (x < ASPECT / 2) == (i == 0)
        s = np.clip((d - 0.04) / 0.38, 0, 1)
        s = (s * s * (3 - 2 * s))[:, :, None]
        c += light[:, :, None] * (np.float32([1.0, 0.45, 0.12]) * (1 - s) + np.float32([0.30, 0.62, 0.42]) * s)
        total += light
    c *= ((1 - 0.34 * wood[:, :, 0]) * (1 - 0.58 * wood[:, :, 1]) * (1 - 0.86 * wood[:, :, 2]))[:, :, None]
    under = y - ground
    strata = (1 + 0.35 * np.sin(90 * under + 3 * np.sin(6 * x))) * (1 - 2.2 * under)
    earth = np.float32([0.0085, 0.0052, 0.0042]) * strata[:, :, None]
    earth = earth + np.float32([0.30, 0.20, 0.09]) * ((0.05 + 0.75 * total) * np.exp(-np.maximum(under, 0) / 0.010))[:, :, None]
    mix = np.clip((under + 0.5 / h) * h, 0, 1)[:, :, None]
    return (c * (1 - mix) + earth * mix).astype(F)


@lru_cache(1)
def _forest() -> np.ndarray:
    """The forest behind, grown by the same rule: how much far, middle and near wood covers a place, 0..1."""
    h, w = 288, 512
    rng = np.random.default_rng(70)
    out = np.zeros((h, w, 3), F)
    spots = [], [], []                                        # by layer: (places, sizes, how dark at most)
    far = [(x, rng.uniform(0.42, 0.66), 0) for x in np.linspace(0.02, ASPECT - 0.02, 19) + rng.uniform(-0.04, 0.04, 19)]
    mid = [(x, rng.uniform(0.55, 0.80), 1) for x in (0.10, 0.27, 0.40, 0.62, 1.18, 1.37, 1.52, 1.70)]
    near = [(-0.015, 0.80, 2), (ASPECT + 0.02, 0.80, 2)]
    for i, (x, high, layer) in enumerate(far + mid + near):
        y = np.linspace(0, 1, 40)
        bow = rng.uniform(-0.05, 0.05)
        p = Plant(900 + i, np.stack([x + bow * np.sin(2.2 * y) + 0.006 * np.sin(9 * y + i), SOIL - high * y], 1), 1.0)
        for _ in range(45):
            p.extend(0.010, (x + rng.uniform(-0.5, 0.5), -0.6), 0.7)
        for xy, r, _, _, first in p.strands():
            if len(xy) < 2:                                   # a tree at the edge has no twigs
                continue
            last = np.zeros(len(xy), bool)
            last[np.append(first[1:], len(xy)) - 1] = True
            on = ~last[:-1]
            a, b, thick = xy[:-1][on], xy[1:][on], r[:-1][on] * (0.75, 0.95, 1.9)[layer]
            u = np.linspace(0, 1, 5)[:-1, None, None]
            spots[layer].append(((a + u * (b - a)).reshape(-1, 2) * h, np.tile(thick * h, 4), np.ones(4 * len(a))))
        q = p.leaf
        k = q["knot"] < p.n[q["strand"]]
        at = p.xy[q["strand"][k], q["knot"][k]] * h
        spots[layer].append((at + rng.normal(0, 2.0, at.shape), rng.uniform(0.8, 2.4, len(at)), np.full(len(at), 0.55)))
    for layer in range(3):
        _stamp(out[:, :, layer], *(np.concatenate(v) for v in zip(*spots[layer])))
    for layer, times in ((0, 3), (1, 1)):                     # the air in between makes far edges soft
        a = out[:, :, layer]
        for _ in range(times):
            a[1:-1] = (a[:-2] + 2 * a[1:-1] + a[2:]) / 4
            a[:, 1:-1] = (a[:, :-2] + 2 * a[:, 1:-1] + a[:, 2:]) / 4
    return out


def _stamp(layer: np.ndarray, at: np.ndarray, r: np.ndarray, most: np.ndarray) -> None:
    """Round spots with soft edges, in pixels; the darkest counts."""
    h, w = layer.shape
    order = np.argsort(-r)                                    # the large ones first: a pixel far out needs only those
    at, r, most = at[order], r[order], most[order] * np.minimum(2 * r[order], 1)
    base = np.floor(at).astype(int)
    reach = int(np.ceil(r[0] + 1))
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            n = np.searchsorted(-r, 1.5 - math.hypot(dx, dy))
            if n == 0:
                continue
            i, j = base[:n, 0] + dx, base[:n, 1] + dy
            v = most[:n] * np.clip(r[:n] + 0.5 - np.hypot(i + 0.5 - at[:n, 0], j + 0.5 - at[:n, 1]), 0, 1)
            ok = (i >= 0) & (i < w) & (j >= 0) & (j < h) & (v > 0)
            np.maximum.at(layer, (j[ok], i[ok]), v[ok].astype(F))


# ------------------------------------------------ marks
def _dotted(f: Frame, way, colour, alpha: float) -> None:
    """Dots at equal distances along a way."""
    way = np.asarray(way, float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(way, axis=0).T))])
    for at in np.arange(0.018, s[-1], 0.018):
        f.disc([np.interp(at, s, way[:, i]) for i in (0, 1)], 0.0032, colour, alpha, over=True)


def _tick(f: Frame, at, way: float, size: float, colour, alpha: float, r: float = 0.0019) -> None:
    n = np.array([math.cos(way), math.sin(way)]) * size
    f.line([at - n, at + n], r, colour, alpha, over=True)


def _drop(f: Frame, at, size: float, colour, alpha: float, full: bool) -> None:
    a = np.linspace(-0.608, math.pi + 0.608, 18)              # from the point the sides touch the circle
    xy = np.array(at) + size * np.concatenate([[(0.0, -1.75)], np.stack([np.cos(a), np.sin(a)], 1), [(0.0, -1.75)]])
    if full:
        f.area(xy[:-1], colour, alpha, over=True)
    else:
        f.line(xy, 0.0016, colour, alpha, over=True)


def _clock(f: Frame, seconds: float, alpha: float) -> None:
    """The same clock for both trees."""
    at, part = (ASPECT / 2, 0.46), min(seconds / 4.5, 1.0)
    f.disc(at, 0.030, NIGHT, 0.85 * alpha, over=True)
    f.ring(at, 0.021, 0.0018, MIST, 0.8 * alpha, over=True)
    if part > 0.01:
        f.ring(at, 0.021, 0.0046, IVORY, alpha, over=True, part=part)
    _label(f, "thời gian tua nhanh", (at[0], at[1] + 0.072), MIST, alpha, 0.026)


def _label(f: Frame, words: str, at, colour, alpha: float = 1.0, cap: float = 0.027) -> None:
    half = 0.36 * cap * len(words) + 0.012
    x, y = min(max(at[0], half + 0.04), ASPECT - half - 0.04), at[1]
    f.plate((x - half, y - 1.35 * cap, 2 * half, 1.85 * cap), NIGHT, 0.62 * alpha, corner=0.012)
    f.text(words, (x, y), cap, colour, alpha)


def _ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def warm(seed: int) -> None:
    """Before the wall is lit: what is computed once."""
    _forest()
