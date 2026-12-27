"""5 · "Đàn cá dưới trăng": a school in a moonlit pond, in which no fish leads. Agent-owned (system side).

What is taught (`seen`, `wishes`, `swim`): a simplified model of moving together, not a law of nature for every animal. LOOK
steps apart a fish looks at those that are nearer than NEAR and not behind it, and has three wishes: not too close to anyone
(nearer than CLOSE), the same way as they swim, and towards the middle of them. It turns to the sum of the wishes, never
faster than TURN, and swims between SLOW and FAST. There is no leader, no goal and no number about the whole school in it: a
fish further away than NEAR changes nothing (a test moves one and looks). The pond's edge and a hand turn only those that
are near them. The answer, the arrows, the highlighted neighbours and both numbers of the lesson (`common`, `spacing`) come
from these functions and the frozen school. The number of fish is the same on a slow computer.

What is art, and in no number or answer: how deep a fish is (size and light), its body and tail that follow the way of the
head (`follow`), the glint of its side, the water, the moon, the leaves, and how fast food is eaten.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from functools import lru_cache

import numpy as np

from livewall.studio import text
from livewall.studio.contract import ASPECT, Controls, Option, Question
from livewall.studio.inputs.script import Move, Script
from livewall.studio.paint import CORAL, F, IVORY, MIST, NIGHT, TURQUOISE, Backdrop, Frame, Shade, grid
from livewall.studio.scenes.base import DT, Action, Scene

FISH = 160
LONG = 0.055                     # canvas units: a fish of middle depth, and the unit in which spacing is told
LOOK = 4                         # steps between two looks: 30 times a second
NEAR, CLOSE = 0.140, 0.075       # canvas units: how far a fish sees (at 0.085 a divided school stays so), what is too close
BEHIND = -0.5                    # cosine of the angle from which on it does not see: 60 degrees to both sides of its tail
APART, SAME, TOGETHER = 7.0, 18.0, 90.0      # how strong the three wishes are, in radians per second
TURN = 7.0                       # radians per second: no fish turns faster (up to twice that when it is frightened)
SLOW, CRUISE, FAST = 0.05, 0.15, 0.45        # canvas units per second
DRIFT = 0.6                      # radians per second: how much a fish strays by itself
EDGE, SHORE = 0.15, 25.0         # canvas units from the edge of the picture where a fish begins to turn away, and how hard
FEAR = 22.0                      # radians per second at the hand itself
QUICK = 0.12                     # seconds in which it changes its speed
CALM = 0.7                       # seconds until a frightened fish swims slower again
LURE = 15.0                      # radians per second towards food, and towards a hand that is followed
REACH = 0.20                     # canvas units: a quiet hand is noticed from here
RULES = ("apart", "same", "together")
NAMES = ("Đừng quá gần bạn", "Bơi cùng hướng với bạn", "Lại gần các bạn")

CUE, SIGHT, MILD = 0.8, 0.25, 0.7        # the lesson's hand: seconds it is there, how far it is seen, how strong it is
LAST = 2.0                       # seconds in which the fish that turn are counted: later a school turns by itself too
TRIES, GOOD = 4, 0.75            # moments that are tried for the question, and what is good enough
STEEP, SIZE = 0.5, (0.17, 0.11)  # its school: sine of the steepest way, and standard deviations along and across at most

JOINTS = 7
WIDE = np.float32([0.020, 0.085, 0.108, 0.095, 0.066, 0.036, 0.015])         # half widths of a body of length 1
MOON = (0.62, -0.78)                                          # where the light comes from
MOON_AT, MOON_R = (1.52, 0.26), 0.070                         # its picture on the water


# ------------------------------------------------ the model
@dataclass
class School:
    """Everything that decides how it goes on. One row for each fish, the deepest first."""
    x: np.ndarray                                             # (n, 2)
    a: np.ndarray                                             # heading, radians
    v: np.ndarray                                             # speed
    stray: np.ndarray                                         # radians per second
    alarm: np.ndarray                                         # 0..1: how frightened it still is
    wish: np.ndarray                                          # (n, 2): the sum of the three wishes at the last look
    body: np.ndarray                                          # (n, JOINTS, 2): art
    beat: np.ndarray                                          # phase of the tail: art
    tick: int = 0

    def copy(self) -> School:
        return School(*[np.copy(getattr(self, f.name)) if f.name != "tick" else self.tick for f in fields(self)])


def way(a) -> np.ndarray:
    return np.stack([np.cos(a), np.sin(a)], 1)


def pairs(x: np.ndarray, r: float):
    """All i, j that are nearer than r, each pair once: only fish in the same and in touching squares of a net are compared.
    Also the vector and the distance from i to j."""
    cell = np.floor(x / r).astype(np.int64)
    cell -= cell.min(0)
    wide = int(cell[:, 0].max()) + 3
    of = cell[:, 1] * wide + cell[:, 0]
    order = np.argsort(of, kind="stable")
    of, n = of[order], len(x)
    first, second = [], []
    for step in (0, 1, wide - 1, wide, wide + 1):             # this square, and four of its eight neighbours
        lo = np.arange(1, n + 1) if step == 0 else np.searchsorted(of, of + step, "left")
        count = np.maximum(np.searchsorted(of, of + step, "right") - lo, 0)
        who = np.repeat(np.arange(n), count)
        first.append(who)
        second.append(np.arange(len(who)) - np.repeat(np.cumsum(count) - count, count) + np.repeat(lo, count))
    i, j = order[np.concatenate(first)], order[np.concatenate(second)]
    d = x[j] - x[i]
    far = np.hypot(d[:, 0], d[:, 1])
    ok = far < r
    return i[ok], j[ok], d[ok], far[ok]


def seen(x: np.ndarray, u: np.ndarray):
    """Who sees whom: i, j, the vector from i to j, its length, and the cosine of the angle to the way i swims."""
    i, j, d, r = pairs(x, NEAR)
    same = r < 1e-9                                           # two at one place: one of them has to be on the right
    d[same], r[same] = (1e-9, 0.0), 1e-9
    n, dx, dy, ux, uy = len(i), d[:, 0], d[:, 1], u[:, 0], u[:, 1]
    c = np.concatenate([dx * ux[i] + dy * uy[i], -dx * ux[j] - dy * uy[j]]) / np.concatenate([r, r])
    ok = np.flatnonzero(c > BEHIND)
    k = ok % n                                                # which pair, and from which of its two sides
    side = np.where(ok < n, 1.0, -1.0)
    return np.where(ok < n, i[k], j[k]), np.where(ok < n, j[k], i[k]), d[k] * side[:, None], r[k], c[ok]


def wishes(x: np.ndarray, u: np.ndarray, see=None) -> np.ndarray:
    """(3, n, 2): what each of the RULES wants a fish to do."""
    i, j, d, r, c = see or seen(x, u)
    n = len(x)

    def add(w):
        return np.stack([np.bincount(i, w[:, 0], n), np.bincount(i, w[:, 1], n)], 1)

    ahead = c - BEHIND                              # those in front count more than those beside
    much = np.maximum(np.bincount(i, ahead, n), 1e-9)[:, None]
    count = np.maximum(np.bincount(i, minlength=n), 1)[:, None]
    return np.stack([-APART * add(d * (np.maximum(1 - r / CLOSE, 0) / r)[:, None]),
                     SAME * add((u[j] - u[i]) * ahead[:, None]) / much, TOGETHER * add(d) / count])


def swim(s: School, rng, on=(1, 1, 1), cues=()) -> tuple[np.ndarray, np.ndarray]:
    """One step. on: which rules hold. cues: (x, y, reach, strength), above 0 avoided, below 0 looked for. Returns which fish
    felt a cue and which felt the edge: nobody else is told about them."""
    u = way(s.a)
    if s.tick % LOOK == 0:
        s.wish = np.tensordot(np.asarray(on, float), wishes(s.x, u), 1)
    s.tick += 1
    side = np.stack([-u[:, 1], u[:, 0]], 1)
    edge = (np.maximum(EDGE - s.x, 0) - np.maximum(s.x - (ASPECT - EDGE, 1 - EDGE), 0)) / EDGE
    want = s.wish + SHORE * edge
    turn, push = (want * side).sum(1) + s.stray, (want * u).sum(1)
    felt = np.zeros(len(s.x), bool)
    s.alarm *= math.exp(-DT / CALM)
    for x, y, reach, strength in cues:
        d = (x, y) - s.x
        r = np.hypot(d[:, 0], d[:, 1])
        near = np.maximum(1 - r / reach, 0)
        across, ahead = (d * side).sum(1) / (r + 1e-9), (d * u).sum(1) / (r + 1e-9)
        felt |= near > 0
        if strength > 0:                                      # round it, on the side on which it would pass anyway
            much = np.where(ahead > 0, np.maximum(np.abs(across), 0.6), np.abs(across))
            turn -= FEAR * strength * near * np.where(across < 0, -much, much)
            s.alarm = np.maximum(s.alarm, strength * near)
        else:
            turn -= LURE * strength * across * np.minimum(3 * near, 1) * np.minimum(r / 0.05, 1)
    s.a += np.clip(turn, -TURN * (1 + s.alarm), TURN * (1 + s.alarm)) * DT
    goal = CRUISE * np.clip(1 + 0.07 * push, 0.6, 1.5) + 0.32 * s.alarm
    s.v += (np.clip(goal, SLOW, FAST) - s.v) * (1 - math.exp(-DT / QUICK))
    s.x += way(s.a) * (s.v * DT)[:, None]
    s.stray += -s.stray * DT / 0.6 + rng.normal(0, DRIFT * math.sqrt(2 * DT / 0.6), len(s.x))
    return felt, np.abs(edge).max(1) > 0


def common(a: np.ndarray) -> float:
    """0..1: how much the school has one heading. 1: all swim the same way, 0: no way more than the others."""
    return float(np.hypot(np.cos(a).mean(), np.sin(a).mean()))


def spacing(x: np.ndarray) -> float:
    """How far the nearest other fish is, in lengths of a fish: the middle one of all fish."""
    d = np.hypot(*(x[:, None] - x[None]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(1))) / LONG


def follow(s: School) -> None:
    """The body is drawn along behind the head like a chain, so it lies on the way the head took."""
    step = LONG / (JOINTS - 1)
    s.body[:, 0] = s.x
    for k in range(1, JOINTS):
        d = s.body[:, k] - s.body[:, k - 1]
        s.body[:, k] = s.body[:, k - 1] + d * (step / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9))[:, None]
    s.beat += (5.0 + 55.0 * s.v) * DT


def turned(a, start: float) -> np.ndarray:
    """Which headings are more than 45 degrees away from `start`."""
    return np.cos(np.asarray(a) - start) < math.cos(math.pi / 4)


class Count:
    """Of the fish of a lesson, from its first step on: who saw the hand, whom the edge has turned, and who has turned."""

    def __init__(self, start: float):
        self.start = start
        self.saw, self.edge, self.new = np.zeros((3, FISH), bool)

    def add(self, s: School, felt=False, edge=False) -> None:
        self.saw |= felt
        now = turned(s.a, self.start)
        self.edge |= edge & ~now & ~self.new & ~self.saw      # what it does from now on it does not have from the others
        self.new |= now & ~self.edge


# ------------------------------------------------ the scene
class Shoal(Scene):
    key, title, invite = "shoal", "Đàn cá dưới trăng", "Đưa tay qua mặt nước để rẽ đàn cá"
    pages = 3
    actions = (Action("a", "Cá né tay hay theo tay"), Action("f", "Rắc mồi"), Action("v", "Tắt luật khác, xem lại", (0, 1)))

    def reset(self) -> None:
        self.rng = np.random.default_rng([self.seed, 5])
        rng = np.random.default_rng([self.seed, 5, 1])        # for the looks alone
        self.depth = np.sort(rng.beta(1.3, 1.1, FISH))        # 0 at the bottom, 1 under the surface
        self.tint = rng.normal(0, 1, FISH)
        self.motes = rng.random((260, 3))
        self.leaves = _leaves(rng)
        school, state = _gathered(self.seed)
        self.school, self.rng.bit_generator.state = school.copy(), state
        self.touches: dict[int, dict] = {}
        self.food: list[dict] = []
        self.rings: list[list] = []                           # x, y, age, strength, inwards
        self.follow = False                                   # what a hand is for the fish: something to avoid or to follow
        self.off = 1                                          # which of the RULES page 1 leaves out
        self.last = None
        self.time = 0.0
        self.lesson = None

    # ------------------------------------------------ explore
    def step(self, c: Controls) -> None:
        self.time += DT
        cues = self._hands(c) + self._feed()
        swim(self.school, self.rng, cues=cues)
        follow(self.school)
        self._rings()

    def _hands(self, c: Controls) -> list[tuple]:
        for id in set(self.touches) - {h.id for h in c.hands} | c.began:
            self.touches.pop(id, None)
        cues = []
        for h in c.hands:
            t = self.touches.get(h.id)
            if t is None:
                t = self.touches[h.id] = {"rest": 0.0, "ring": h.xy, "age": 0.0, "at": h.xy}
                self._ring(h.xy, 1.0)
            if not h.seen:                                    # nobody is frightened by a hand that may not be there
                continue
            quick = math.hypot(*h.v)
            t["age"], t["at"] = t["age"] + DT, h.xy
            t["rest"] = t["rest"] + DT if quick < 0.06 and not h.pinch else 0.0
            if math.dist(h.xy, t["ring"]) > 0.09 + 0.08 * quick or h.id in c.pressed or (self.follow and t["age"] % 0.9 < DT):
                t["ring"] = h.xy
                self._ring(h.xy, 1.0 if h.id in c.pressed else 0.45)
            self.last = h.xy
            if self.follow:
                cues.append((*h.xy, 0.55, -1.0))
                continue
            calm = min(max((t["rest"] - 0.4) / 0.5, 0.0), 1.0)                  # a hand that rests frightens nobody
            if calm < 1:
                cues.append((*h.xy, REACH + 0.08 * min(quick, 1.0) + 0.07 * h.pinch, 1.0 - calm))
            elif t["rest"] > 1.0 and not any(math.dist(h.xy, p["at"]) < 0.12 for p in self.food):
                self._sow(h.xy)
        return cues

    def _sow(self, at) -> None:
        self.food = [*self.food[-2:], {"at": tuple(at), "left": 1.0}]
        self._ring(at, 0.7)

    def _feed(self) -> list[tuple]:
        for p in self.food:
            eating = (np.hypot(*(self.school.x - p["at"]).T) < 0.05).sum()
            p["left"] -= DT * (0.05 + 0.012 * min(eating, 10))
        self.food = [p for p in self.food if p["left"] > 0]
        return [(*p["at"], 0.42, -1.0) for p in self.food]

    def _ring(self, at, much: float) -> None:
        self.rings = [*self.rings[-23:], [*at, 0.0, much, self.follow]]

    def _rings(self) -> None:
        for r in self.rings:
            r[2] += DT
        self.rings = [r for r in self.rings if r[2] < 1.6]

    def act(self, key: str) -> str | None:
        w = self.lesson
        if key == "v":
            if w and w["page"] == 0:
                return "Xem lại từ đầu"
            if w and w["page"] == 1:
                self.off = (self.off + 1) % 3
            elif not w:
                self.off = (self.off + 1) % 3
            return f"Luật bị tắt ở bước so sánh: {NAMES[self.off].lower()}"
        if w:
            return "Đang trong bài học: bấm E để đi tiếp"
        if key == "f":
            self._sow(self.last or (ASPECT / 2, 0.5))
            return "Đã rắc mồi"
        if key == "a":
            self.follow = not self.follow
            return "Bây giờ cá bơi theo tay" if self.follow else "Bây giờ cá né tay"
        return None

    # ------------------------------------------------ the lesson
    def asking(self):
        """The question is whether a school CAN turn together. A hand is put before the first fish for CUE seconds, and the
        same `swim` as always tells what happens in LAST seconds. For this the school is moved and turned as a whole to open
        water, so that the edge turns nobody, and one that is torn apart is drawn together (`_place`). A school also wanders
        by itself: the same LAST seconds are played without the hand, and a moment is looked for in which few turn then.
        In this model not every turn has gone through all by then: a moment a little later is tried, and if none of TRIES is
        good, the best is shown and the answer is another. Nearly always the others follow later, while the class still
        looks: so question and sentence name the seconds."""
        s, rng = self.school, np.random.default_rng([self.seed, 5, 2, self.school.tick])
        w, tries = {"rank": -9.0}, 0
        for wait in range(8):
            s = _place(s)
            if common(s.a) > 0.9 or wait > 7 - TRIES:
                x, y = _before(s)
                low = min(max(y, 0.30), 0.68) - y             # all together, until the hand is below the question
                s.x[:, 1], s.body[..., 1] = s.x[:, 1] + low, s.body[..., 1] + low
                new = {"school": s.copy(), "seed": [self.seed, 5, 3, self.school.tick, wait], "page": None}
                new |= {"start": _mean(s.a), "cue": (x, y + low)}
                new |= yield from self._outcome(new)
                w, tries = max(w, new, key=lambda o: o["rank"]), tries + 1
                if w["rank"] > GOOD or tries == TRIES:
                    break
            for _ in range(90):
                swim(s, rng)
                follow(s)
                yield
        self.lesson = w
        s, middle = w["school"], w["school"].x.mean(0)
        w["one"] = self._typical(s, w["saw"])
        together = w["common"]
        right = w["right"] = 2 if together < 0.6 else 0 if w["turned"] > 0.8 * FISH else 1
        return Question(f"Mỗi con chỉ nhìn những con gần nó. Trong {LAST:.0f} giây, cả đàn có cùng đổi hướng không?",
                        (Option("Có, cả đàn cùng đổi", tuple(middle), "circle"),
                         Option("Chỉ một phần đổi", w["cue"], "triangle"),
                         Option("Đàn chia ra", tuple(middle + (0, 0.2)), "square")), right, None,
                        "Mỗi con theo các bạn ở gần, nên lượt đổi hướng truyền từ con này sang con khác."
                        + ("", f" Lần này, sau {LAST:.0f} giây nó chưa truyền hết đàn.", " Lần này đàn chia ra.")[right],
                        {"places": tuple(map(tuple, s.x)), "headings": tuple(s.a), "cue": w["cue"], "saw": int(w["saw"].sum()),
                         "turned": w["turned"], "alone": w["alone"], "common": together}, "",
                        "gom đàn ra chỗ trống, đặt một bàn tay trước mũi")

    def _run(self, w: dict, on=(1, 1, 1), hand: bool = True):
        """The lesson's school from its beginning, step by step: (school, which fish the hand turns, which the edge turns)."""
        s, rng = w["school"].copy(), np.random.default_rng(w["seed"])
        while True:
            yield s, *swim(s, rng, on, ((*w["cue"], SIGHT, MILD),) if hand and s.tick < round(CUE / DT) else ())

    def _outcome(self, w: dict):
        """In pieces, as `asking`."""
        count, alone = Count(w["start"]), Count(w["start"])
        for _, (s, felt, edge), (other, _, _) in zip(range(round(LAST / DT)), self._run(w), self._run(w, hand=False)):
            count.add(s, felt, edge)
            alone.add(other)
            yield
        saw, own, now = count.saw, count.edge.sum() / FISH, count.new.sum()
        return {"saw": saw, "turned": int(now), "common": common(s.a), "end": s.x[:, 0].mean(), "alone": int(alone.new.sum()),
                "rank": now / FISH * common(s.a) - 3 * own - 2 * max(saw.mean() - 0.2, 0) - alone.new.mean()}

    def _typical(self, s: School, saw) -> int:
        """The fish that is shown: it does not see the hand, and has about as many neighbours as most."""
        i, *_ = seen(s.x, way(s.a))
        count = np.bincount(i, minlength=FISH)
        far = np.hypot(*(s.x - s.x.mean(0)).T)
        return int(np.argmin(np.abs(count - np.median(count)) + 30 * far + 1000 * saw))

    def explain(self, page: int) -> str:
        w = self.lesson
        w.update(page=page, t=0.0)
        if page == 2:
            w["one"] = self._typical(self.school, np.zeros(FISH, bool))
            return "Đưa tay chọn một con cá: nó chỉ nhìn các bạn trong vòng sáng."
        w["run"] = self._run(w, [page == 0 or k != self.off for k in range(3)])
        w["now"], w["count"] = w["school"], Count(w["start"])
        w["all"] = self._run(w) if page == 1 else None        # beside it, not shown: the same with all three rules
        w["numbers"] = w["whole"] = common(w["now"].a), spacing(w["now"].x)
        if page == 1:
            return "Chỉ đổi một điều: tắt một trong ba luật. Đàn cá sẽ ra sao?"
        saw = int(w["saw"].sum())
        end = ("Không con nào dẫn đầu.", "Chưa hết đàn.", "Đàn chia ra, không còn cùng hướng.")[w["right"]]
        return f"Trong {LAST:.0f} giây: {saw} con thấy bàn tay, {w['turned']} con đổi hướng. {end}"

    def explain_step(self, c: Controls) -> None:
        w = self.lesson
        w["t"] += DT
        if w["page"] == 2:
            if c.hands:
                w["one"] = int(np.argmin(np.hypot(*(self.school.x - c.hands[0].point).T)))
            return
        w["now"], felt, edge = next(w["run"])
        whole = next(w["all"])[0] if w["all"] else w["now"]
        follow(w["now"])
        if w["now"].tick <= round(LAST / DT):                 # one that has turned stays gold, as it is counted
            w["count"].add(w["now"], felt, edge)
        if w["now"].tick % (3 * LOOK) == 0:
            w["numbers"] = common(w["now"].a), spacing(w["now"].x)
            w["whole"] = common(whole.a), spacing(whole.x)

    def resume(self) -> None:
        self.lesson = None

    # ------------------------------------------------ the picture
    def _shown(self) -> School:
        w = self.lesson
        return self.school if not w or w["page"] == 2 else w["school"] if w["page"] is None else w["now"]

    def draw(self, f: Frame, part: float = 1.0) -> None:
        w, s = self.lesson, self._shown()
        time = self.time + (w["t"] if w and w["page"] is not None else 0.0)
        f.art.append(Backdrop("pond", _pond, 0.6 if w else 1.0))
        slow, much = (0.35, 0.6) if self.calm else (1.0, 1.0)
        much *= (0.4 if w else 1.0) * (0.55 + 0.45 * self.amount)
        f.art.append(Shade("ripples", RIPPLES, {"t": time * slow, "much": much}, {},
                           lambda wide, high, t=time * slow, k=much: _ripples(wide, high, t, k), add=True))
        still = not w or w["page"] in (0, 1)
        head = s.x - way(s.a) * (s.v * (1 - part) * DT)[:, None] if still else s.x
        body = self._bodies(s, head)
        self._draw_shadows(f, body, 0.5 if w else 1.0)
        for p in self.food if not w else ():
            self._draw_food(f, p)
        rgb = self._colours(s)
        self._draw_fish(f, body, rgb)
        if not w:
            self._draw_glints(f, s, body, time * slow)
        self._draw_surface(f, time * slow, 0.35 if w else 1.0)
        for x, y, age, much, inwards in self.rings if not w else ():
            _wave(f, (x, y), age, much, inwards)
        if not w:
            for t in self.touches.values():
                self._draw_hand(f, t)

    def _bodies(self, s: School, head: np.ndarray) -> np.ndarray:
        """(n, JOINTS, 2): the chains, each in the size of its fish, with the swing of the tail."""
        size = (0.72 + 0.56 * self.depth)[:, None, None]
        out = (s.body - s.body[:, :1]) * size
        along = np.linspace(0, 1, JOINTS)
        t = np.gradient(out, axis=1)
        t /= np.maximum(np.hypot(t[:, :, 0], t[:, :, 1]), 1e-9)[:, :, None]
        swing = (0.6 if self.calm else 1.0) * 0.095 * LONG * size[:, :, 0] * along ** 2 * (0.7 + 1.4 * s.v)[:, None]
        swing = swing * np.sin(s.beat[:, None] - 4.2 * along)
        return head[:, None] + out + np.stack([-t[:, :, 1], t[:, :, 0]], 2) * swing[:, :, None]

    def _colours(self, s: School) -> np.ndarray:
        """Silver, darker with the depth. In the lesson only what is spoken about is bright."""
        z = self.depth[:, None]
        silver = np.array([0.66, 0.92, 1.0]) + self.tint[:, None] * (0.05, 0.02, -0.03)
        rgb = silver * (0.07 + 1.05 * z ** 1.5) + np.array([0.0, 0.035, 0.045]) * (1 - z)
        w = self.lesson
        if not w:
            return rgb
        if w["page"] in (0, 1):
            new = w["count"].new[:, None]
            return np.where(new, np.array([1.25, 0.72, 0.26]) * (0.55 + 0.45 * z), silver * (0.12 + 0.20 * z))
        i, j, *_ = seen(s.x, way(s.a))
        friends = j[i == w["one"]]
        rgb = silver * (0.05 + 0.10 * z)
        rgb[friends] = np.array([0.55, 0.95, 0.92])
        rgb[w["one"]] = 1.5 * np.array(IVORY)
        return rgb

    def _draw_shadows(self, f: Frame, body: np.ndarray, much: float) -> None:
        """On the ground of the pond: the higher a fish, the further away."""
        off = np.array([-0.35, 1.0]) * (0.012 + 0.030 * self.depth)[:, None]
        xy, tri = _outline(body + off[:, None], 0.92 * LONG * (0.72 + 0.56 * self.depth))
        f.mesh(xy, (0.0, 0.004, 0.006, 0.42 * much), tri)

    def _draw_fish(self, f: Frame, body: np.ndarray, rgb: np.ndarray) -> None:
        """All fish are one mesh, the deepest first: for each a dark back between two sides that the moon lights or not."""
        n, long = len(body), LONG * (0.72 + 0.56 * self.depth)
        t = np.gradient(body, axis=1)
        t /= np.maximum(np.hypot(t[:, :, 0], t[:, :, 1]), 1e-9)[:, :, None]
        side = np.stack([-t[:, :, 1], t[:, :, 0]], 2)
        out = side * (WIDE * long[:, None])[:, :, None]
        moon = side @ np.array(MOON)
        fade = np.linspace(1.0, 0.62, JOINTS)
        left, right = (0.34 + 0.90 * np.clip(k, 0, 1) for k in (moon, -moon))
        light = np.stack([left * fade, 0.56 * fade * np.ones((n, 1)), right * fade], 2)
        xy = np.stack([body + out, body, body - out], 2).reshape(n, -1, 2)
        c = (light[:, :, :, None] * rgb[:, None, None]).reshape(n, -1, 3)
        # tail and side fins: thin, the light comes through
        end, back, across = body[:, -1], t[:, -1], side[:, -1]        # t runs from the head to the tail
        big = long[:, None]
        fins = [end - back * 0.05 * big, end + (0.24 * back + 0.105 * across) * big, end + 0.13 * back * big,
                end + (0.24 * back - 0.105 * across) * big]
        for k in (1, -1):
            at = body[:, 2] + k * out[:, 2] * 0.8
            fins += [at, at + (0.10 * k * side[:, 2] + 0.15 * t[:, 2]) * big, body[:, 3] + k * out[:, 3] * 0.7]
        fins = np.stack(fins, 1)
        xy = np.concatenate([fins, xy], 1)
        c = np.concatenate([np.repeat(0.46 * rgb[:, None], fins.shape[1], 1), c], 1)
        a = np.concatenate([np.full((n, fins.shape[1]), 0.62), np.ones((n, 3 * JOINTS))], 1)
        each = xy.shape[1]
        tri = (FINS_AND_BODY[None] + np.arange(n)[:, None, None] * each).reshape(-1, 3)
        f.mesh(xy.reshape(-1, 2), np.concatenate([c, a[:, :, None]], 2).reshape(-1, 4), tri)

    def _draw_glints(self, f: Frame, s: School, body: np.ndarray, time: float) -> None:
        """A side that is turned to the moon flashes for a moment."""
        across = np.abs(np.cos(s.a - math.atan2(MOON[0], -MOON[1])))
        flash = np.clip(across - 0.75, 0, 1) * 4 * np.clip(np.sin(1.7 * time + 9 * self.tint) - 0.6, 0, 1) * 2.5
        who = np.argsort(-flash * self.depth)[:int(40 * self.amount)]
        shine = np.outer(flash[who] * self.depth[who], (0.4, 1.0, 0.8, 0.0)).ravel()
        rgba = np.concatenate([np.broadcast_to(np.float32([1.5, 1.6, 1.4]), (len(shine), 3)), shine[:, None]], 1)
        f.lines(body[who, 1:5].reshape(-1, 2), LONG * 0.030, rgba, 4 * np.arange(len(who)), add=True)

    def _draw_food(self, f: Frame, p: dict) -> None:
        n = int(34 * p["left"]) + 1
        a, r = 2.4 * np.arange(n), 0.0085 * np.sqrt(np.arange(n))
        at = np.stack([p["at"][0] + r * np.cos(a), p["at"][1] + r * np.sin(a)], 1)
        at += 0.002 * np.sin(1.3 * self.time + np.stack([a, 2 * a], 1))
        f.dots(at, 0.0036, (0.95, 0.55, 0.20))
        f.glow(p["at"], 0.07, (0.05 * p["left"], 0.028 * p["left"], 0.010 * p["left"]))

    def _draw_hand(self, f: Frame, t: dict) -> None:
        """The light of a hand on the water. Its mark is drawn by the lesson's `cursor` where that is needed."""
        come = min(t["age"] / 0.2, 1.0)
        f.glow(t["at"], 0.085, np.array([0.05, 0.09, 0.09]) * come)

    def _draw_surface(self, f: Frame, time: float, much: float) -> None:
        """What floats: the broken picture of the moon, small motes, and leaves in the corners."""
        n = 48
        k = np.arange(n)
        y = MOON_AT[1] - MOON_R + (k + 0.5) * 0.0078
        off = (y - MOON_AT[1]) / MOON_R
        inside = np.sqrt(np.clip(1 - off ** 2, 0, 1)) * MOON_R
        below = np.clip((y - MOON_AT[1]) / 0.3, 0, 1)
        long = np.maximum(inside, 0.055 * (1 - below) * (off > 0.5) * (0.5 + 0.5 * np.sin(1.9 * time + 2.3 * k)))
        shift = (0.004 + 0.022 * below) * np.sin(1.3 * time + 1.7 * k) + 0.004 * np.sin(2.9 * time + 0.9 * k)
        part = np.linspace(-1, 1, 7)
        xy = np.stack([MOON_AT[0] + shift[:, None] + long[:, None] * part,
                       y[:, None] + 0.0012 * np.sin(5 * part + k[:, None])], 2)
        r = 0.0031 * np.sqrt(np.clip(1 - part ** 2, 0.02, 1)) * np.minimum(long[:, None] / 0.01, 1)
        light = much * (0.95 - 0.75 * below) * (long > 0.002)
        rgba = np.concatenate([np.broadcast_to(np.float32([1.05, 1.06, 0.90]), (n, 7, 3)),
                               np.broadcast_to(light[:, None, None], (n, 7, 1))], 2)
        f.lines(xy.reshape(-1, 2), r.ravel(), rgba.reshape(-1, 4), k * 7, add=True)
        some = self.motes[:int(len(self.motes) * self.amount)]
        at = some[:, :2] * (ASPECT, 1) + 0.006 * np.sin(0.4 * time + 40 * some[:, 1:])
        f.dots(at, 0.0011 + 0.0010 * some[:, 2], np.outer((0.10 + 0.35 * some[:, 2] ** 6) * much, (0.7, 1.0, 0.95)))
        for xy, rgba, tri in self.leaves:
            f.mesh(xy + 0.003 * np.sin(0.7 * time + 9 * xy[0, 0]), rgba * (*(3 * [0.4 + 0.6 * much]), 1.0), tri)

    # ------------------------------------------------ circles, arrows, numbers
    def draw_question(self, f: Frame) -> None:
        w = self.lesson
        self._sight(f, w["school"], w["one"])
        self._hand_cue(f, 1.0)
        words = f"{(np.hypot(*(w['school'].x - w['cue']).T) < SIGHT).sum()} con đang thấy tay"     # those in the circle
        half = text.width(words, 0.030) / 2 + 0.018
        x, y = min(max(w["cue"][0], half + 0.05), ASPECT - half - 0.05), w["cue"][1] - 0.055
        f.plate((x - half, y - 0.036, 2 * half, 0.050), NIGHT, 0.70, corner=0.012)
        f.text(words, (x, y), 0.030, CORAL)

    def _hand_cue(self, f: Frame, alpha: float) -> None:
        at = self.lesson["cue"]
        f.ring(at, 0.020, 0.0040, CORAL, alpha, over=True)
        f.disc(at, 0.0075, CORAL, alpha, over=True)
        for k in range(24):                                   # how far it is noticed
            f.ring(at, SIGHT, 0.0016, CORAL, 0.75 * alpha, over=True, part=0.022, start=k * 2 * math.pi / 24)

    def _sight(self, f: Frame, s: School, one: int) -> None:
        """What one fish sees: a circle that is open behind it, and a line to each neighbour."""
        at, open_ = s.x[one], math.acos(BEHIND)
        a = s.a[one] + np.linspace(-open_, open_, 60)
        rim = at + NEAR * np.stack([np.cos(a), np.sin(a)], 1)
        f.line(np.concatenate([[at], rim, [at]]), 0.0022, IVORY, 0.9, over=True)
        i, j, *_ = seen(s.x, way(s.a))
        for k in j[i == one]:
            f.line([at, s.x[k]], 0.0011, TURQUOISE, 0.65, over=True)

    def draw_page(self, f: Frame, page: int, seconds: float) -> None:
        w = self.lesson
        if page == 2:
            self._draw_rules(f)
            return
        if w["t"] < CUE + 0.4:
            self._hand_cue(f, min((CUE + 0.4 - w["t"]) / 0.4, 1.0))
        else:
            for at in w["now"].x[w["count"].saw]:             # these have seen it with their own eyes
                f.disc(at, 0.0062, CORAL, over=True)
        if seconds > 0.3:
            self._numbers(f, page)

    def _numbers(self, f: Frame, page: int) -> None:
        """One number that a class can say aloud. Page 1: the same moment with all rules above, without one below."""
        w = self.lesson
        gap = page == 1 and self.off != 1
        rows = [("Cả đàn cùng hướng", w["numbers"][gap], (1.0, 0.72, 0.30))]
        if page == 1:
            rows = [("Đủ ba luật", w["whole"][gap], MIST), ("Tắt một luật", rows[0][1], CORAL)]
        wide, tall = 0.80, 0.055 * len(rows) + (0.125 if page else 0.030)
        x, y = 0.05 if w["end"] > ASPECT / 2 else ASPECT - 0.05 - wide, (0.915 if page else 0.835) - tall
        f.plate((x, y, wide, tall), NIGHT, 0.80, corner=0.02)
        if page:
            f.text(f"Tắt luật: {NAMES[self.off].lower()}", (x + 0.025, y + 0.050), 0.031, IVORY, align="start")
            f.text("Khoảng cách tới bạn gần nhất:" if gap else "Cả đàn cùng hướng:", (x + 0.025, y + 0.105), 0.027, MIST,
                   align="start")
        for i, (name, value, rgb) in enumerate(rows):
            base = y + tall - 0.024 - 0.055 * (len(rows) - 1 - i)
            left, long = x + (0.280 if page else 0.400), 0.25 if page else 0.22
            f.text(name, (x + 0.025, base), 0.027, rgb, align="start")
            f.line([(left, base - 0.0135), (left + long, base - 0.0135)], 0.0075, MIST, 0.22, over=True)
            full = min(max(value, 0.01), 1)
            f.line([(left, base - 0.0135), (left + long * full, base - 0.0135)], 0.0075, rgb, over=True)
            said = f"{value:.1f}".replace(".", ",") + " thân cá" if gap else f"{100 * value:.0f} %"
            f.text(said, (x + wide - 0.025, base), 0.027, rgb, align="end")

    def _draw_rules(self, f: Frame) -> None:
        """Three arrows: what each rule asks of the fish now. The same function that moves it, one scale for all three."""
        w, s = self.lesson, self.school
        one = w["one"]
        self._sight(f, s, one)
        wants = wishes(s.x, way(s.a))[:, one]
        longest = np.hypot(*wants.T).max()
        for k, (v, rgb) in enumerate(zip(wants * min(0.020, 0.17 / max(longest, 1e-9)), (CORAL, TURQUOISE, IVORY))):
            if math.hypot(*v) > 0.012:
                f.arrow(s.x[one], s.x[one] + v, 0.0040, rgb)
                at = s.x[one] + v * (1 + 0.024 / math.hypot(*v)) + (0, 0.010)
                low, high = (0.025, 0.215), (ASPECT - 0.025, 0.980)            # below the sentence
                inside = np.clip(at, low, high)
                if np.abs(inside - at).max() > 1e-6:          # the arrow leaves the picture: its number stands beside it
                    side = np.array((-v[1], v[0])) * 0.030 / math.hypot(*v)
                    inside = np.clip(at + side * (1 if (side * (np.array((ASPECT / 2, 0.5)) - at)).sum() > 0 else -1), low, high)
                f.text(str(k + 1), tuple(inside), 0.026, rgb)
        low = s.x[one][1] < 0.62 or s.x[one][0] > 0.9
        x, y = 0.05, 0.690 if low else 0.23
        f.plate((x, y, 0.82, 0.225), NIGHT, 0.80, corner=0.02)
        for k, (name, rgb) in enumerate(zip(NAMES, (CORAL, TURQUOISE, IVORY))):
            base = y + 0.055 + 0.050 * k
            f.arrow((x + 0.025, base - 0.012), (x + 0.085, base - 0.012), 0.0040, rgb)
            f.text(f"{k + 1}. {name}", (x + 0.105, base), 0.027, rgb, align="start")
        f.text("Mô hình đơn giản, không đúng cho mọi loài", (x + 0.025, y + 0.202), 0.026, MIST, align="start")

    @staticmethod
    def rehearsal() -> Script:
        return Script([Move(1.2, 5.6, ((1.36, 0.46), (1.28, 0.64), (1.10, 0.70), (0.90, 0.60), (0.72, 0.46), (0.56, 0.36)))],
                      [(8.4, "next"), (10.4, "choose:1"), (11.4, "next"), (15.6, "next")], 20.0)

    def facts(self) -> dict:
        s = self.school
        out = {"fish": len(s.a), "common": common(s.a), "spacing": spacing(s.x), "food": len(self.food),
               "speed": [float(s.v.min()), float(s.v.max())], "middle": s.x.mean(0).tolist()}
        w = self.lesson
        if w:
            out |= {"saw": int(w["saw"].sum()), "turned": w["turned"], "lesson": w["common"]}
            if w["page"] in (0, 1):
                out["now"] = list(w["numbers"])
        return out


SCENE = Shoal


def _mean(a: np.ndarray) -> float:
    return math.atan2(np.sin(a).mean(), np.cos(a).mean())


@lru_cache(maxsize=2)
def _gathered(seed: int) -> tuple[School, dict]:
    """The school of this seed after its first three seconds, and the state of the dice then: a reset need not wait for it."""
    rng = np.random.default_rng([seed, 5])
    x = rng.normal(0, 1, (FISH, 2)) * (0.17, 0.11) + (0.55, 0.52)
    a = rng.normal(0, 0.3, FISH)
    body = x[:, None] - way(a)[:, None] * np.linspace(0, LONG, JOINTS)[:, None]
    school = School(x, a, np.full(FISH, CRUISE), np.zeros(FISH), np.zeros(FISH), np.zeros((FISH, 2)), body, 6.3 * rng.random(FISH))
    for _ in range(3 * 120):                                  # until they are a school
        swim(school, rng)
        follow(school)
    return school, rng.bit_generator.state


def _place(s: School) -> School:
    """The same school, moved and turned as a whole to the middle of the pond, and not too steep. Of a torn one the headings
    are brought nearer to each other and the fish nearer to the middle, no more than to the size of a school at rest."""
    s, start, middle = s.copy(), _mean(s.a), s.x.mean(0)
    flat = math.asin(min(max(math.sin(start), -STEEP), STEEP))
    new = flat if math.cos(start) >= 0 else math.pi - flat
    s.a = s.a + new - start if common(s.a) > 0.9 else new + 0.4 * np.sin(s.a - start)
    along, across = way([start])[0], way([start + math.pi / 2])[0]
    part = (s.x - middle) @ np.array([along, across]).T
    part *= np.minimum(1, SIZE / part.std(0).clip(1e-9))
    to = np.clip(middle, (0.72, 0.50), (ASPECT - 0.72, 0.54))
    x = to + part @ np.array([way([new])[0], way([new + math.pi / 2])[0]])
    c, k = math.cos(new - start), math.sin(new - start)
    s.x, s.body = x, x[:, None] + (s.body - s.x[:, None]) @ np.array([[c, k], [-k, c]])
    s.tick = 0                                                # so that its first step is a look: no wish is left from before
    return s


def _before(s: School) -> tuple[float, float]:
    """A place before the first fish of the school. One that swims alone is not its first."""
    ahead = way(np.array([_mean(s.a)]))[0]
    i, j, *_ = pairs(s.x, NEAR)
    among = s.x[np.bincount(np.concatenate([i, j]), minlength=len(s.a)) > 4]
    among = among if len(among) > 8 else s.x
    first = among[np.argsort(among @ ahead)[-8:]].mean(0)
    return tuple(np.clip(first + 0.20 * ahead, 0.05, (ASPECT - 0.05, 0.95)))


def _body_triangles() -> np.ndarray:
    """One fish: 10 corners of fins first, then left, back and right side at every joint."""
    tri = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (7, 8, 9)]
    for k in range(JOINTS - 1):
        for j in (0, 1):
            a = 10 + 3 * k + j
            tri += [(a, a + 1, a + 3), (a + 1, a + 4, a + 3)]
    return np.array(tri)


FINS_AND_BODY = _body_triangles()


def _outline(body: np.ndarray, long: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Only the shape: two sides, and a small triangle for the tail."""
    n = len(body)
    t = np.gradient(body, axis=1)
    t /= np.maximum(np.hypot(t[:, :, 0], t[:, :, 1]), 1e-9)[:, :, None]
    out = np.stack([-t[:, :, 1], t[:, :, 0]], 2) * (WIDE * long[:, None])[:, :, None]
    end, back, across = body[:, -1], t[:, -1] * long[:, None], out[:, -1] / WIDE[-1]
    xy = np.concatenate([np.stack([body + out, body - out], 2).reshape(n, -1, 2),
                         np.stack([end + 0.24 * back + 0.11 * across, end + 0.24 * back - 0.11 * across], 1)], 1)
    k = 2 * np.arange(JOINTS - 1)
    tri = np.concatenate([np.stack([k, k + 1, k + 2], 1), np.stack([k + 1, k + 3, k + 2], 1),
                          [(2 * JOINTS - 2, 2 * JOINTS, 2 * JOINTS + 1)]])
    return xy.reshape(-1, 2), (tri[None] + np.arange(n)[:, None, None] * xy.shape[1]).reshape(-1, 3)


def _wave(f: Frame, at, age: float, much: float, inwards: bool) -> None:
    """Rings on the water. For a hand that is followed they run inwards."""
    for k in range(3 if much > 0.65 else 1):
        t = age - 0.16 * k
        if t < 0 or t > 1.3:
            continue
        r = 0.02 + 0.17 * t ** 0.8 if not inwards else 0.21 - 0.15 * t
        fade = much * (1 - t / 1.3) ** 1.6 / (1 + 0.7 * k) * min(1.0, 8 * t + 0.6)
        f.ring(at, r, 0.0016 + 0.0010 * t, (0.62, 0.95, 0.90), 0.75 * fade, add=True, start=0.0)


def _leaves(rng) -> list[tuple]:
    """Leaves of water lilies in the corners: dark, with a lit rim on the side of the moon."""
    out = []
    for x, y, r in ((0.06, 0.95, 0.105), (0.215, 1.015, 0.075), (0.02, 0.765, 0.055), (1.735, 0.945, 0.090),
                    (1.60, 1.03, 0.065), (0.05, 0.04, 0.070), (0.175, -0.015, 0.050)):
        turn, n = rng.uniform(0, 2 * math.pi), 40
        a = turn + np.linspace(0.16, 2 * math.pi - 0.16, n)
        wave = r * (1 + 0.02 * np.sin(7 * a + turn))
        rim = np.stack([np.cos(a), np.sin(a)], 1)
        xy = np.concatenate([[(x, y)], (x, y) + rim * 0.93 * wave[:, None], (x, y) + rim * wave[:, None]])
        lit = np.clip(rim @ np.array(MOON), 0, 1)[:, None]
        vein = 0.8 + 0.2 * np.cos(9 * (a - turn))[:, None]
        rgb = np.concatenate([[(0.010, 0.030, 0.024)], (0.006, 0.022, 0.018) * vein + lit * (0.010, 0.030, 0.024),
                              (0.010, 0.032, 0.028) + lit ** 2 * (0.16, 0.30, 0.26)])
        k = np.arange(1, n)
        tri = np.concatenate([np.stack([0 * k, k, k + 1], 1), np.stack([k, k + n, k + 1], 1),
                              np.stack([k + 1, k + n, k + n + 1], 1)])
        out.append((xy.astype(F), np.concatenate([rgb, np.ones((len(rgb), 1))], 1).astype(F), tri))
    return out


RIPPLES = """
uniform float t; uniform float much;
vec3 shade(vec2 p) {
    float a = sin(17.0 * p.x + 2.2 * sin(9.0 * p.y + 0.50 * t) + 0.60 * t);
    float b = sin(19.0 * p.y + 2.2 * sin(8.0 * p.x - 0.40 * t) - 0.50 * t);
    float c = sin(15.0 * (p.x + p.y) + 2.0 * sin(9.0 * (p.x - p.y) + 0.30 * t));
    float line = pow(1.0 - abs(a + b + c) / 3.0, 12.0);
    vec2 d = (p - vec2(1.25, 0.30)) / vec2(0.85, 0.60);
    return vec3(0.006, 0.030, 0.030) * line * much * (0.25 + exp(-dot(d, d)));
}"""


def _ripples(width: int, height: int, t: float, much: float) -> np.ndarray:
    """RIPPLES for the processor."""
    x, y = grid(max(width // 3, 16), max(height // 3, 9))
    a = np.sin(17 * x + F(2.2) * np.sin(9 * y + F(0.5 * t)) + F(0.6 * t))
    b = np.sin(19 * y + F(2.2) * np.sin(8 * x - F(0.4 * t)) - F(0.5 * t))
    c = np.sin(15 * (x + y) + 2 * np.sin(9 * (x - y) + F(0.3 * t)))
    line = (1 - np.abs(a + b + c) / 3) ** 12
    line *= F(0.25) + np.exp(-((x - F(1.25)) / F(0.85)) ** 2 - ((y - F(0.30)) / F(0.60)) ** 2)
    return line[:, :, None] * np.float32([0.006, 0.030, 0.030]) * F(much)


def _pond(w: int, h: int) -> np.ndarray:
    """Deep green water: lighter where the moon comes in, soft ground with stones, dark at the rims."""
    x, y = grid(w, h)
    rng = np.random.default_rng(11)
    ground = np.zeros_like(x)
    for k in range(1, 7):
        a, b, turn = *rng.uniform(0, 2 * math.pi, 2), rng.uniform(0, math.pi)
        u, v = x * math.cos(turn) + y * math.sin(turn), y * math.cos(turn) - x * math.sin(turn)
        ground += np.sin(2.1 * k * u + a + 0.8 * np.sin(1.7 * k * v + b)) * np.sin(2.6 * k * v + b) / k
    ground = np.clip(0.5 + 0.30 * ground, 0, 1)
    moon = np.exp(-((x - 1.30) / 0.80) ** 2 - ((y - 0.30) / 0.55) ** 2)
    rim = 1 - 0.75 * np.clip(((x / ASPECT - 0.5) ** 2 * 1.2 + (y - 0.5) ** 2) * 2.4, 0, 1)
    deep = np.stack([0.0010 + 0.0022 * ground, 0.0070 + 0.0100 * ground, 0.0100 + 0.0110 * ground], 2)
    halo = np.exp(-np.hypot(x - MOON_AT[0], y - MOON_AT[1]) / 0.10)[:, :, None] * np.float32([0.030, 0.048, 0.046])
    out = deep + (moon * (0.55 + 0.45 * ground))[:, :, None] * np.float32([0.004, 0.034, 0.036]) + halo
    n = 260                                                   # stones on the ground
    for sx, sy, r, g in zip(rng.random(n) * ASPECT, rng.random(n), 0.006 + 0.022 * rng.random(n) ** 3, rng.random(n)):
        x0, x1 = (int(np.clip(v * w / ASPECT, 0, w)) for v in (sx - 2 * r, sx + 2 * r))
        y0, y1 = (int(np.clip(v * h, 0, h)) for v in (sy - 2 * r, sy + 2 * r))
        if x0 < x1 and y0 < y1:
            dx, dy = (x[y0:y1, x0:x1] - F(sx)) / F(r), (y[y0:y1, x0:x1] - F(sy)) / F(r)
            lit = np.clip(1.15 - np.hypot(dx, 1.25 * dy), 0, 1) * (1 + 0.5 * (dx * MOON[0] + dy * MOON[1]))
            out[y0:y1, x0:x1] *= (1 + (0.9 * g - 0.35) * np.clip(1.6 * lit, 0, 1))[:, :, None]
    return (out * rim[:, :, None]).astype(F)


def warm(seed: int) -> None:
    """Before the wall is lit: what is computed once."""
    _gathered(seed)
