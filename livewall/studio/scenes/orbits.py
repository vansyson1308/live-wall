"""4 · "Vườn quỹ đạo": small planets round one star, let go by a hand. Agent-owned (system side).

What is taught (`fly`, `fate`, `conic`): one star that stands still and pulls with a = GM / r^2, and planets so light that
they pull nothing, not even each other. `fly` is velocity Verlet with SUB equal parts of a step: symplectic, so the energy
swings a little and does not drift. A planet that comes closer than HIT to the middle of the star has hit it and is gone;
closer than that nothing is claimed. The speed of a circle, sqrt(GM / r), and the speed that is enough to leave, sqrt(2)
times as much, come from the same GM as every step, every arrow, every mark and the answer.

The Solar System view (`PLANETS`) has the documented mean distances from the Sun (semi-major axis, 10^6 km) and times of one
turn (sidereal orbit period, days) of NASA's Planetary Fact Sheets (NSSDCA). Distances are to scale with each other. Sizes
are not to scale, time runs faster (one year is `YEAR` seconds), orbits are drawn as circles, and all planets begin on one line:
it is a race, not where the planets are today. How long a turn takes on the wall is not put in: it comes out of `fly`.

What is art, and never in a number, an arrow or an answer: the dust (each grain goes round with the true speed of its circle,
but a hand can push it and it swings back), the rays of the star, the petals behind a planet (their borders are true equal
times), the shadow, how long a line stays, and that a planet nobody looks at any more fades away.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from livewall.studio.contract import ASPECT, Controls, Option, Question
from livewall.studio.inputs.script import Move, Script
from livewall.studio.paint import CORAL, F, IVORY, MIST, NIGHT, TURQUOISE, Backdrop, Frame, grid
from livewall.studio.scenes.base import DT, Action, Scene

STAR = (ASPECT / 2, 0.515)
GM = 0.040                       # canvas units^3 / s^2
HIT = 0.050                      # canvas units from the middle of the star: a planet that comes so close is gone
SUB = 4                          # equal parts of one step
GAIN = 2.0                       # 1/s: a pull over 0.1 of the picture's height gives 0.2 canvas units per second
FAST = 1.1                       # canvas units per second: no pull gives more
FAR = 2.6                        # further out than this a planet is no longer followed
ROOM = 6                         # planets at once that hands have let go
BEAT = 0.25                      # seconds between two petal borders
DUST = 4200
GAPS = ((0.150, 0.013), (0.232, 0.026), (0.385, 0.018), (0.56, 0.032))       # distance and half width
FACTORS = (1.2, 1.5, 0.7)        # times the speed of the circle, in the order in which the lesson offers them
PRESETS = {"g": (1.0, "Đã phóng với tốc độ của vòng tròn"), "f": (1.2, "Đã phóng nhanh gấp 1,2 lần: hình bầu dục"),
           "x": (1.5, "Đã phóng nhanh gấp 1,5 lần: đủ để thoát")}
CIRCLE, ELLIPSE, ESCAPE, FALL = "circle", "ellipse", "escape", "fall"

PLANETS = (("Sao Thủy", 57.909, 87.969, 0.38, (0.80, 0.70, 0.60)), ("Sao Kim", 108.210, 224.701, 0.95, (1.00, 0.80, 0.50)),
           ("Trái Đất", 149.598, 365.256, 1.00, (0.30, 0.68, 0.95)), ("Sao Hỏa", 227.956, 686.980, 0.53, (1.00, 0.42, 0.26)))
AU = 0.235                       # canvas units: how far the Earth is from the star
YEAR = 2 * math.pi * math.sqrt(AU ** 3 / GM)                 # seconds on the wall

GOLD, SEA, ROSE = (1.0, 0.72, 0.34), (0.20, 0.86, 0.82), (1.0, 0.42, 0.32)
QUIET = ((0.55, 0.42, 0.26), (0.26, 0.40, 0.52), (0.46, 0.38, 0.46))         # the planets of the garden
SHOWN = 0.62 / GAIN              # canvas units an arrow of the lesson is long for each unit of speed


# ------------------------------------------------ the model
def fly(x: float, y: float, vx: float, vy: float, seconds: float = DT, parts: int = SUB) -> tuple:
    """The same planet a little later. Places are measured from the star."""
    h = seconds / parts
    k = -GM / max(x * x + y * y, HIT * HIT / 4) ** 1.5
    for _ in range(parts):
        vx, vy = vx + h / 2 * k * x, vy + h / 2 * k * y
        x, y = x + h * vx, y + h * vy
        k = -GM / max(x * x + y * y, HIT * HIT / 4) ** 1.5
        vx, vy = vx + h / 2 * k * x, vy + h / 2 * k * y
    return x, y, vx, vy


def circular(r: float) -> float:
    """The speed, straight across, that keeps a planet at the distance r."""
    return math.sqrt(GM / r)


def elements(x: float, y: float, vx: float, vy: float) -> dict:
    """What place and speed decide for all times: energy and turn (per mass), shape, nearest and furthest distance, period."""
    r = math.hypot(x, y)
    energy, turn = (vx * vx + vy * vy) / 2 - GM / r, x * vy - y * vx
    e = math.sqrt(max(1 + 2 * energy * turn * turn / GM ** 2, 0.0))
    bound = energy < 0
    a = -GM / (2 * energy) if bound else math.inf
    return {"energy": energy, "turn": turn, "e": e, "near": turn * turn / GM / (1 + e),
            "far": a * (1 + e) if bound else math.inf, "period": 2 * math.pi * math.sqrt(a ** 3 / GM) if bound else math.inf}


def fate(x: float, y: float, vx: float, vy: float) -> str:
    """How it goes on: FALL into the star, ESCAPE, CIRCLE or ELLIPSE."""
    o = elements(x, y, vx, vy)
    if o["near"] < HIT and (o["energy"] < 0 or x * vx + y * vy < 0):
        return FALL
    return ESCAPE if o["energy"] >= -1e-12 else CIRCLE if o["e"] < 0.1 else ELLIPSE


def conic(at, k: float, sense: int, n: int = 240) -> np.ndarray:
    """Places from the star of a planet that starts at `at` straight across with k times the speed of the circle."""
    r, q = math.hypot(*at), k * k
    end = math.pi if q < 2 else math.acos(-1 / (q - 1)) - 1e-3
    a = np.linspace(-end, end, n) if q < 2 else np.linspace(0, end, n)
    far = r * q / (1 + (q - 1) * np.cos(a))
    a = math.atan2(at[1], at[0]) + sense * a
    return np.stack([far * np.cos(a), far * np.sin(a)], 1)[far < FAR]


class Planet:
    """One planet and the way it has taken. `way`: (x, y, seconds since the start), closer together where it turns."""

    def __init__(self, at, v, rgb, size: float = 0.0135, beat: float = BEAT, name: str = "", stays: bool = False):
        self.s = (*at, *v)
        self.rgb, self.size, self.beat, self.name, self.stays = rgb, size, max(round(beat / DT), 1), name, stays
        self.steps, self.turned, self.end, self.over = 0, 0.0, None, 0.0
        self.way = deque([(*at, 0.0)], 420)
        self.marks = [tuple(at)]                              # places at equal times, for the first turn
        self.about = elements(*self.s)
        self._heading = math.atan2(v[1], v[0])

    @property
    def t(self) -> float:
        return self.steps * DT

    def step(self) -> None:
        if self.end:                                          # hit, far or done: only its light goes on, and out
            self.over += DT
            return
        x, y, *_ = self.s
        self.s = X, Y, vx, vy = fly(*self.s)
        self.steps += 1
        self.turned += math.atan2(x * Y - y * X, x * X + y * Y)
        r = math.hypot(X, Y)
        heading, last = math.atan2(vy, vx), self.way[-1]
        mark = self.steps % self.beat == 0
        bend = abs((heading - self._heading + math.pi) % (2 * math.pi) - math.pi)
        if mark or bend > 0.075 or math.hypot(X - last[0], Y - last[1]) > 0.03:
            self.way.append((X, Y, self.t))
            self._heading = heading
        if mark and abs(self.turned) < 2 * math.pi - 1e-3 and len(self.marks) < 64:
            self.marks.append((X, Y))
        self.end = "hit" if r < HIT else "far" if r > FAR else None

    def taken(self) -> np.ndarray:
        """(n, 3): the way up to now."""
        return np.array([*self.way, (*self.s[:2], self.t)], F)

    def place(self, part: float = 1.0) -> tuple[float, float]:
        x, y, vx, vy = self.s
        back = 0.0 if self.end else (1 - part) * DT
        return STAR[0] + x - vx * back, STAR[1] + y - vy * back


class Aim:
    """A planet that a pinch has put down and that is not on its way yet."""

    def __init__(self, hand):
        self.hand, self.at, self.pull, self.age = hand, _outside(hand), (0.0, 0.0), 0.0

    @property
    def v(self) -> tuple[float, float]:
        k = GAIN * min(1.0, FAST / max(GAIN * math.hypot(*self.pull), 1e-9))
        return self.pull[0] * k, self.pull[1] * k


class Ring:
    """What an open hand shows: the circle at its distance, and a light that goes round there as a planet would."""

    def __init__(self, at):
        self.at, self.age, self.angle, self.shine = at, 0.0, math.atan2(at[1], at[0]), 0.0

    @property
    def r(self) -> float:
        return max(math.hypot(*self.at), HIT)


# ------------------------------------------------ the scene
class Orbits(Scene):
    key, title, invite = "orbits", "Vườn quỹ đạo", "Chụm tay, kéo rồi thả để phóng hành tinh"
    actions = (Action("g", "Phóng gần tròn"), Action("f", "Phóng nhanh hơn"), Action("x", "Phóng cho thoát"),
               Action("v", "Cùng chỗ cũ, đổi tốc độ", (1,)), Action("n", "Hệ Mặt Trời"))
    pages = 4

    def reset(self) -> None:
        rng = np.random.default_rng([self.seed, 4])
        self.time, self.quiet = 0.0, 9.0
        self.aims: dict[int, Aim] = {}
        self.rings: dict[int, Ring] = {}
        self.flares: list = []                                # (place, age) of planets that hit the star
        self.last = None                                      # the last launch: place, v, sense
        self.seen = None                                      # where the last hand was
        self.solar, self.count = False, 0
        self.k = 0                                            # which of FACTORS is offered now
        self.lesson = None
        self.planets = self._garden(rng)
        for _ in range(round(7 / DT)):                        # the garden is there before anybody comes
            for p in self.planets:
                p.step()
        self._sow(rng)
        self.rays = np.stack([rng.uniform(0, 2 * math.pi, 220), rng.random(220) ** 2.5, rng.uniform(0, 2 * math.pi, 220),
                              rng.uniform(0.3, 0.9, 220)], 1)
        self.set_amount(self.amount)

    @staticmethod
    def _garden(rng) -> list[Planet]:
        """Three quiet ones: a circle, an ellipse and a long one like a comet's."""
        out = []
        for near, e, lies, rgb, size in ((0.150, 0.03, 0.6, QUIET[0], 0.0100), (0.215, 0.24, -0.5, QUIET[1], 0.0135),
                                         (0.170, 0.66, 0.20, QUIET[2], 0.0090)):
            a = lies + rng.uniform(-0.12, 0.12)
            v = circular(near) * math.sqrt(1 + e)
            out.append(Planet((near * math.cos(a), near * math.sin(a)), (v * math.sin(a), -v * math.cos(a)), rgb, size,
                              stays=True))
        return out

    def _sow(self, rng) -> None:
        """Fine dust that lies as the rings of the backdrop do."""
        far, dense = _rings()
        many = np.cumsum(dense ** 1.5 * (far + 0.10))
        r = np.interp(rng.random(DUST), many / many[-1], far)
        self.dust_r = r.astype(F)
        self.dust_a = (rng.random(DUST) * 2 * math.pi).astype(F)
        self.dust_w = (-np.sqrt(GM / r ** 3)).astype(F)       # the true speed of each circle
        self.dust_m = rng.random(DUST).astype(F)
        self.dust_d, self.dust_v = np.zeros((DUST, 2), F), np.zeros((DUST, 2), F)
        self.dust_lit = np.zeros(DUST, F)

    def set_amount(self, amount: float) -> None:
        super().set_amount(amount)
        self._n = max(int(DUST * amount), 500)

    # ------------------------------------------------ explore
    def step(self, c: Controls) -> None:
        self.time += DT
        self.quiet = 0.0 if c.hands else self.quiet + DT
        self._hands(c)
        for p in self.planets:
            p.step()
            if p.end == "hit" and p.over == 0:
                self.flares = [*self.flares[-3:], [p.s[:2], 0.0]]
                p.over = DT
            if not p.stays and not p.end and self.quiet > 25 and p.t > 25:
                p.end = "done"                                # nobody is there any more: the garden gets quiet again
        self.planets = [p for p in self.planets if p.over < 1.2]
        for f in self.flares:
            f[1] += DT
        self.flares = [f for f in self.flares if f[1] < 1.5]
        self._dust_step(c)

    def _hands(self, c: Controls) -> None:
        for id in [*c.lost, *c.began, *c.broken, *(self.aims.keys() - {h.id for h in c.hands})]:
            self.aims.pop(id, None)                           # a hand that is out of sight has not let go: nothing flies
        for h in c.hands:
            at = h.point[0] - STAR[0], h.point[1] - STAR[1]
            self.seen = at
            if h.id in c.pressed:
                self.aims[h.id] = Aim(at)
            aim = self.aims.get(h.id)
            if aim:
                aim.age += DT
                if h.pinch:
                    aim.pull = at[0] - aim.hand[0], at[1] - aim.hand[1]
                if h.id in c.released:
                    self.launch(aim.at, aim.v)
                    del self.aims[h.id]
            ring = self.rings.get(h.id)
            if ring is None or h.id in c.began:
                ring = self.rings[h.id] = Ring(at)
            ring.at = at
            ring.age += DT
            ring.angle -= math.sqrt(GM / ring.r ** 3) * DT
            ring.shine += ((0.0 if aim else 1.0) - ring.shine) * (1 - math.exp(-DT / 0.10))
        now = {h.id for h in c.hands}
        for id, ring in list(self.rings.items()):
            if id not in now:
                ring.shine -= DT / 0.5
                if ring.shine <= 0:
                    del self.rings[id]

    def launch(self, at, v) -> None:
        """at: from the star. The oldest one makes room."""
        p = Planet(at, v, (SEA, ROSE, GOLD)[self.count % 3])
        self.count += 1
        flying = [q for q in self.planets if not q.stays and not q.end]
        if len(flying) >= ROOM:
            flying[0].end = "done"
        self.planets.append(p)
        self.last = {"at": tuple(at), "v": tuple(v), "sense": 1 if p.about["turn"] >= 0 else -1}

    def _spot(self) -> tuple[tuple[float, float], int]:
        """Where an action launches: at the hand if it is in the middle of the picture, else where the last one was."""
        sense = self.last["sense"] if self.last else -1
        if self.seen and self.rings and 1.6 * HIT < math.hypot(*self.seen) < 0.45:
            return self.seen, sense
        return (self.last["at"] if self.last else (-0.22, 0.0)), sense

    def across(self, at, k: float, sense: int) -> tuple[float, float]:
        """The velocity straight across, k times that of the circle at this distance. sense: 1 is clockwise on the wall."""
        r = math.hypot(*at)
        v = k * circular(r) * sense / r
        return -at[1] * v, at[0] * v

    def act(self, key: str) -> str | None:
        w = self.lesson
        if w and key == "v" and w["page"] == 1:
            i = FACTORS.index(w["other"]) if w["other"] in FACTORS else 0
            w["other"] = next(k for k in (FACTORS[i + 1:] + FACTORS)[:3] if abs(k - w["k"]) > 0.11)
            return f"Tốc độ phóng bằng {_vi(w['other'])} lần tốc độ của vòng tròn"
        if w:
            return "Đang trong bài học: bấm E để đi tiếp"
        if key == "n":
            return self._solar_view()
        if key == "v":
            at, sense = (self.last["at"], self.last["sense"]) if self.last else self._spot()
            factor = FACTORS[self.k]
            self.k = (self.k + 1) % len(FACTORS)
            self.launch(at, self.across(at, factor, sense))
            return f"Cùng chỗ cũ, tốc độ bằng {_vi(factor)} lần tốc độ của vòng tròn"
        if key not in PRESETS:
            return None
        at, sense = self._spot()
        self.launch(at, self.across(at, PRESETS[key][0], sense))
        return PRESETS[key][1]

    def _solar_view(self) -> str:
        self.solar = not self.solar
        for p in self.planets:
            p.end = p.end or "done"
        self.since = self.time
        if not self.solar:
            self.planets += self._garden(np.random.default_rng([self.seed, 4]))
            return "Vườn quỹ đạo"
        for name, far, _, big, rgb in PLANETS:
            r = AU * far / PLANETS[2][1]
            self.planets.append(Planet((r, 0.0), self.across((r, 0.0), 1.0, -1), rgb, 0.017 * big ** 0.6, YEAR / 12, name,
                                       stays=True))
        return f"Hệ Mặt Trời: 1 năm là {_vi(YEAR)} giây, kích thước không theo tỉ lệ, không phải vị trí hôm nay"

    def _dust_step(self, c: Controls) -> None:
        n = self._n
        self.dust_a[:n] += self.dust_w[:n] * F(DT)
        d, v = self.dust_d[:n], self.dust_v[:n]
        v += (d * F(-9.0) - v * F(3.2)) * F(DT)
        lit = self.dust_lit[:n]
        lit *= F(math.exp(-DT / 0.5))
        for h in (h for h in c.hands if h.seen):
            at = self._dust(n) - (np.float32(h.point) - np.float32(STAR))
            r2 = (at * at).sum(1)
            near = np.exp(-r2 / F(0.075 ** 2))
            quick = min(math.hypot(*h.v), 1.6)
            v += (np.float32(h.v) * F(5.0 * min(1.0, 1.6 / max(quick, 1e-6))) + at * F(16.0)) * (near * F(DT))[:, None]
            np.maximum(lit, near * F(min(0.55 + quick, 1.0)), out=lit)
        d += v * F(DT)

    def _dust(self, n: int) -> np.ndarray:
        a, r = self.dust_a[:n], self.dust_r[:n]
        return np.stack([r * np.cos(a), r * np.sin(a)], 1) + self.dust_d[:n]

    # ------------------------------------------------ the lesson
    def ask(self) -> Question:
        """The place and the sense of the last launch, or the place of the hand, or of a planet that is there. It is moved
        along its own ray until all that will be compared fits on the wall, and the snapshot says so."""
        self.aims.clear()
        sense = self.last["sense"] if self.last else -1
        if self.solar:
            source, at = "Trái Đất", next(p for p in self.planets if p.name == "Trái Đất").s[:2]
        elif self.last:
            source, at = "launch", self.last["at"]
        elif self.seen:
            source, at = "hand", _outside(self.seen)
        else:
            source, at = "garden", next(p for p in self.planets if not p.end).s[:2]
        r = math.hypot(*at)
        fits = [(k, far) for far in np.clip(r, 0.13, 0.25) * np.linspace(1, 0.6, 9) for k in (1.25, 1.2, 1.15, 1.1)
                if far >= 0.13 and _fits(conic((at[0] / r * far, at[1] / r * far), k, sense))]
        small, far = fits[0] if fits else (1.1, 0.13)
        place = at[0] / r * far, at[1] / r * far
        k = FACTORS[self.k] if self.k else small
        self.lesson = w = {"place": place, "sense": sense, "k": k, "small": small, "from": source, "moved": abs(far - r) > 1e-6,
                           "speed": circular(far), "page": None, "other": 1.5 if k != 1.5 else small, "planets": []}
        kinds = [fate(*place, *self.across(place, q, sense)) for q in (1.0, k)]
        w["fate"] = kinds[1]
        options = (Option("Vẫn vòng tròn", (0, 0), "circle"), Option("Thành bầu dục", (0, 0), "square"),
                   Option("Bay đi mãi" if kinds[1] != FALL else "Rơi vào ngôi sao", (0, 0), "triangle"))
        more = f"nhanh gấp {_vi(k)}" if k > 1 else f"với tốc độ chỉ bằng {_vi(k)}"
        because = {ELLIPSE: "Khác tốc độ ở cùng một chỗ thì khác quỹ đạo: ở đây là hình bầu dục.",
                   ESCAPE: "Tốc độ này đủ để rời khỏi ngôi sao mãi mãi.",
                   FALL: "Tốc độ này quá nhỏ: hành tinh rơi vào ngôi sao."}.get(kinds[1], "")
        right = {ELLIPSE: 1, CIRCLE: 0}.get(kinds[1], 2)
        return Question(f"Cùng một vị trí, phóng {more} lần thì quỹ đạo đổi thế nào?", options, right, None, because,
                        {q: v for q, v in w.items() if q != "planets"}, "",
                        "dời chỗ phóng cho vừa hình" if w["moved"] else "" if source == "launch" else "chọn sẵn chỗ phóng")

    def explain(self, page: int) -> str:
        w = self.lesson
        w.update(page=page, t=0.0, rest=0.0, first=None)
        k = w["other"] if page == 1 else w["k"]
        if page == 2 and w["fate"] != ELLIPSE:
            k = w["small"]
        w["now"] = k
        if page == 3:
            w["try"], w["wanted"], w["still"], w["planets"] = k, k, 0.0, []
            return "Đưa tay kéo mũi tên: nhanh bao nhiêu thì vừa đủ thoát?"
        v = self.across(w["place"], k, w["sense"])
        about, kind = elements(*w["place"], *v), fate(*w["place"], *v)
        beat = (2 * math.pi * math.sqrt(math.hypot(*w["place"]) ** 3 / GM)) / 8 if page < 2 else about["period"] / 14
        w["planets"] = [Planet(w["place"], v, _ink(k), 0.0155, beat)]
        if page < 2:
            w["planets"].insert(0, Planet(w["place"], self.across(w["place"], 1.0, w["sense"]), MIST, 0.0125, beat))
        if page == 0:
            if kind == ELLIPSE and k > 1:
                far = about["far"] / math.hypot(*w["place"])
                return f"Quỹ đạo thành hình bầu dục: vươn ra xa gấp {_vi(far)} lần rồi quay về."
            return {ELLIPSE: "Quỹ đạo thành hình bầu dục: rơi lại gần ngôi sao rồi vòng trở ra.",
                    ESCAPE: "Đủ nhanh để thoát: hành tinh bay đi mãi, không quay về.",
                    FALL: "Quá chậm: hành tinh rơi vào ngôi sao."}[kind]
        if page == 1:
            return "Chỉ đổi một điều: tốc độ lúc phóng. Vị trí và hướng vẫn như cũ."
        w["hops"] = hops = self._hops(w["place"], v, beat)
        return f"Trong cùng thời gian, ở gần ngôi sao hành tinh đi xa gấp {_vi(hops.max() / hops.min())} lần."

    @staticmethod
    def _hops(at, v, beat: float) -> np.ndarray:
        """How far a planet goes in each of the equal times of its first turn."""
        s, way, n = (*at, *v), [], max(round(beat / DT), 1)
        for _ in range(14):
            far = 0.0
            for _ in range(n):
                new = fly(*s)
                far += math.hypot(new[0] - s[0], new[1] - s[1])
                s = new
            way.append(far)
        return np.array(way)

    def explain_step(self, c: Controls) -> None:
        w = self.lesson
        w["t"] += DT
        if w["page"] == 3:
            self._try(c)
        if w["t"] < 0.9 and w["page"] < 3:                    # first the arrows, then the flight
            return
        if w["rest"] > 0:
            w["rest"] -= DT
            return
        for p in w["planets"]:
            p.step()
        if w["page"] == 2:
            p = w["planets"][0]
            if p.steps % p.beat == 0 and len(p.marks) < 14:
                w["rest"] = 0.22                              # a stop after each of the equal times, for the eye
            if w["first"] is None and p.steps >= 14 * p.beat and abs(p.turned) >= 2 * math.pi:
                w["first"] = p.taken()                        # a planet forgets its way after some turns, and a class talks longer

    def _try(self, c: Controls) -> None:
        """The hand is the tip of the arrow. When it rests, a planet goes with that speed."""
        w = self.lesson
        if c.hands:
            h, r = c.hands[0], math.hypot(*w["place"])
            tx, ty = -w["place"][1] / r * w["sense"], w["place"][0] / r * w["sense"]
            along = (h.point[0] - STAR[0] - w["place"][0]) * tx + (h.point[1] - STAR[1] - w["place"][1]) * ty
            w["wanted"] = min(max(along * GAIN / w["speed"], 0.0), 1.8)
        w["try"] += (w["wanted"] - w["try"]) * (1 - math.exp(-DT / 0.09))
        if w["planets"] and abs(w["now"] - w["try"]) > 0.03:
            w["planets"] = []
        w["still"] = w["still"] + DT if abs(w["wanted"] - w["try"]) < 0.004 else 0.0
        if not w["planets"] and w["still"] > 0.35:
            w["now"] = w["try"]
            w["planets"] = [Planet(w["place"], self.across(w["place"], w["now"], w["sense"]), _ink(w["now"]), 0.0155)]

    def resume(self) -> None:
        self.lesson = None
        self.aims.clear()

    # ------------------------------------------------ the picture
    def draw(self, f: Frame, part: float = 1.0) -> None:
        dim = 0.30 if self.lesson else 1.0                    # frozen, the class still sees what it has made
        f.art.append(Backdrop("orbits", _sky, 1.0 if not self.lesson else 0.55))
        self._draw_dust(f, dim)
        self._draw_ways(f, dim)
        if not self.lesson:
            for ring in self.rings.values():
                self._draw_ring(f, ring)
        _shadows(f, [(p.place(part), dim * _left(p)) for p in self.planets])
        self._draw_star(f)
        for at, age in self.flares:
            place = STAR[0] + at[0], STAR[1] + at[1]
            f.glow(place, 0.035 + 0.05 * age, tuple(c * 1.4 * math.exp(-4 * age) for c in GOLD))
            f.ring(STAR, 0.045 + 0.22 * age, 0.0022, GOLD, 0.7 * math.exp(-3.2 * age), add=True)
        _globes(f, [(p.place(part), p.size, p.rgb, dim * _left(p)) for p in self.planets])
        if not self.lesson:
            for aim in self.aims.values():
                self._draw_aim(f, aim)
            if self.solar:
                self._draw_solar(f, part)

    def _draw_dust(self, f: Frame, dim: float) -> None:
        n = self._n
        at = self._dust(n)
        m, lit, r = self.dust_m[:n], self.dust_lit[:n], self.dust_r[:n]
        fill = min((DUST / n) ** 0.5, 2.0)
        light = (0.09 + 0.40 * m ** 10) * (F(0.16) / (r + F(0.10))) * fill * dim
        light *= F(0.35 if self.calm else 1.0)                 # it has the true speed: less of it is seen, not a slower one
        warm = np.clip(1.15 - 2.2 * r, 0, 1)[:, None]
        rgb = np.float32([1.0, 0.62, 0.30]) * warm + np.float32([0.42, 0.62, 0.95]) * (1 - warm)
        rgb = (rgb * light[:, None] + np.float32([1.0, 0.84, 0.56]) * (lit * F(0.62 * dim))[:, None]) * F(1.7)
        f.dots(at + np.float32(STAR), (0.0009 + 0.0008 * m ** 10 + 0.0014 * lit) * F(fill ** 0.5), rgb)

    def _draw_ways(self, f: Frame, dim: float) -> None:
        ways, r, rgba = [], [], []
        for p in self.planets:
            way = p.taken()
            stay = min(0.93 * p.about["period"], 11.0)
            alpha = np.clip(1 - (p.t - way[:, 2]) / stay, 0, 1) * F(_left(p) * dim)
            if not p.stays:
                self._petals(f, p, way, alpha)
            ways.append(way[:, :2])
            r.append(0.0007 + 0.0010 * alpha)
            rgba.append(np.concatenate([np.broadcast_to(np.float32(p.rgb), (len(way), 3)),
                                        (0.52 if p.stays else 0.72) * (alpha ** 1.3)[:, None]], 1))
        first = np.cumsum([0] + [len(w) for w in ways[:-1]])
        f.lines(np.concatenate(ways) + np.float32(STAR), np.concatenate(r), np.concatenate(rgba), first, add=True)

    @staticmethod
    def _petals(f: Frame, p: Planet, way: np.ndarray, alpha: np.ndarray) -> None:
        """The areas between star and planet, one petal for each BEAT of time: long and narrow, or short and wide."""
        a, b, beat = way[:-1], way[1:], p.beat * DT
        which = np.floor(a[:, 2] / beat + 1e-4)
        x = np.stack([a[:, 2] / beat - which, b[:, 2] / beat - which], 1).clip(0, 1)
        shine = (0.20 + 0.80 * x ** 2) * np.stack([alpha[:-1], alpha[1:]], 1) ** 1.6
        n, cuts = len(a), (0.16, 0.62, 1.0)
        xy, rgba = np.empty((n, 2, 3, 2), F), np.empty((n, 2, 3, 4), F)
        rgba[..., :3] = p.rgb
        for i, (cut, much) in enumerate(zip(cuts, (0.0, 0.055, 0.21))):
            xy[:, 0, i], xy[:, 1, i] = a[:, :2] * cut, b[:, :2] * cut
            rgba[:, :, i, 3] = shine * much
        i = np.arange(n)[:, None] * 6
        tri = np.concatenate([i + k for k in ((0, 1, 3), (1, 4, 3), (1, 2, 4), (2, 5, 4))])
        f.mesh(xy.reshape(-1, 2) + np.float32(STAR), rgba.reshape(-1, 4), tri, add=True)

    def _draw_ring(self, f: Frame, ring: Ring) -> None:
        """It grows out of the hand to both sides until it is a whole circle."""
        shine = max(ring.shine, 0.0)
        if shine <= 0:
            return
        grown = min(0.10 + ring.age / 0.55, 1.0)
        r, start = ring.r, math.atan2(ring.at[1], ring.at[0])
        a = np.linspace(-math.pi, math.pi, 121) * grown
        far = np.abs(a) / math.pi
        xy = np.stack([STAR[0] + r * np.cos(start + a), STAR[1] + r * np.sin(start + a)], 1)
        f.line(xy, 0.0014, (*IVORY,), (0.62 - 0.40 * far) * shine, add=True)
        at = STAR[0] + ring.at[0], STAR[1] + ring.at[1]
        f.line([STAR, at], 0.0007, IVORY, np.float32([0.0, 0.30 * shine]), add=True)
        tail = np.linspace(0, 0.9, 24)                        # the light that goes round as a planet at this distance would
        run = np.stack([STAR[0] + r * np.cos(ring.angle + tail), STAR[1] + r * np.sin(ring.angle + tail)], 1)
        f.line(run, 0.0030 * (1 - tail), SEA, 0.9 * shine * (1 - tail / 0.9) ** 1.5, add=True)
        f.glow(run[0], 0.0075, tuple(1.3 * shine * c for c in (0.6, 1.0, 0.95)))
        f.glow(at, 0.040, tuple(0.35 * shine * c for c in GOLD))
        _globes(f, [(at, 0.0145, (0.95, 0.90, 0.80), shine)])

    def _draw_aim(self, f: Frame, aim: Aim) -> None:
        at = STAR[0] + aim.at[0], STAR[1] + aim.at[1]
        r = math.hypot(*aim.at)
        come = min(aim.age / 0.2, 1.0)
        turn = math.atan2(aim.at[1], aim.at[0])               # an arrow to one of these two arcs makes a circle
        for side in (turn + math.pi / 2, turn - math.pi / 2):
            f.ring(at, circular(r) / GAIN, 0.0015, IVORY, 0.55 * come, add=True, part=0.11, start=side - 0.11 * math.pi)
        f.glow(at, 0.045, tuple(0.4 * c for c in GOLD))
        _globes(f, [(at, 0.0165, IVORY, 1.0)])
        v = np.array(aim.v) / GAIN
        far = math.hypot(*v)
        if far > 0.028:
            u = v / far
            f.arrow(np.array(at) + u * 0.024, np.array(at) + v, 0.0034, IVORY, 0.95)

    def _draw_star(self, f: Frame) -> None:
        """A disc as big as HIT, brighter in the middle, in a crown of fine threads that breathe."""
        breath = 0 if self.calm else 1
        a, long, phase, w = self.rays.T
        far = 0.064 + 0.115 * long * (1 + 0.25 * breath * np.sin(w * self.time + phase))
        turn = a + 0.02 * breath * np.sin(0.3 * self.time + phase)
        bow = 0.10 * np.sin(phase * 3)                        # none of them is quite straight
        xy = np.stack([np.stack([np.cos(turn + bow * q * q), np.sin(turn + bow * q * q)], 1)
                       * (0.042 + (far - 0.042) * q)[:, None] for q in (0.0, 0.3, 0.65, 1.0)], 1).reshape(-1, 2) + STAR
        n = len(a)
        rgba = np.tile(np.float32([[1, 0.62, 0.28, 0.22], [1, 0.56, 0.24, 0.13], [1, 0.50, 0.20, 0.05], [1, 0.40, 0.20, 0]]),
                       (n, 1))
        f.lines(xy, np.tile(np.float32([0.0011, 0.0009, 0.0006, 0.0004]), n), rgba, np.arange(n) * 4, add=True)
        f.glow(STAR, 0.30, (0.040, 0.019, 0.008))
        f.glow(STAR, 0.105, (0.20, 0.095, 0.036))
        ring = np.arange(48) * 2 * math.pi / 48
        out = np.stack([np.cos(ring), np.sin(ring)], 1)
        xy = np.concatenate([[STAR], STAR + out * 0.030, STAR + out * 0.044, STAR + out * HIT])
        rgba = np.repeat(np.float32([[2.6, 2.0, 1.25, 1], [2.3, 1.60, 0.85, 1], [1.7, 0.95, 0.38, 1], [1.2, 0.50, 0.14, 0]]),
                         (1, 48, 48, 48), 0)
        f.mesh(xy, rgba, _STAR_TRI)

    def _draw_solar(self, f: Frame, part: float) -> None:
        come = min((self.time - self.since) / 0.8, 1.0)
        here = [p for p in self.planets if p.name]
        for p in here[1:]:
            x, y = p.place(part)
            dx, dy = x - STAR[0], y - STAR[1]
            r = math.hypot(dx, dy)
            far = 0.030 + p.size
            f.text(p.name, (x + dx / r * far, y + dy / r * far + 0.013), 0.026, IVORY, come,
                   "start" if dx > 0.35 * r else "end" if dx < -0.35 * r else "middle")
        taken = [(0.035, 0.045, 0.50, 0.260), (ASPECT - 0.395, 0.055, 0.360, 0.270)]
        for table in taken:                                   # planets and their names pass under the tables
            f.plate(table, NIGHT, 0.72 * come, corner=0.02)
        f.text("Hệ Mặt Trời", (0.06, 0.092), 0.034, IVORY, come, "start")
        for i, words in enumerate(("Khoảng cách: đúng tỉ lệ", "Kích thước: phóng to", f"Thời gian: 1 năm = {_vi(YEAR)} giây",
                                   "Không phải vị trí hôm nay")):
            f.text(words, (0.06, 0.148 + 0.045 * i), 0.026, MIST, come, "start")
        f.text("Số vòng đã đi", (ASPECT - 0.06, 0.092), 0.026, MIST, come, "end")
        for i, p in enumerate(here):
            y = 0.148 + 0.052 * i
            f.text(p.name, (ASPECT - 0.335, y), 0.026, IVORY, come, "start")
            f.text(_vi(abs(p.turned) / (2 * math.pi)), (ASPECT - 0.06, y), 0.026, IVORY, come, "end")
        _globes(f, [((ASPECT - 0.365, 0.135 + 0.052 * i), p.size, p.rgb, come) for i, p in enumerate(here)], toward=(-1.0, 0.0),
                halo=False)
        for h in self.rings.values():                         # the same law at the distance of the hand
            if h.shine > 0.1 and h.r > 1.2 * HIT:
                x, y = STAR[0] + h.at[0], STAR[1] + h.at[1]
                box = _free(min(max(x, 0.2), ASPECT - 0.2) - 0.168, y + (0.028 if y < 0.8 else -0.074), 0.336, 0.047, taken)
                taken.append(box)
                f.plate(box, NIGHT, 0.80 * h.shine * come, corner=0.012)
                f.text(f"1 vòng: {_vi((h.r / AU) ** 1.5)} năm", (box[0] + 0.168, box[1] + 0.034), 0.028, IVORY, h.shine * come)

    # ------------------------------------------------ the lesson's picture
    def draw_question(self, f: Frame) -> None:
        w = self.lesson
        self._path(f, 1.0, MIST, 0.85)
        self._launch_arrows(f, w["k"], 1.0)
        _globes(f, [(_on(w["place"]), 0.0155, IVORY, 1.0)], over=True)

    def _path(self, f: Frame, k: float, rgb, alpha: float, r: float = 0.0016) -> None:
        w = self.lesson
        way = conic(w["place"], k, w["sense"])
        far = np.hypot(*way.T)
        if k < 1 and far.min() < HIT:                         # only from the place to the star: there it ends
            way, far = way[len(way) // 2:], far[len(way) // 2:]
            way = way[:np.argmax(far < HIT) + 1]
        f.line(way + STAR, r, rgb, alpha, over=True)

    def _launch_arrows(self, f: Frame, k: float, grow: float) -> None:
        """The speed of the circle and the other one, from the same place in the same direction, in one scale."""
        w = self.lesson
        at, u = np.array(_on(w["place"])), np.array(self.across(w["place"], 1.0, w["sense"]))
        one = math.hypot(*u) * SHOWN
        u = u / math.hypot(*u)
        out = np.array(w["place"]) / math.hypot(*w["place"])
        for q, rgb, side in ((1.0, MIST, -0.013), (k, _ink(k), 0.013)):
            a = at + out * side + u * 0.022
            f.arrow(a, a + u * max(one * q * grow, 0.002), 0.0042, rgb)
        if w["page"] == 3:                                    # there it stands in the sentence below
            return
        tip = at + out * 0.048 + u * one * k * grow * 0.72
        f.text(f"×{_vi(k)}", (tip[0], tip[1] + 0.016), 0.032, _ink(k), align="start" if out[0] > 0.5 else "end" if out[0] < -0.5
               else "middle")

    def draw_page(self, f: Frame, page: int, seconds: float) -> None:
        w = self.lesson
        if page == 3:
            return self._draw_try(f)
        self._path(f, 1.0, MIST, 0.55 if page < 2 else 0.25, 0.0012)
        if page == 1:
            self._path(f, w["k"], _ink(w["k"]), 0.40, 0.0012)
        if page == 2:
            self._draw_hops(f)
        for p in w["planets"]:
            if page < 2:
                f.line(p.taken()[:, :2] + np.float32(STAR), 0.0026, p.rgb, 0.95, over=True)
            for m in p.marks[1:]:
                f.shape("circle" if p.rgb is MIST else _mark(w["now"]), _on(m), 0.0080, p.rgb)
        if page < 2:
            self._launch_arrows(f, w["now"], _ease(seconds / 0.7))
        if page == 1 and seconds > 1.5:
            self._outcome(f, w["now"], 1)
        for p in w["planets"]:
            if p.end == "hit":
                f.ring(STAR, 0.055 + 0.03 * min(p.over, 1.0), 0.0030, p.rgb, over=True)
        _globes(f, [(p.place(), p.size, p.rgb, 1.0) for p in w["planets"] if not p.end], over=True)

    def _draw_hops(self, f: Frame) -> None:
        """Equal times as areas: every second one filled, and the longest and the shortest way named."""
        w = self.lesson
        p = w["planets"][0]
        way = p.taken() if w["first"] is None else w["first"]                  # only the first turn is compared
        way = way[way[:, 2] <= 14 * p.beat * DT + 1e-6]
        beat = p.beat * DT
        which = np.floor(way[:, 2] / beat + 1e-4)
        hops = w["hops"]                                      # the first one of those that are as good as equal
        best = {int(np.argmax(hops > 0.98 * hops.max())): "nhanh", int(np.argmax(hops < 1.02 * hops.min())): "chậm"}
        for i in range(int(which[-1]) + 1):
            piece = way[(way[:, 2] >= i * beat - 1e-6) & (way[:, 2] <= (i + 1) * beat + 1e-6), :2]
            if len(piece) < 2:
                continue
            strong = i in best
            n = len(piece)
            xy = np.concatenate([piece * (0.06 / np.hypot(*piece.T))[:, None], piece]) + np.float32(STAR)
            rgba = np.empty((2 * n, 4), F)
            rgba[:], rgba[:n, 3] = (*SEA, 0.36 if strong else 0.17 if i % 2 else 0.06), 0.01
            k = np.arange(n - 1)[:, None]
            f.mesh(xy, rgba, np.concatenate([k + (0, n, 1), k + (1, n, n + 1)]), add=True)
            f.line(piece + np.float32(STAR), 0.0052 if strong else 0.0022, IVORY if strong else p.rgb, over=True)
            if strong and which[-1] > i:
                at = piece[n // 2] * (1 + 0.052 / max(np.hypot(*piece[n // 2]), 0.05))
                f.text(best[i], (STAR[0] + at[0], STAR[1] + at[1] + 0.015), 0.030, IVORY,
                       align="start" if at[0] > 0.05 else "end" if at[0] < -0.05 else "middle")

    def _draw_try(self, f: Frame) -> None:
        w = self.lesson
        k = w["try"]
        self._path(f, 1.0, MIST, 0.45, 0.0012)
        self._path(f, max(k, 0.05), _ink(k), 0.85, 0.0024)
        _globes(f, [(p.place(), p.size, p.rgb, 1.0) for p in w["planets"] if not p.end], over=True)
        self._launch_arrows(f, k, 1.0)
        _globes(f, [(_on(w["place"]), 0.0125, IVORY, 1.0)], over=True)
        self._outcome(f, k, 2)

    def _outcome(self, f: Frame, k: float, digits: int) -> None:
        """What becomes of a planet with this speed, in words. It follows the arrow, so it is not in the sentence above."""
        w = self.lesson
        start = *w["place"], *self.across(w["place"], max(k, 1e-6), w["sense"])
        kind = fate(*start)
        back = "bầu dục, còn quay về" if elements(*start)["far"] < FAR else "bầu dục, lâu mới về"
        word = {CIRCLE: "gần tròn", ELLIPSE: back, ESCAPE: "thoát, không quay về",
                FALL: "rơi vào ngôi sao"}[kind]
        f.plate((ASPECT / 2 - 0.42, 0.818, 0.84, 0.094), NIGHT, 0.82, corner=0.03)
        f.shape(_mark(k) if kind != CIRCLE else "circle", (ASPECT / 2 - 0.36, 0.865), 0.0135, _ink(k))
        f.text(f"×{_vi(k, digits)}: {word}", (ASPECT / 2 - 0.31, 0.882), 0.034, IVORY, align="start")

    # ------------------------------------------------ for the tour and the tests
    @staticmethod
    def rehearsal() -> Script:
        x, y = STAR[0] - 0.205, STAR[1]
        come = Move(1.2, 5.2, ((x - 0.24, y - 0.10), (x - 0.10, y - 0.04), (x, y), (x, y), (x, y + 0.11), (x, y + 0.226),
                               (x, y + 0.226), (x - 0.01, y + 0.215)), ((2.6, 4.7),))
        return Script([come], [(8.6, "next"), (10.6, "choose:0"), (11.6, "next"), (16.4, "next")], 20.0)

    def facts(self) -> dict:
        flying = [p for p in self.planets if not p.end]
        w = self.lesson or {}
        return {"planets": len(flying), "launched": self.count, "aims": len(self.aims),
                "energy": [elements(*p.s)["energy"] for p in flying], "start energy": [p.about["energy"] for p in flying],
                "distance": [math.hypot(*p.s[:2]) for p in flying],
                "lesson distance": [math.hypot(*p.s[:2]) for p in w.get("planets", ())],
                "dust pushed": float(np.abs(self.dust_d[:self._n]).max())}


SCENE = Orbits


# ------------------------------------------------ small things
def _vi(x: float, digits: int = 1) -> str:
    """A number as it is written in Vietnam. A factor such as 1,25 keeps its second place."""
    if digits == 1 and abs(x * 100 - round(x * 100)) < 1e-6 and round(x * 100) % 10:
        digits = 2
    return f"{x:.{digits}f}".replace(".", ",")


def _free(x: float, y: float, w: float, h: float, taken) -> tuple[float, float, float, float]:
    """A plate as near above or under its place as the ones that are there already let it."""
    near = [q for q in taken if q[0] < x + w and x < q[0] + q[2]]
    places = [y] + [v for q in near for v in (q[1] + q[3] + 0.008, q[1] - h - 0.008)]
    free = [v for v in places if 0.03 <= v <= 0.97 - h and not any(q[1] < v + h and v < q[1] + q[3] for q in near)]
    return x, min(free, key=lambda v: abs(v - y), default=y), w, h


def _ink(k: float) -> tuple:
    return CORAL if k * k >= 2 else TURQUOISE if k > 1.0 else IVORY


def _mark(k: float) -> str:
    return "triangle" if k * k >= 2 else "square" if k > 1.0 else "diamond"


def _on(at) -> tuple[float, float]:
    return STAR[0] + at[0], STAR[1] + at[1]


def _outside(at) -> tuple[float, float]:
    """The nearest place a planet can start from: outside the star."""
    r, least = math.hypot(*at), 1.8 * HIT
    if r >= least:
        return tuple(at)
    return (at[0] / r * least, at[1] / r * least) if r > 1e-9 else (least, 0.0)


def _fits(way: np.ndarray) -> bool:
    lo, hi = way.min(0) + STAR, way.max(0) + STAR
    return bool(lo[0] > 0.05 and hi[0] < ASPECT - 0.05 and lo[1] > 0.17 and hi[1] < 0.87)


def _left(p: Planet) -> float:
    """How much of its light a planet still has."""
    return min(p.t / 0.15 + 0.35, 1.0) if not p.end else 0.0 if p.end == "hit" else max(1 - p.over / 0.8, 0.0)


def _ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


_R, _A = np.meshgrid((0.45, 0.82, 1.0), np.arange(18) * 2 * math.pi / 18, indexing="ij")
_BALL = np.concatenate([[[0.0, 0.0]], np.stack([_R * np.cos(_A), _R * np.sin(_A)], 2).reshape(-1, 2)])
_UP = np.sqrt(np.maximum(1 - (_BALL ** 2).sum(1), 0))


def _discs(n: int, rings: int) -> np.ndarray:
    """Triangles of a round area: its middle, then `rings` circles of n corners each."""
    i = np.arange(n)
    j = (i + 1) % n
    parts = [np.stack([0 * i, 1 + i, 1 + j], 1)]
    for k in range(0, n * (rings - 1), n):
        parts += [np.stack([1 + k + i, 1 + n + k + i, 1 + k + j], 1), np.stack([1 + k + j, 1 + n + k + i, 1 + n + k + j], 1)]
    return np.concatenate(parts)


_BALL_TRI, _STAR_TRI = _discs(18, 3), _discs(48, 3)


def _globes(f: Frame, balls, over: bool = False, toward=None, halo: bool = True) -> None:
    """Small balls (place, radius, colour, how visible) with their day side to the star, or in the direction `toward`."""
    balls = [b for b in balls if b[3] > 0]
    if not balls:
        return
    xy, rgba, tri = [], [], []
    for i, (at, r, rgb, shine) in enumerate(balls):
        dx, dy = toward or (STAR[0] - at[0], STAR[1] - at[1])
        d = math.hypot(dx, dy) or 1.0
        day = np.clip((_BALL @ (dx / d, dy / d)) * 0.90 + _UP * 0.42, 0, 1)[:, None]
        c = np.float32(rgb) * (0.30 + 0.75 * day if over else 0.05 + 1.35 * day)
        xy.append(np.array(at) + _BALL * r)
        rgba.append(np.concatenate([c, np.full((len(c), 1), shine)], 1))
        tri.append(_BALL_TRI + i * len(_BALL))
    if halo and not over:
        f.dots([b[0] for b in balls], np.float32([2.1 * b[1] for b in balls]),
               np.float32([[0.16 * b[3] * c for c in b[2]] for b in balls]))
    f.mesh(np.concatenate(xy), np.concatenate(rgba), np.concatenate(tri), over)


def _shadows(f: Frame, planets) -> None:
    """The night that each planet (place, how visible) throws behind it, through the dust."""
    xy, rgba = [], []
    for at, much in planets:
        u = np.array(at) - STAR
        far = math.hypot(*u)
        if far > 1e-6 and much > 0:
            u /= far
            side, long = np.array([-u[1], u[0]]) * 0.011, u * min(0.30, 0.10 + 0.4 * far)
            xy += [at + side, at - side, at - side * 1.9 + long, at + side * 1.9 + long]
            rgba += [(0.0, 0.0, 0.004, 0.62 * much)] * 2 + [(0.0, 0.0, 0.004, 0.0)] * 2
    if xy:
        i = np.arange(0, len(xy), 4)[:, None]
        f.mesh(xy, np.float32(rgba), np.concatenate([i + (0, 1, 2), i + (0, 2, 3)]))


def _rings() -> tuple[np.ndarray, np.ndarray]:
    """How dense the dust lies at each distance from the star: grooves, and gaps where the garden's planets go."""
    r, rng = np.linspace(0, 1.1, 420), np.random.default_rng(43)
    fine = np.convolve(rng.random(424) ** 2.2, [0.2, 0.6, 1.0, 0.6, 0.2], "valid") / 2.6
    slow = np.interp(r, np.linspace(0, 1.1, 24), rng.random(24) * 0.7 + 0.3)
    dense = fine * slow * (r > 0.085) * np.exp(-r / 0.40)
    for gap, wide in GAPS:
        dense *= 1 - 0.92 * np.exp(-((r - gap) / wide) ** 4)
    return r, dense


def _sky(w: int, h: int) -> np.ndarray:
    """Nearly black. Round the star lie fine rings of dust with gaps, like grooves; far out a faint band and few stars."""
    x, y = grid(w, h)
    rng = np.random.default_rng(41)
    r, turn = np.sqrt((x - STAR[0]) ** 2 + (y - STAR[1]) ** 2), np.arctan2(y - STAR[1], x - STAR[0])
    dense = np.interp(r, *_rings()) * (0.72 + 0.28 * np.sin(turn + 1.1 + 3 * r) + 0.10 * np.sin(3 * turn - 9 * r))
    near = np.exp(-r / 0.13)
    along, across = x * 0.86 + y * 0.51, y * 0.86 - x * 0.51
    band = np.zeros_like(x)
    for k in range(1, 5):
        a, b = rng.uniform(0, 2 * math.pi, 2)
        band += np.sin(3.1 * k * along + a + 1.5 * np.sin(2 * k * across + b)) / k
    lane = np.exp(-((across - 0.06 + 0.05 * np.sin(2.2 * along)) / 0.17) ** 2) * np.clip(0.5 + 0.3 * band, 0, 1.2)
    warm = np.exp(-r / 0.26)
    base = np.stack([0.0012 + 0.0030 * lane + 0.026 * near + dense * (0.016 + 0.150 * warm),
                     0.0016 + 0.0040 * lane + 0.011 * near + dense * (0.030 + 0.052 * warm),
                     0.0062 + 0.0115 * lane + 0.004 * near + dense * (0.060 - 0.030 * warm)], 2)
    base *= (1 - 0.55 * np.clip(((x / ASPECT - 0.5) ** 2 + (y - 0.5) ** 2) * 2.4, 0, 1))[:, :, None]
    n = 420
    px, py = (rng.random(n) * w).astype(int), (rng.random(n) * h).astype(int)
    tint = np.where((rng.random(n) < 0.3)[:, None], np.float32([1.0, 0.80, 0.62]), np.float32([0.78, 0.88, 1.0]))
    base[py, px] += (0.02 + 0.60 * rng.random(n) ** 9)[:, None] * tint
    return base.astype(F)
