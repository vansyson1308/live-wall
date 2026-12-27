"""1 · "Vũ điệu lực hút": two sources of attraction in a sky of small lights. Agent-owned (system side).

What is taught (`pull`, `path`): softened attraction to each source, a = s d / (|d|^2 + EPS^2)^(3/2), d from the sample to
the source, added up. No drag, no limit, nothing else: the arrows, the answer and the released grain of the lesson come from
these two functions and the frozen positions and strengths.

What is shown (`_art_step`): the same force moves the lights, and a second layer makes it a picture. That layer is not
physics and no number of it is shown: stars go back to their place in the sky where the pull is weak, get a turn round a
source instead of a heap in its middle, are carried a little by a fast hand, grow old and begin anew, and have a top speed.
"""
from __future__ import annotations

import math

import numpy as np

from livewall.studio.contract import ASPECT, Controls, Option, Question
from livewall.studio.inputs.script import Move, Script
from livewall.studio.paint import CORAL, F, IVORY, TURQUOISE, Backdrop, Frame, Trails, grid
from livewall.studio.scenes.base import DT, Action, Scene

EPS = 0.075                      # canvas units: how soft a source is
PULL = 0.085                     # strength 1, canvas units^3 / s^2
STARS = 12000
CORE = 0.050                     # radius of the dark middle
LONGEST = 0.30                   # no arrow is drawn longer; one that was cut has two strokes across it
ROOM = np.array([[0.10, 0.22], [ASPECT - 0.10, 0.79]])       # of the two sources of a question: clear of the words
MIDDLE = np.array([[0.33, 0.29], [ASPECT - 0.33, 0.76]])     # of the place between them: room for "tổng = 0" and the flight
MOVED = 0.01                                                  # a source that the question puts further from its hand is told
SETTLE, WAY = 1.5, 0.5           # seconds that the lights still move in a question whose sources are not where they were
FLY, PAUSE = 1.2, 0.9            # seconds until the grain of page 2 comes in, and between two flights
ASIDE = 0.30                     # of the way from the middle to a source: where the grain of the other question lies
LEFT, STAY, RIGHT = 0, 1, 2


def pull(at: np.ndarray, sources) -> np.ndarray:
    """(k, n, 2): what each source (x, y, strength) does to a grain at each of n places."""
    at = np.asarray(at, float).reshape(-1, 2)
    out = np.empty((len(sources), len(at), 2))
    for k, (x, y, s) in enumerate(sources):
        d = (x, y) - at
        out[k] = s * d / ((d * d).sum(1) + EPS * EPS)[:, None] ** 1.5
    return out


def way_through(at, along, sources, reach: float, slow: float = 0.14, dt: float = 1 / 480) -> np.ndarray:
    """Places of a grain that comes from outside, flies through `at`, the middle of two equal sources, and leaves on the
    other side: from `reach` before it to `reach` behind it, where it still has the speed `slow`."""
    def depth(p):                                             # the potential whose slope is `pull`
        return -sum(s / math.sqrt((x - p[0]) ** 2 + (y - p[1]) ** 2 + EPS * EPS) for x, y, s in sources)
    at, along = np.array(at, float), np.array(along, float)
    v = math.sqrt(slow ** 2 + 2 * max(depth(at + along * reach) - depth(at), 0.0))
    out = path(at, v * along, sources, 2 * reach / slow, dt)
    out = out[:max(int(np.argmax((out - at) @ along >= reach)), 2)]
    return np.concatenate([2 * at - out[:0:-1], out])         # the way in is the way out, turned round the middle


def path(at, v, sources, seconds: float, dt: float = 1 / 480) -> np.ndarray:
    """Places of a grain that is let go at `at` with velocity v: velocity Verlet, no drag."""
    x, v = np.array(at, float), np.array(v, float)
    a = pull(x, sources).sum(0)[0]
    out = [x.copy()]
    for _ in range(round(seconds / dt)):
        v += a * dt / 2
        x = x + v * dt
        a = pull(x, sources).sum(0)[0]
        v += a * dt / 2
        out.append(x.copy())
    return np.array(out)


class Source:
    """A hand that pulls. strength follows the pinch smoothly; after the hand is lost only its light fades."""

    def __init__(self, id: int, xy, turn: int):
        self.id, self.xy, self.v, self.turn = id, tuple(xy), (0.0, 0.0), turn
        self.strength, self.age, self.held, self.gone, self.pinned = 1.0, 0.0, True, 0.0, False
        self.seen = True                                      # False: it still shines, but it pulls nothing
        self.begun = tuple(xy)


class Field(Scene):
    key, title, invite = "field", "Vũ điệu lực hút", "Giơ tay để gọi ánh sáng"
    pages = 4
    actions = (Action("v", "Đổi nguồn mạnh gấp đôi", (1,)),)

    # ------------------------------------------------ the sky
    def reset(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.threads = _threads(rng)
        self.home = _constellation(rng, STARS, self.threads)
        self.mass = rng.random(STARS).astype(F)               # 0..1: decides size, colour and how lazily a star answers
        self.phase = (rng.random(STARS) * 2 * math.pi).astype(F)
        self.life = (5 + 9 * rng.random(STARS)).astype(F)
        self.age = (rng.random(STARS) * self.life).astype(F)
        self.x = self.home.copy()
        self.v = np.zeros((STARS, 2), F)
        self.drawn = self.x.copy()                            # where the last picture had them: for the trails
        self.kick = np.zeros(STARS, F)                        # light left over from a ripple
        self.bent = self.threads.copy()
        self.sources: dict[int, Source] = {}
        self.time, self.quiet, self.last = 0.0, 9.0, []
        self.fresh, self.stood = True, 0.0
        self.double, self.trial = RIGHT, 0
        self.lesson, self.move, self.ways = None, 0.0, {}
        self.set_amount(self.amount)

    def set_amount(self, amount: float) -> None:
        super().set_amount(amount)
        self._n = max(int(STARS * amount), 1200)

    @staticmethod
    def changes() -> list[str]:
        """All that a question can say about what is not as the class left it."""
        return [_changed(added, moved, weak) for added in range(3) for moved in range(3 - added) for weak in (False, True)]

    # ------------------------------------------------ explore
    def step(self, c: Controls) -> None:
        self.time += DT
        self._hands(c)
        live = [s for s in self.sources.values() if s.held]
        self.quiet = 0.0 if live else self.quiet + DT
        if live:
            self.last = [s.xy for s in live[:2]]
        elif self.quiet > 8:
            self.last = []
        self._art_step(live)

    def _hands(self, c: Controls) -> None:
        now = {h.id for h in c.hands}
        for s in self.sources.values():                       # first who is gone, so that a new one gets the free turn
            s.held = s.held and s.id in now
        for h in c.hands:
            s = self.sources.get(h.id)
            if s is None or not s.held:
                turns = {o.turn for o in self.sources.values() if o.held}
                s = self.sources[h.id] = Source(h.id, h.xy, -1 if 1 in turns else 1)
            s.xy, s.v, s.pinned, s.seen = h.xy, h.v, h.pinned, h.seen
            s.strength += ((2.2 if h.pinch else 1.0) - s.strength) * (1 - math.exp(-DT / 0.18))
        for s in list(self.sources.values()):
            s.age += DT
            if not s.held:
                s.gone += DT
                if s.gone > 1.6:
                    del self.sources[s.id]

    def _slow(self) -> float:
        return 0.5 if self.calm else 1.0

    def _art_step(self, live: list[Source]) -> None:
        n, dt = self._n, DT * self._slow()                    # calm: the same ways at half the speed
        x, v, home = self.x[:n], self.v[:n], self.home[:n]
        a = np.zeros_like(x)
        lazy, older = 0.65 + 0.7 * self.mass[:n], np.ones(n, F)
        pulls = [s for s in live if s.seen]                   # not one whose hand is not in the picture just now
        for s in pulls:
            d = np.float32(s.xy) - x
            r2 = (d * d).sum(1)
            r = np.sqrt(r2) + F(1e-6)
            reach = np.clip((0.10 + 1.9 * s.age - r) / 0.25, 0, 1)              # it spreads from the hand outwards
            g = F(PULL * s.strength) * reach / (r2 + F(EPS * EPS)) ** F(1.5)
            a += d * g[:, None]
            # a turn round the source at the speed of a circle, in place of a fall into the middle
            speed = np.sqrt(np.maximum(g, 0)) * r
            near = np.exp(-(r / 0.50) ** 2) * reach
            side = np.stack([-d[:, 1], d[:, 0]], 1) / r[:, None] * F(s.turn)
            a += (side * speed[:, None] - v) * (3.2 * near)[:, None]
            older += 3.0 * np.exp(-(r / 0.16) ** 2)                             # and no heap: close by, light is short
            a -= d / r[:, None] * (9.0 * np.clip(1 - r / (1.25 * CORE), 0, 1))[:, None]
            quick = math.hypot(*s.v)
            if quick > 0.05:                                                    # a sweep takes along what is close
                a += (np.float32(s.v) - v) * (min(quick, 1.5) * 9 * np.exp(-(r / 0.10) ** 2))[:, None]
            front = 1.15 * s.age                                                # one soft ripple when the hand comes
            if front < 1.6:
                hit = np.exp(-((r - front) / 0.035) ** 2) * math.exp(-1.6 * s.age)
                a -= d / r[:, None] * (2.4 * hit)[:, None]
                self.kick[:n] = np.maximum(self.kick[:n], hit)
        if len(pulls) == 2:
            self._stream(pulls, x, v, a)
        to = home - x
        far = (to * to).sum(1)
        free = 1 / (1 + ((a * a).sum(1) / 0.12) ** 1.5)                         # where nothing pulls, a star goes home
        near = free * np.exp(-far / 0.10 ** 2)
        swell = 0.004 * math.sin(self.time * 0.8)
        a += (to + swell * (home - (ASPECT / 2, 0.5))) * (2.2 * near)[:, None] - v * (0.10 + 1.1 * free + 1.4 * near)[:, None]
        if not live:                                                            # one that is lost far away fades there
            older += 6.0 * np.clip(self.quiet / 1.5, 0, 1) * (1 - np.exp(-far / 0.05 ** 2))
        v += a * (F(dt) / lazy)[:, None]
        quick = np.sqrt((v * v).sum(1))
        v *= np.minimum(1, F(2.2) / np.maximum(quick, F(1e-6)))[:, None]
        x += v * F(dt)
        self.kick[:n] *= F(math.exp(-dt / 0.35))
        self.age[:n] += F(dt) * older
        old = np.flatnonzero(self.age[:n] > self.life[:n])
        if len(old):                                                            # begins again at its place in the sky
            self.age[old] = 0
            self.x[old] = self.drawn[old] = self.home[old]
            self.v[old] = 0
        self._bend(live)

    def _stream(self, live: list[Source], x, v, a) -> None:
        """One star in twelve threads its way from the first source to the second."""
        p, q = np.float32(live[0].xy), np.float32(live[1].xy)
        long = float(np.hypot(*(q - p)))
        if long < 3 * CORE:
            return
        u = (q - p) / F(long)
        who = np.flatnonzero(self.mass[:len(x)] < 0.085)
        d = x[who] - p
        along = d @ u
        across = d @ np.float32([-u[1], u[0]])
        part = along / long
        bow = 0.020 * np.sin(part * 2 * math.pi + self.time * 1.3) + 0.012 * np.sin(self.phase[who] + 5 * part)
        there = (part > 0.10) & (part < 0.93) & (np.abs(across) < 0.09)
        flow = F(0.42) * u + np.float32([-u[1], u[0]]) * ((bow - across) * 7)[:, None]
        a[who[there]] = (flow[there] - v[who[there]]) * F(9)
        new = who[~there & (self.age[who] > 0.35 * self.life[who])]             # begins again at the first rim
        turn = self.phase[new] * 0.12 - 0.38
        away = (self.mass[new] * 120 + F(self.time) * 0.37) % 1                 # not all on one line: it would show
        out = np.stack([u[0] * np.cos(turn) - u[1] * np.sin(turn), u[1] * np.cos(turn) + u[0] * np.sin(turn)], 1)
        x[new] = self.drawn[new] = p + out * (CORE * 1.4 + 0.30 * long * away)[:, None]
        v[new], self.age[new] = F(0.3) * u, 0.05 * self.phase[new] / 6.3 * self.life[new]

    def _bend(self, live: list[Source]) -> None:
        """The long threads: every knot hangs on its place and leans to the hands."""
        aim = self.threads.copy()
        for s in live:
            d = np.float32(s.xy) - self.threads
            r = np.sqrt((d * d).sum(2)) + F(1e-6)
            reach = np.clip((0.12 + 1.5 * s.age - r) / 0.2, 0, 1)
            lean = np.minimum(0.055 * s.strength * reach / (r + F(0.10)) * np.exp(-(r / 0.55) ** 2), 0.7 * r)
            aim += d / r[:, :, None] * lean[:, :, None]
        self.bent += (aim - self.bent) * F(1 - math.exp(-DT / 0.12))

    def act(self, key: str) -> str | None:
        if key != "v":
            return None
        self.double = LEFT if self.double == RIGHT else RIGHT
        name = self._names()[0 if self.double == LEFT else 1]
        if self.lesson and self.lesson["aside"]:
            return f"Lần hỏi hạt ở chính giữa, nguồn {name} sẽ mạnh gấp đôi"
        return f"Nguồn mạnh gấp đôi: {name}" if self.lesson and self.lesson["page"] == 1 else \
            f"Ở trang 2 của phần giải thích, nguồn {name} sẽ mạnh gấp đôi"

    # ------------------------------------------------ the lesson
    def ask(self) -> Question:
        """Two equal sources where the hands are, or were until a moment ago. A missing one is put opposite. The wall says what
        is not as the class left it. If they are not what the lights have moved by, the lights move by them first (`question_step`).
        In turn the grain rests in the middle, where the two pulls cancel, and nearer to one of them, where they do not."""
        turn = self.seed + self.trial
        aside = 0 if turn % 2 else 1 if turn // 2 % 2 else -1                              # -1: nearer to the first source
        least = 0.64 if aside else 0.45
        places, added = list(self.last), 2 - len(self.last)
        live = [s for s in self.sources.values() if s.held][:2]
        if not places:
            places = [(0.55, 0.5), (ASPECT - 0.55, 0.5)]
        elif len(places) == 1:
            x, y = places[0]
            far = max(abs(ASPECT - 2 * x), 0.7)
            places.append((x + far if x < ASPECT / 2 else x - far, y))
        there = [np.array(p, float) for p in places]
        a, b = (np.clip(p, *ROOM) for p in there)
        middle = (a + b) / 2
        if math.hypot(*(b - a)) < least:                      # so close that nothing can be drawn between them: apart
            u = (b - a) / (math.hypot(*(b - a)) or 1.0) if (a != b).any() else np.array([1.0, 0.0])
            steep = (ROOM[1] - ROOM[0])[1] / least                # one above the other there is less room: then aslant
            if abs(u[1]) > steep:
                u = np.copysign((math.sqrt(1 - steep * steep), steep), u)
            a, b = middle - u * least / 2, middle + u * least / 2
        shift = np.clip(middle, *MIDDLE) - middle
        a, b = a + shift, b + shift
        shift = np.maximum(ROOM[0] - np.minimum(a, b), 0) + np.minimum(ROOM[1] - np.maximum(a, b), 0)
        a, b = a + shift, b + shift                           # both of them clear of the words, however the pair stands
        added = added if live else 2                          # no hand is there now: the program puts both
        gone = [] if live else [math.dist(p, q) > MOVED for p, q in zip((a, b), self.last)]          # where they were: put elsewhere?
        moved = sum(math.dist(p, q) > MOVED for p, q in zip((a, b), there[:2 - added]))
        if moved or len(live) < 2 or any(abs(s.strength - 1) > 0.15 for s in live):
            self._settle(live, there, (a, b))
        a, b = sorted((tuple(a), tuple(b)), key=lambda p: p[0] if abs(a[0] - b[0]) >= abs(a[1] - b[1])
                      else p[1])
        half, middle = math.dist(a, b) / 2, (np.array(a) + b) / 2
        near = (1 - ASIDE) * half
        # one length scale for all arrows of this question: twice the pull at the middle, or the longest one, just has room
        most = float(-pull((near, 0), [(0, 0, PULL)])[0, 0, 0]) if aside else 2 * float(-pull((half, 0), [(0, 0, PULL)])[0, 0, 0])
        room = min(max(near - CORE - 0.03, 0.10), 0.28) if aside else min(max(half - CORE - 0.03, 0.15), 0.28)
        self.lesson = {"a": a, "b": b, "s": (PULL, PULL), "spot": tuple(middle + ASIDE * aside * (np.array(b) - middle)),
                       "aside": aside, "probe": None, "added": added, "page": None, "upright": abs(a[0] - b[0]) < abs(a[1] - b[1]),
                       "t": 0.0, "scale": room / most}
        self.lesson["probe"] = self.lesson["spot"]
        self.trial += 1
        names, probe = self._names(), self.lesson["probe"]
        force = self._sum(probe)
        right = STAY if np.hypot(*force) < 1e-9 else LEFT if force @ (np.array(a) - probe) > 0 else RIGHT
        weak = any(abs(s.strength - 1) > 0.15 for s in live)
        where = f"Lệch về phía {names[max(aside, 0)]}" if aside else "Ở chính giữa"
        return Question(f"Hai nguồn mạnh bằng nhau. {where}, một hạt đang đứng yên sẽ bắt đầu đi về đâu?",
                        (Option(f"Về nguồn {names[0]}", a, "triangle"), Option("Vẫn đứng yên", probe, "circle"),
                         Option(f"Về nguồn {names[1]}", b, "square")), right, None,
                        "Nguồn ở gần kéo mạnh hơn: tổng hai lực hướng về phía nó." if aside else
                        "Hai lực bằng nhau, ngược chiều: chúng triệt tiêu.", dict(self.lesson),
                        (f"Hai nguồn quá gần nhau hoặc quá sát mép: Studio dời {('một', 'hai')[moved - 1]} nguồn vào chỗ thấy rõ" if moved else
                         "Có tay đang chụm mạnh hơn: trong câu hỏi Studio cho hai nguồn mạnh bằng nhau"
                         if weak else "",
                         "Mới có một nguồn: Studio tự đặt nguồn thứ hai" + (", và dời nguồn kia vào chỗ thấy rõ" if moved else
                                                                          " ở phía đối diện"),
                         "Không còn nguồn nào: Studio đặt lại " + _again(gone) if gone else
                         "Không có nguồn nào: Studio tự đặt cả hai nguồn")[added],
                        _changed(added, moved, weak))

    def _settle(self, live: list[Source], there, places) -> None:
        """The two sources of the question take over: from the hands to their places, or new there."""
        self.sources, self.ways, self.move = {}, {}, SETTLE / self._slow()
        for i, to in enumerate(places):
            old = live[i] if i < len(live) else None
            turn = old.turn if old else -next(iter(self.sources.values())).turn if self.sources else 1
            s = self.sources[-1 - i] = Source(-1 - i, there[i] if old else to, turn)
            if old:
                s.strength, s.age, s.begun = old.strength, old.age, old.begun
            self.ways[s.id] = np.array(s.xy), np.array(to)

    def question_step(self) -> None:
        """What is seen stands still only when the lights have moved by the two sources that the question is about."""
        if self.move <= 0:
            return
        self.move -= DT
        self.time += DT
        k = _ease((SETTLE / self._slow() - self.move) / WAY)
        for s in self.sources.values():
            p, q = self.ways[s.id]
            at = p + (q - p) * k
            s.v, s.xy = tuple((at - s.xy) / DT), tuple(at)
            s.strength += (1 - s.strength) * (1 - math.exp(-DT / 0.18))
            s.age += DT
        self._art_step(list(self.sources.values()))

    def _names(self) -> tuple[str, str]:
        return ("bên trên", "bên dưới") if self.lesson and self.lesson["upright"] else ("bên trái", "bên phải")

    def _pair(self):
        (ax, ay), (bx, by), (sa, sb) = self.lesson["a"], self.lesson["b"], self.lesson["s"]
        return (ax, ay, sa), (bx, by, sb)

    def strengths(self):
        """The two sources of the lesson: x, y, how many times the usual strength."""
        return tuple((x, y, s / PULL) for x, y, s in self._pair())

    def _sum(self, at) -> np.ndarray:
        return pull(at, self._pair()).sum(0)[0]

    def explain(self, page: int) -> str:
        w = self.lesson
        middle = tuple((np.array(w["a"]) + w["b"]) / 2)
        w.update(page=page, t=0.0, probe=middle, s=(PULL, PULL), path=np.array([middle]))
        across = np.array([-(w["b"][1] - w["a"][1]), w["b"][0] - w["a"][0]])
        across = across / np.hypot(*across)
        across = across if across[1] < 0 else -across
        text = "Hai lực bằng nhau, ngược chiều: cộng lại bằng 0. Hạt vẫn đứng yên."
        near = self._names()[max(w["aside"], 0)]
        if w["aside"] and page == 0:
            w["probe"] = w["spot"]
            text = f"Nguồn {near} ở gần hơn nên kéo mạnh hơn. Tổng hai lực hướng về đó, hạt bắt đầu đi về đó."
            w["path"] = self._fall(w["spot"])
        elif w["aside"] and page == 1:
            text = "Chỉ đổi một điều: đặt hạt vào chính giữa. Hai lực bằng nhau, ngược chiều: tổng bằng 0."
        elif page == 1:
            w["s"] = (2 * PULL, PULL) if self.double == LEFT else (PULL, 2 * PULL)
            text = f"Chỉ đổi một điều: nguồn {self._names()[0 if self.double == LEFT else 1]} mạnh gấp đôi. Hạt đi về phía đó."
            w["path"] = self._fall(middle)
        elif page == 2:
            room = min(middle[1] - 0.17, 0.95 - middle[1]) / max(abs(across[1]), 0.05)
            w["path"] = way_through(middle, across, self._pair(), min(max(room, 0.10), 0.20))
            text = "Vẫn hai nguồn bằng nhau, nhưng hạt đang bay. Ở giữa lực bằng 0, hạt vẫn không dừng lại."
        elif page == 3:
            text = "Đưa tay dời hạt thử. Ở đâu hai lực triệt tiêu?"
        return text

    def _fall(self, at) -> np.ndarray:
        """The way of a grain that is let go at rest. It ends where it reaches a source."""
        way = path(at, (0.0, 0.0), self._pair(), 2.6)
        there = np.flatnonzero(np.minimum(*(np.hypot(*(way - p).T) for p in (self.lesson["a"], self.lesson["b"]))) < CORE)
        return way[:there[0]] if len(there) else way

    def explain_step(self, c: Controls) -> None:
        self.question_step()                                  # the operator may be quicker
        w = self.lesson
        w["t"] += DT
        if w["page"] == 3 and c.hands and c.hands[0].seen:
            at, k = np.array(w["probe"]), 1 - math.exp(-DT / 0.08)
            w["probe"] = tuple(at + (np.clip(c.hands[0].point, (0.05, 0.16), (ASPECT - 0.05, 0.84)) - at) * k)

    def resume(self) -> None:
        self.lesson, self.move = None, 0.0
        self.stood = 0.0

    # ------------------------------------------------ the picture
    def draw(self, f: Frame, part: float = 1.0) -> None:
        n, dim = self._n, 0.30 if self.lesson else 1.0
        frozen = self.lesson is not None and self.stood == self.time
        elapsed = 0.0 if frozen else self.time - self.stood   # long: the wall was black, and nobody saw the way from there
        f.art.append(Backdrop("field", _night, 1.0 if not self.lesson else 0.6))
        now = self.x[:n] - self.v[:n] * F((1 - part) * DT * self._slow())
        quick = np.sqrt((self.v[:n] ** 2).sum(1))
        t = self.age[:n]
        alive = np.clip(t / 0.8, 0, 1) * np.clip((self.life[:n] - t) / 1.2, 0, 1)
        twinkle = 0.75 + 0.25 * np.sin(self.phase[:n] + F(self.time) * (0.6 + self.mass[:n]))
        heat = np.clip(quick / 0.9, 0, 1)[:, None]
        slow, fast = np.float32([1.0, 0.86, 0.64]), np.float32([0.10, 0.72, 0.80])
        gold = np.float32([1.0, 0.60, 0.24])
        warm = np.where((self.mass[:n] > 0.72)[:, None], gold, slow)
        rgb = warm * (1 - heat) + fast * heat
        # so that a smaller number of lights makes a sky of the same brightness
        fill = min((STARS / n) ** 0.5, 2.2)
        light = alive * (0.13 + 1.1 * self.mass[:n] ** 9 + 0.10 * heat[:, 0] + 1.3 * self.kick[:n]) * twinkle * fill
        if self.calm:                                         # one sees where the light goes, not each point that races by
            light *= 1 - np.clip(quick / 0.35, 0, 0.8)
        jump = (np.abs(now - self.drawn[:n]).max(1) > 0.15) | (elapsed > 0.6)
        a = np.where(jump[:, None], now, self.drawn[:n])
        glow = (0.25 + 0.75 * heat[:, 0]) * alive * np.clip((quick - 0.02) / 0.15, 0, 1) * fill * 0.055
        some = 0 if frozen else n                             # frozen: the light that is there stays, none is added
        f.art.append(Trails("field", a[:some], now[:some], rgb[:some] * glow[:some, None], 0.0011,
                            1.0 if self.calm else 0.55, max(elapsed, 0.0), self.fresh, 0.45 if self.lesson else 1.0))
        if not frozen:
            self.drawn[:n], self.stood, self.fresh = now, self.time, False
        self._draw_threads(f, dim)
        f.dots(now, (0.0009 + 0.0024 * self.mass[:n] ** 9) * F(fill ** 0.5), rgb * (light * dim * 1.9)[:, None])
        for s in self.sources.values() if not self.lesson or self.move > 0 else ():
            self._draw_source(f, s)
        if self.lesson and self.move <= 0:
            for (x, y, s) in self._pair():
                self._rim(f, (x, y), (s / PULL) ** 0.5, 1.0)

    def _draw_threads(self, f: Frame, dim: float) -> None:
        lines, knots, _ = self.bent.shape
        moved = np.sqrt(((self.bent - self.threads) ** 2).sum(2))
        ends = np.sin(np.linspace(0, math.pi, knots, dtype=F)).clip(0) ** 0.7
        alpha = (0.10 + np.clip(moved / 0.06, 0, 1) * 0.55) * ends * dim
        rgba = np.concatenate([np.broadcast_to(np.float32([0.16, 0.62, 0.66]), (lines, knots, 3)), alpha[:, :, None]], 2)
        f.lines(self.bent.reshape(-1, 2), 0.0009 + 0.0010 * np.clip(moved.ravel() / 0.06, 0, 1), rgba.reshape(-1, 4),
                np.arange(lines) * knots, add=True)

    def _draw_source(self, f: Frame, s: Source) -> None:
        shine = min(s.age / 0.25, 1.0) if s.held else max(1 - s.gone / 0.5, 0.0)
        front = 1.15 * s.age
        if front < 1.6:
            f.ring(s.begun, 0.02 + front, 0.0016, (0.5, 1.0, 0.95), (0.15 if self.calm else 0.32) * math.exp(-2.0 * s.age), add=True)
        if shine > 0:
            self._rim(f, s.xy, s.strength ** 0.5, shine)

    def _rim(self, f: Frame, at, size: float, shine: float) -> None:
        r = CORE * (0.72 + 0.28 * size)
        n = 40
        ring = np.linspace(0, 2 * math.pi, n, endpoint=False)
        round_ = np.stack([np.cos(ring), np.sin(ring)], 1)
        xy = np.concatenate([[at], at + round_ * r, at + round_ * r * 1.9])
        rgba = np.zeros((2 * n + 1, 4), F)
        rgba[:, :3], rgba[:n + 1, 3] = (0.002, 0.003, 0.010), 0.86 * shine
        k = np.arange(n)
        j = (k + 1) % n
        tri = np.concatenate([np.stack([0 * k, 1 + k, 1 + j], 1), np.stack([1 + k, 1 + n + k, 1 + j], 1),
                              np.stack([1 + j, 1 + n + k, 1 + n + j], 1)])
        f.mesh(xy, rgba, tri)
        f.ring(at, r, 0.0016, (1.7, 1.45, 1.05), shine, add=True)
        f.ring(at, r * 1.12, 0.0030, (0.5, 0.34, 0.15), 0.35 * shine, add=True)
        f.ring(at, r * 1.24, 0.0045, (0.4, 0.26, 0.10), 0.16 * shine, add=True)

    # ------------------------------------------------ arrows
    def draw_question(self, f: Frame) -> None:
        self._marks(f, 0.5)
        self._centre(f, self.marks(None, 0)["centre"])
        self._grain(f, self.lesson["probe"])

    def _marks(self, f: Frame, alpha: float) -> None:
        a, b = self.lesson["a"], self.lesson["b"]
        p, q = np.array(a), np.array(b)
        u = (q - p) / np.hypot(*(q - p))
        for k in np.arange(CORE * 1.5, np.hypot(*(q - p)) - CORE * 1.5, 0.028):
            f.disc(p + u * k, 0.0018, IVORY, 0.5 * alpha, over=True)

    def _centre(self, f: Frame, at) -> None:
        """A stroke across the line between the sources, half-way: the grain does not lie there."""
        if at is not None:
            (ax, ay), (bx, by) = self.lesson["a"], self.lesson["b"]
            across = np.array([ay - by, bx - ax]) / math.dist((ax, ay), (bx, by)) * 0.030
            f.line([np.array(at) - across, np.array(at) + across], 0.0024, IVORY, 0.85, over=True)
            f.text("giữa", (at[0] + 0.045 * (abs(across[0]) > abs(across[1])), at[1] + 0.066), 0.026, IVORY)

    def _grain(self, f: Frame, at) -> None:
        f.disc(at, 0.0125, (0.02, 0.03, 0.08), 0.9, over=True)
        f.ring(at, 0.0125, 0.0022, IVORY, over=True)
        f.disc(at, 0.0055, IVORY, over=True)

    def arrows(self) -> dict:
        """What the picture shows at the probe, in canvas units per second^2."""
        w = self.lesson
        one, two = pull(w["probe"], self._pair())[:, 0]
        return {"a": tuple(one), "b": tuple(two), "sum": tuple(one + two), "at": tuple(w["probe"])}

    def marks(self, page: int | None, seconds: float) -> dict:
        """What question (page None) and explanation draw over the frozen sky, as places: for `draw_page`, and for a picture
        that another program makes. way: from where to where the grain has moved. a, b, sum: (start, tip) of the arrows,
        cut: those that would be longer than LONGEST. still: there is no sum to draw. grain: None between two flights.
        zero: the middle of the foot of the words "tổng = 0". centre: the middle between the sources, if the grain is not there."""
        w = self.lesson
        out = {"grain": tuple(w["probe"]), "way": None, "a": None, "b": None, "sum": None, "still": False, "cut": (), "zero": None,
               "centre": tuple((np.array(w["a"]) + w["b"]) / 2) if w["aside"] and page in (None, 0) else None}
        if page is None:
            return out
        way = w["path"]
        falls = page == (0 if w["aside"] else 1)
        if falls:
            here = min(int(max(w["t"] - 1.6, 0) * 480), len(way) - 1)
            out |= {"grain": tuple(way[here]), "way": way[:here + 1]}
        elif page == 2:                                       # again and again: one that has flown away has not stopped
            here = int((max(w["t"] - FLY, 0) % (len(way) / 480 + PAUSE)) * 480) if w["t"] > FLY else len(way)
            out |= {"grain": tuple(way[here]) if here < len(way) else None, "way": way[:here + 1] if w["t"] > FLY else way[:1]}
        show, probe = {k: np.array(v) * w["scale"] for k, v in self.arrows().items() if k != "at"}, np.array(w["probe"])
        long = {k: float(np.hypot(*v)) for k, v in show.items()}
        out["cut"] = tuple(k for k, v in long.items() if v > LONGEST)
        same = abs(float(show["a"] @ show["b"])) / max(long["a"] * long["b"], 1e-12)             # on one line: side by side
        for name, off in (("a", 1), ("b", -1)):
            u = show[name] / max(long[name], 1e-9)
            start = probe + u * 0.022 + np.array([-u[1], u[0]]) * 0.020 * off * (same if page == 3 else 1)
            out[name] = tuple(start), tuple(start + u * min(long[name], LONGEST) * _ease(seconds / 0.7))
        if page in (0, 1, 2) and not falls and seconds > 1.0:
            off = np.array((0.180, 0.0) if w["upright"] else (0.0, 0.092))
            if page == 2:                                     # half-way between the arrows and the flight, below them
                u = (np.array(w["b"]) - w["a"]) / math.dist(w["a"], w["b"])
                off = 0.150 * max(((i * u + j * np.array([-u[1], u[0]])) / 2 ** 0.5 for i in (1, -1) for j in (1, -1)),
                                  key=lambda p: round(p[1], 6) + 1e-3 * p[0])
            out["zero"] = float(w["probe"][0] + off[0]), float(w["probe"][1] + off[1] + 0.013)
        if seconds > 0.9:
            total, long = show["sum"], long["sum"]
            far = min(long, LONGEST) * _ease((seconds - 0.9) / 0.5)
            out["still"] = bool(far <= 0.012)
            if not out["still"]:
                out["sum"] = tuple(probe + total / long * 0.022), tuple(probe + total / long * (0.022 + far))
        return out

    def draw_page(self, f: Frame, page: int, seconds: float) -> None:
        w, show = self.lesson, self.marks(page, seconds)
        self._marks(f, 0.8)
        for x, y, s in self.strengths():
            if abs(s - 1) > 1e-9:
                f.text(f"×{s:.0f}", (x, y + 0.013), 0.026, IVORY)
        if show["way"] is not None and len(show["way"]) > 3:
            f.line(show["way"][::6], 0.0022, IVORY, 0.75, over=True)
        if page < 2:
            self._grain(f, w["probe"])
        self._centre(f, show["centre"])
        for name, colour, r in (("a", TURQUOISE, 0.0042), ("b", CORAL, 0.0042), ("sum", IVORY, 0.0072)):
            if show[name]:
                f.arrow(*show[name], r, colour)
                if name in show["cut"]:
                    _strokes(f, *show[name], r, colour)
        if show["still"]:
            f.ring(w["probe"], 0.030 + 0.003 * math.sin(3 * seconds), 0.0026, IVORY, over=True)
        if show["grain"]:
            self._grain(f, show["grain"])
        if show["zero"]:
            f.text("tổng = 0", show["zero"], 0.026)

    @staticmethod
    def rehearsal() -> Script:
        first = ((0.42, 0.72), (0.50, 0.58), (0.66, 0.44), (0.60, 0.55), (0.56, 0.52), (0.56, 0.52), (0.56, 0.52))
        second = ((1.55, 0.70), (1.36, 0.55), (1.22, 0.45), (1.20, 0.50), (1.20, 0.50), (1.20, 0.50))
        return Script([Move(1.2, 9.6, first, ((3.4, 4.4),)), Move(4.8, 9.6, second)],
                      [(9.0, "next"), (11.2, "choose:1"), (12.2, "next"), (15.4, "next")], 20.0)

    def facts(self) -> dict:
        n = self._n
        live = [s for s in self.sources.values() if s.held]
        near = {s.id: int((np.hypot(*(self.x[:n] - s.xy).T) < 0.15).sum()) for s in live}
        return {"stars": n, "sources": {s.id: (s.xy, s.strength) for s in live}, "near": near,
                "speed": float(np.sqrt((self.v[:n] ** 2).sum(1)).mean()) * self._slow(),
                "bent": float(np.abs(self.bent - self.threads).max())}


SCENE = Field


def _changed(added: int, moved: int, weak: bool) -> str:
    """added: sources without a hand. moved, weak: what was done to those of the hands."""
    return ", ".join(filter(None, (["", "thêm một nguồn", "đặt cả hai nguồn"][added],
                                   ["", "dời nguồn kia" if added else "dời một nguồn", "dời hai nguồn"][moved],
                                   "chỉnh hai nguồn mạnh bằng nhau" if weak and added < 2 else "")))


def _again(gone: list[bool]) -> str:
    """The sources that hands have left are put back. gone: for each of them, is it now at another place?"""
    far = "dời một nguồn vào chỗ thấy rõ" if gone in ([True, False], [False, True]) else "dời vào chỗ thấy rõ" if gone[0] else ""
    if len(gone) == 1:
        return f"nguồn cũ, {far}, và thêm một nguồn" if far else "nguồn cũ và thêm một nguồn"
    return f"hai nguồn, {far}" if far else "hai nguồn ở chỗ cũ"


def _ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _strokes(f: Frame, start, tip, r: float, colour) -> None:
    """A gap between two strokes across an arrow, as in a cut axis: in truth it is longer."""
    p, v = np.array(start), np.array(tip) - start
    long = float(np.hypot(*v))
    if long < 0.10:                                           # it is still growing
        return
    u = v / long
    lean = (0.8 * np.array([-u[1], u[0]]) + 0.6 * u) * (r + 0.012)
    a, b = p + u * (long * 0.55 - 0.007), p + u * (long * 0.55 + 0.007)
    f.line([a, b], 1.3 * r, (0.004, 0.006, 0.016), over=True)
    for q in (a, b):
        f.line([q - lean, q + lean], 0.0022, colour, over=True)


def _constellation(rng, n: int, threads: np.ndarray) -> np.ndarray:
    """Places for the stars: most hang on the threads like dew, in knots and gaps, some in loose drifts, few alone."""
    veil = rng.random((n, 2)) * (ASPECT + 0.1, 1.1) - 0.05
    lines, knots, _ = threads.shape
    line = rng.integers(0, lines, n)
    k = rng.random(n) * (knots - 1)
    for i in range(3):                                        # towards the bright places of each thread
        k += 5.0 * np.sin(k / (4.1 + 1.7 * i) + line * 2.4 + i)
    k = np.clip(k, 0, knots - 1.001)
    j = k.astype(int)
    on = threads[line, j] + (threads[line, j + 1] - threads[line, j]) * (k - j)[:, None]
    on += rng.normal(0, 1, (n, 2)) * (0.0035 + 0.022 * rng.random(n) ** 3)[:, None]
    count = 7
    middle = rng.random((count, 2)) * (ASPECT, 1.0)
    turn = rng.normal(-0.45, 0.35, count)
    long, wide = rng.uniform(0.10, 0.28, count), rng.uniform(0.015, 0.045, count)
    of = rng.integers(0, count, n)
    s, q = rng.normal(0, 1, n) * long[of], rng.normal(0, 1, n) * wide[of]
    drift = middle[of] + np.stack([s * np.cos(turn[of]) - q * np.sin(turn[of]) + 0.25 * s ** 2,
                                   s * np.sin(turn[of]) + q * np.cos(turn[of])], 1)
    kind = rng.random(n)[:, None]
    out = np.where(kind < 0.60, on, np.where(kind < 0.80, drift, veil))
    return np.where(((out < -0.08) | (out > (ASPECT + 0.08, 1.08))).any(1)[:, None], veil, out).astype(F)


def _threads(rng) -> np.ndarray:
    """(lines, knots, 2): long quiet curves from side to side."""
    lines, knots = 15, 96
    x = np.linspace(-0.05, ASPECT + 0.05, knots)
    out = np.empty((lines, knots, 2), F)
    for i in range(lines):
        y = (i + 0.5 + rng.uniform(-0.25, 0.25)) / lines
        p, q = rng.uniform(0, 2 * math.pi, 2)
        out[i, :, 0] = x
        out[i, :, 1] = (y + 0.060 * np.sin(1.7 * x + 0.9 + 0.16 * i) + 0.020 * np.sin(3.9 * x + 0.35 * i + 0.4 * p)
                        + 0.006 * np.sin(9 * x + q))
    return out


def _night(w: int, h: int) -> np.ndarray:
    """Indigo, a little lighter where the threads are, with a faint dust of stars that never move."""
    x, y = grid(w, h)
    rng = np.random.default_rng(7)
    cloud = np.zeros_like(x)
    for k in range(1, 5):
        a, b = rng.uniform(0, 2 * math.pi, 2)
        turn = rng.uniform(-0.6, 0.3)
        cloud += np.sin(2.3 * k * (x * math.cos(turn) + y * math.sin(turn)) + a) * np.sin(2.9 * k * (y - 0.3 * x) + b) / k
    cloud = np.clip(0.5 + 0.32 * cloud, 0, 1) ** 2
    edge = 1 - 0.55 * np.clip(((x / ASPECT - 0.5) ** 2 + (y - 0.5) ** 2) * 2.2, 0, 1)
    base = np.stack([0.0030 + 0.0075 * cloud, 0.0042 + 0.0090 * cloud, 0.0165 + 0.0300 * cloud], 2) * edge[:, :, None]
    n = 900
    px, py = (rng.random(n) * w).astype(int), (rng.random(n) * h).astype(int)
    base[py, px] += (0.02 + 0.10 * rng.random(n) ** 5)[:, None] * np.float32([1.0, 0.92, 0.80])
    return base.astype(F)
