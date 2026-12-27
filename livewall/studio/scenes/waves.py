"""2 · "Mặt hồ biết hát": waves on a pond that add up. Agent-owned (system side).

What is taught (`Pond`): a height h with a sign over a still surface, h_tt = c^2 (h_xx + h_yy) - 2 DAMP h_t + what the sources
push, on a grid, leapfrog in time. It is linear, so each hand has a height field of its own and the water is their sum: every
column, answer and probe of the lesson is read from these two fields. A wall holds the surface at h = 0 (a fixed edge: a crest
comes back as a trough; at the wall of a real pool the water is free to go up and down, and a crest comes back as a crest).
DAMP is a choice of the model so that a pond comes to rest; the outer edge of the grid is beyond the picture and swallows
waves, so the pond has no shore.

What is shown (SHADE): the same heights turned into light. Silver lines on the ridges, a floor seen through the bent surface,
leaves that float. How bright a place is says nothing about its height: heights are only in the columns of the lesson.
"""
from __future__ import annotations

import math
from collections import deque
from functools import lru_cache

import numpy as np

from livewall.studio.contract import ASPECT, Controls, Option, Question
from livewall.studio.inputs.script import Move, Script
from livewall.studio.paint import CORAL, F, IVORY, MIST, NIGHT, TURQUOISE, Frame, Shade, grid
from livewall.studio.scenes.base import DT, Action, Scene

SPEED = 0.32                     # of a wave, canvas units per second
PERIOD = 56                      # steps of one swing of a source: 0.47 s
WAVE = SPEED * PERIOD * DT       # length of a wave, 0.149
K = 2 * math.pi / WAVE
DAMP = 0.30                      # 1/s: a free wave has 1/e of its height after 1 / DAMP seconds
COLS, ROWS, EDGE = 288, 162, 26  # cells of the picture, and cells around it that swallow waves
CELL = 1 / ROWS
SPOT = 0.016                     # size of a finger tip in the water
PUSH = 1.9                       # of a source: one wave length away the water swings about 1
WAKE = 1100.0                    # of a finger that moves, for each canvas unit per second
HOLD = 0.55                      # seconds a finger stays in one place before it begins to swing
REACH = 6 * PERIOD               # steps after which a new beat has reached all that the lesson speaks of
TURN = 2 * PERIOD                # steps in which a source comes to a new beat: softly, for a jerk is a wave of its own
GAP, GRAB = 0.15, 0.07           # height of the gap in a wall; how near a pinch takes hold of the wall
NO_WALL, WALL, OPEN = 0, 1, 2
HIGH, FLAT, LOW = 0, 1, 2         # what the water does where the two waves meet
EVEN = 0.15                      # the two waves of a question are told as equal: more than that apart, the water is made anew


def stable(speed: float, dt: float, cell: float) -> bool:
    """The nine point grid below is stable up to speed dt / cell = sqrt(3) / 2."""
    return speed * dt / cell < math.sqrt(0.75)


class Pond:
    """Two height fields, one for each hand, that know nothing of each other. steps: age of the water, and its beat."""

    def __init__(self, steps: int = 0):
        if not stable(SPEED, DT, CELL):
            raise ValueError("the grid is too fine for this wave speed and time step")
        shape = 2, ROWS + 2 * EDGE, COLS + 2 * EDGE
        self.steps, self.now, self.old, self._new = steps, *(np.zeros(shape, F) for _ in range(3))
        self._row, self._a, self._b = np.zeros((2, shape[1], shape[2] - 2), F), *(np.zeros((2, shape[1] - 2, shape[2] - 2), F)
                                                                                  for _ in range(2))
        self.dry = [None, None]                               # cells of each field that a wall holds at 0

    def copy(self) -> "Pond":
        out = Pond(self.steps)
        out.now[:], out.old[:], out.dry = self.now, self.old, list(self.dry)
        return out

    def step(self, pushes=()) -> None:
        """pushes: (field, x, y, amount, kind). "spot" lifts, "ring" lifts the middle and lowers the rim, in sum nothing."""
        s2 = F((SPEED * DT / CELL) ** 2 / 6)
        keep, gain = _edges()
        u, a, b = self.now, self._a, self._b
        across = np.add(u[:, :, :-2], u[:, :, 2:], out=self._row)
        np.add(across[:, :-2], across[:, 2:], out=a)          # the four corners, then the four neighbours, then the middle
        np.multiply(a, s2, out=a)
        np.add(u[:, :-2, 1:-1], u[:, 2:, 1:-1], out=b)
        np.add(b, across[:, 1:-1], out=b)
        np.multiply(b, 4 * s2, out=b)
        np.add(a, b, out=a)
        np.multiply(u[:, 1:-1, 1:-1], 2 - 20 * s2, out=b)
        np.add(a, b, out=a)
        for k, x, y, amount, kind in pushes:
            where, shape = _spot(x, y, kind)
            a[k][where] += shape * F(amount * DT * DT)
        np.multiply(a, gain, out=a)
        np.multiply(self.old[:, 1:-1, 1:-1], keep, out=b)
        np.subtract(a, b, out=self._new[:, 1:-1, 1:-1])
        for k, cells in enumerate(self.dry):
            if cells is not None:
                self._new[k].reshape(-1)[cells] = 0
        self.old, self.now, self._new = self.now, self._new, self.old
        self.steps += 1

    def drop(self, k: int, at, height: float) -> None:
        """A drop falls in: the surface has a hollow with a rim, at rest."""
        where, shape = _spot(*at, "ring")
        for u in (self.now, self.old):
            u[k, 1:-1, 1:-1][where] -= shape * F(height)

    def at(self, xy) -> np.ndarray:
        """The two heights at one place, between the cells."""
        x, y = xy[0] / CELL - 0.5 + EDGE, xy[1] / CELL - 0.5 + EDGE
        i = min(max(int(x), 0), self.now.shape[2] - 2)
        j = min(max(int(y), 0), self.now.shape[1] - 2)
        u, v = x - i, y - j
        q = self.now[:, j:j + 2, i:i + 2].astype(float)
        return (q[:, 0, 0] * (1 - u) + q[:, 0, 1] * u) * (1 - v) + (q[:, 1, 0] * (1 - u) + q[:, 1, 1] * u) * v

    def seen(self, part: float = 1.0, fields=(0, 1)) -> np.ndarray:
        """The water of these fields in the picture and two cells around it, `part` of the way to the last step."""
        inner = list(fields), slice(EDGE - 2, -EDGE + 2), slice(EDGE - 2, -EDGE + 2)
        now = self.now[inner].sum(0)
        return now if part >= 1 else now * F(part) + self.old[inner].sum(0) * F(1 - part)


def swing(steps: int) -> float:
    """The beat that all sources share. Half a period late is the same swing with the other sign."""
    return math.sin(2 * math.pi * (steps % PERIOD) / PERIOD)


@lru_cache(maxsize=1)
def _edges() -> tuple[np.ndarray, np.ndarray]:
    """What is left of the step before, and of the new one: DAMP in the picture, more and more of it outside."""
    def far(n):
        i = np.arange(1, n - 1)
        return np.clip(np.maximum(EDGE - i, i - (n - 1 - EDGE)) / EDGE, 0, 1)
    out = np.hypot(far(COLS + 2 * EDGE)[None], far(ROWS + 2 * EDGE)[:, None]).clip(0, 1)
    g = (DAMP + 22.0 * out ** 2.5) * DT
    return ((1 - g) / (1 + g)).astype(F), (1 / (1 + g)).astype(F)


def _spot(x: float, y: float, kind: str):
    """Cells around a place (of the inner grid) and a soft bump there: "spot" has the volume 1, "ring" the height 1 and none."""
    reach = 4.2 * SPOT / CELL
    cx, cy = x / CELL - 0.5 + EDGE - 1, y / CELL - 0.5 + EDGE - 1
    i0, i1 = max(math.ceil(cx - reach), 0), min(int(cx + reach) + 1, COLS + 2 * EDGE - 2)
    j0, j1 = max(math.ceil(cy - reach), 0), min(int(cy + reach) + 1, ROWS + 2 * EDGE - 2)
    if i0 >= i1 or j0 >= j1:
        return (slice(0, 0), slice(0, 0)), np.zeros((0, 0), F)
    q = CELL * CELL / (2 * SPOT * SPOT)
    dx, dy = (np.arange(i0, i1) - cx) ** 2 * q, (np.arange(j0, j1) - cy)[:, None] ** 2 * q
    shape = np.exp(-dx - dy)
    shape = shape / (2 * math.pi * SPOT ** 2) if kind == "spot" else shape * (1 - dx - dy)
    return (slice(j0, j1), slice(i0, i1)), shape.astype(F)


class Finger:
    """A hand on the water, with a field of its own. It lifts nothing any more once the hand is lost; only its light fades."""

    def __init__(self, id: int, field: int, xy):
        self.id, self.field, self.xy = id, field, np.array(xy, float)
        self.speed = self.still = self.power = self.steady = self.age = self.gone = 0.0
        self.stood = self.xy                                  # where it has been swinging for `steady` seconds, without a wall
                                                              # and in step: so long the water had time to become what the lesson says
        self.drift = np.zeros(2)                              # its speed without the trembling of a hand in the air
        self.held, self.drags, self.seen = True, False, True                                  # not seen: it moves no water


class Waves(Scene):
    key, title, invite = "waves", "Mặt hồ biết hát", "Đưa tay chạm mặt hồ"
    pages = 4
    actions = (Action("n", "Tường: đặt, mở khe, bỏ"), Action("d", "Dời tường"), Action("v", "Nguồn 2 lệch nửa nhịp"))

    # ------------------------------------------------ the pond
    def reset(self) -> None:
        rng = np.random.default_rng([self.seed, 2])
        self.pond = Pond()
        self.drops = np.stack([rng.uniform(0.25, 1.05, 64), rng.uniform(0.28, 0.62, 64), rng.uniform(2.2, 3.6, 64)], 1)
        self.leaves = _leaves(rng)
        self.fingers: dict[int, Finger] = {}
        self.last: dict[int, tuple] = {}                      # field: (place, seconds since a hand was there)
        self.quiet, self.next_drop, self.fallen = 9.0, 0.35, 0
        self.turned, self.beat = False, 1.0                   # is source 2 half a period late? beat 1: in step, -1: late
        self.wall, self.wall_x, self.wall_to, self.gap_y = NO_WALL, 1.10, 1.10, 0.5
        self.lesson, self.trial, self.before = None, 0, None  # questions so far, and what came out of the last one

    # ------------------------------------------------ explore
    def step(self, c: Controls) -> None:
        self._hands(c)
        self._move_wall(c)
        live = [f for f in self.fingers.values() if f.held]
        self.quiet = 0.0 if live else self.quiet + DT
        self.last = {k: (xy, ago + DT) for k, (xy, ago) in self.last.items() if ago < 8}
        if self.quiet > 3:
            self.next_drop -= DT
            if self.next_drop <= 0:                           # a pond that nobody touches: a drop now and then
                x, y, wait = self.drops[self.fallen % len(self.drops)]
                self.pond.drop(0, (x, y), 3.0)
                self.fallen, self.next_drop = self.fallen + 1, wait * (2.5 if self.calm else 1.0)
        self.beat = min(max((-1.0 if self.turned else 1.0), self.beat - 2 / TURN), self.beat + 2 / TURN)
        push = []
        for f in live:
            if not f.seen:
                continue
            push.append((f.field, *f.xy, PUSH * f.power * swing(self.pond.steps) * (self.beat if f.field else 1), "spot"))
            push.append((f.field, *f.xy, -WAKE * min(f.speed, 1.6) * (1 - f.power), "ring"))
        self.pond.step([p for p in push if p[3]])

    def _hands(self, c: Controls) -> None:
        for h in c.hands:
            f = self.fingers.get(h.id)
            if f is None or h.id in c.began or not f.held:
                taken = {o.field for o in self.fingers.values() if o.held and o.id != h.id and c.hand(o.id)}
                f = self.fingers[h.id] = Finger(h.id, 1 if 0 in taken else 0, h.point)
                self.pond.drop(f.field, h.point, 3.0)
            step = (np.array(h.point) - f.xy) * (1 - math.exp(-DT / 0.02))
            f.xy = f.xy + step
            f.speed += (math.hypot(*step) / DT - f.speed) * (1 - math.exp(-DT / 0.03))
            f.drift = f.drift + (step / DT - f.drift) * (1 - math.exp(-DT / 0.12))
            f.still = f.still + DT if math.hypot(*f.drift) < 0.07 else 0.0
            if h.id in c.pressed and self.wall and not h.pinned and abs(h.point[0] - self.wall_x) < GRAB:
                f.drags = True
            f.drags, f.seen = f.drags and h.pinch and h.id not in c.broken, h.seen
            on = (h.pinned or h.pinch or f.still > HOLD) and not f.drags
            f.power += (on - f.power) * (1 - math.exp(-DT / 0.12))
            if f.power < 0.97 or math.dist(f.stood, f.xy) > 0.03 or self.wall or abs(self.beat) != 1:
                f.steady, f.stood = 0.0, f.xy
            f.steady += DT
            self.last[f.field] = tuple(f.xy), 0.0
        now = {h.id for h in c.hands}
        for f in list(self.fingers.values()):
            f.age += DT
            if f.id not in now:
                f.held, f.gone = False, f.gone + DT
                if f.gone > 0.6:
                    del self.fingers[f.id]

    def _move_wall(self, c: Controls) -> None:
        """Less than one cell in a step: water never finds itself on the other side."""
        for f in self.fingers.values():
            if f.drags and f.held:
                self.wall_to = min(max(f.xy[0], 0.15), ASPECT - 0.15)
                self.gap_y += float(np.clip(min(max(f.xy[1], 0.15), 0.85) - self.gap_y, -0.7 * DT, 0.7 * DT))
        self.wall_x += min(max(self.wall_to - self.wall_x, -0.7 * DT), 0.7 * DT)
        cells = _upright(self.wall_x, self.gap_y if self.wall == OPEN else None) if self.wall else None
        self.pond.dry = [cells, cells]

    def act(self, key: str) -> str | None:
        if key == "v":
            w = self.lesson
            if w and w.get("page") != 3:
                return "Đổi nhịp được lúc Khám phá, hoặc ở trang tự dời điểm thử"
            if w:
                w["turned"] = not w["turned"]
            else:
                self.turned = not self.turned
            return "Nguồn 2 chậm nửa nhịp" if (w["turned"] if w else self.turned) else "Hai nguồn cùng nhịp"
        if self.lesson:
            return "Tường dùng được lúc Khám phá"
        if key == "n":
            self.wall = (self.wall + 1) % 3
            return ("Đã bỏ tường", "Đã dựng tường: gợn dội lại", "Tường có khe: gợn lọt qua và xòe ra")[self.wall]
        if key == "d":
            stops = (0.45, 0.67, 0.89, 1.11, 1.33)
            self.wall_to = next((s for s in stops if s > self.wall_to + 0.01), stops[0])
            return "Đang dời tường" if self.wall else "Chưa có tường: bấm N để dựng"
        return None

    # ------------------------------------------------ the lesson
    def asking(self):
        """One place and one moment: at A, as far from one source as from the other, when wave 1 has a crest or a trough there. In
        turn crest meets crest, crest meets an equal trough (source 2 half a beat late), trough meets trough. The sources are
        where the hands are, or were until a moment ago. If they have stood there long enough in the beat that is asked about, the
        water is taken as it is. If not (one hand, a wall, a hand that moved) it is made anew from still water, and the snapshot
        says so."""
        last = [self.last[k][0] for k in sorted(self.last)]
        a, b, moved = _places(last)
        live = [f for f in self.fingers.values() if f.held]
        ready = not moved and not self.wall and len(live) == 2 and min(f.steady for f in live) > REACH * DT
        out = (self.seed - 1 + self.trial) % 3
        out = (out + 1) % 3 if out == self.before else out    # the class has built that itself for the question before
        if ready and self.beat == -1 and self.before != FLAT:
            out = FLAT                                        # what the class has built itself
        late, at = out == FLAT, _probes(a, b)
        pond = heights = None
        if ready and self.beat == (-1 if late else 1):
            pond = self.pond.copy()
            yield from _until(pond, a, b, at[0], out, late)
            heights = pond.at(at[0]).tolist()
            if _comes_out(*heights) != out or abs(abs(heights[1] / heights[0]) - 1) > EVEN:                        # hands that sway
                pond = None
        real = pond is not None
        if not real:
            pond = Pond(begin := self.pond.steps)
            for _ in range(REACH):
                _run(pond, 1, a, b, -1.0 if late else 1.0, begin=begin)
                yield
            yield from _until(pond, a, b, at[0], out, late)
            heights = pond.at(at[0]).tolist()
        self.lesson = {"a": a, "b": b, "probes": at, "pond": pond, "start": pond.copy(), "real": real, "page": None,
                       "turned": late, "late": late, "wall": None}
        w = self.lesson
        w["before"] = [self._heights(p) for p in at]
        went = sum(math.dist((a, b)[sorted(self.last).index(h.field)], h.xy) > 0.01 for h in live)      # sources that a hand holds
        did = [("đặt cả hai nguồn", "đặt lại hai nguồn" if went else "thêm một nguồn",
                ("", "dời một nguồn", "dời hai nguồn")[went])[min(len(live), 2)], "bỏ tường" if self.wall else "", "" if self.beat == (-1 if late else 1) else
               "nguồn 2 chậm nửa nhịp" if late else "hai nguồn cùng nhịp"]
        self.trial, self.before = self.trial + 1, out
        one, two = ("đỉnh (+)" if h > 0 else "đáy (–)" for h in heights)
        second = f"gợn 2 cũng là {two}" if one == two else f"gợn 2 là {two}, cao thấp bằng nhau"
        return Question(f"Đúng lúc này, ở điểm A, gợn 1 là {one}, {second}. Mặt nước ở A sẽ thế nào?",
                        (Option("Cao hơn hẳn", at[0], "triangle"), Option("Gần như phẳng", at[0], "circle"),
                         Option("Trũng sâu hơn", at[0], "square")), _comes_out(*heights), None,
                        "Hai gợn cộng lại, tính cả dấu: cùng dấu thì mạnh thêm, trái dấu thì bớt đi.",
                        {"a": a, "b": b, "probes": at, "heights": w["before"], "real": real, "steps": pond.steps, "late": late},
                        "" if real else "Đã cho hai nguồn đứng yên từ mặt nước phẳng để hỏi",
                        "" if real else ", ".join(filter(None, did)) or "cho gợn lan lại từ mặt nước phẳng")

    def explain(self, page: int) -> str:
        """Page 1 and 2 go on from the frozen moment for REACH steps, a whole number of swings: they end at the same beat."""
        w = self.lesson
        late, (one, two, _) = w["late"], w["before"][0]
        w.update(page=page, pond=w["start"].copy(), turned=late != (page == 1), wall=None, left=0 if page == 0 else REACH,
                 beat=-1.0 if late else 1.0)
        if page == 1:
            if late:
                return "Chỉ đổi một điều: nguồn 2 về cùng nhịp. Giờ A dâng cao, còn B phẳng lặng."
            return f"Chỉ đổi một điều: nguồn 2 chậm nửa nhịp. Giờ A phẳng lặng, còn B {'dâng cao' if one > 0 else 'trũng sâu'}."
        if page == 2:
            w["wall"] = _middle_line(w["a"], w["b"])
            w["pond"] = Pond(w["start"].steps)
            w["pond"].dry = [None, _beyond(*w["wall"])]
            return "Thay nguồn 2 bằng một bức tường giữ yên mặt nước: gợn dội lại y như nguồn 2 chậm nửa nhịp."
        if page == 3:
            w["probe"], w["past"] = np.array(w["probes"][0]), deque(maxlen=PERIOD)
            w["side"] = 1 if w["probe"][0] < ASPECT / 2 else -1
            return self.saying()
        p, q = (round(h / abs(one), 1) for h in (one, two))
        names = ["đỉnh" if h > 0 else "đáy" for h in (one, two)]
        return f"Ở A, {names[0]} cộng {names[1]}: ({_signed(p)}) + ({_signed(q)}) = {_signed(p + q)}. Mặt nước {WORDS[_comes_out(one, two)]}."

    def saying(self) -> str | None:
        """On the last page V puts source 2 half a beat late, and back."""
        w = self.lesson
        if w["page"] == 3:
            return (("Nguồn 2 đang chậm nửa nhịp." if w["turned"] else "Hai nguồn lại cùng nhịp.")
                    + " Đưa tay dời điểm thử: chỗ nào nước luôn phẳng?")
        return None

    def explain_step(self, c: Controls) -> None:
        w = self.lesson
        w["beat"] = min(max((-1.0 if w["turned"] else 1.0), w["beat"] - 2 / TURN), w["beat"] + 2 / TURN)
        if w["page"] == 3:
            if c.hands and c.hands[0].seen:
                aim = np.clip(c.hands[0].point, (0.06, 0.22), (ASPECT - 0.06, 0.84))
                w["probe"] = w["probe"] + (aim - w["probe"]) * (1 - math.exp(-DT / 0.06))
            if abs(w["probe"][0] - ASPECT / 2) > 0.08:        # the columns stay on the other side, and do not flutter
                w["side"] = 1 if w["probe"][0] < ASPECT / 2 else -1
            _run(w["pond"], 1, w["a"], w["b"], w["beat"])
            w["past"].append(self._heights(w["probe"]))
        elif w["left"]:
            w["left"] -= 1
            _run(w["pond"], 1, w["a"], None if w["wall"] else w["b"], w["beat"], w["start"].steps if w["wall"] else None)

    def _heights(self, at) -> tuple[float, float, float]:
        """At one place of the lesson: from source 1, from source 2 (or thrown back by the wall), and the water itself."""
        one, two = self.lesson["pond"].at(at).tolist()
        return (one, two - one, two) if self.lesson["wall"] else (one, two, one + two)

    def resume(self) -> None:
        """The water goes on as the last page left it."""
        w, self.lesson = self.lesson, None
        if w and w["page"] == 3:
            self.pond = w["pond"]
        self.fingers = {}
        self.quiet = 0.0

    # ------------------------------------------------ the picture
    def draw(self, f: Frame, part: float = 1.0) -> None:
        w = self.lesson
        pond = w["pond"] if w else self.pond
        h = pond.seen(part, (1,) if w and w["wall"] else (0, 1)) * F(0.5 if self.calm else 1.0)      # what is seen, not the water
        lamps, glint = LAMPS * np.float32([1, 1, 1, 0.35 if w else 1.0]), 0.6 if self.calm else 1.0
        f.art.append(Shade("waves", SHADE, {"cell": CELL, "k": K, "lamps": lamps, "glint": glint},
                           {"height": h, "ground": _ground()}, lambda wide, high: _shade(h, lamps, glint, wide, high)))
        self._draw_leaves(f, h)
        if w and w["wall"]:
            self._draw_wall(f, *w["wall"], None)
        elif not w and self.wall:
            self._draw_wall(f, np.array([self.wall_x, 0.5]), np.array([1.0, 0.0]), self.gap_y if self.wall == OPEN else None)
        for s in self.fingers.values() if not w else ():
            shine = min(s.age / 0.05, 1.0) if s.held else max(1 - s.gone / 0.5, 0.0)
            f.dots([s.xy] * 2, [0.009, 0.034], np.float32([[1.5, 1.7, 1.6], [0.10, 0.15, 0.14]]) * shine)
            if s.held and (s.power > 0.05 or s.still > 0.1):  # it fills up while the hand holds still, then the source is on
                f.ring(s.xy, 0.024, 0.0014, (0.9, 1.0, 0.96), 0.7 * shine, add=True, part=max(s.power, min(s.still / HOLD, 1)))

    def _draw_leaves(self, f: Frame, h: np.ndarray) -> None:
        """They go up, down and a little to the side with the water, and stay where they are: a wave does not carry them off."""
        p = self.leaves[:max(round(len(self.leaves) * self.amount), 3)]
        i, j = (p[:, 0] / CELL + 1.5).astype(int), (p[:, 1] / CELL + 1.5).astype(int)
        slope = np.stack([h[j, i + 1] - h[j, i - 1], h[j + 1, i] - h[j - 1, i]], 1) / (2 * CELL * K)
        at = p[:, :2] - 0.008 * np.clip(slope, -2, 2)
        t = np.linspace(-1, 1, 9)
        lit = np.clip(0.8 - 0.6 * (slope @ (0.55, 0.83)), 0.2, 2.0)
        k = np.arange(8)
        tri = np.concatenate([np.stack([k, k + 1, k + 9], 1), np.stack([k + 1, k + 10, k + 9], 1)])
        for (x, y), (_, _, size, turn), shine in zip(at, p, lit):
            u, v = np.array([math.cos(turn), math.sin(turn)]) * size, np.array([-math.sin(turn), math.cos(turn)]) * size
            side = (0.22 * (1 - t * t) * (1 - 0.35 * t))[:, None]
            spine = t[:, None] * u + (0.10 * t * t)[:, None] * v
            for s, tone in ((side, 1.0), (-side, 0.5)):
                green = np.array([0.105, 0.110, 0.045]) * tone * shine
                f.mesh(np.concatenate([spine, spine + s * v]) + (x, y), (*green, 0.96), tri)

    def _draw_wall(self, f: Frame, at, normal, gap) -> None:
        """A bar over the cells that hold still. normal: across it."""
        along, half = np.array([-normal[1], normal[0]]), 1.5 * CELL
        pieces = [(-2.2, 2.2)] if gap is None else [(-2.2, gap - GAP / 2 - at[1]), (gap + GAP / 2 - at[1], 2.2)]
        for lo, hi in pieces:
            p, q = at + along * lo, at + along * hi
            f.mesh([p - normal * half, q - normal * half, q + normal * half, p + normal * half],
                   [(0.030, 0.026, 0.020, 1.0)] * 2 + [(0.010, 0.009, 0.008, 1.0)] * 2, [(0, 1, 2), (0, 2, 3)])
            for side, shine in ((-1, 0.55), (1, 0.18)):
                f.line([p + normal * half * side, q + normal * half * side], 0.0010, np.array([0.95, 0.80, 0.58]) * shine)

    # ------------------------------------------------ marks and columns
    def draw_question(self, f: Frame) -> None:
        """What each wave does at A is told. What they do together is the question."""
        w = self.lesson
        self._draw_columns(f, "A", w["probes"][0], 1, w["before"][0], self._size(), told=False)
        self._draw_sources(f)
        self._draw_probe(f, "A", w["probes"][0])

    def _size(self) -> float:
        """What fills a column: twice the higher wave, whatever the sum is. A size taken from the sum would tell it in the question."""
        return 2 * max(abs(h) for before in self.lesson["before"] for h in before[:2])

    def _draw_sources(self, f: Frame) -> None:
        w = self.lesson
        for name, at, colour in (("1", w["a"], TURQUOISE), ("2", w["b"], CORAL)):
            if name == "2" and w["wall"]:
                continue
            f.disc(at, 0.030, NIGHT, 0.80, over=True)
            f.ring(at, 0.030, 0.0026, colour, over=True)
            f.text(name, (at[0], at[1] + 0.0135), 0.027, colour)

    def _draw_probe(self, f: Frame, name: str, at) -> None:
        f.disc(at, 0.0125, NIGHT, 0.85, over=True)
        f.ring(at, 0.0125, 0.0024, IVORY, over=True)
        f.disc(at, 0.0048, IVORY, over=True)
        f.text(name, (at[0], at[1] - 0.024), 0.030)

    def draw_page(self, f: Frame, page: int, seconds: float) -> None:
        w = self.lesson
        size = self._size()
        if page == 3:
            return self._draw_search(f, size)
        grow = _ease((seconds - 0.3) / 0.7) if page == 0 else 1.0
        for name, at, side, before in zip("AB", w["probes"], (1, -1), w["before"]):
            self._draw_columns(f, name, at, side, self._heights(at), size, grow, (0.0, before[2] if page else 0.0))
        self._draw_sources(f)
        for name, at in zip("AB", w["probes"]):
            self._draw_probe(f, name, at)

    def _draw_columns(self, f: Frame, name: str, at, side: int, heights, size: float, grow=1.0, before=(0.0, 0.0), told=True) -> None:
        """The heights at a probe as columns on the still surface: up is a crest, down a trough. before: an outline at the sum,
        from one height to another. told: False, if the sum is what the class is asked about. When the water stands still, the
        numbers are there too, with their signs: 1 is the height of wave 1 at A in the question."""
        x, y = (ASPECT - 0.195 if side > 0 else 0.195), 0.50
        f.line([at, (x - side * 0.15, min(max(at[1], y - 0.19), y + 0.19))], 0.0012, IVORY, 0.55, over=True)
        f.plate((x - 0.15, y - 0.26, 0.30, 0.48), NIGHT, 0.82, corner=0.022, edge=(0.42, 0.46, 0.46), r=0.0010)
        f.line([(x - 0.135, y), (x + 0.135, y)], 0.0013, MIST, 0.9, over=True)
        if name:
            f.text(name, (x - 0.115, y - 0.208), 0.032)
        unit = abs(self.lesson["before"][0][0]) if self.lesson["page"] != 3 and not self.lesson.get("left") else 0
        told_ = [round(h / unit, 1) for h in heights[:2]] if unit else []                 # what is written adds up as it is written
        names = ("1", "dội" if self.lesson["wall"] else "2", "tổng")
        for k, (h, name, colour) in enumerate(zip(heights, names, (TURQUOISE, CORAL, IVORY))):
            cx, tall, half = x + (-0.095, -0.020, 0.075)[k], 0.150 * h / size * grow, (0.018, 0.018, 0.030)[k]
            if k == 2 and not told:
                f.text("?", (cx, y + 0.022), 0.055, colour)
                f.text(name, (cx, y + 0.200), 0.027, colour)
                continue
            if unit and grow == 1:
                f.text(_signed([*told_, sum(told_)][k]), (cx, y - 0.166), 0.026, colour)
            if k == 2 and before[0] != before[1]:
                lo, hi = (y - 0.150 * b / size for b in before)
                box = [(cx + i * half, j) for i, j in ((-1, lo), (-1, hi), (1, hi), (1, lo), (-1, lo))]
                f.line(box, 0.0013, MIST, 0.8, over=True)
            if abs(tall) > 0.002:
                f.area([(cx - half, y), (cx + half, y), (cx + half, y - tall), (cx - half, y - tall)], colour, over=True)
            else:
                f.line([(cx - half, y), (cx + half, y)], 0.0030, colour, over=True)
            f.text(name, (cx, y + 0.200), 0.027, colour)

    def _draw_search(self, f: Frame, size: float) -> None:
        """Page 3: how far the water at the probe goes up and down in one swing."""
        w = self.lesson
        at, past = tuple(w["probe"]), np.array(w["past"] or [self._heights(w["probe"])])
        one, two, both = np.abs(past).max(0)
        self._draw_columns(f, "", at, w["side"], past[-1], max(size, one, two, both), before=(-both, both))
        self._draw_sources(f)
        self._draw_probe(f, "", at)
        if len(past) == PERIOD and both < 0.18 * (one + two) and one + two > 0.05 * size:
            farther = abs(math.dist(at, w["a"]) - math.dist(at, w["b"])) / WAVE
            f.ring(at, 0.026, 0.0030, TURQUOISE, over=True)
            x = min(max(at[0], 0.32), ASPECT - 0.32)          # the words stay in the picture where the ring is at its side
            covers = any(abs(p[0] - x) < 0.31 and 0.0 < p[1] - at[1] < 0.17 for p in (w["a"], w["b"]))
            y = at[1] - 0.158 if covers and at[1] > 0.36 else at[1]           # over the ring if a source is under it
            f.text("phẳng lặng", (x, y + 0.072), 0.030, TURQUOISE)
            f.text(f"đường đi chênh {farther:.1f} bước sóng".replace(".", ","), (x, y + 0.120), 0.026, TURQUOISE)

    @staticmethod
    def rehearsal() -> Script:
        first = ((0.36, 0.70), (0.52, 0.42), (0.74, 0.60), (0.60, 0.54), *[(0.60, 0.54)] * 5)
        second = ((1.50, 0.80), (1.30, 0.60), (1.18, 0.47), *[(1.18, 0.47)] * 6)
        return Script([Move(1.2, 9.7, first), Move(4.0, 9.7, second)],
                      [(9.6, "next"), (11.6, "choose:0"), (12.6, "next"), (15.9, "next")], 20.0)

    def facts(self) -> dict:
        h = self.pond.seen()
        return {"highest": float(np.abs(h).max()), "steps": self.pond.steps, "wall": self.wall,
                "sources": {f.id: (*map(float, f.xy), float(f.power)) for f in self.fingers.values() if f.held}}


SCENE = Waves


def _ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _run(pond: Pond, steps: int, a, b=None, beat: float = 1.0, begin: int | None = None) -> None:
    """Source 1 at a, source 2 at b; without b source 1 is in both fields: with a wall and without it. begin: the step in which
    they started on still water."""
    for _ in range(steps):
        one = PUSH * swing(pond.steps) * (1.0 if begin is None else _ease((pond.steps - begin) / TURN))
        pond.step(((0, *a, one, "spot"), (1, *(a if b is None else b), one if b is None else one * beat, "spot")))


def _places(last: list) -> tuple[tuple, tuple, bool]:
    """Two places for the sources near those of the hands, far enough apart, and with both probes away from the words and the
    columns. True: they had to be moved."""
    if not last:
        last = [(0.62, 0.52), (ASPECT - 0.62, 0.52)]
    elif len(last) == 1:
        x, y = last[0]
        last = [(x, y), (x + 0.6 if x < ASPECT / 2 else x - 0.6, y)]
    a, b = (np.array(p, float) for p in last)
    d = math.dist(a, b)
    u = (b - a) / d if d > 1e-6 else np.array([1.0, 0.0])
    half = u * min(max(d, 0.46), 0.88 / max(abs(u[0]), 1e-6), 0.50 / max(abs(u[1]), 1e-6)) / 2
    middle = (a + b) / 2
    all_ = np.array([-half, half, *_probes(-half, half)])
    middle = np.clip(middle, np.array([0.42, 0.25]) - all_.min(0), np.array([ASPECT - 0.42, 0.80]) - all_.max(0))
    a1, b1 = middle - half, middle + half
    return tuple(a1.tolist()), tuple(b1.tolist()), max(math.dist(a, a1), math.dist(b, b1)) > 1e-6


def _probes(a, b) -> tuple[tuple, tuple]:
    """A: as far from one source as from the other. B: as far from source 1 as A is, half a wave farther from source 2, on
    the other side of the line. So the wave of source 1 has a crest at both when it has one at A."""
    a, b = np.array(a), np.array(b)
    d = math.dist(a, b)
    u = (b - a) / d
    n = np.array([u[1], -u[0]])
    n = n if n @ (0.5, -1.0) > 0 else -n
    q = 0.12
    r = math.hypot(d / 2, q)
    s = (r * r - (r + WAVE / 2) ** 2) / (2 * d)
    low = math.sqrt(max(r * r - (s + d / 2) ** 2, 0.0))
    middle = (a + b) / 2
    return tuple((middle + n * q).tolist()), tuple((middle + u * s - n * low).tolist())


WORDS = "cao hơn hẳn", "gần như phẳng", "trũng sâu hơn"


def _comes_out(one: float, two: float) -> int | None:
    """What two heights make together, beside the stronger of them alone. None: neither clearly more nor nearly nothing."""
    both, alone = one + two, max(abs(one), abs(two))
    return FLAT if abs(both) < 0.35 * alone else HIGH if both > 1.2 * alone else LOW if both < -1.2 * alone else None


def _until(pond: Pond, a, b, at, out: int, late: bool):
    """The water goes on, in small pieces, until wave 1 has its crest at `at`, or its trough."""
    sign, seen = -1 if out == LOW else 1, []
    for _ in range(2 * PERIOD):
        seen.append(sign * float(pond.at(at)[0]))
        if len(seen) > 2 and 0 < seen[-2] > max(seen[-3], seen[-1]):
            return
        _run(pond, 1, a, b, -1.0 if late else 1.0)
        yield


def _signed(h: float) -> str:
    """+1, –0,9 or 0."""
    return "0" if abs(h) < 0.05 else f"{h:+.1f}".replace(".0", "").replace(".", ",").replace("-", "–")


def _upright(x: float, gap: float | None) -> np.ndarray:
    """Cells of a wall from top to bottom, three wide, with or without a gap."""
    rows, cols = ROWS + 2 * EDGE, COLS + 2 * EDGE
    i = round(x / CELL - 0.5) + EDGE
    j = np.arange(rows)
    if gap is not None:
        j = j[np.abs((j - EDGE + 0.5) * CELL - gap) >= GAP / 2]
    return (j[:, None] * cols + np.arange(i - 1, i + 2)).ravel()


def _middle_line(a, b) -> tuple[np.ndarray, np.ndarray]:
    """(place, normal) of a wall whose face is the line of equal distance, normal away from a. Its middle is behind the face."""
    a, b = np.array(a), np.array(b)
    n = (b - a) / math.dist(a, b)
    return (a + b) / 2 + n * 1.5 * CELL, n


def _beyond(at, n) -> np.ndarray:
    """Cells of that wall."""
    y, x = np.mgrid[:ROWS + 2 * EDGE, :COLS + 2 * EDGE]
    s = ((x - EDGE + 0.5) * CELL - at[0]) * n[0] + ((y - EDGE + 0.5) * CELL - at[1]) * n[1]
    return np.flatnonzero(np.abs(s) <= 1.5 * CELL)


def _leaves(rng) -> np.ndarray:
    """x, y, size, turn: a few long leaves in loose groups, away from the middle."""
    group = np.array([(0.20, 0.72), (1.56, 0.72), (0.40, 0.87), (0.15, 0.34)])
    n = 9
    at = group[np.arange(n) % len(group)] + rng.normal(0, 1, (n, 2)) * (0.050, 0.040)
    return np.concatenate([np.clip(at, (0.06, 0.06), (ASPECT - 0.06, 0.94)), rng.uniform(0.018, 0.032, (n, 1)),
                           rng.uniform(0, 2 * math.pi, (n, 1))], 1)


# ------------------------------------------------ from heights to light
LAMPS = np.float32([[1.245, 0.235, 0.021, 1.0], [1.42, 0.325, 0.036, 1.0], [1.585, 0.21, 0.027, 1.0]])    # x, y, size, light

# A bicubic surface through the cells gives height, slope g and bend b (xx, xy, yy) without corners; lengths are in 1 / k.
SHADE = """
uniform sampler2D height; uniform sampler2D ground; uniform float cell; uniform float k; uniform float glint;
uniform vec4 lamps[3];
void surface(vec2 p, out float h, out vec2 g, out vec3 b) {
    vec2 at = p / cell + 1.5, f = fract(at), u = 1.0 - f; ivec2 i = ivec2(floor(at));
    mat2x4 v, s, c;
    for (int a = 0; a < 2; a++) {
        float x = f[a], y = u[a];
        v[a] = vec4(y*y*y, 3.0*x*x*x - 6.0*x*x + 4.0, 3.0*y*y*y - 6.0*y*y + 4.0, x*x*x) / 6.0;
        s[a] = vec4(-y*y, 3.0*x*x - 4.0*x, 4.0*y - 3.0*y*y, x*x) / 2.0;
        c[a] = vec4(y, 3.0*x - 2.0, 3.0*y - 2.0, x);
    }
    h = 0.0; g = vec2(0); b = vec3(0);
    for (int r = 0; r < 4; r++) {
        vec4 row;
        for (int q = 0; q < 4; q++) row[q] = texelFetch(height, i + ivec2(q - 1, r - 1), 0).r;
        float a = dot(row, v[0]), d = dot(row, s[0]);
        h += a * v[1][r]; g += vec2(d * v[1][r], a * s[1][r]); b += vec3(dot(row, c[0]) * v[1][r], d * s[1][r], a * c[1][r]);
    }
    float w = 1.0 / (k * cell); g *= w; b *= w * w;
}
vec3 shade(vec2 p) {
    float h; vec2 g; vec3 b; surface(p, h, g, b);
    float swing = sqrt(h * h + dot(g, g));
    // the floor through the bent surface, lighter under a crest
    float stone = texture(ground, (p - 0.022 * g) / vec2(ASPECT, 1.0)).r;
    vec2 m = (p - vec2(0.48 * ASPECT, 0.50)) * vec2(0.60, 1.0);
    vec3 jade = mix(vec3(0.0010, 0.0085, 0.0080), vec3(0.0028, 0.0290, 0.0245), exp(-dot(m, m) / 0.20));
    vec3 c = jade * (0.50 + 1.3 * stone) * clamp(1.0 + 1.1 * h / (swing + 0.35), 0.12, 2.0);
    // a silver line where the slope along the strongest bend is 0: the ridge of a crest
    float mid = 0.5 * (b.x + b.z), d = length(vec2(0.5 * (b.x - b.z), b.y)) + 1e-5, low = mid - d;
    vec2 L = vec2(0.53, 0.85);
    float off = max(((mid + d) * dot(g, g) - b.x * g.x * g.x - 2.0 * b.y * g.x * g.y - b.z * g.y * g.y) / (2.0 * d), 0.0);
    float facing = clamp((mid + d - b.x * L.x * L.x - 2.0 * b.y * L.x * L.y - b.z * L.y * L.y) / (2.0 * d), 0.0, 1.0);
    off /= max(low * low, 1e-6);
    float up = pow(max(h, 0.0), 1.5), high = up / (0.30 + up) * smoothstep(0.40, 0.90, -low / (swing + 0.06));
    float line = 0.80 * exp(-off / 0.011) + 0.20 / (1.0 + off / 0.03);
    c += vec3(0.66, 0.88, 0.88) * line * high * (0.30 + 0.70 * facing) * (0.6 + 0.4 * glint);
    c += vec3(0.027, 0.038, 0.038) * glint * pow(clamp(-dot(g, L), 0.0, 1.4), 2.0);
    // paper lanterns in the mirror of the surface: whole on still water, torn to slivers by a wave
    for (int i = 0; i < 3; i++) {
        vec2 e = g * 0.30 * glint - (lamps[i].xy - p);
        float d2 = dot(e, e) / (lamps[i].z * lamps[i].z);
        c += (vec3(1.0, 0.70, 0.36) * exp(-d2 * d2) + vec3(0.05, 0.027, 0.011) * exp(-d2 / 9.0)) * lamps[i].w;
    }
    return c;
}
"""


def _shade(h: np.ndarray, lamps: np.ndarray, glint: float, wide: int, high: int) -> np.ndarray:
    """SHADE for the processor, in a small picture."""
    wide, high = min(wide, 480), min(high, 270)
    (a, gy, yy), (gx, xy), (xx,) = ([q.T for q in _curve(m.T, high, n)] for m, n in zip(_curve(h, wide, 3), (3, 2, 1)))
    x, y = grid(wide, high)
    g2 = gx * gx + gy * gy
    swing = np.sqrt(a * a + g2)
    ground = _ground()
    i = np.clip((x - F(0.022) * gx) * ground.shape[0], 0, ground.shape[1] - 1).astype(np.int32)
    j = np.clip((y - F(0.022) * gy) * ground.shape[0], 0, ground.shape[0] - 1).astype(np.int32)
    base = (F(0.5) + F(1.3) * ground[j, i]) * np.clip(1 + F(1.1) * a / (swing + F(0.35)), 0.12, 2.0)
    deep = np.exp(-((x - F(0.48 * ASPECT)) ** 2 * F(0.36) + (y - F(0.5)) ** 2) * F(5))
    mid = (xx + yy) / 2
    d = np.sqrt(((xx - yy) / 2) ** 2 + xy * xy) + F(1e-5)
    low = mid - d
    off = np.maximum((mid + d) * g2 - xx * gx * gx - 2 * xy * gx * gy - yy * gy * gy, 0) / (2 * d)
    off /= np.maximum(low * low, F(1e-6))
    facing = np.clip((mid + d - F(0.281) * xx - F(0.901) * xy - F(0.722) * yy) / (2 * d), 0, 1)
    up = np.maximum(a, 0) ** F(1.5)
    t = np.clip((-low / (swing + F(0.06)) - F(0.4)) / F(0.5), 0, 1)
    line = (F(0.8) * np.exp(-off / F(0.02)) + F(0.2) / (1 + off / F(0.03))) * up / (F(0.3) + up) * t * t * (3 - 2 * t)
    line *= (F(0.3) + F(0.7) * facing) * F(0.6 + 0.4 * glint)
    sheen = np.clip(-F(0.53) * gx - F(0.85) * gy, 0, 1.4) ** 2 * F(glint)
    c = np.empty((high, wide, 3), F)
    for n, (dark, light, silver, soft) in enumerate(((0.0010, 0.0028, 0.66, 0.027), (0.0085, 0.0290, 0.88, 0.038),
                                                     (0.0080, 0.0245, 0.88, 0.038))):
        c[:, :, n] = base * (F(dark) + F(light - dark) * deep) + F(silver) * line + F(soft) * sheen
    for lx, ly, size, light in lamps:
        d2 = ((gx * F(0.3 * glint) + x - lx) ** 2 + (gy * F(0.3 * glint) + y - ly) ** 2) / (size * size)
        c += (np.exp(-d2 * d2) * light)[:, :, None] * np.float32([1.0, 0.70, 0.36])
        c += (np.exp(-d2 / 9) * light)[:, :, None] * np.float32([0.05, 0.027, 0.011])
    return c


def _curve(h: np.ndarray, n: int, many: int) -> list[np.ndarray]:
    """The smooth curve through the cells of each line of h (2 are outside on each side), its slope and bend, at n places."""
    at = (np.arange(n) + 0.5) * (h.shape[1] - 4) / n + 1.5
    i, x, w = np.floor(at).astype(int), (at % 1).astype(F), F(1 / (K * CELL))
    y = 1 - x
    parts = (((y * y * y) / 6, (3 * x * x * x - 6 * x * x + 4) / 6, (3 * y * y * y - 6 * y * y + 4) / 6, x * x * x / 6),
             (-w / 2 * y * y, w / 2 * (3 * x * x - 4 * x), w / 2 * (4 * y - 3 * y * y), w / 2 * x * x),
             (w * w * y, w * w * (3 * x - 2), w * w * (3 * y - 2), w * w * x))[:many]
    near = [h[:, i + k] for k in (-1, 0, 1, 2)]
    return [sum(a * b for a, b in zip(near, p)) for p in parts]


@lru_cache(maxsize=1)
def _ground() -> np.ndarray:
    """Round stones on the floor, 0..1: many in two corners, none in the deep middle."""
    wide, high = 640, 360
    x, y = grid(wide, high)
    rng = np.random.default_rng(5)

    def shallow(x, y):
        return np.clip(np.abs((x / ASPECT - 0.5) * 0.75 - (y - 0.5) * 0.95) * 1.9 - 0.28
                       + 0.12 * np.sin(5 * x + 3 * y) * np.cos(4 * y - 2 * x), 0, 1)
    out, kept = np.zeros((high, wide), F), np.empty((0, 3))
    for _ in range(420):
        px, py, r = rng.random() * ASPECT, rng.random(), 0.012 + 0.034 * rng.random() ** 2
        turn, flat, tone = rng.random() * math.pi, 0.65 + 0.3 * rng.random(), 0.35 + 0.65 * rng.random()
        if shallow(px, py) < 0.02 + 0.5 * rng.random() or (np.hypot(kept[:, 0] - px, kept[:, 1] - py)
                                                           < 0.82 * (kept[:, 2] + r)).any():
            continue
        kept = np.vstack([kept, (px, py, r)])
        where = (slice(max(int((py - 2 * r) * high), 0), int((py + 2 * r) * high)),
                 slice(max(int((px - 2 * r) * high), 0), int((px + 2 * r) * high)))
        u, v = x[where] - px, y[where] - py
        a, b = u * math.cos(turn) + v * math.sin(turn), v * math.cos(turn) - u * math.sin(turn)
        d = np.sqrt(a * a + (b / flat) ** 2) / r * (1 + 0.06 * np.sin(3 * np.arctan2(b, a) + 9 * tone))
        body = np.clip((1.05 - d) / 0.30, 0, 1)
        body = body * body * (3 - 2 * body)
        out[where] = out[where] * (1 - body) + body * tone * (0.55 - 0.45 * np.clip((u * 0.5 + v * 0.8) / r, -1, 1))
    out = (out * np.clip(shallow(x, y) * 1.4 + 0.15, 0, 1)).astype(F)
    out.setflags(write=False)
    return out


def warm(seed: int) -> None:
    """Before the wall is lit: what is computed once."""
    _edges(), _ground()
