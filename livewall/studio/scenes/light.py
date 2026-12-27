"""3 · "Xưởng pha ánh sáng": coloured lights that add up. Agent-owned (system side).

What is taught (`lights`): three lamps throw a red, a green and a blue disc on a neutral wall. Light is counted in linear RGB,
each lamp has only its own channel, and where discs overlap the counts are added: that is all. The wall, the dust, the sum on
the right side and the right answer read this one function. Only at the very end the sum becomes a display colour
(paint.srgb). A full lamp uses SHOW of what a display can do.

The film curve and the bloom of the renderers would change a sum. So this scene has no bloom, and SHADE undoes the curve
before the renderer applies it: a disc on the wall has the same colour as its clean patch in the column, which is drawn over
the finished picture and touched by neither. What a projector, a tinted wall or a camera makes of it is not known here.

Colour never tells alone: the red lamp has rays around its edge, the green one beads, the blue one a wavy line. They are
part of the light, like the cut metal in front of a stage lamp.

What is art: the grain of the wall, the beams in the air, the shine around a disc (only where no disc is) and the dust, that
is white and shows the light it floats in. The paint of the third question is a second small model: every coat gives back only a part of
the light that falls on it, so the parts are multiplied.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from livewall.studio import paint
from livewall.studio.contract import ASPECT, NOTHING, Controls, Option, Question
from livewall.studio.inputs.script import Move, Script
from livewall.studio.paint import F, IVORY, MIST, NIGHT, Frame, Shade, grid
from livewall.studio.rested import Rested
from livewall.studio.scenes.base import DT, Action, Scene

RED, GREEN, BLUE = range(3)
NAMES = "đỏ", "xanh lá", "xanh dương"
KEYS = "adf"
SHOW = 0.82                      # linear light of a full lamp: the dust can still shine a little brighter than a disc
FULL, SOFT = 0.150, 0.240        # a disc is even up to FULL, and dark from SOFT on
MARK, FAR = 0.252, 0.276         # where the edge marks are, and where they end
RAYS, BEADS, WAVES = 72, 36, 16
LEVELS = (1.0, 0.5, 0.2, 0.0)
HOME = np.array([(0.36, 0.36), (1.42, 0.36), (0.89, 0.58)])
LANTERNS = np.array([(0.40, -0.30), (1.38, -0.30), (0.89, -0.34)])                         # over the picture

STILL, REST, PICK = 0.03, 1.5, 0.8                            # not farther than this, for so long: put down, or picked up
AWAY = 0.5                       # seconds without the hand before a lamp goes back
LEAVE = 0.24                     # so far from a lamp that was put down a hand is free for the next one
MET = 0.4                       # seconds over each other, and the class has seen the mixture
SAME = 0.75                      # a channel with this share of the brightest one counts as just as strong
MIX = {(1, 0, 0): "đỏ", (0, 1, 0): "xanh lá", (0, 0, 1): "xanh dương", (1, 1, 0): "vàng", (1, 0, 1): "hồng tím",
       (0, 1, 1): "xanh lơ", (1, 1, 1): "trắng"}
BETWEEN = {("đỏ", "vàng"): "cam", ("đỏ", "hồng tím"): "hồng đậm", ("xanh lá", "vàng"): "xanh nõn chuối",
           ("xanh lá", "xanh lơ"): "xanh ngọc", ("xanh dương", "xanh lơ"): "xanh da trời", ("xanh dương", "hồng tím"): "tím"}
PALE = {"hồng đậm": "hồng", "xanh nõn chuối": "xanh nõn nhạt"}
PAIRS = ((RED, GREEN), (RED, BLUE), (GREEN, BLUE))
ASKED = ((RED, BLUE), (GREEN, BLUE), (RED, GREEN))            # the class begins with red and green, so that comes last
PLANS = {"first": ("sum", "apart", "again"), "off": ("left", "other"), "next": ("sum", "white", "paint", "make")}
WRONG = {(RED, GREEN): ("nâu", "trắng"), (RED, BLUE): ("trắng", "nâu"), (GREEN, BLUE): ("vàng", "trắng")}
PAINT = np.array([(0.80, 0.10, 0.07), (0.16, 0.52, 0.12), (0.09, 0.15, 0.62)])             # what a coat gives back

GROUP, SIDE = np.array([0.60, 0.535]), 0.215                  # the middle of three discs in a lesson, and how far apart
AROUND = SIDE / math.sqrt(3) * np.array([(-math.sqrt(3) / 2, -0.5), (math.sqrt(3) / 2, -0.5), (0.0, 1.0)])
START = np.array([(0.30, 0.36), (0.93, 0.36), (0.61, 0.82)])  # the last page of three lamps: they wait around the target
APART = np.array([(-0.26, -0.10), (0.26, 0.10)])              # from the ring: nothing of either disc falls into it, nor of its marks
LEFT, CARD = np.array([0.50, 0.50]), (1.03, 0.25, 0.50, 0.50)


# ------------------------------------------------ the model
def lights(at, lamps: np.ndarray) -> np.ndarray:
    """Linear RGB, 0..1, that falls on the places at (..., 2). lamps: x, y, level, turn of the marks. Lamp k shines in channel
    k alone, so the sum of the three has their parts side by side."""
    at = np.asarray(at, F)
    out = np.zeros((*at.shape[:-1], 3), F)
    for k, (x, y, level, turn) in enumerate(np.asarray(lamps, F)):
        dx, dy = at[..., 0] - x, at[..., 1] - y
        near = (np.abs(dx) < FAR) & (np.abs(dy) < FAR)
        if level > 0 and near.any():
            out[near, k] = level * _disc(k, dx[near], dy[near], turn)
    return out


def colour_name(rgb) -> str:
    """The word for a mixture. What all three channels have in common is white: it makes the rest paler. The rest is named from
    the channels that are about as strong as the strongest one, and those that are there."""
    rgb = np.asarray(rgb, float)
    top, white = rgb.max(), rgb.min()
    if top < 0.03:
        return "tối"
    if white > SAME * top:
        return "trắng"
    rest = rgb - white
    strong, all_ = (MIX[tuple((rest > share * rest.max()).astype(int).tolist())] for share in (SAME, 0.08))
    name = strong if strong == all_ else BETWEEN[strong, all_]
    return name if white <= 0.08 * top else PALE.get(name, f"{name} nhạt")


def shown(rgb) -> tuple:
    """The display colour of a sum of lights."""
    return tuple(paint.srgb(SHOW * np.asarray(rgb, float)).tolist())


def _step(a: float, b: float, x):
    t = np.clip((x - F(a)) * F(1 / (b - a)), 0, 1)
    return t * t * (3 - 2 * t)


def _disc(k: int, dx, dy, turn: float):
    """The light of one full lamp at a distance from its middle: an even disc, a soft edge, and its mark outside."""
    r = np.hypot(dx, dy)
    body = 1 - _step(FULL, SOFT, r)
    out = body * body
    rim = r > SOFT
    a, r = np.arctan2(dy[rim], dx[rim]) + F(turn), r[rim]
    if k == RED:                                              # a long ray and a short one in turn, that get thinner
        n = (a * F(RAYS / (2 * math.pi))) % RAYS
        end = np.where(np.floor(n) % 2 > 0.5, F(FAR), F(MARK))
        wide = 0.62 - 0.45 * _step(SOFT, FAR, r)
        mark = 1 - _step(0.4, 1.0, np.abs(n % 1 - F(0.5)) * 2 / wide)
        mark *= (1 - _step(-0.010, 0.0, r - end)) * _step(SOFT, SOFT + 0.005, r)
    elif k == GREEN:                                          # a large bead and a small one in turn
        n = (a * F(BEADS / (2 * math.pi))) % BEADS
        size = np.where(np.floor(n) % 2 > 0.5, F(0.0034), F(0.0072))
        far = np.hypot((n % 1 - F(0.5)) * F(2 * math.pi / BEADS * MARK), r - F(MARK))
        mark = 1 - _step(0.7, 1.2, far / size)
    else:                                                     # two waves that cross each other
        wave = F(0.0085) * np.sin(a * WAVES)
        mark = 1 - _step(0.0010, 0.0036, np.abs(np.abs(r - F(MARK)) - np.abs(wave)))
    out[rim] = 0.8 * mark
    return out


SHADE = """
uniform vec4 lamps[3]; uniform vec4 lanterns[3]; uniform vec4 card_at; uniform float card_on; uniform float show;
uniform sampler2D grain; uniform sampler2D card;
const float FULL = %(FULL)f, SOFT = %(SOFT)f, MARK = %(MARK)f, FAR = %(FAR)f, TAU = 6.2831853;
float disc(int k, vec2 d, float turn) {
    float r = length(d), body = 1.0 - smoothstep(FULL, SOFT, r);
    if (r <= SOFT) return body * body;
    if (r > FAR) return 0.0;
    float a = atan(d.y, d.x) + turn;
    if (k == 0) {
        float n = mod(a * %(RAYS)d.0 / TAU, %(RAYS)d.0), end = mod(floor(n), 2.0) > 0.5 ? FAR : MARK;
        float wide = 0.62 - 0.45 * smoothstep(SOFT, FAR, r);
        return 0.8 * (1.0 - smoothstep(0.4, 1.0, abs(fract(n) - 0.5) * 2.0 / wide)) * (1.0 - smoothstep(end - 0.010, end, r))
               * smoothstep(SOFT, SOFT + 0.005, r);
    }
    if (k == 1) {
        float n = mod(a * %(BEADS)d.0 / TAU, %(BEADS)d.0), size = mod(floor(n), 2.0) > 0.5 ? 0.0034 : 0.0072;
        return 0.8 * (1.0 - smoothstep(0.7, 1.2, length(vec2((fract(n) - 0.5) * TAU / %(BEADS)d.0 * MARK, r - MARK)) / size));
    }
    return 0.8 * (1.0 - smoothstep(0.0010, 0.0036, abs(abs(r - MARK) - abs(0.0085 * sin(a * %(WAVES)d.0)))));
}
vec3 shade(vec2 p) {
    vec3 light = vec3(0.0), air = vec3(0.0);
    for (int k = 0; k < 3; k++) {
        vec2 d = p - lamps[k].xy, way = lamps[k].xy - lanterns[k].xy, q = p - lanterns[k].xy;
        light[k] = lamps[k].z * disc(k, d, lamps[k].w);
        float t = clamp(dot(q, way) / dot(way, way), 0.0, 1.0), side = abs(q.x * way.y - q.y * way.x) / length(way);
        float beam = 1.0 - smoothstep(0.25, 1.0, side / mix(0.05, SOFT, t));
        air[k] = lamps[k].z * (0.030 * exp(-max(length(d) - SOFT, 0.0) / 0.085) + 0.055 * beam * (1.0 - t) * (1.0 - 0.4 * t));
    }
    for (int k = 0; k < 3; k++)                               // no shine and no beam where a disc is
        air *= 1.0 - min(lamps[k].z * 3.0, 1.0) * (1.0 - smoothstep(FULL, FAR, length(p - lamps[k].xy)));
    float wall = texture(grain, uv).r;
    vec2 c = p / vec2(ASPECT, 1.0) - vec2(0.5, 0.45);
    vec3 dark = vec3(0.0021, 0.0020, 0.0030) * (1.0 - 1.5 * dot(c, c));
    vec3 seen = show * wall * light + wall * (dark + air);
    vec2 at = (p - card_at.xy) / card_at.zw;
    if (card_on > 0.0 && all(greaterThan(at, vec2(0.0))) && all(lessThan(at, vec2(1.0)))) {
        vec4 sheet = texture(card, at);
        seen = mix(seen, sheet.rgb, sheet.a * card_on);
    }
    return -log(max(1.0 - seen, vec3(0.0006)));               // the film curve of the renderer turns this back into `seen`
}
""" % {k: v for k, v in globals().items() if k in ("FULL", "SOFT", "MARK", "FAR", "RAYS", "BEADS", "WAVES")}


def _air(x, y, lamps) -> np.ndarray:
    """Beams, and the shine around the discs: only where no disc is."""
    out, clear = np.zeros((*x.shape, 3), F), np.ones(x.shape, F)
    for k, ((cx, cy, on, _), (lx, ly)) in enumerate(zip(np.asarray(lamps, F), LANTERNS)):
        if on <= 0:
            continue
        r = np.hypot(x - cx, y - cy)
        wx, wy = float(cx - lx), float(cy - ly)
        qx, qy, size = x - F(lx), y - F(ly), wx * wx + wy * wy
        t = np.clip((qx * F(wx) + qy * F(wy)) / F(size), 0, 1)
        side = np.abs(qx * F(wy) - qy * F(wx)) / F(math.sqrt(size))
        beam = 1 - _step(0.25, 1.0, side / (F(0.05) + F(SOFT - 0.05) * t))
        out[..., k] = on * (F(0.030) * np.exp(-np.maximum(r - F(SOFT), 0) / F(0.085))
                            + F(0.055) * beam * (1 - t) * (1 - F(0.4) * t))
        clear *= 1 - min(on * 3, 1) * (1 - _step(FULL, FAR, r))
    return out * clear[..., None]


# ------------------------------------------------ lamps and hands
@dataclass
class Grip:
    """What one hand is doing. lamp: the one that follows it. Without one it is free as soon as it has left `down`, the place
    where it put the last one."""
    xy: tuple
    rest: tuple                                               # where it has been for `still` seconds
    lamp: int | None = None
    down: tuple | None = None
    moved: float = 0.0
    still: float = 0.0
    clicked: bool = False                                     # the pinch that is held now has picked the lamp up
    had: int | None = None                                    # lamp, one step ago
    was: tuple | None = None                                  # where that lamp was when this hand took it
    rested: Rested | None = None                              # where this hand has rested with it


class Stage:
    """Three lamps and the hands that move them."""

    def __init__(self, at=HOME, level=(1.0, 1.0, 1.0)):
        self.at, self.v = np.array(at, float), np.zeros((3, 2))
        self.level, self.want = np.array(level, float), np.array(level, float)
        self.down = [False] * 3                               # put down: only a pinch or a hand that rests on it takes it up
        self.goal: np.ndarray | None = None                   # where lamps go that nobody holds
        self.pull = 5.0
        self.grips: dict[int, Grip] = {}
        self.homing = False                                   # a lamp that went out with a hand comes back: see step. `goal` is
                                                              # then of this stage alone, and says for each lamp where it belongs
        self.back: dict[int, list] = {}                       # lamp: [where to, seconds since its hand is gone]

    def lamps(self, turn: float = 0.0, back: float = 0.0) -> np.ndarray:
        """As `lights` takes them. back: seconds before now."""
        turns = np.float32([[turn], [-turn], [turn]])
        return np.concatenate([self.at - self.v * back, self.level[:, None], turns], 1).astype(F)

    def step(self, c: Controls = NOTHING, again: bool = False) -> None:
        """again: nobody has been here for a while, so a new hand may take a lamp that was put down."""
        for id in [id for id in self.grips if c.hand(id) is None]:
            g = self.grips.pop(id)                            # its lamp stays where it is, and is not put down ...
            if self.homing and g.had is not None:             # ... or goes back to where this hand rested with it, or took it
                self.back[g.had] = [g.rested.place(0.0) or g.was, 0.0]
        for h in c.hands:
            g = self.grips.get(h.id)
            if g is None or h.id in c.began:
                self.grips.pop(h.id, None)
                g = self.grips[h.id] = Grip(h.point, h.point)
                self._begin(g, h, again)
            self._follow(g, h, c)
            if g.lamp != g.had:
                at = self.goal if self.homing else self.at    # on the last page: where it belongs, it may be on its way there
                g.had, g.was = g.lamp, None if g.lamp is None else tuple(at[g.lamp])
                before = self.back.pop(g.lamp, None)          # a camera lost the hand for a moment: it rested where it did
                g.rested = Rested(h.point, before and before[0])
            if g.lamp is not None:
                g.rested.see(h.point)
                if self.homing:
                    self.goal[g.lamp] = self.at[g.lamp]       # from now on it stays where a hand leaves it
        held = {g.lamp: g.xy for g in self.grips.values() if g.lamp is not None}
        for k in range(3):
            if k in held:
                self._to(k, held[k], 26.0)
            elif k in self.back:
                self.back[k][1] += DT                         # a camera loses a hand for a moment: that is no reason to go
                self._to(k, self.back[k][0] if self.back[k][1] > AWAY else self.at[k], 12.0)
                self.goal[k] = self.back[k][0]
                if self.back[k][1] > AWAY + 0.8:
                    del self.back[k]
            elif self.goal is not None and not self.down[k]:
                self._to(k, self.goal[k], self.pull)
            else:
                self.v[k] *= math.exp(-DT / 0.04)
        self.at += self.v * DT
        self.level += np.clip(self.want - self.level, -1.6 * DT, 1.6 * DT)

    def _to(self, k: int, aim, w: float) -> None:
        """A spring that does not swing. From far away the lamp flies, but not faster than the eye follows."""
        self.v[k] += (w * w * (np.asarray(aim) - self.at[k]) - 2 * w * self.v[k]) * DT
        speed = math.hypot(*self.v[k])
        if speed > 3.2:
            self.v[k] *= 3.2 / speed

    def _begin(self, g: Grip, h, again: bool) -> None:
        if h.pinned:                                          # the operator leaves a hand here: it takes the lamp over
            for o in self.grips.values():
                if o is not g and o.lamp is not None and math.dist(o.xy, h.point) < 0.08:
                    g.lamp, o.lamp, o.down = o.lamp, None, o.xy
                    return
        g.lamp = self._nearest(h.point)
        if g.lamp is None and again:
            g.lamp = self._nearest(h.point, down=True)
            if g.lamp is not None:
                self.down[g.lamp] = False

    def _follow(self, g: Grip, h, c: Controls) -> None:
        if not h.seen:                                        # it does not rest anywhere either
            return
        g.still += DT
        if math.dist(h.point, g.rest) > STILL:                # a hand in the air trembles: that is not moving
            g.moved, g.rest, g.still = g.moved + math.dist(h.point, g.rest), h.point, 0.0
        g.xy = h.point
        if h.pinned:
            return
        if g.down is not None and math.dist(h.point, g.down) > LEAVE:
            g.down = None
        if h.id in c.released and g.lamp is not None and g.clicked and g.moved > 0.05:
            self._put(g)                                      # picked up, dragged and let go
        elif h.id in c.pressed:
            if g.lamp is not None:
                self._put(g)
            else:
                self._take(g, h.point, clicked=True)
        elif g.lamp is not None:
            if g.still > REST and g.moved > 0.15:
                self._put(g)
        elif g.down is None:
            g.lamp = self._nearest(h.point)
            if g.lamp is not None:
                g.still = 0.0
            elif g.still > PICK:                              # all are put down: rest on one to take it up again
                self._take(g, h.point)

    def _put(self, g: Grip) -> None:
        self.down[g.lamp] = True
        g.lamp, g.down, g.moved, g.still, g.clicked = None, g.xy, 0.0, 0.0, False

    def _take(self, g: Grip, at, clicked: bool = False) -> None:
        k = self._nearest(at, down=True, within=SOFT)
        if k is not None:
            self.down[k] = False
            g.lamp, g.down, g.moved, g.still, g.clicked = k, None, 0.0, 0.0, clicked

    def _nearest(self, at, down: bool = False, within: float = 9.0) -> int | None:
        """The nearest lamp that burns and that no hand has. down: also of those that were put down."""
        held = {g.lamp for g in self.grips.values()}
        free = [(math.dist(at, self.at[k]), k) for k in range(3)
                if k not in held and self.want[k] > 0 and (down or not self.down[k])]
        far, k = min(free, default=(9.0, None))
        return k if far < within else None

    def dim(self, k: int) -> str:
        """The next lower level, and after dark full again. A hand lets go of a dark lamp."""
        now = min(range(len(LEVELS)), key=lambda i: abs(LEVELS[i] - self.want[k]))
        self.want[k] = LEVELS[(now + 1) % len(LEVELS)]
        for g in self.grips.values():
            if g.lamp == k and self.want[k] == 0:
                g.lamp, g.down, g.still = None, g.xy, 0.0
        return f"Đèn {NAMES[k]}: {percent(self.want[k])}" if self.want[k] else f"Đã tắt đèn {NAMES[k]}"


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


class Light(Scene):
    key, title = "light", "Xưởng pha ánh sáng"
    actions = (Action("a", "Đèn đỏ: 100, 50, 20, tắt"), Action("d", "Đèn xanh lá: 100, 50, 20, tắt"),
               Action("f", "Đèn xanh dương: 100, 50, 20, tắt"), Action("n", "Hiện hoặc ẩn tên màu"))

    def reset(self) -> None:
        rng = np.random.default_rng([self.seed, 3])
        self.stage, self.lesson = Stage(HOME, (1.0, 1.0, 0.0)), None                       # blue comes with the first question
        self.trial, self.last = 0, None                       # questions so far, and the pair of the last one
        self.order = list(ASKED)                              # the pair that was asked about longest ago comes first
        self.turn = 0.0                                       # of the edge marks
        self.names = False
        self.quiet = 60.0
        self.met: dict[tuple, float] = {}                     # seconds that two discs lay over each other
        n = 220
        self.dust = np.stack([rng.uniform(0, ASPECT, n), rng.uniform(0, 1, n)], 1)
        self.drift = np.stack([rng.uniform(-0.012, 0.012, n), rng.uniform(-0.016, 0.004, n)], 1)
        self.push = np.zeros((n, 2))
        self.speck = np.stack([rng.uniform(0.0013, 0.0034, n), rng.uniform(0.25, 1.0, n) ** 2, rng.uniform(0, 6.28, n)], 1)

    @property
    def invite(self) -> str:
        """To lay two lamps over each other that burn now, rather two that have not met yet."""
        burn = [p for p in PAIRS if all(self.stage.want[k] > 0 for k in p)]
        if not burn:
            return "Đưa tay vào để dời đèn"
        i, j = min(burn, key=lambda p: self.met.get(p, 0) >= MET)
        return f"Đưa đèn {NAMES[i]} chồng lên đèn {NAMES[j]}"

    # ------------------------------------------------ explore
    def step(self, c: Controls) -> None:
        s = self.stage
        again = self.quiet > 12
        self.quiet = 0.0 if any(not h.pinned for h in c.hands) else self.quiet + DT
        s.goal, s.pull = (HOME if self.quiet > 8 else None), 0.9
        s.step(c, again)
        for i, j in PAIRS:
            if min(lights((s.at[i] + s.at[j]) / 2, s.lamps())[[i, j]]) > 0.15:
                self.met[i, j] = self.met.get((i, j), 0.0) + DT
        self._float(s)

    def _float(self, s: Stage) -> None:
        """Dust falls and floats, and goes a little way with a lamp that passes."""
        self.turn += DT * (0.02 if self.calm else 0.07)
        self.push *= math.exp(-DT / 0.9)
        for k in range(3):
            speed = math.hypot(*s.v[k])
            if speed > 0.02 and s.level[k] > 0:
                d = self.dust - s.at[k]
                r = np.hypot(d[:, 0], d[:, 1])
                near = np.exp(-(r / 0.17) ** 2)[:, None] * min(speed, 1.5) / speed
                swirl = np.stack([-d[:, 1], d[:, 0]], 1) * (s.v[k][0] * d[:, 1:] - s.v[k][1] * d[:, :1]) * -9.0
                self.push += (0.30 * s.v[k] + swirl - self.push) * near * (1 - math.exp(-DT / 0.10))
        self.dust += (self.drift + self.push) * (0.4 if self.calm else 1.0) * DT
        self.dust %= (ASPECT, 1.0)

    def act(self, key: str) -> str | None:
        if key == "n":
            self.names = not self.names
            return "Đang hiện tên màu" if self.names else "Đã ẩn tên màu"
        if key in KEYS:
            if self.lesson and not self._own():
                return "Đổi độ sáng được lúc Khám phá, hoặc ở trang cuối"
            return (self.lesson["stage"] if self.lesson else self.stage).dim(KEYS.index(key))
        return None

    # ------------------------------------------------ the lesson
    @property
    def pages(self) -> int:
        return len(self.lesson["plan"] if self.lesson else PLANS["first"])

    def _page(self) -> str | None:
        w = self.lesson
        return None if w is None or w["page"] is None else w["plan"][w["page"]]

    def _own(self) -> bool:
        """The pages on which the class moves the lamps."""
        return self._page() in ("again", "make")

    def ask(self) -> Question:
        """In turn: what two lamps make that the class has not laid over each other yet, and what is left when one of them is
        switched off. Red and blue first, then without the red one, then green and blue."""
        rng = np.random.default_rng([self.seed, 3, self.trial])
        q = self._ask_off(rng) if self.trial % 2 else self._ask_pair(rng)
        self.trial += 1
        return q

    def _ask_pair(self, rng) -> Question:
        """The two are asked about apart, at full light and with the third one dark, at the places where the class left them if
        there is room for the words."""
        i, j = min(self.order, key=lambda p: self.met.get(p, 0) >= MET)
        self.order.remove((i, j))
        self.order.append((i, j))
        k = 3 - i - j
        spots = _apart(self.stage.at[i], self.stage.at[j])
        s = Stage(HOME, [float(n != k) for n in range(3)])
        s.at[[i, j]] = spots
        first, second = (i, j) if spots[0][0] <= spots[1][0] else (j, i)
        group = np.zeros((3, 2))
        group[[first, second, k]] = GROUP + AROUND
        s.at[k] = group[k]
        total = lights(GROUP, Stage(group, s.level).lamps())  # as the first page will show it
        name = colour_name(total)
        self.lesson = {"stage": s, "page": None, "pair": (i, j), "third": k, "order": (first, second), "group": group,
                       "card": 0.0, "off": None, "plan": PLANS["next" if self.trial else "first"]}
        self.met[i, j], self.last = 1.0, (i, j)
        return self._question(f"Ánh sáng {NAMES[i]} chồng lên ánh sáng {NAMES[j]} sẽ thành màu gì?", (name, *WRONG[i, j]), rng,
                              tuple(np.mean(spots, 0).tolist()),
                              f"Ánh sáng cộng vào nhau: chỗ chồng nhận cả phần {NAMES[i]} lẫn phần {NAMES[j]}.", total,
                              self._moved((i, j), spots) + self._switched(i, j, k))

    def _ask_off(self, rng) -> Question:
        """The two of the last question lie over each other, and one of them goes out. If the class has laid them into the ring
        itself, they stay where they are."""
        i, j = self.last
        k, off = 3 - i - j, self.last[self.trial // 2 % 2]
        first, second = (i, j) if self.stage.at[i][0] <= self.stage.at[j][0] else (j, i)
        group = np.zeros((3, 2))
        group[[first, second, k]] = GROUP + AROUND
        old = self.stage.at[[i, j]]
        if max(math.dist(p, GROUP) for p in old) < FULL - 0.02 and math.dist(*old) > 0.15:                    # and both are seen
            group[[i, j]] = old
        s = Stage(group, [float(n != k) for n in range(3)])
        both = colour_name(lights(GROUP, s.lamps()))
        left = lights(GROUP, Stage(group, [float(n not in (k, off)) for n in range(3)]).lamps())
        name = colour_name(left)
        self.lesson = {"stage": s, "page": None, "pair": (i, j), "third": k, "order": (first, second), "group": group,
                       "card": 0.0, "off": off, "plan": PLANS["off"]}
        return self._question(f"Hai đèn {NAMES[i]} và {NAMES[j]} chồng nhau thành màu {both}. Tắt đèn {NAMES[off]} thì trong vòng tròn "
                              "còn màu gì?", (name, f"vẫn {both}", "tối hẳn"), rng, tuple(GROUP.tolist()),
                              f"Tắt đèn {NAMES[off]} chỉ bớt phần {NAMES[off]}, phần {name} vẫn tới tường.", left,
                              self._moved((i, j), group[[i, j]]) + self._switched(i, j, k))

    def _moved(self, pair, places) -> list[str]:
        """Which of the two lamps do not lie where the class left them."""
        gone = [k for k, p in zip(pair, places) if math.dist(p, self.stage.at[k]) > 1e-6]
        return [f"dời {'hai đèn' if len(gone) == 2 else f'đèn {NAMES[gone[0]]}'}"] if gone else []

    def _switched(self, i: int, j: int, k: int) -> list[str]:
        """What the question changed at the lamps of the class: both full, the third one dark. Short: it is one line of the wall."""
        now = self.stage.want
        on, dim = [n for n in (i, j) if now[n] == 0], any(0 < now[n] < 1 for n in (i, j))
        lit = "cả hai sáng hết mức" if dim else "bật hai đèn" if len(on) == 2 else f"bật đèn {NAMES[on[0]]}" if on else ""
        return [lit] * bool(lit) + [f"tắt đèn {NAMES[k]}"] * bool(now[k] > 0)

    def _question(self, words: str, colours, rng, where, because: str, light, did: list[str]) -> Question:
        """colours: the right one first. In which place it stands comes from the seed and the number of the question: in three
        questions it has stood in all three."""
        w, order = self.lesson, (1 + rng.permutation(2)).tolist()
        order.insert(np.random.default_rng([self.seed, 4, self.trial // 3]).permutation(3)[self.trial % 3], 0)
        options = tuple(Option(colours[n][0].upper() + colours[n][1:], where, shape)
                        for n, shape in zip(order, ("triangle", "circle", "square")))
        done = ", ".join(did)
        return Question(words, options, order.index(0), None, because,
                        {"pair": w["pair"], "off": w["off"], "places": [tuple(p) for p in w["stage"].at[list(w["pair"])].tolist()],
                         "sum": light.tolist(), "name": colours[0], "real": not did},
                        f"Để hỏi, máy đã đổi: {done}" if did else "", done)

    def explain(self, page: int) -> str:
        """Every page says which lamps burn and where they go. The stage of the page before goes on, so nothing jumps."""
        w = self.lesson
        s, (i, j), k, what = w["stage"], w["pair"], w["third"], w["plan"][page]
        w["page"], s.goal, s.pull, s.homing = page, w["group"].copy(), 5.0, False
        rest = i + j - w["off"] if w["off"] is not None else None
        burns = {"white": (i, j, k), "make": (i, j, k), "left": (rest,), "other": (w["off"],)}.get(what, (i, j))
        s.want = np.array([float(n in burns) for n in range(3)])
        total = colour_name(lights(GROUP, Stage(w["group"], s.want).lamps()))
        if what == "sum":
            return f"Thành màu {total}. Hai ánh sáng cộng vào nhau, nên chỗ chồng sáng hơn từng đèn."
        if what == "apart":
            s.goal[list(w["order"])] = GROUP + APART
            return f"Chỉ đổi một điều: dời hai đèn ra xa. Không còn chỗ chồng, nên không còn màu {total}."
        if what == "again":
            s.goal[list(w["order"])], s.pull, s.homing = GROUP + APART, 4.0, True
            return f"Đến lượt lớp: đưa cả hai đèn vào vòng tròn để làm lại màu {total}."
        if what == "left":
            return f"Còn màu {total}. Tắt đèn {NAMES[w['off']]} chỉ bớt phần {NAMES[w['off']]}, phần {total} vẫn tới tường."
        if what == "other":
            return f"Làm ngược lại: bật đèn {NAMES[w['off']]}, tắt đèn {NAMES[rest]}. Trong vòng tròn còn màu {total}."
        if what == "white":
            return f"Chỉ thêm một điều: bật đèn {NAMES[k]}. Chỗ cả ba chồng nhau thành màu {total}."
        if what == "paint":
            s.goal = w["group"] - GROUP + LEFT + (0, AROUND[2][1] / 2)
            return "Màu vẽ thì khác: mỗi lớp màu giữ lại bớt ánh sáng, nên chỗ chồng sẫm đi."
        s.goal, s.pull, s.homing = START.copy(), 4.0, True
        return "Đến lượt lớp: đưa cả ba đèn vào vòng tròn để tạo một vùng sáng trắng."

    def explain_step(self, c: Controls) -> None:
        w = self.lesson
        s = w["stage"]
        s.step(replace(c, hands=tuple(h for h in c.hands if h.id)) if self._own() else NOTHING)
        w["card"] = min(max(w["card"] + (DT if self._page() == "paint" else -DT) / 0.5, 0.0), 1.0)
        self._float(s)

    def resume(self) -> None:
        """The lamps go on from where the last page left them."""
        if self.lesson:
            self.stage, self.lesson = self.lesson["stage"], None
            self.stage.goal, self.stage.grips, self.stage.homing, self.stage.back = None, {}, False, {}
        self.quiet = 0.0

    # ------------------------------------------------ the picture
    def draw(self, f: Frame, part: float = 1.0) -> None:
        w = self.lesson
        s = w["stage"] if w else self.stage
        lamps = s.lamps(self.turn, (1 - part) * DT if not w else 0.0)
        card, on = (_card(*w["order"]), w["card"]) if w else (_card(RED, GREEN), 0.0)
        f.bloom = 0.0                                         # it would add light to a sum that is taught
        f.art.append(Shade("light", SHADE, {"lamps": lamps, "lanterns": np.concatenate([LANTERNS, np.zeros((3, 2))], 1),
                                            "card_at": np.float32(CARD), "card_on": float(on), "show": SHOW},
                           {"grain": _grain(), "card": card},
                           lambda wide, high: _shade(wide, high, lamps, card, on)))
        n = round(len(self.dust) * self.amount)
        at, (r, shine, turn) = self.dust[:n], self.speck[:n].T
        seen = 3.0 * lights(at, lamps) + 9.0 * _air(at[:, 0].astype(F), at[:, 1].astype(F), lamps)
        f.dots(at, r, seen * (0.9 * shine * (0.75 + 0.25 * np.sin(turn + 9 * self.turn)))[:, None])
        for g in s.grips.values():
            if g.lamp is None or math.dist(g.xy, s.at[g.lamp]) > 0.05:                     # no lamp yet, or it is on its way
                _mark(f, g.xy, 0.017, 0.0022)
            if g.lamp is None:
                rest = g.still / PICK if g.down is None else 0.0
            else:
                rest = (g.still / REST - 0.2) / 0.8 if g.moved > 0.15 else 0.0
            if rest > 0:
                _mark(f, g.xy, 0.030, 0.0032, min(rest, 1.0))
        for k in range(3):
            if s.down[k] and s.level[k] > 0.1:                # a pin through the disc
                f.disc(s.at[k], 0.0085, NIGHT, 0.85, over=True)
                f.ring(s.at[k], 0.0085, 0.0014, IVORY, 0.9, over=True)
        if self.names and not w:
            self._draw_names(f, s, percents=True)

    def _draw_names(self, f: Frame, s: Stage, percents: bool = False, room=(0.0, 0.0, ASPECT, 1.0), ring: float = 0.0) -> None:
        """In every disc, on the side away from the others: most of all from the nearest one. room: where nothing else is. ring: how
        wide the ring is that no name may lie on."""
        lamps, burns, told = s.lamps(), [k for k in range(3) if s.level[k] > 0.1], []
        for k in burns:
            away = 1e-3 * AROUND[k]                           # three discs at one place: each name still has its own side
            for m in burns:
                d = s.at[k] - s.at[m]
                away = away + d / (float(d @ d) + 1e-3)
            u = away / max(math.hypot(*away), 1e-9)           # a long name beside the middle stays on its disc
            x, y = s.at[k] + u * (min(0.11, FULL + 0.01 - 0.0115 * len(NAMES[k]) * abs(u[0])) if len(burns) > 1 else 0.0)
            half = 0.013 * len(NAMES[k])
            x = min(max(x, room[0] + half + 0.03), room[2] - half - 0.03)
            y = min(max(y, room[1] + 0.05), room[3] - (0.10 if percents else 0.06))
            if ring and abs(x - GROUP[0]) < half + ring and abs(y - GROUP[1]) < ring + 0.030:                   # over it or under it
                side = 1 if s.at[k][1] > GROUP[1] or any(y0 < GROUP[1] and abs(x - x0) < half + half0 for x0, y0, half0 in told) else -1
                y = GROUP[1] + side * (ring + 0.030)
            for (x0, y0, half0) in told:                      # one lamp on another: the names one below the other
                if abs(x - x0) < half + half0 and abs(y - y0) < 0.05 + 0.05 * percents:
                    y = y0 + (0.05 + 0.05 * percents) * (1 if (y0 > GROUP[1] if ring else y0 < 0.5) else -1)
            told.append((x, y, half))
            _write(f, NAMES[k], (x, y + 0.014), 0.030, lights((x, y), lamps))
            if percents:
                _write(f, percent(s.want[k]), (x, y + 0.060), 0.026, lights((x, y + 0.046), lamps))

    def draw_question(self, f: Frame) -> None:
        ring = 0.055 if self.lesson["off"] is not None else 0.0
        self._draw_names(f, self.lesson["stage"], ring=ring)
        if ring:
            f.ring(GROUP, ring, 0.0040, NIGHT, over=True)

    def draw_page(self, f: Frame, page: int, seconds: float) -> None:
        w = self.lesson
        s, here = w["stage"], lights(GROUP, w["stage"].lamps())
        if self._page() == "paint":
            show = min(max(seconds - 0.8, 0) / 0.4, 1)
            f.text("ánh sáng: cộng thêm", (LEFT[0], 0.845), 0.032, IVORY, show)
            f.text("màu vẽ: giữ bớt lại", (CARD[0] + CARD[2] / 2, 0.845), 0.032, IVORY, show)
            return
        self._draw_names(f, s, room=(0.0, 0.19, 1.12, 0.90), ring=0.070 if self._own() else 0.020)          # over the guess of the class and the line of what was built
        self._draw_sum(f, here, (*w["pair"], w["third"]))
        burns = here[s.want > 0]
        if self._own():
            f.ring(GROUP, 0.055, 0.0040, NIGHT if max(here) > 0.3 else IVORY, over=True)
            if min(burns, default=0) > SAME * max(here) > 0.1:                             # done: all of them are in the ring
                f.ring(GROUP, 0.070, 0.0040, NIGHT, over=True)
        else:
            f.ring(GROUP, 0.020, 0.0030, NIGHT if max(here) > 0.3 else MIST, over=True)

    def _draw_sum(self, f: Frame, here, order) -> None:
        """What falls into the ring, lamp by lamp, written like a sum. These patches are the clean colours."""
        x, y = 1.27, 0.285
        f.plate((1.12, 0.215, 0.60, 0.655), NIGHT, 0.80, corner=0.03, edge=(0.34, 0.35, 0.42), r=0.0010)
        for n, k in enumerate(order):
            part = np.zeros(3)
            part[k] = here[k]
            at = x, y + 0.125 * n + 0.02
            if n:
                f.text("+", (1.165, at[1] + 0.013), 0.032, MIST)
            _patch(f, k, at, 0.036, part)
            f.text(NAMES[k], (x + 0.080, at[1] - 0.004), 0.029, align="start")
            f.text(percent(here[k]) if here[k] > 0.005 else "tắt" if self.lesson["stage"].want[k] == 0 else "0%",
                   (x + 0.080, at[1] + 0.040), 0.026, MIST, align="start")
        y += 0.385
        f.line([(1.15, y - 0.012), (1.69, y - 0.012)], 0.0016, MIST, over=True)
        f.text("=", (1.165, y + 0.098), 0.032, MIST)
        f.disc((x + 0.006, y + 0.085), 0.060, shown(here), over=True)
        f.ring((x + 0.006, y + 0.085), 0.060, 0.0012, MIST, over=True)
        f.text(colour_name(here), (x + 0.088, y + 0.097), 0.030, align="start")

    @staticmethod
    def rehearsal() -> Script:
        red = ((0.42, 0.46), (0.50, 0.70), (0.68, 0.64), (0.76, 0.50), *[(0.76, 0.50)] * 5)
        green = ((1.36, 0.44), (1.30, 0.66), (1.02, 0.48), *[(1.02, 0.48)] * 4)
        return Script([Move(1.2, 8.6, red), Move(4.0, 8.6, green)],
                      [(8.5, "next"), (10.6, "choose:0"), (11.6, "next"), (15.2, "next")], 19.0)

    def facts(self) -> dict:
        s = self.stage
        held = [g.lamp for g in s.grips.values() if g.lamp is not None]
        return {"lamps": s.lamps().tolist(), "down": list(s.down), "held": held,
                "middle": lights(s.at.mean(0), s.lamps()).tolist()}


SCENE = Light


def _apart(a, b) -> np.ndarray:
    """Two places near a and b where both discs are whole, clear of the words, and do not touch."""
    low, high = np.array([FAR + 0.03, 0.46]), np.array([ASPECT - FAR - 0.03, 0.55])
    old = np.array([a, b], float)
    new = np.clip(old, low, high)
    if math.dist(*new) < 2 * FAR + 0.02:
        middle = np.clip(new.mean(0), low + (FAR + 0.01, 0), high - (FAR + 0.01, 0))
        side = (FAR + 0.01) * (1 if old[0][0] <= old[1][0] else -1)
        new = np.array([middle - (side, 0), middle + (side, 0)])
    return new


def _mark(f: Frame, at, radius: float, r: float, part: float = 1.0) -> None:
    """A ring for a hand, that is seen on a white place as well as on the black stage."""
    f.ring(at, radius, r + 0.0022, NIGHT, 0.7, over=True, part=part)
    f.ring(at, radius, r, IVORY, 0.95, over=True, part=part)


def _write(f: Frame, words: str, at, cap: float, ground) -> None:
    """Dark letters on a bright disc, light ones on a dark place or on deep red and blue."""
    r, g, b = SHOW * np.asarray(ground, float)
    f.text(words, at, cap, NIGHT if 0.21 * r + 0.72 * g + 0.07 * b > 0.20 else IVORY)


def _patch(f: Frame, k: int, at, radius: float, light) -> None:
    """A clean disc of one lamp's light with the mark of the lamp around it."""
    x, y = at
    a = np.linspace(0, 2 * math.pi, 73)
    if max(light) > 0.005:
        f.disc(at, radius, shown(light), over=True)
    if k == RED:
        t = np.arange(16) * 2 * math.pi / 16
        q = np.stack([np.cos(t), np.sin(t)], 1)
        ends = np.stack([q * (radius + 0.005), q * (radius + 0.013)], 1).reshape(-1, 2) + (x, y)
        f.lines(ends, 0.0018, (*IVORY, 0.9), np.arange(0, 32, 2), over=True)
    elif k == GREEN:
        for t in np.arange(14) * 2 * math.pi / 14:
            f.disc((x + (radius + 0.010) * math.cos(t), y + (radius + 0.010) * math.sin(t)), 0.0034, IVORY, 0.9, over=True)
    else:
        r = radius + 0.010 + 0.0036 * np.sin(9 * a)
        f.line(np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1), 0.0016, IVORY, 0.9, over=True)


def _shade(w: int, h: int, lamps, card, card_on: float) -> np.ndarray:
    """SHADE for the processor. The soft light in the air is computed on a coarse grid."""
    at, wall, dark = _wall(w, h)
    air = _wider(np.swapaxes(_wider(_air(*grid(80, 45), lamps), w), 0, 1), h)
    seen = wall * (F(SHOW) * lights(at, lamps) + np.swapaxes(air, 0, 1)) + dark
    if card_on > 0:
        u, v = (at[..., 0] - F(CARD[0])) / F(CARD[2]), (at[..., 1] - F(CARD[1])) / F(CARD[3])
        on = (u > 0) & (u < 1) & (v > 0) & (v < 1)
        sheet = _at(card, u[on], v[on])
        seen[on] += (sheet[:, :3] - seen[on]) * sheet[:, 3:] * F(card_on)
    return -np.log(np.maximum(1 - seen, F(0.0006)))


@lru_cache(maxsize=2)
def _wall(w: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What stays the same from picture to picture: the places, the grain, and the wall without a lamp."""
    x, y = grid(w, h)
    wall = _at(_grain()[..., None], x / F(ASPECT), y)
    cx, cy = x / F(ASPECT) - F(0.5), y - F(0.45)
    dark = np.float32([0.0021, 0.0020, 0.0030]) * (1 - 1.5 * (cx * cx + cy * cy))[..., None]
    return np.stack([x, y], -1), wall, (wall * dark).astype(F)


def _wider(a: np.ndarray, n: int) -> np.ndarray:
    """(h, w, channels) with n columns."""
    x = np.clip((np.arange(n, dtype=F) + F(0.5)) * F(a.shape[1] / n) - F(0.5), 0, a.shape[1] - 1.001)
    i = x.astype(int)
    x = (x - i)[None, :, None].astype(F)
    return a[:, i] * (1 - x) + a[:, i + 1] * x


def _at(a: np.ndarray, u, v) -> np.ndarray:
    """Between the pixels of a (h, w, channels) at u, v = 0..1."""
    h, w = a.shape[:2]
    x, y = np.clip(u * w - F(0.5), 0, w - 1.001), np.clip(v * h - F(0.5), 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    x, y = (x - i)[..., None], (y - j)[..., None]
    return ((a[j, i] * (1 - x) + a[j, i + 1] * x) * (1 - y) + (a[j + 1, i] * (1 - x) + a[j + 1, i + 1] * x) * y).astype(F)


def _noise(rng, h: int, w: int, cells: int) -> np.ndarray:
    """Soft random numbers 0..1, `cells` of them over the height."""
    a = rng.random((cells + 1, round(cells * w / h) + 2, 1)).astype(F)
    u, v = np.meshgrid((np.arange(w, dtype=F) + F(0.5)) / w, (np.arange(h, dtype=F) + F(0.5)) / h)
    return _at(a, u, v)[..., 0]


@lru_cache(maxsize=1)
def _grain() -> np.ndarray:
    """A wall that was plastered by hand: what it gives back, of every colour alike, 0.70..1."""
    rng = np.random.default_rng(3)
    h, w = 360, 640
    u, v = np.meshgrid((np.arange(w, dtype=F) + F(0.5)) / w, (np.arange(h, dtype=F) + F(0.5)) / h)
    bend = [0.05 * (_noise(rng, h, w, 5) - 0.5) for _ in range(2)]                         # strokes of the trowel
    strokes = _at(_noise(rng, h, w, 34)[..., None], (0.3 * u + 0.2 * v + bend[0]) % 1, (v + 0.25 * u + bend[1]) % 1)[..., 0]
    a = 0.62 * strokes + 0.24 * _noise(rng, h, w, 9) + 0.14 * _noise(rng, h, w, 170)
    out = (0.70 + 0.30 * np.clip((a - 0.22) / 0.5, 0, 1)).astype(F)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=3)
def _card(one: int, two: int) -> np.ndarray:
    """A sheet of paper with a coat of paint `one` and a coat of paint `two` that share a place, under white light. Linear RGB
    and how much of the sheet covers the wall. Every coat multiplies: twice as thick is once more."""
    n = 256
    rng = np.random.default_rng([3, one, two])
    x, y = np.meshgrid(*[(np.arange(n, dtype=F) + F(0.5)) / n * 2 - 1] * 2)
    seen = np.float32([0.80, 0.77, 0.69]) * (0.93 + 0.07 * _noise(rng, n, n, 90))[..., None]
    for k, side in ((one, -1), (two, 1)):
        dx, dy = x - F(0.27 * side), y - F(0.05 * side)
        a, r = np.arctan2(dy, dx), np.hypot(dx, dy)
        turn = rng.uniform(0, 6.28, 3)
        edge = 0.53 + sum(size * np.sin(m * a + b) for size, m, b in zip((0.018, 0.012, 0.006), (3, 5, 11), turn))
        thick = 0.82 + 0.30 * _noise(rng, n, n, 12) + 0.35 * _step(-0.07, 0.0, r - edge)
        thick *= 1 - _step(-0.016, 0.016, r - edge)
        seen = seen * np.float32(PAINT[k]) ** thick[..., None]
    q = np.hypot(np.maximum(np.abs(x) - 0.90, 0), np.maximum(np.abs(y) - 0.90, 0))
    out = np.concatenate([seen, (1 - _step(0.06, 0.08, q))[..., None]], -1).astype(F)
    out.setflags(write=False)
    return out


def warm(seed: int) -> None:
    """Before the wall is lit: what is computed once."""
    _grain()
    for two in (RED, GREEN), (GREEN, BLUE), (RED, BLUE):
        _card(*two)
