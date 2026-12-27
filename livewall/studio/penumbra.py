"""What Penumbra needs to draw the field: one flat JSON object of numbers per picture, to this computer only. Agent-owned.

    with Sender(7015) as send:
        send.picture(session, now)          # every turn of the studio, also while paused or black
    print(send.report())                    # for the operator

The studio decides everything: hands, the state of the lesson, places and lengths of its arrows. Penumbra
(integrations/penumbra/studio) moves its own lights by the same law and draws. It never sees a camera, and nothing of a
person goes out: no picture, no name, no score, only places on the canvas. Another format, version and port than the replay
of a throw (livewall/replay/udp.py, whose socket this uses): neither project understands the other's packets.

Penumbra keeps the last number of every channel until another one comes. So a packet always has all fields of FIELDS, and
what is absent is 0 with a flag that says so: nothing old is left to be taken for new. `epoch` goes up when the scene begins
anew, `reset` marks the first packet of it. `t_ms` is the time of the sender since its start and only goes up (it begins
again at 0 after 4.6 hours, like `seq` at 2**24): the receiver finds packets with it that waited somewhere. `fresh_ms`: how
long ago the last answer about the hands came.

Whole numbers stay below 2**24: float32 holds them exactly. All others are the nearest steps of 1/4096, written with five
decimals, and below 1000: float32 is always nearer to the right step than to the next. So the receiver can work out `check`
again from what it reads: a packet with a field that is missing, no number or damaged does not count.

The words are on a sheet that lies in the project (words.png, tools/make_penumbra_words.py). A packet names the row.
"""
from __future__ import annotations

import math
import time
from functools import lru_cache

from livewall.replay import udp
from livewall.studio import lesson, text
from livewall.studio.contract import SCRIPT
from livewall.studio.engine import EXPLAIN, EXPLORE, PREDICT

VERSION, PORT, SCENE = 2, 7015, "field"
COUNT = udp.COUNT
SHAPES = "circle", "square", "triangle", "diamond"
STATES = EXPLORE, PREDICT, EXPLAIN
FLAG, WHOLE = (0, 1), (0, COUNT - 1)
FAR = (-1.0, 3.0)                                             # places on the canvas, and a little around it
SLOTS, PLATES, ARROWS = ("a", "b"), ("o1", "o2", "o3"), ("one", "two", "sum")

# name: (smallest, largest). Two whole numbers: a whole number. The reader's side: integrations/penumbra/studio/packet.schema.json
FIELDS: dict[str, tuple] = {
    "studio": (VERSION, VERSION), "check": WHOLE, "session": WHOLE, "seq": WHOLE, "t_ms": WHOLE, "epoch": WHOLE, "reset": FLAG, "end": FLAG,
    "dark": FLAG, "paused": FLAG, "sample": FLAG, "calm": FLAG, "bright": (0.0, 2.0),
    "state": (0, 2), "page": (0, 7), "state_s": (0.0, 600.0), "moving": FLAG,
    "hands": (0, 2), "fresh": FLAG, "fresh_ms": (0, 60000)}
for _s in SLOTS:                                              # the sources: held by a hand or pinned, or fading after it
    FIELDS |= {f"{_s}_on": FLAG, f"{_s}_pin": FLAG, f"{_s}_x": FAR, f"{_s}_y": FAR, f"{_s}_vx": (-32.0, 32.0),
               f"{_s}_vy": (-32.0, 32.0), f"{_s}_s": (0.0, 8.0), f"{_s}_age": (0.0, 600.0), f"{_s}_gone": (0.0, 8.0),
               f"{_s}_turn": (-1, 1), f"{_s}_x0": FAR, f"{_s}_y0": FAR}
FIELDS |= {f"p_{k}": FAR for k in "xy"} | {f"q_{k}": FAR for k in "xy"} | {"p_s": (0.0, 8.0), "q_s": (0.0, 8.0)}
FIELDS |= {"still": FLAG, "probe_x": FAR, "probe_y": FAR}
for _s in ("grain", "zero"):
    FIELDS |= {f"{_s}_on": FLAG, f"{_s}_x": FAR, f"{_s}_y": FAR}
for _s in ("way", *ARROWS):
    FIELDS |= {f"{_s}_on": FLAG, f"{_s}_x0": FAR, f"{_s}_y0": FAR, f"{_s}_x1": FAR, f"{_s}_y1": FAR}
FIELDS |= {f"{_s}_cut": FLAG for _s in ARROWS}                # longer in truth than it is drawn
FIELDS |= {"say": (0, 99), "lines": (0, 3), "invite": (0.0, 1.0), "guess": (0.0, 1.0), "guess_row": (0, 99),
           "guess_shape": (0, 3), "guess_w": (0.0, 3.0), "opts": (0, 3)}
for _s in PLATES:
    FIELDS |= {f"{_s}_row": (0, 99), f"{_s}_shape": (0, 3), f"{_s}_x": FAR, f"{_s}_w": (0.0, 3.0)}
FIELDS |= {"over": (0, 3), "chosen": (0, 3), "rest": (0.0, 1.0), "cursors": (0, 2)}
for _s in ("c1", "c2"):
    FIELDS |= {f"{_s}_x": FAR, f"{_s}_y": FAR}
FIELDS |= {"mid_on": FLAG, "mid_x": FAR, "mid_y": FAR, "staged_row": (0, 99)}
UNREAD = {"check", "reset", "fresh", "fresh_ms"}              # the receiver has no use for the last three: they are for people


def packet(*, session: int, seq: int, epoch: int, reset: bool = False, end: bool = False, **state) -> dict:
    """All fields of one datagram. state: any of FIELDS; what is left out or not finite is 0."""
    unknown = state.keys() - FIELDS.keys()
    if unknown:
        raise ValueError(f"no such field: {sorted(unknown)}")
    state |= {"studio": VERSION, "session": session % COUNT, "seq": seq % COUNT, "epoch": epoch % COUNT, "reset": reset, "end": end}
    out = {name: _number(state.get(name, 0), *span) for name, span in FIELDS.items()}
    return out | {"check": check(out)}


def check(p: dict) -> int:
    """One number from all fields that the receiver reads, in their order; receiver.wgsl works it out in the same way."""
    n = 0
    for name, span in FIELDS.items():
        if name not in UNREAD:
            n = (n * 31 + round(p[name] * (1 if span == WHOLE else udp.STEP))) % 2 ** 32
    return n >> 8


def _number(x, low, high):
    x = float(x)
    x = min(max(x, low), high) if math.isfinite(x) else min(max(0.0, low), high)
    x = round(x) if isinstance(low, int) else round(round(x * udp.STEP) / udp.STEP, 5)
    return int(x) if x == int(x) else x                       # "0" and not "0.0": a packet has more than a hundred numbers


# ------------------------------------------------ the words
def _phrases():
    """Every sentence that the scene and its lesson can say, by asking them."""
    from livewall.studio.scenes import make
    yield "Chưa nhận được Studio"                             # Penumbra's own, for the preview: row 1
    yield "Chuyển động mẫu"
    yield "tổng = 0"
    yield "×2"
    yield make(SCENE).invite
    yield "giữa"
    yield lesson.EXAMPLE
    for at in (((0.5, 0.5), (1.3, 0.5)), ((0.9, 0.25), (0.9, 0.75))):
        scene = make(SCENE)
        for _ in range(4):                                    # the middle, beside it, the middle, on the other side of it
            scene.last = list(at)
            q = scene.ask()
            yield q.text
            yield lesson.why(q.text)
            for o in q.options:
                yield o.text
                yield lesson.guess(o.text)
            for _ in range(2):
                yield from (scene.explain(page) for page in range(scene.pages))
                scene.act("v")
            scene.resume()
    yield from (lesson.rebuilt(what) for what in scene.changes() if what)


@lru_cache(maxsize=1)
def rows() -> tuple[str, ...]:
    """The rows of the sheet. Row 0 is empty. A long sentence has several rows, one after the other."""
    out = [""]
    for phrase in dict.fromkeys(_phrases()):
        out += lesson.lines(phrase)
    return tuple(out)


@lru_cache(maxsize=64)
def find(phrase: str) -> tuple[int, int]:
    """(first row, number of rows) of a sentence. (0, 0): it is not on the sheet, so Penumbra shows no words, never others."""
    want, have = tuple(lesson.lines(phrase)) if phrase else (), rows()
    for i in range(1, len(have) - len(want) + 1):
        if want and have[i:i + len(want)] == want:
            return i, len(want)
    return 0, 0


# ------------------------------------------------ what to say about a session
def tell(s, now: float) -> dict:
    """The state of this session (engine.Session) as fields of a packet."""
    seen = s.hub.seen
    t = s.time - s.since
    clock = s.time if seen is not None and seen.source == SCRIPT else now
    age = clock - seen.result if seen is not None else math.inf
    out = {"dark": s.black or s.key != SCENE, "paused": s.paused, "calm": s.look.calm, "bright": s.exposure(),
           "sample": seen is not None and seen.source == SCRIPT, "state": STATES.index(s.state), "page": s.page, "state_s": t,
           "hands": min(len(s.last_controls.hands), 2), "fresh": s.hub.fresh(clock),
           "fresh_ms": 1000 * age if math.isfinite(age) else 60000}
    if s.key != SCENE:
        return out
    out["moving"] = moving = s.state == EXPLORE or s.scene.move > 0     # a question can move the lights first
    if moving:
        shown = sorted(s.scene.sources.values(), key=lambda x: (not x.held, x.gone))[:2]
        for name, x in zip(SLOTS, sorted(shown, key=lambda x: x.id)):
            out |= {f"{name}_{k}": v for k, v in
                    {"on": x.held, "pin": x.pinned, "x": x.xy[0], "y": x.xy[1], "vx": x.v[0], "vy": x.v[1],
                     "s": x.strength if x.seen else 0.0, "age": x.age, "gone": x.gone, "turn": x.turn, "x0": x.begun[0], "y0": x.begun[1]}.items()}
    return out | ({"invite": s.inviting()} if s.state == EXPLORE else _lesson(s, t))


def _lesson(s, t: float) -> dict:
    scene, q = s.scene, s.question
    (px, py, ps), (qx, qy, qs) = scene.strengths()
    marks = scene.marks(s.page if s.state == EXPLAIN else None, t)
    say, lines = find(s.saying())
    out = {"p_x": px, "p_y": py, "p_s": ps, "q_x": qx, "q_y": qy, "q_s": qs, "still": marks["still"], "say": say, "lines": lines,
           **_two("probe", scene.lesson["probe"])}
    for name, at in (("grain", marks["grain"]), ("zero", marks["zero"]), ("mid", marks["centre"])):
        if at:
            out |= {f"{name}_on": 1, **_two(name, at)}
    out["staged_row"] = find(lesson.rebuilt(q.staged, s.state == EXPLAIN))[0]
    for name, mark, pair in (("way", None, _ends(marks["way"])), ("one", "a", marks["a"]), ("two", "b", marks["b"]),
                             ("sum", "sum", marks["sum"])):
        if pair:
            out |= {f"{name}_on": 1, f"{name}_x0": pair[0][0], f"{name}_y0": pair[0][1], f"{name}_x1": pair[1][0],
                    f"{name}_y1": pair[1][1]}
        if pair and mark in marks["cut"]:
            out[f"{name}_cut"] = 1
    if s.state == PREDICT:
        out |= {"opts": len(q.options), "over": 0 if s.over is None else s.over + 1, "rest": s.rest / lesson.DWELL,
                "chosen": 0 if s.answer is None or s.answer.choice is None else s.answer.choice + 1}
        for name, o, (x, _, w, _) in zip(PLATES, q.options, lesson.plates(q)):
            out |= {f"{name}_row": find(o.text)[0], f"{name}_shape": SHAPES.index(o.shape), f"{name}_x": x, f"{name}_w": w}
        hands = [h.point for h in s.last_controls.hands if not h.pinned][:2]
        out["cursors"] = len(hands)
        for name, at in zip(("c1", "c2"), hands):
            out |= _two(name, at)
    elif s.page == 0 and s.answer is not None and s.answer.choice is not None:
        o = q.options[s.answer.choice]
        out |= {"guess": s.guessing(), "guess_row": find(lesson.guess(o.text))[0], "guess_shape": SHAPES.index(o.shape),
                "guess_w": lesson.guess_width(o.text)}
    return out


def _two(name: str, at) -> dict:
    return {f"{name}_x": at[0], f"{name}_y": at[1]}


def _ends(way):
    """The way of the grain is straight in every page of this scene: from where it was let go to its furthest place."""
    if way is None or len(way) < 2:
        return None
    far = ((way - way[0]) ** 2).sum(1).argmax()
    return tuple(way[0]), tuple(way[far])


class Sender(udp.Sender):
    packet = staticmethod(packet)
    goodbye: dict = {}

    def __init__(self, port: int = PORT, clock=time.perf_counter):
        super().__init__(port, clock)
        self._born, self._epoch_no, self._scene = clock(), 0, None
        self._failed, self._when = 0, 0.0                     # refusals seen by the panel, and when the last one came

    def picture(self, s, now: float) -> bool:
        """The state of this session, unless the last packet left less than 1/100 s ago."""
        scene = s.key, s.shown                                # when this scene began: a reset is a new beginning too
        if scene != self._scene:
            self._scene, self._epoch_no = scene, self._epoch_no + 1
        return self.show(epoch=self._epoch_no, t_ms=round((self._clock() - self._born) * 1000) % COUNT, **tell(s, now))

    def status(self) -> str:
        """Short, for the panel."""
        return "Penumbra chưa mở" if self.refused_lately() else f"Penumbra, cổng {self.port}"

    def refused_lately(self) -> bool:
        """The system told us in the last second that nobody listens. Windows may never tell."""
        if self.failed != self._failed:
            self._failed, self._when = self.failed, self._clock()
        return self.failed > 0 and self._clock() - self._when < 1.0

    def words(self) -> str:
        """For the operator. It never says that something was seen, because nothing here can know that."""
        bad = f", {self.failed} gói bị từ chối: chưa có chương trình nào nghe ở cổng này" if self.failed else ""
        return (f"Đã gửi {self.sent} gói tới cổng {self.port} của máy này{bad}. Gửi được chưa có nghĩa là đã có hình: nhìn cửa sổ "
                "của Penumbra")
