"""One lesson at a time: input, steps, the scene and its three states. Agent-owned (system side).

    s = Session("field")
    s.advance(source, elapsed, now)          once for every picture
    frame = s.frame()                        what the wall shows; the laptop shows the same, smaller
    s.do("next")                             a key or a button

A live source (mouse, camera) is asked once per picture and lives in the time of the computer. A script lives in the time
of the scene: it is asked at every step, so the same script gives the same scene at 30, 60 or 240 pictures a second.

States: EXPLORE -next-> PREDICT -next, after an answer or `skip`-> EXPLAIN page 0, 1, ... -next-> EXPLORE. What is drawn in
the last two comes from the snapshot that the scene made in ask(). The simulation of EXPLORE stands still meanwhile.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from livewall.studio import lesson
from livewall.studio.clock import Steps
from livewall.studio.contract import CAMERA, NOTHING, SCRIPT, Answer, Controls, Hand
from livewall.studio.hub import Hub
from livewall.studio.paint import Frame
from livewall.studio.scenes import make
from livewall.studio.scenes.base import DT

EXPLORE, PREDICT, EXPLAIN = "explore", "predict", "explain"
STATE_VI = {EXPLORE: "Khám phá", PREDICT: "Dự đoán", EXPLAIN: "Giải thích"}
INVITE_AGAIN = 12.0                                           # seconds without a hand
RESTED, SLOW, BACK, WAY = 0.3, 0.15, 0.6, 2.0                 # s, canvas units per s, s, s: see _where_it_rested
SWAY, ROUND = 0.5, 0.07                                       # so many seconds in so small a circle is a place too
AWHILE = 0.5                                                  # seconds: a hand that is lost for less was there all the time


@dataclass(frozen=True)
class Look:
    """How the wall looks, never what is taught."""
    amount: float = 1.0
    calm: bool = False
    bright: float = 1.0


class Session:
    def __init__(self, key: str = "field", seed: int = 1, look: Look = Look()):
        self.look, self.seed = look, seed
        self.hub, self.clock = Hub(), Steps(DT)
        self.black = self.paused = False
        self.time = 0.0                                       # seconds of all steps in this session
        self.pinch = False                                    # the key that stands for a pinch
        self.last_controls = NOTHING
        self.said = ""                                        # one line for the operator
        self.away = False                                     # the pointer is not on the picture: it chooses nothing there
        self.hushed = False                                   # something else is written where the invitation would be
        self.switch(key)

    # ------------------------------------------------ scenes
    def switch(self, key: str) -> None:
        self.scene = make(key, seed=self.seed, amount=self.look.amount, calm=self.look.calm)
        self.key = key
        self._fresh_start()

    def reset(self) -> None:
        self.scene.reset()
        self._fresh_start()

    def _fresh_start(self) -> None:
        self.state, self.page = EXPLORE, 0
        self.question = self.answer = self.over = None
        self.text, self.rest, self.at_place = "", 0.0, None
        self.since = self.time                                # when this state or page began
        self.shown = self.time                                # when this scene began: it comes out of the dark
        self.alone, self.busy = INVITE_AGAIN, 0.0
        self.paused = self.pinch = False
        self.said = ""
        self.clock.paused, self.clock.left = False, 0.0
        self.hub.forget()

    def set_look(self, **change) -> None:
        self.look = replace(self.look, **change)
        self.scene.calm = self.look.calm
        self.scene.set_amount(self.look.amount)

    # ------------------------------------------------ keys and buttons
    def do(self, what: str) -> None:
        """next, skip, pause, reset, black, pin, pinch, scene:<key>, choose:<i>, act:<key>."""
        name, _, arg = what.partition(":")
        if name == "black":
            self.black = not self.black
        elif name == "scene":
            self.switch(arg)
        elif name == "reset":
            self.reset()
        elif name == "pause":
            self.paused = self.clock.paused = not self.paused
            if not self.paused:
                self.hub.forget(pins=False)                   # what the hands did meanwhile does not count
        elif self.paused:
            self.said = "Đang tạm dừng: bấm Space để chạy tiếp"
        elif name in ("next", "skip"):
            self._next(name == "skip")
        elif name == "choose" and self.state == PREDICT and int(arg) < len(self.question.options):
            self.answer = Answer(int(arg))
            self.rest = -math.inf                             # a hand that lies on a choice does not change it back
        elif name == "pin":
            self._pin()
        elif name == "pinch":
            self.pinch = not self.pinch
        elif name == "act":
            self.said = self.scene.act(arg) or self.said
            pages = next((a.pages for a in self.scene.actions if a.key == arg), ())
            if self.state == EXPLAIN and self.page in pages:   # it begins again: words and picture say the same
                self.text, self.since = self.scene.explain(self.page), self.time
                self.rests, self.ways, self.kept = {}, {}, None

    def _pin(self) -> None:
        if self.hub.pins:
            self.hub.unpin()
            self.said = "Đã bỏ ghim"
        else:
            self.said = ("Đã ghim: tay kia có thể thêm nguồn thứ hai" if self.hub.pin() is not None else
                         "Chưa thấy tay nào để ghim")

    def _next(self, skip: bool) -> None:
        if self.state == EXPLORE:
            if skip:
                return
            self.question, self.answer = self.scene.ask(), None
            self.text = self.question.text
            self._enter(PREDICT)
            self.said = self.question.note
        elif self.state == PREDICT:
            if self.answer is None and not skip:
                self.said = "Lớp chưa chọn. Chọn hộ lớp ở đây, hoặc bấm S để bỏ qua"
                return
            self.answer = self.answer or Answer(skipped=True)
            self.page, self.text = 0, self.scene.explain(0)
            self._enter(EXPLAIN)
        elif self.page + 1 < self.scene.pages:
            self.page += 1
            self.text = self.scene.explain(self.page)
            self._enter(EXPLAIN)
        else:
            self.scene.resume()
            self.question = self.answer = None
            self.text, self.alone, self.busy = "", 0.0, 0.0
            self._enter(EXPLORE)

    def look_again(self) -> None:
        """The hands have been doing something else, for instance the setup of their reach: where one lies now is no choice."""
        self.lying, self.been, self.asked, self.over, self.rest = None, {}, self.time, None, 0.0

    def _enter(self, state: str) -> None:
        self.state, self.since, self.over, self.rest, self.at_place = state, self.time, None, 0.0, None
        self.lying, self.been = None if self.alone < AWHILE else {}, {}          # None: where a hand lies has still to be seen
        self.asked, self.said = self.time, ""
        self.rests, self.ways, self.kept = {}, {}, None
        self.hub.forget(pins=False)                           # a hand that held on to something begins anew

    # ------------------------------------------------ time
    def advance(self, source, elapsed: float, now: float) -> int:
        """Everything up to this picture. Returns the number of steps."""
        script = source is not None and source.kind == SCRIPT
        if source is not None and not script:
            self.hub.take(source.poll(now))
        steps = self.clock.due(elapsed)
        for i in range(steps):
            if script:
                self.hub.take(source.poll(self.time))
                for cue in source.cues(self.time):
                    self.do(cue)
            self._step(self.time if script else now)
            self.time += DT
        return steps

    def _step(self, now: float) -> None:
        c = self.last_controls = self.hub.step(now, DT)
        if any(not h.pinned for h in c.hands) or c.body:
            self.alone, self.busy = 0.0, self.busy + DT
        else:
            self.alone += DT
            if self.alone > INVITE_AGAIN:
                self.busy = 0.0
        if self.state == EXPLORE:
            self.scene.step(c)
        elif self.state == PREDICT:
            self.scene.question_step()
            self._choose(c)
        else:
            self.scene.explain_step(replace(c, hands=self._where_it_rested(self._own(c))))

    def _own(self, c: Controls) -> tuple[Hand, ...]:
        """The hands that somebody moves now, for the choices and the pages: no pin, and no pointer that left the picture."""
        return () if self.away else tuple(h for h in c.hands if not h.pinned)

    def _where_it_rested(self, hands) -> tuple[Hand, ...]:
        """What a hand moves on a page of the explanation stays where that hand last rested, not where it went out of the
        picture: a pointer on its way to the buttons, an arm that is let down. So such a hand is there for BACK seconds more,
        at that place: where it stood still, or, if that is longer ago than a way out takes, the middle of where it swayed.
        A camera loses a hand also on its way: there nothing goes back before AWHILE, and a hand that comes back under a new
        name has rested where the one before it did."""
        before = (self.kept[0], self.kept[1]) if self.kept else (None, -math.inf)
        for h in hands:
            way = self.ways.setdefault(h.id, deque(maxlen=round(WAY / DT)))
            way.append(h.point)
            near, slow, rest, when = self.rests.get(h.id, (h.point, 0.0, *before))
            x, y = (n + (p - n) * (1 - math.exp(-DT / 0.05)) for n, p in zip(near, h.point))
            slow = slow + DT if math.dist((x, y), h.point) < 0.05 * SLOW else 0.0
            self.rests[h.id] = (x, y), slow, *((h, self.time) if slow > RESTED else (rest, when))
            self.kept = None
        gone = [(self.rests[id][2:], way) for id, way in self.ways.items() if not any(h.id == id for h in hands)]
        self.rests, self.ways = ({h.id: d[h.id] for h in hands} for d in (self.rests, self.ways))
        if hands:
            return hands
        if gone:
            (rest, when), way = gone[0]
            at = rest.point if rest else None
            if self.time - when > WAY:
                at = _swayed(np.array(way)) or at
            if at:
                self.kept = Hand(0, at, tip=at), when, self.time + (AWHILE if self.hub.seen.source == CAMERA else 0.0)
        return (self.kept[0],) if self.kept and 0 <= self.time - self.kept[2] < BACK else ()

    def _choose(self, c: Controls) -> None:
        q = self.question
        hands = self._own(c)
        if q.options:
            hit = self._meant(hands, {h.id: lesson.pointed(q, h) for h in hands}, c.pressed)
            over = hit[0] if hit else None
            self.rest = self.rest + DT if over is not None and over == self.over else 0.0
            self.over = over
            if hit and (hit[1].id in c.pressed or self.rest >= lesson.DWELL):
                self.answer = Answer(over)
        elif q.place is not None and hands:
            h = hands[0]
            old = self.at_place
            if old is None or math.dist(old, h.point) > 0.030:
                self.at_place, self.rest = h.point, 0.0
            else:
                self.rest += DT
            if h.id in c.pressed or self.rest >= 1.4 * lesson.DWELL:
                self.answer = Answer(place=h.point)
                self.rest = 0.0

    def _meant(self, hands, on: dict, pressed) -> tuple[int, Hand] | None:
        """The first choice that a hand means. A hand that already lay on one when the question came has not chosen it. It
        does if it comes to it from elsewhere, if it clicks, or if nobody was there for AWHILE: a hand that is lost for a
        moment has another id when it is seen again."""
        if self.lying is None and (hands or self.time - self.asked > AWHILE):
            self.lying = {i: 0.0 for i in on.values() if i is not None}
        lying = self.lying or {}
        for i in list(lying):
            lying[i] = 0.0 if i in on.values() else lying[i] + DT
            if lying[i] > AWHILE or any(on.get(id) == i for id in pressed):
                del lying[i]
        for id, i in on.items():
            self.been.setdefault(id, set()).add(i)
        return next(((i, h) for h in hands for i in (on[h.id],) if i is not None and (i not in lying or len(self.been[h.id]) > 1)),
                    None)

    # ------------------------------------------------ the picture
    def frame(self) -> Frame:
        f = Frame(dark=self.black)
        if self.black:
            return f
        t = self.time - self.since
        self.scene.draw(f, self.clock.part if self.state == EXPLORE else 1.0)
        if self.state == EXPLORE:
            if self.inviting():
                lesson.invitation(f, self.scene.invite, self.inviting())
        elif self.state == PREDICT:
            self.scene.draw_question(f)
            lesson.sentence(f, self.text, min(t / 0.4, 1))
            q = self.question
            if q.options:
                lesson.choices(f, q, self.answer, self.over, self.rest / lesson.DWELL)
            elif self.answer is not None and self.answer.place:
                lesson.place(f, self.answer.place, 0, True)
            for h in self.last_controls.hands:
                if not h.pinned and not self.away:
                    lesson.cursor(f, h)
        else:
            self.scene.draw_page(f, self.page, t)
            lesson.sentence(f, self.text, min(t / 0.4, 1))
            if self.page == 0:
                lesson.guessed(f, self.question, self.answer, self.guessing())
        f.exposure = self.exposure()
        return f

    def inviting(self) -> float:
        """How visible the invitation is, 0..1."""
        if self.busy >= 0.6 or self.hushed:
            return 0.0
        return min(max(self.time - self.shown - 0.6, 0) / 1.2, 1) * lesson.pulse(self.time) * (1 - self.busy / 0.6)

    def guessing(self) -> float:
        """How visible the class's own answer is under the explanation, 0..1."""
        return min(max(self.time - self.since - 1.2, 0) / 0.5, 1)

    def exposure(self) -> float:
        """The operator's brightness; a scene comes out of the dark in half a second."""
        return self.look.bright * min((self.time - self.shown) / 0.5, 1.0)


def _swayed(way: np.ndarray) -> tuple[float, float] | None:
    """The middle of the last SWAY seconds in which a hand stayed in a small circle. way: a place for every step."""
    n = round(SWAY / DT)
    for end in range(len(way), n - 1, -4):
        part = way[end - n:end]
        middle = np.median(part, axis=0)                      # and not the mean: the first steps of the way out are in it
        if np.hypot(*(part - middle).T).max() <= ROUND:
            return tuple(map(float, middle))
    return None
