"""One lesson at a time: input, steps, the scene and its three states. Agent-owned (system side).

    s = Session("field")
    s.advance(source, elapsed, now)          once for every picture
    frame = s.frame()                        what the wall shows; the laptop shows the same, smaller
    s.do("next")                             a key or a button

A live source (mouse, camera) is asked once per picture and lives in the time of the computer. A script lives in the time
of the scene: it is asked at every step, so the same script gives the same scene at 30, 60 or 240 pictures a second.

States: EXPLORE -next-> PREDICT -next, after an answer or `skip`-> EXPLAIN page 0, 1, ... -next-> EXPLORE. What is drawn in
the last two comes from the snapshot that the scene made in ask(). The simulation of EXPLORE stands still meanwhile.

A question may take a second to compute. With `patience` (the window sets it) it is made in pieces, a few milliseconds in every
picture: until it is there the state is EXPLORE, the scene and its time stand still, and only a dark wall, a pause, a reset,
another scene and the way out are listened to. A reset or another scene drops what was begun: nothing of it can come later.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

from livewall.studio import lesson
from livewall.studio.clock import Steps
from livewall.studio.contract import CAMERA, NOTHING, SCRIPT, Answer, Controls, Hand
from livewall.studio.hub import Hub
from livewall.studio.paint import Frame
from livewall.studio.rested import Rested
from livewall.studio.scenes import make
from livewall.studio.scenes.base import DT

EXPLORE, PREDICT, EXPLAIN = "explore", "predict", "explain"
STATE_VI = {EXPLORE: "Khám phá", PREDICT: "Dự đoán", EXPLAIN: "Giải thích"}
INVITE_AGAIN = 12.0                                           # seconds without a hand
BACK = 0.6                                                    # seconds: see _where_it_rested
AWHILE = 0.5                                                  # seconds: a hand that is lost for less was there all the time
ASKING = "Đang chuẩn bị câu hỏi, đợi một chút"
WHY = "Lớp đã chọn. Hỏi vì sao trước, rồi bấm E để xem giải thích"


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
        self._now = None                                      # the clock of the program, if it has one
        self.patience: float | None = None                    # seconds of computing in one picture; None: until it is done
        self.timer = time.perf_counter                        # what it is measured with
        self.asking = None                                    # the question that is being made
        self.switch(key)

    # ------------------------------------------------ scenes
    def switch(self, key: str) -> None:
        self.scene = make(key, seed=self.seed, amount=self.look.amount, calm=self.look.calm)
        self.key = key
        self._fresh_start()

    def reset(self) -> None:
        if self.asking is not None:                           # a look that waited for the question
            self._dress()
        self.scene.reset()
        self._fresh_start()

    def _fresh_start(self) -> None:
        self.state, self.page = EXPLORE, 0
        self.question = self.answer = self.over = self.asking = None
        self.text, self.rest, self.at_place = "", 0.0, None
        self.since = self.time                                # when this state or page began
        self.shown = self.time                                # when this scene began: it comes out of the dark
        self.alone, self.busy = INVITE_AGAIN, 0.0
        self.paused = self.pinch = False
        self.said = ""
        self.clock.paused, self.clock.left = False, 0.0
        self.forget()

    def forget(self, pins: bool = True) -> None:
        """From now on only what a hand does after this moment counts."""
        self.hub.forget(pins, *([self._now()] if self._now else []))

    def set_look(self, **change) -> None:
        self.look = replace(self.look, **change)
        if self.asking is None:                               # else when the question is there: it is made from a scene that stands still
            self._dress()

    def _dress(self) -> None:
        self.scene.calm = self.look.calm
        self.scene.set_amount(self.look.amount)

    # ------------------------------------------------ keys and buttons
    def do(self, what: str) -> None:
        """next, skip, pause, reset, black, pin, pinch, scene:<key>, choose:<i>, act:<key>."""
        name, _, arg = what.partition(":")
        if name == "black":
            self.black = not self.black
            self.forget(pins=False)                           # in the dark a hand does nothing (_step), and what it did there
                                                              # does not go on in the light
        elif name == "scene":
            self.switch(arg)
        elif name == "reset":
            self.reset()
        elif name == "pause":
            self.paused = self.clock.paused = not self.paused
            if not self.paused:
                self.forget(pins=False)                       # what the hands did meanwhile does not count
                self.said = ASKING if self.asking is not None else self.said
        elif self.paused:
            self.said = "Đang tạm dừng: bấm Space để chạy tiếp"
        elif self.asking is not None:
            self.said = ASKING
        elif name in ("next", "skip"):
            self._next(name == "skip")
        elif name == "choose" and self.state == PREDICT and int(arg) < len(self.question.options):
            self.answer, self.said = Answer(int(arg)), WHY
            self.rest = -math.inf                             # a hand that lies on a choice does not change it back
        elif name == "pin":
            self._pin()
        elif name == "pinch":
            self.pinch = not self.pinch
        elif name == "act":
            self.said = self.scene.act(arg) or self.said
            pages = next((a.pages for a in self.scene.actions if a.key == arg), ())
            if self.state == EXPLAIN and self.page not in pages:
                self.text = self.scene.saying() or self.text
            elif self.state == EXPLAIN:                       # it begins again: words and picture say the same
                self.text, self.since = self.scene.explain(self.page), self.time
                self.rests, self.kept = {}, None

    def _pin(self) -> None:
        if self.hub.pins:
            self.hub.unpin()
            self.said = "Đã bỏ ghim"
        else:
            now = self._now() if self._now else None
            self.said = ("Đã ghim: tay kia có thể thêm nguồn thứ hai" if self.hub.pin(now=now) is not None else
                         "Chưa thấy tay nào để ghim")

    def _next(self, skip: bool) -> None:
        if self.state == EXPLORE:
            if skip:
                return
            self.asking, self.said = self.scene.asking(), ASKING
            self._prepare()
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

    def _prepare(self) -> None:
        """Go on with the question for as long as there is patience, and ask it when it is there."""
        end = None if self.patience is None else self.timer() + self.patience
        try:
            next(self.asking)
            while end is None or self.timer() < end:
                next(self.asking)
        except StopIteration as done:
            self.asking, self.question, self.answer = None, done.value, None
            self.text = self.question.text
            self._dress()
            self._enter(PREDICT)
            self.said = self.question.note

    def look_again(self) -> None:
        """The hands have been doing something else, for instance the setup of their reach: where one lies now is no choice."""
        self.lying, self.been, self.asked, self.over, self.rest = None, {}, self.time, None, 0.0

    def _enter(self, state: str) -> None:
        self.state, self.since, self.over, self.rest, self.at_place = state, self.time, None, 0.0, None
        self.lying, self.been = None if self.alone < AWHILE else {}, {}          # None: where a hand lies has still to be seen
        self.asked, self.said = self.time, ""
        self.rests, self.kept = {}, None
        self.forget(pins=False)                               # a hand that held on to something begins anew

    # ------------------------------------------------ time
    def advance(self, source, elapsed: float, now: float, clock=None) -> int:
        """Everything up to this picture. Returns the number of steps. clock: read again at every step, because the steps before
        it took time too, and a hand grows old meanwhile. Without it all of them happen at `now`."""
        script = source is not None and source.kind == SCRIPT
        self._now = None if script else clock                 # a trace has the time of the steps
        if source is not None and not script:
            at = clock() if clock else now                    # the pointer is there now, not when this picture was begun
            self.hub.take(source.poll(at), clock() if clock else now)
        if self.asking is not None and not self.paused:
            self._prepare()
        if self.asking is not None:
            self.clock.dropped += max(elapsed, 0.0)
            return 0
        steps = self.clock.due(elapsed)
        for i in range(steps):
            if script:
                self.hub.take(source.poll(self.time), self.time)
                for cue in source.cues(self.time):
                    self.do(cue)
                if self.asking is not None:                   # the trace goes on at this very moment when the question is there
                    return i
            self._step(self.time if script else clock() if clock else now)
            self.time += DT
        return steps

    def _step(self, now: float) -> None:
        self.hub.purpose, self.hub.dark = self.state, self.black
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
        """The hands of a page of the explanation, and for BACK seconds after the last one is gone a hand with the id 0 at the
        place where it rested (see rested.py): what it moves goes back there. A camera loses a hand also on its way: there
        nothing goes back before AWHILE, and a hand that comes back under a new name has rested where the one before it did."""
        before = self.kept and self.kept[0].point
        for h in hands:
            self.rests.setdefault(h.id, Rested(h.point, before)).see(h.point)
            self.kept = None
        gone = [r for id, r in self.rests.items() if not any(h.id == id for h in hands)]
        self.rests = {h.id: self.rests[h.id] for h in hands}
        if hands:
            return hands
        if gone and (at := gone[0].place()):
            source = self.hub.seen.source if self.hub.seen else CAMERA                     # none: it is just opened anew
            self.kept = Hand(0, at, tip=at), self.time + (AWHILE if source == CAMERA else 0.0)
        return (self.kept[0],) if self.kept and 0 <= self.time - self.kept[1] < BACK else ()

    def _choose(self, c: Controls) -> None:
        q = self.question
        hands = self._own(c)
        if q.options:
            hit = self._meant(hands, {h.id: lesson.pointed(q, h) for h in hands}, c.pressed)
            over = hit[0] if hit else None
            seen = hit is not None and hit[1].seen            # else the time that it rested stands still, and it does not click
            self.rest = self.rest + DT * seen if over is not None and over == self.over else 0.0
            self.over = over
            if hit and (hit[1].id in c.pressed or self.rest >= lesson.DWELL):
                self.answer, self.said = Answer(over), WHY
        elif q.place is not None and hands:
            h = hands[0]
            old = self.at_place
            if old is None or math.dist(old, h.point) > 0.030:
                self.at_place, self.rest = h.point, 0.0
            else:
                self.rest += DT * h.seen
            if h.id in c.pressed or self.rest >= 1.4 * lesson.DWELL:
                self.answer, self.said = Answer(place=h.point), WHY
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
    def saying(self) -> str:
        """The sentence at the top. When the class has chosen it is asked why, before anything is explained."""
        return lesson.why(self.text) if self.state == PREDICT and self.answer is not None else self.text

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
            lesson.sentence(f, self.saying(), min(t / 0.4, 1))
            q = self.question
            lesson.staged(f, q.staged, min(t / 0.4, 1))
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
            lesson.staged(f, self.question.staged, page=True)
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
