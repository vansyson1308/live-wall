"""What every scene can do. Agent-owned (system side).

A scene has one simulation and three states of a lesson on it. The engine calls, in this order:

    step(controls)               Khám phá: DT seconds of the simulation
    ask() -> Question            the moment is frozen. What is asked, the right answer and everything that is drawn later
                                 come from the snapshot that is made here, never from a table
    question_step()              DT seconds while the question is there. For a scene whose question is not quite what was
                                 going on: it goes over to it, and then stands still
    explain(page) -> str         Giải thích, page 0, 1, ...: the sentence for the wall. A page that says "Chỉ đổi một
                                 điều" or "Chỉ thêm một điều" changes exactly one thing against the page before it
    explain_step(controls)       DT seconds of that page. A hand with the id 0 is nobody any more: see engine._where_it_rested
    saying() -> str | None       the sentence of this page again, if a key has changed what is true
    resume()                     back to Khám phá

    draw(frame, part)            the art, in every state. part: 0..1 between the last two steps
    draw_question(frame), draw_page(frame, page, seconds)      arrows, probes and labels over it: canvas units, few words

The sentence, the options and the choice of the class are drawn by the engine (lesson.py), the same way in all scenes.
`calm` asks for less motion, `amount` for fewer particles: neither may change a number that is taught.
"""
from __future__ import annotations

from dataclasses import dataclass

from livewall.studio.contract import Controls, Question
from livewall.studio.inputs.script import Script
from livewall.studio.paint import Frame

DT = 1 / 120


def finish(pieces):
    """What a generator returns in the end."""
    while True:
        try:
            next(pieces)
        except StopIteration as end:
            return end.value


@dataclass(frozen=True)
class Action:
    """Something only this scene can do: a button on the laptop, and a key for it."""
    key: str
    label: str
    pages: tuple = ()                                         # of the explanation, that begin again after this key


class Scene:
    key = title = invite = ""
    needs = "hands"                                           # which provider the camera has to run: hands or pose
    pages = 1
    actions: tuple[Action, ...] = ()

    def __init__(self, seed: int = 1, amount: float = 1.0, calm: bool = False):
        self.seed, self.amount, self.calm = seed, amount, calm
        self.reset()

    # ------------------------------------------------ the simulation
    def reset(self) -> None:
        raise NotImplementedError

    def step(self, c: Controls) -> None:
        raise NotImplementedError

    def act(self, key: str) -> str | None:
        """An action was chosen. Returns one line for the laptop."""
        return None

    def set_amount(self, amount: float) -> None:
        self.amount = amount

    # ------------------------------------------------ the lesson
    def asking(self):
        """The question, in small pieces: a generator that yields again and again while it computes and returns the Question.
        Between two pieces the window goes on, so that a dark wall and the way out never wait for it. It works on copies: what
        it needs of the scene it takes before its first yield, and it changes the scene (`lesson`) only after its last one. So it
        can be dropped at any moment, and nothing of it is left. A scene that asks at once has only `ask`."""
        return self.ask()
        yield                                                 # makes this a generator too

    def ask(self) -> Question:
        """The same question, all at once."""
        return finish(self.asking())

    def question_step(self) -> None:
        pass

    def explain(self, page: int) -> str:
        raise NotImplementedError

    def explain_step(self, c: Controls) -> None:
        pass

    def saying(self) -> str | None:
        return None

    def resume(self) -> None:
        pass

    # ------------------------------------------------ the picture
    def draw(self, frame: Frame, part: float = 1.0) -> None:
        raise NotImplementedError

    def draw_question(self, frame: Frame) -> None:
        pass

    def draw_page(self, frame: Frame, page: int, seconds: float) -> None:
        pass

    @staticmethod
    def rehearsal() -> Script:
        """The trace of the tour: 15 to 20 seconds, with one question and what comes out when one thing is changed."""
        raise NotImplementedError

    def facts(self) -> dict:
        """Numbers of the simulation for the tests and for `--self-test`. Not for the wall."""
        return {}
