"""The tour: every scene with its own short trace, one after the other. Agent-owned (system side)."""
from __future__ import annotations

from livewall.studio.scenes import ORDER


class Tour:
    """Feeds a Session. The traces go through the same input, simulation and lesson as a hand does."""

    def __init__(self, session, order=ORDER, again: bool = True):
        self.session, self.again = session, again
        self.left = list(order[order.index(session.key):]) if session.key in order else list(order)
        self.order, self.running, self.over = order, None, False

    def source(self, now_used):
        """The source for the next picture: the trace that runs, or that of the next scene."""
        s = self.session
        if self.running is None or self.running.over(s.time):
            if not self.left:
                if not self.again:
                    self.over = True
                    return now_used
                self.left = list(self.order)
            key = self.left.pop(0)
            if self.running is not None or key != s.key:
                s.switch(key)
            self.running = s.scene.rehearsal()
            self.running.begin = s.time
            s.hub.new_source()
        return self.running

    def stop(self) -> None:
        self.running = None


class Loop:
    """One scene's trace, again and again: `--input script` without --tour."""

    def __new__(cls, session):
        return Tour(session, (session.key,))
