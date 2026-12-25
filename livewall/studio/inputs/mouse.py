"""The mouse plays the first hand. Agent-owned (system side).

The hand is where the pointer is on the picture. When the pointer goes to the buttons beside it, the hand stays where it
left, so that the teacher can press one while "the hand" holds still. It is gone when the pointer leaves the window. The left
button is a pinch. A second hand: pin the first one (key P, or the right button) and go on.
"""
from __future__ import annotations

from livewall.studio.contract import MOUSE, Hand, Observation
from livewall.studio.hub import inside


class Mouse:
    kind, name = MOUSE, "Chuột (đóng vai bàn tay)"

    def __init__(self):
        self.at = None                                        # canvas units, None: not in the window
        self.down = self.held = False                         # held: the key that stands for a pinch
        self._seq = self._id = 0
        self._was = None                                      # (time, place) of the last answer
        self._v = (0.0, 0.0)

    # ------------------------------------------------ from the window
    def move(self, xy) -> None:
        """xy in canvas units; one outside the picture is ignored: the hand stays."""
        x, y = inside(xy)
        if abs(x - xy[0]) < 1e-9 and abs(y - xy[1]) < 1e-9:
            if self.at is None:
                self._id += 1
                self._was = None
            self.at = x, y

    def leave(self) -> None:
        self.at, self.down = None, False

    def button(self, down: bool) -> None:
        self.down = down

    # ------------------------------------------------ to the hub
    def poll(self, now: float) -> Observation:
        self._seq += 1
        hands = ()
        if self.at is not None:
            if self._was is None:
                self._v = (0.0, 0.0)
            elif now > self._was[0]:
                (t, (x, y)), dt = self._was, now - self._was[0]
                k = min(dt / 0.04, 1.0)
                new = (self.at[0] - x) / dt, (self.at[1] - y) / dt
                self._v = tuple(a + (b - a) * k for a, b in zip(self._v, new))
            self._was = now, self.at
            hands = Hand(self._id, self.at, self._v, self.at, self.down or self.held),
        return Observation(self._seq, now, now, MOUSE, hands)

    def close(self) -> None:
        self.leave()
