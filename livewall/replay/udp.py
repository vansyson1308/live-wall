"""Playback states for Penumbra: one small JSON object per UDP datagram, to this computer only. Agent-owned.

    say = teller(trial)
    with Sender(7000) as s:
        s.show(**say(playback, now))        # as often as the loop likes, also while paused
    print(s.report())                       # for the operator

This is the only file of LiveWall that sends anything. Only `--renderer penumbra` of `replay` and of `studio`
(livewall/studio/penumbra.py, another format) loads it. It needs the standard library and never leaves 127.0.0.1. The fields and their limits: integrations/penumbra/packet.schema.json.

Penumbra keeps the last number of every channel until another one comes. So what is absent must never look like data:

- What is not known is left out, and a flag that is always there says so: `valid` for x_m, y_m, u and v_down,
  `speed_valid` for vx_mps and vy_mps.
- `epoch` counts how often the history was thrown away (restart, seek, another trial), `run` the unbroken stretches of
  measured positions. Both are in every packet, so losing the packet at a reset or in a gap joins nothing: a line may
  only be drawn between two positions of the same epoch and run. `reset` marks the first packet of an epoch.
- `seen` is 1 as soon as anything was measured up to t_s. Without it a picture could not say why there is no ball.
- `seq` goes on while the playback is paused. A receiver that sees no new `seq` for 200 ms has lost its sender.
  `end` says that the sender is leaving, so that nobody has to wait for that.
- u and v_down are the position in the marked rectangle, 0 to 1 from its left and its top edge: for a diagram, not for a
  picture that lies on the wall. `projection_valid` is 0 until there is such a mapping. The diagram has some room around
  the rectangle (ROOM). A position further out is not valid, `outside` says why. It is not moved to the edge.

Whole numbers stay below 2**24 and all others are multiples of 1/4096 below 4096: Penumbra's channels (float64) and
shaders (float32) hold both exactly.

The newest state is sent when the last packet is old enough. Nothing waits in a queue and nothing is sent again. A packet
that was sent proves nothing about a picture, and UDP does not tell when one is lost.
"""
from __future__ import annotations

import json
import math
import socket
import time

VERSION = 1
HOST, PORT = "127.0.0.1", 7000
COUNT = 1 << 24                  # session, seq, epoch and run start again at 0 here
STEP = 4096
ROOM = 0.125, 0.25               # the diagram goes on this far at the sides, above and below, in sizes of the rectangle
MAX_HZ = 100.0                   # a loop at 60 Hz gets every state out
FAREWELL = 3                     # packets with `end`: one may get lost


def packet(*, session: int, seq: int, epoch: int, run: int, t_s: float, playing: bool, rect, xy=None, velocity=None,
           seen: bool = False, synthetic: bool = False, video: bool = False, dark: bool = False, reset: bool = False,
           end: bool = False) -> dict:
    """The fields of one datagram. xy, velocity: wall metres, y up; None or not finite: not known. rect: x and y of the
    bottom left mark, width and height of the marked rectangle (timeline.Trial.rect). seen: something was measured before.
    synthetic: calculated. video: from a film, not from a camera at the wall. dark: show nothing at all."""
    width, height = _exact(rect[2]), _exact(rect[3])
    if not (width and height and width > 0 and height > 0):
        raise ValueError(f"the marked rectangle has no size: {rect!r}")
    flags = {"playing": playing, "valid": 0, "outside": 0, "seen": seen, "speed_valid": 0, "projection_valid": 0,
             "synthetic": synthetic, "video": video, "dark": dark, "reset": reset, "end": end}
    out = {"v": VERSION, "session": session % COUNT, "seq": seq % COUNT, "epoch": epoch % COUNT, "run": run % COUNT,
           **{k: int(bool(x)) for k, x in flags.items()}, "width_m": width, "height_m": height}
    t = _exact(t_s)
    if t is not None and t >= 0:
        out["t_s"] = t
    at, speed = _known(xy), _known(velocity)
    if at and not in_diagram(xy, rect):
        out |= {"outside": 1, "seen": 1}
    elif at:
        out |= {"valid": 1, "seen": 1, "x_m": at[0], "y_m": at[1], "u": _exact((xy[0] - rect[0]) / rect[2]),
                "v_down": _exact(1 - (xy[1] - rect[1]) / rect[3])}
        if speed:
            out |= {"speed_valid": 1, "vx_mps": speed[0], "vy_mps": speed[1]}
    return out


def encode(fields: dict) -> bytes:
    return json.dumps(fields, separators=(",", ":"), allow_nan=False).encode("ascii")


def in_diagram(xy, rect) -> bool:
    u, up = (xy[0] - rect[0]) / rect[2], (xy[1] - rect[1]) / rect[3]
    return -ROOM[0] <= u <= 1 + ROOM[0] and -ROOM[1] <= up <= 1 + ROOM[1]


def _exact(x) -> float | None:
    """The next multiple of 1/4096; None if there is none that float32 holds."""
    if x is None or not math.isfinite(x) or abs(x) >= STEP - 1:
        return None
    return round(float(x) * STEP) / STEP + 0.0               # + 0.0: no "-0.0"


def _known(pair) -> tuple[float, float] | None:
    if pair is None:
        return None
    a, b = _exact(pair[0]), _exact(pair[1])
    return None if a is None or b is None else (a, b)


def teller(trial):
    """What to show of this trial (timeline.Trial): (playback, now, dark) -> the arguments of Sender.show. A run of the
    trial that leaves the diagram and comes back counts as two: the way between was not shown."""
    starts, run, before, runs = {a for a, _ in trial.runs}, 0, False, []
    for i, xy in enumerate(trial.xy.tolist()):               # numpy's False would make `run` a number of numpy: no JSON
        here = _known(xy) is not None and in_diagram(xy, trial.rect)
        run += here and (not before or i in starts)
        before = here
        runs.append(run)

    def say(p, now: float, dark: bool = False) -> dict:
        state = trial.at(p.at(now))
        return {"t_s": state.t, "playing": p.running(now), "rect": trial.rect, "xy": state.xy_m, "velocity": state.v_mps,
                "run": 0 if state.row is None else runs[state.row], "epoch": p.epoch, "seen": bool(state.trail),
                "synthetic": trial.synthetic, "video": trial.video, "dark": dark}
    return say


class Sender:
    packet = staticmethod(packet)                            # another format replaces these two
    goodbye = {"xy": None, "velocity": None, "playing": False}

    def __init__(self, port: int = PORT, clock=time.monotonic):
        if not 1 <= port <= 65535:
            raise ValueError(f"port {port}: needs 1 to 65535")
        self.port, self._clock = port, clock
        self.session = int(time.time()) % COUNT              # a later replay has a higher number
        self.seq = self.sent = self.failed = 0
        self.problem = ""                                    # of the last packet that was refused
        self._epoch = self._last = self._state = None
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setblocking(False)
        self._socket.connect((HOST, port))                   # sends nothing; a closed port is reported to us from now on

    def show(self, *, epoch: int = 0, **state) -> bool:
        """Send this state (see `packet`), unless the last packet left less than 1/MAX_HZ ago: then the next call brings
        a newer one. Returns whether it left. A socket that refuses is counted and does not stop the playback."""
        now = self._clock()
        if self._socket is None or self._last is not None and now - self._last < 1 / MAX_HZ:
            return False
        self._last, state = now, dict(state, epoch=epoch)
        gone = self._send(state, reset=epoch != self._epoch)
        self._state = state                                  # it was a packet, so `close` can say goodbye with it
        if gone:
            self._epoch = epoch
        return gone

    def close(self) -> None:
        """Say goodbye and close. A receiver that misses it notices the silence."""
        if self._socket is None:
            return
        if self._state is not None:
            for _ in range(FAREWELL):
                self._send(self._state, end=True, **self.goodbye)
        self._socket.close()
        self._socket = None

    def __enter__(self) -> "Sender":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _send(self, state: dict, **more) -> bool:
        self.seq += 1
        data = encode(self.packet(session=self.session, seq=self.seq, **(state | more)))
        try:
            self._socket.send(data)
        except OSError as e:
            self.failed += 1
            self.problem = ("nothing listens on this port" if isinstance(e, (ConnectionRefusedError, ConnectionResetError))
                            else e.strerror or str(e))
            return False
        self.sent += 1
        return True

    def report(self) -> str:
        """For the operator. It never says that something was seen, because nothing here can know that."""
        return (f"{self.sent} packets sent to {HOST}:{self.port}" + (f", {self.failed} refused" if self.failed else "")
                + (f" (the last one: {self.problem})" if self.problem else "")
                + ". A sent packet is no proof of a picture: look at the window of Penumbra")
