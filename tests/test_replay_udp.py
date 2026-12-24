"""livewall/replay/udp.py: what is not known never looks like data, and the format is the one in integrations/penumbra."""
import json
import socket
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from livewall.replay import udp

ROOT = Path(__file__).parents[1]
KIT = ROOT / "integrations" / "penumbra"
SCHEMA = json.loads((KIT / "packet.schema.json").read_text(encoding="utf-8"))
HERE = {"session": 12, "seq": 81, "epoch": 1, "run": 1, "t_s": 0.85, "playing": True, "rect": (0.0, 0.0, 3.0, 1.5)}
STATE = {"t_s": 0.85, "playing": True, "xy": (1.5, 0.75), "rect": (0.0, 0.0, 3.0, 1.5), "run": 1, "epoch": 1}
MEASURED, SPEED = {"x_m", "y_m", "u", "v_down"}, {"vx_mps", "vy_mps"}


def wrong(value, schema, at="packet"):
    """Why `value` does not fit `schema`; empty if it fits. Only the words that packet.schema.json uses."""
    if schema is False:
        return [f"{at}: not allowed here"]
    out = []
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    kinds = {"object": isinstance(value, dict), "number": number, "integer": number and value == int(value)}
    limits = {"minimum": lambda x: value >= x, "maximum": lambda x: value <= x, "exclusiveMinimum": lambda x: value > x,
              "exclusiveMaximum": lambda x: value < x, "multipleOf": lambda x: value % x == 0}
    for word, x in schema.items():
        if word == "type":
            ok = kinds[x]
        elif word in ("const", "enum"):
            ok = number and value in (x if word == "enum" else [x])
        elif word in limits:
            ok = number and limits[word](x)
        elif word == "required":
            ok = set(x) <= set(value)
        elif word == "additionalProperties":
            ok = x is False and set(value) <= set(schema["properties"])
        elif word == "properties":
            ok = True
            for name in set(x) & set(value):
                out += wrong(value[name], x[name], name)
        elif word == "allOf":
            ok = True
            for part in x:
                out += wrong(value, part, at)
        elif word == "if":
            ok = True
            out += wrong(value, schema.get("else", {}) if wrong(value, x) else schema["then"], at)
        else:
            assert word in ("then", "else", "$schema", "title", "description"), f"this check does not know {word!r}"
            ok = True
        if not ok:
            out.append(f"{at}: {word} {x}")
    return out


def lines(name):
    return (KIT / "fixtures" / name).read_text(encoding="ascii").splitlines()


@pytest.fixture
def ear():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        s.settimeout(2)
        yield s


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


def heard(ear):
    """Every datagram that is there."""
    out = []
    ear.setblocking(False)
    try:
        while True:
            out.append(ear.recvfrom(65536)[0])
    except BlockingIOError:
        return out


def sender(ear, clock=None):
    s = udp.Sender(ear.getsockname()[1], clock or Clock())
    s.session = 12
    return s


def story(ear):
    """A short playback: two positions, a gap, a jump out of the diagram, a pause, a black picture, a restart, the end."""
    clock = Clock()
    with sender(ear, clock) as s:
        for more in ({}, {"t_s": 0.9, "xy": (1.6, 0.9), "velocity": (2.0, 3.0)}, {"t_s": 0.95, "xy": None},
                     {"t_s": 1.0, "xy": (3.4, 0.9)}, {"t_s": 1.05, "xy": (3.0, 0.0), "run": 2, "playing": False},
                     {"t_s": 1.05, "xy": (3.0, 0.0), "run": 2, "playing": False, "dark": True},
                     {"t_s": 0.0, "xy": (0, 1.8), "epoch": 2, "synthetic": True}):
            clock.now += 0.02
            assert s.show(**(STATE | more))
    return heard(ear)


def test_the_format_is_the_one_in_the_fixtures(ear):
    assert [d.decode("ascii") for d in story(ear)] == lines("packets.jsonl")


@pytest.mark.parametrize("line", lines("packets.jsonl"))
def test_a_good_packet_fits_the_schema(line):
    assert wrong(json.loads(line), SCHEMA) == []


@pytest.mark.parametrize("line", lines("refused.jsonl"))
def test_a_bad_packet_does_not_fit_the_schema(line):
    bad = json.loads(line)
    why = bad.pop("why")
    assert wrong(bad, SCHEMA), why


def test_the_position_goes_from_the_bottom_left_mark_to_the_top_left_of_the_picture():
    def uv(x, y):
        p = udp.packet(**HERE, xy=(x, y))
        return p["u"], p["v_down"]

    assert [uv(0, 0), uv(3, 0), uv(3, 1.5), uv(0, 1.5), uv(1.5, 0.375)] == [(0, 1), (1, 1), (1, 0), (0, 0), (0.5, 0.75)]
    assert uv(-0.375, 1.875) == (-0.125, -0.25) and uv(3.375, -0.375) == (1.125, 1.25)      # the corners of the diagram
    moved = udp.packet(**(HERE | {"rect": (-1.0, 0.5, 2.0, 1.0)}), xy=(-0.5, 0.75))        # the first mark is not the origin
    assert (moved["u"], moved["v_down"], moved["x_m"], moved["y_m"]) == (0.25, 0.75, -0.5, 0.75) and not wrong(moved, SCHEMA)


@pytest.mark.parametrize("xy, outside", [(None, 0), ((float("nan"), 0.5), 0), ((0.5, float("inf")), 0), ((1e9, 0.5), 0),
                                         ((-0.376, 0.5), 1), ((3.376, 0.5), 1), ((0.5, 1.876), 1), ((0.5, -0.376), 1)])
def test_a_position_that_is_unknown_or_outside_the_diagram_is_left_out_and_not_moved_to_its_edge(xy, outside):
    p = udp.packet(**HERE, xy=xy, velocity=(1.0, 2.0))
    assert (p["valid"], p["speed_valid"], p["outside"]) == (0, 0, outside)
    assert not (MEASURED | SPEED) & set(p) and wrong(p, SCHEMA) == []


@pytest.mark.parametrize("velocity", [None, (float("nan"), 1.0), (1.0, float("-inf"))])
def test_an_unknown_speed_is_left_out(velocity):
    p = udp.packet(**HERE, xy=(1, 1), velocity=velocity)
    assert p["valid"] == 1 and p["speed_valid"] == 0 and not SPEED & set(p)


@pytest.mark.parametrize("t", [float("nan"), -0.5, 1e6])
def test_an_unusable_time_is_left_out(t):
    p = udp.packet(**(HERE | {"t_s": t}))
    assert "t_s" not in p and wrong(p, SCHEMA) == []


@pytest.mark.parametrize("size", [(0, 1.5), (3, -1), (float("nan"), 1.5), (1e-9, 1.5)])
def test_a_rectangle_without_a_size_is_refused(size):
    with pytest.raises(ValueError, match="no size"):
        udp.packet(**(HERE | {"rect": (0, 0, *size)}))


def test_every_number_survives_the_way_through_float32():
    p = udp.packet(**(HERE | {"session": 2**24 - 1, "seq": 2**24 - 1, "t_s": 1234.56789, "rect": (0.123456, 0.1, 2.987654, 1.512345)}),
                   xy=(1.23456789, 0.987654321), velocity=(-3.21098765, 7.6543211))
    got = json.loads(udp.encode(p))
    assert got == p and all(struct.unpack("f", struct.pack("f", x))[0] == x for x in got.values())
    assert abs(got["x_m"] - 1.23456789) < 1.3e-4 and abs(got["t_s"] - 1234.56789) < 1.3e-4


def test_the_counts_start_again_at_zero(ear):
    clock = Clock()
    s = sender(ear, clock)
    s.seq = 2**24 - 2
    for _ in range(3):
        clock.now += 1
        s.show(**STATE)
    assert [json.loads(d)["seq"] for d in heard(ear)] == [2**24 - 1, 0, 1]


def test_it_never_sends_faster_than_its_rate_and_always_the_newest_state(ear):
    clock = Clock()
    s = sender(ear, clock)
    for ms in range(1000):                                # a loop that turns 1000 times a second
        clock.now = 100 + ms / 1000
        s.show(**(STATE | {"t_s": ms / 1000}))
    got = [json.loads(d)["t_s"] for d in heard(ear)]
    assert 90 <= len(got) <= 101 and all(b - a >= 0.0097 for a, b in zip(got, got[1:]))
    clock.now += 5                                        # a loop that stood still has nothing to catch up on
    s.show(**(STATE | {"t_s": 9}))
    s.show(**(STATE | {"t_s": 9}))
    assert [json.loads(d)["t_s"] for d in heard(ear)] == [9]


def test_a_paused_playback_goes_on_counting(ear):
    clock = Clock()
    s = sender(ear, clock)
    for _ in range(3):
        clock.now += 0.1
        s.show(**(STATE | {"playing": False}))
    got = [json.loads(d) for d in heard(ear)]
    assert [p["seq"] for p in got] == [1, 2, 3] and len({p["t_s"] for p in got}) == 1


def test_only_the_first_packet_of_an_epoch_says_reset_and_it_is_repeated_until_it_left(ear):
    clock, real = Clock(), None
    s = sender(ear, clock)

    class Full:
        def send(self, data):
            raise BlockingIOError(11, "Resource temporarily unavailable")

    for epoch, broken in ((1, False), (1, False), (2, True), (2, False), (2, False)):
        clock.now += 0.1
        real = real or s._socket
        s._socket = Full() if broken else real
        assert s.show(**(STATE | {"epoch": epoch})) is not broken
    assert [(p["epoch"], p["reset"]) for p in map(json.loads, heard(ear))] == [(1, 1), (1, 0), (2, 1), (2, 0)]
    assert (s.sent, s.failed) == (4, 1)


def test_the_farewell_has_no_position_and_a_later_call_sends_nothing(ear):
    clock = Clock()
    s = sender(ear, clock)
    s.show(**(STATE | {"velocity": (1, 1)}))
    s.close()
    s.close()
    clock.now += 1
    assert s.show(**STATE) is False
    first, *rest = [json.loads(d) for d in heard(ear)]
    assert first["valid"] == 1 and len(rest) == udp.FAREWELL
    assert all((p["end"], p["valid"], p["speed_valid"]) == (1, 0, 0) and not MEASURED & set(p) for p in rest)


def test_a_sender_that_never_showed_anything_says_nothing(ear):
    sender(ear).close()
    assert heard(ear) == []


def test_a_port_where_nobody_listens_does_not_stop_the_playback_and_is_reported():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    clock = Clock()
    with udp.Sender(port, clock) as s:
        for _ in range(10):
            clock.now += 0.1
            s.show(**STATE)
        assert s.sent + s.failed == s.seq == 10
        if sys.platform == "linux":                       # another system may not tell that nobody listens
            assert s.failed > 0
        assert "no proof of a picture" in s.report()


@pytest.mark.parametrize("port", [0, 65536, -1])
def test_a_port_that_does_not_exist_is_refused(port):
    with pytest.raises(ValueError, match="port"):
        udp.Sender(port)


def test_it_sends_to_this_computer_only(ear):
    s = sender(ear)
    assert s._socket.getpeername()[0] == udp.HOST == "127.0.0.1"
    s.close()


def test_no_other_command_loads_the_sender():
    code = ("import sys\n"
            "from livewall import app, demo, hardware, scalecheck\n"
            "from livewall.__main__ import build_parser\n"
            "from livewall.latency import video\n"
            "build_parser()\n"
            "sys.exit('livewall.replay.udp' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0
    others = [p for p in (ROOT / "livewall").rglob("*.py") if p.name != "feasibility.py" and p.parent.name != "replay"]
    assert [p.name for p in others if "udp" in p.read_text(encoding="utf-8")] in ([], ["__main__.py"])
