"""livewall/replay/udp.py: what is not known never looks like data, and the format is the one in integrations/penumbra."""
import itertools
import json
import socket
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from test_replay import Desk, _log, _run, _trial

from livewall import hardware, projector_lock
from livewall.replay import main as command
from livewall.replay import playback, timeline, udp

ROOT = Path(__file__).parents[1]
KIT = ROOT / "integrations" / "penumbra"
needs_kit = pytest.mark.skipif(not KIT.is_dir(), reason="integrations/penumbra is not there; LiveWall works without it")
SCHEMA = json.loads((KIT / "packet.schema.json").read_text(encoding="utf-8")) if KIT.is_dir() else {}    # {}: all fits
HERE = {"session": 12, "seq": 81, "epoch": 1, "run": 1, "t_s": 0.85, "playing": True, "rect": (0.0, 0.0, 3.0, 1.5)}
STATE = {"t_s": 0.85, "playing": True, "xy": (1.5, 0.75), "rect": (0.0, 0.0, 3.0, 1.5), "run": 1, "epoch": 1,
         "seen": True}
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
    """A short playback: no ball yet, two positions, a gap, a jump out of the diagram, a pause, a black picture, a restart, a film, the end."""
    clock = Clock()
    with sender(ear, clock) as s:
        for more in ({"t_s": 0.8, "xy": None, "seen": False}, {}, {"t_s": 0.9, "xy": (1.6, 0.9), "velocity": (2.0, 3.0)},
                     {"t_s": 0.95, "xy": None},
                     {"t_s": 1.0, "xy": (3.4, 0.9)}, {"t_s": 1.05, "xy": (3.0, 0.0), "run": 2, "playing": False},
                     {"t_s": 1.05, "xy": (3.0, 0.0), "run": 2, "playing": False, "dark": True},
                     {"t_s": 0.0, "xy": (0, 1.8), "epoch": 2, "synthetic": True},
                     {"t_s": 0.0, "epoch": 2, "video": True}):
            clock.now += 0.02
            assert s.show(**(STATE | more))
    return heard(ear)


@needs_kit
def test_the_format_is_the_one_in_the_fixtures(ear):
    assert [d.decode("ascii") for d in story(ear)] == lines("packets.jsonl")


@needs_kit
def test_a_good_packet_fits_the_schema():
    assert [wrong(json.loads(line), SCHEMA) for line in lines("packets.jsonl")] == [[]] * 12


@needs_kit
def test_a_bad_packet_does_not_fit_the_schema():
    bad = {p.pop("why"): p for p in map(json.loads, lines("refused.jsonl"))}
    assert len(bad) == 21 and [why for why, p in bad.items() if not wrong(p, SCHEMA)] == []


@needs_kit
def test_the_project_that_a_copy_is_made_of_has_no_display_and_its_projector_is_off():
    """Penumbra writes what the operator chose into the project that is open. This one must never have been open."""
    text = (KIT / "project" / "project.ron").read_text(encoding="utf-8")
    assert '"/projector": (kind: "out.projector", params: {"active": false}, inputs' in text and '"display"' not in text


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
    p = udp.packet(**(HERE | {"session": 2**24 - 1, "seq": 2**24 - 1, "t_s": 1234.56789,
                              "rect": (0.123456, 0.1, 2.987654, 1.512345)}),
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


def test_a_state_that_is_no_packet_does_not_take_the_goodbye_with_it(ear):
    clock = Clock()
    with pytest.raises(ValueError, match="no size"):
        with sender(ear, clock) as s:
            s.show(**STATE)
            clock.now += 1
            s.show(**(STATE | {"rect": (0, 0, 0, 1)}))
    assert [json.loads(d)["end"] for d in heard(ear)] == [0] + [1] * udp.FAREWELL


def test_a_sender_that_never_showed_anything_says_nothing(ear):
    sender(ear).close()
    assert heard(ear) == []


def test_a_port_where_nobody_listens_does_not_stop_the_playback_and_is_reported():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    clock = Clock()
    with udp.Sender(port, clock) as s:
        went = []
        for _ in range(11):
            clock.now += 0.1
            went.append(s.show(**STATE))
        assert s.sent + s.failed == s.seq == 11
        if sys.platform == "linux":                       # another system may not tell that nobody listens
            assert went[-2:] == [False, True]             # here every second one leaves all the same
            assert "nothing listens" in s.report()
        assert "no proof of a picture" in s.report()


@pytest.mark.parametrize("port", [0, 65536, -1])
def test_a_port_that_does_not_exist_is_refused(port):
    with pytest.raises(ValueError, match="port"):
        udp.Sender(port)


def test_it_sends_to_this_computer_only(ear):
    s = sender(ear)
    assert s._socket.getpeername()[0] == udp.HOST == "127.0.0.1"
    s.close()


# ---------------------------------------------------------------- the command
@pytest.fixture(scope="module")
def throw():
    return timeline.load(*command.EXAMPLE)


def said(trial, t, epoch=0, **more):
    """The packet at source time t, as it would leave."""
    p = playback.begin(trial.start_s, trial.end_s, 0.25).seek(t, 0.0)
    return json.loads(udp.encode(udp.packet(session=1, seq=1, **(udp.teller(trial)(p, 0.0) | more))))


def test_a_packet_says_what_the_trial_knows_and_nothing_else(throw):
    for i in range(0, 1000):
        t = throw.start_s + i / 1000 * (throw.end_s - throw.start_s)
        state, p = throw.at(t), said(throw, t)
        assert (p["valid"], p["speed_valid"], p["synthetic"]) == (state.xy_m is not None, state.v_mps is not None, 1)
        assert p["seen"] == bool(state.trail)
        if state.xy_m:
            assert (p["x_m"], p["y_m"], p["u"], p["v_down"]) == pytest.approx((*state.xy_m, *throw.uv(state.xy_m)), abs=2e-4)


def test_two_positions_share_a_run_exactly_if_the_native_picture_joins_them(throw):
    row = {i: said(throw, throw.t[i])["run"] for a, b in throw.runs for i in range(a, b)}
    for i, j in zip(list(row), list(row)[1:]):
        assert (row[i] == row[j]) == any(a <= i and j < b for a, b in throw.runs)


def test_a_way_outside_the_diagram_ends_the_run_also_when_no_packet_was_sent_there(tmp_path):
    trial = _trial(tmp_path, [(k, (0.5 + 0.01 * k, 1.0 if k != 20 else 1.9)) for k in range(40)])
    assert len(trial.runs) == 1
    before, there, after = (said(trial, trial.t[k]) for k in (19, 20, 21))
    assert (before["valid"], there["valid"], there["outside"], after["valid"]) == (1, 0, 1, 1)
    assert after["run"] == before["run"] + 1


def checked(ear):
    """Every packet that came. None is missing, each fits the format, and what is counted is a whole number in the text."""
    got = [json.loads(d) for d in heard(ear)]
    assert [wrong(p, SCHEMA) for p in got] == [[]] * len(got) and [p["seq"] for p in got] == list(range(1, len(got) + 1))
    parts = {"width_m", "height_m", "t_s"} | MEASURED | SPEED
    assert not [(k, x) for p in got for k, x in p.items() if type(x) is not (float if k in parts else int)]
    return got


def high(k):
    """A fall whose top, in picture 21, is at 1.9 m: 2.5 cm above the diagram."""
    return 0.5 + 0.02 * k, 1.9 - 4.905 * (k / 60 - 0.35) ** 2


RIGHT, PLAY = 0x270000, {0.1: " ", 1.3: "q"}
FLIGHTS = {"over the top": (high, PLAY, ["ball", "outside", "ball", "none"]),
           "in from one side and out at the other": (lambda k: (0.1 * k - 0.6, 1.0), PLAY, ["outside", "ball", "outside", "none"]),
           "outside all the time": (lambda k: (0.5 + 0.02 * k, 1.9), PLAY, ["outside", "none"]),
           "a jump to the top while it stands": (high, {0.1: RIGHT, 0.2: RIGHT, 0.3: RIGHT, 0.4: RIGHT, 0.5: RIGHT, 0.7: "q"},
                                                 ["ball", "outside", "ball"])}


@pytest.mark.parametrize("waited", [0.006, None], ids=["camera", "film"])
@pytest.mark.parametrize("flight", FLIGHTS)
def test_a_ball_that_leaves_the_diagram_is_sent_to_the_end_and_its_line_is_broken(ear, monkeypatch, tmp_path, flight, waited):
    way, keys, course = FLIGHTS[flight]
    log = _log(tmp_path / "p.csv", [(k, way(k)) for k in range(42)], waited=waited)
    real = socket.socket
    Desk(monkeypatch, tmp_path, keys)
    monkeypatch.setattr("socket.socket", real)
    assert _run("--log", log, "--calib", command.EXAMPLE[1], "--speed", 1, "--renderer", "penumbra", "--port",
                ear.getsockname()[1]) == 0
    seen = [(name, list(p)) for name, p in itertools.groupby(checked(ear), lambda p: "end" if p["end"] else "ball" if p["valid"]
                                                             else "outside" if p["outside"] else "none")]
    assert [name for name, _ in seen] == [*course, "end"] and len(seen[-1][1]) == udp.FAREWELL
    runs = [{p["run"] for p in packets} for name, packets in seen if name == "ball"]
    assert runs == [{i + 1} for i in range(len(runs))], "a line would go over the way outside"
    assert {p["video"] for _, packets in seen for p in packets} == {int(waited is None)}


def test_the_command_sends_what_its_own_window_shows(ear, monkeypatch, tmp_path, capsys):
    real = socket.socket
    Desk(monkeypatch, tmp_path, {0.2: " ", 0.5: "b", 0.7: "b", 0.9: "r", 1.1: " ", 1.4: "q"})
    monkeypatch.setattr("socket.socket", real)
    assert _run("--example", "--renderer", "penumbra", "--port", ear.getsockname()[1]) == 0
    got = checked(ear)
    changes = [(p["playing"], p["dark"], p["epoch"], p["end"]) for p in got]
    assert [c for i, c in enumerate(changes) if c != changes[max(i - 1, 0)] or not i] == \
        [(0, 0, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0), (1, 0, 0, 0), (1, 0, 1, 0), (0, 0, 1, 0), (0, 0, 1, 1)]
    sent, last = capsys.readouterr().out.splitlines()[-2:]
    assert "no proof of a picture" in sent
    assert "turn `active` of the node `projector` off" in last and "before the next recording" in last


@pytest.mark.parametrize("pictures", [0, 50])
def test_a_log_that_cannot_be_shown_is_not_sent(monkeypatch, tmp_path, pictures):
    Desk(monkeypatch, tmp_path, {1: "q"})                                                  # a socket is an error there
    log = _log(tmp_path / "p.csv", [(k, "no ball") for k in range(pictures)])
    if not pictures:
        log.write_text(",".join(hardware.LOG_COLUMNS) + "\n")
    assert _run("--log", log, "--calib", command.EXAMPLE[1], "--renderer", "penumbra") == 1
    assert not projector_lock.path().exists()


def test_it_is_refused_while_another_command_has_the_projector(monkeypatch, tmp_path, capsys):
    """Penumbra may show the picture on the wall, and the other command may measure there. (A socket is an error here.)"""
    d = Desk(monkeypatch, tmp_path, {1: "q"})
    with projector_lock.hold("calibrate"):
        assert _run("--example", "--renderer", "penumbra") == 2
        assert "in use by `livewall calibrate`" in capsys.readouterr().err and not d.shown
        assert _run("--example") == 0                                                # a window on this screen is no harm


def test_no_other_command_gets_the_projector_while_it_sends(ear, monkeypatch, tmp_path, capsys):
    real, codes = socket.socket, []
    d = Desk(monkeypatch, tmp_path, {1: "q"})
    monkeypatch.setattr("socket.socket", real)

    def measure():
        return hardware._exit("latency", lambda: None, projector="latency")
    monkeypatch.setattr("cv2.imshow", lambda *a: (d._show(*a), codes.append(measure())))
    assert _run("--example", "--renderer", "penumbra", "--port", ear.getsockname()[1]) == 0
    assert codes and set(codes) == {2} and "in use by `livewall replay --renderer penumbra`" in capsys.readouterr().err
    assert measure() == 0 and checked(ear)[-1]["end"] == 1


@pytest.mark.parametrize("args, why", [("--renderer penumbra --display 1", "chosen in Penumbra"), ("--port 7000", "--renderer"),
                                       ("--renderer penumbra --png out", "leave out"),
                                       ("--renderer penumbra --on-wall 0,0.7,3,0.7", "--on-wall. The projector"),
                                       ("--renderer penumbra --port 0", "port")])
def test_arguments_that_do_not_go_together_are_named(monkeypatch, tmp_path, capsys, args, why):
    Desk(monkeypatch, tmp_path, {1: "q"})
    assert _run("--example", *args.split()) != 0
    assert why in capsys.readouterr().err


def test_no_other_command_loads_the_sender():
    code = ("import sys\n"
            "from livewall import app, demo, hardware, scalecheck\n"
            "from livewall.__main__ import build_parser\n"
            "from livewall.latency import video\n"
            "build_parser()\n"
            "sys.exit('livewall.replay.udp' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0
    others = [p for p in (ROOT / "livewall").rglob("*.py") if p.name != "feasibility.py" and p.parent.name != "replay"]
    assert not [p.name for p in others if "replay.udp" in p.read_text(encoding="utf-8")]
