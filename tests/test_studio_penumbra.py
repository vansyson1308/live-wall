"""livewall/studio/penumbra.py: every packet is whole, nothing old or unknown looks like news, nothing of a person is in it, and
the project in integrations/penumbra/studio fits it. The project itself is tested in the real program: test_engine.py there."""
import argparse
import json
import math
import re
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_studio_camera import Windows

from livewall import projector_lock
from livewall.replay import udp
from livewall.studio import app, cli, lesson, penumbra, text, wall
from livewall.studio.contract import ASPECT, CAMERA, MOUSE, Hand, Observation
from livewall.studio.engine import Look, Session
from livewall.studio.inputs.mouse import Mouse
from livewall.studio.inputs.script import Move, Script
from livewall.studio.scenes import field

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "integrations" / "penumbra" / "studio"
SCHEMA = json.loads((KIT / "packet.schema.json").read_text(encoding="utf-8"))
LOW = Look(amount=0.17)


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def ear():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        yield s


def heard(ear):
    out = []
    ear.setblocking(False)
    try:
        while True:
            out.append(json.loads(ear.recvfrom(65536)[0]))
    except BlockingIOError:
        return out


def wrong(p):
    """Why a packet does not fit packet.schema.json; empty if it does."""
    out = [f"{k}: missing" for k in SCHEMA["required"] if k not in p] + [f"{k}: unknown" for k in p if k not in SCHEMA["properties"]]
    for name, rule in SCHEMA["properties"].items():
        v = p.get(name, 0)
        ok = isinstance(v, (int, float)) and not isinstance(v, bool)
        if ok and "const" in rule:
            ok = v == rule["const"]
        elif ok and "enum" in rule:
            ok = v in rule["enum"]
        elif ok:
            ok = rule["minimum"] <= v <= rule["maximum"] and (isinstance(v, int) if rule["type"] == "integer" else abs(v * 4096 - round(v * 4096)) < 0.03)
        if not ok and name in p:
            out.append(f"{name}: {v!r}")
    return out


HANDS = Script([Move(1.0, 9.0, ((0.42, 0.72), (0.60, 0.50), (0.60, 0.50)), ((3.0, 5.0),)), Move(2.0, 9.0, ((1.55, 0.70), (1.20, 0.50)))], [], 99.0)
STORY = [("nobody", 0.95, ""), ("one hand", 1.75, ""), ("two hands", 2.8, ""), ("one is stronger", 4.9, ""), ("the question", 5.8, "next"),
         ("chosen", 6.8, "choose:1"), ("equal", 8.6, "next"), ("one is twice as strong", 11.0, "next"), ("in flight", 13.5, "next"),
         ("a free probe", 15.0, "next"), ("back", 15.4, "next"), ("the question beside the middle", 17.4, "next"),
         ("why", 17.8, "choose:0"), ("to the nearer one", 20.6, "next"), ("paused", 20.8, "pause"), ("black", 21.0, "black")]


def story(ear):
    """What the sender says in one lesson: {moment: packet}, and the goodbye."""
    clock, s = Clock(), Session("field", 1, LOW)
    out, HANDS.begin = {}, 0.0
    with penumbra.Sender(ear.getsockname()[1], clock) as send:
        send.session = 12
        t = 0.0
        for name, until, key in STORY:
            if key:
                s.do(key)
            while t < until - 1e-9:
                s.advance(HANDS, 0.05, clock.now)
                t, clock.now = t + 0.05, clock.now + 0.05
                send.picture(s, clock.now)
            out[name] = heard(ear)[-1]
    out["goodbye"] = heard(ear)[-1]
    return out


@pytest.fixture(scope="module")
def told():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as ear:
        ear.bind(("127.0.0.1", 0))
        return story(ear)


# ---------------------------------------------------------------- the format
def test_the_schema_the_sender_and_the_project_name_the_same_fields():
    assert SCHEMA["required"] == list(SCHEMA["properties"]) == list(penumbra.FIELDS)
    project = (KIT / "project" / "project.ron").read_text(encoding="utf-8")
    used = set(re.findall(r'"packets:(\w+)"', project))
    assert penumbra.FIELDS.keys() - used == penumbra.UNREAD - {"check"}, "what only a person looks at"
    assert used <= penumbra.FIELDS.keys()
    params = re.findall(r"^// @param (\w+)", (KIT / "project" / "receiver.wgsl").read_text(encoding="utf-8"), re.M)
    bound = {name.split(".")[0] for name in re.findall(r'"([\w.]+)": "packets:', project)}
    assert set(params) - bound == {"stale", "hold", "max_lag", "max_hz"} and bound <= set(params)


def test_the_packets_of_a_lesson_are_the_ones_in_the_fixtures(told):
    kept = {p.pop("moment"): p for p in map(json.loads, (KIT / "fixtures" / "packets.jsonl").read_text(encoding="utf-8").splitlines())}
    assert list(kept) == list(told)
    for name, p in told.items():
        assert wrong(p) == [] and p.keys() == kept[name].keys(), name
        assert p["check"] == penumbra.check(p) and kept[name].pop("check") == penumbra.check(kept[name] | {"check": 0}), name
        # another computer rounds another way, by a step or two
        assert all(abs(p[k] - v) <= (0 if isinstance(penumbra.FIELDS[k][0], int) else 3 / 4096) for k, v in kept[name].items()), name


def test_the_receiver_adds_up_the_same_fields_in_the_same_order():
    code = (KIT / "project" / "receiver.wgsl").read_text(encoding="utf-8")
    project = (KIT / "project" / "project.ron").read_text(encoding="utf-8")
    comes = dict(re.findall(r'"([\w.]+)": "packets:(\w+)"', project))
    total = code[code.index("fn total()"):code.index("return i32(n >> 8u)")]
    order = []
    for name, part in re.findall(r"params\.(\w+)(?:\.([xyzw]+))?", total):
        size = re.search(rf"^// @param {name} (?:vec(\d))?", code, re.M)[1]
        order += [comes[name]] if not size else [comes[f"{name}.{'xyzw'.index(k)}"] for k in part or "xyzw"[:int(size)]]
    assert order == [k for k in penumbra.FIELDS if k not in penumbra.UNREAD]
    unscaled = re.findall(r"params\.(\w+)", next(line for line in total.splitlines() if "whole(" in line))
    assert unscaled == [k for k, span in penumbra.FIELDS.items() if span == penumbra.WHOLE and k != "check"]


def test_a_bad_packet_does_not_fit_the_schema():
    bad = [json.loads(line) for line in (KIT / "fixtures" / "refused.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(bad) == 9 and all(wrong({k: v for k, v in p.items() if k != "why"}) for p in bad), [p["why"] for p in bad]


def test_every_packet_is_whole_and_small_and_float32_tells_every_step(told):
    for name, p in told.items():
        assert p.keys() == penumbra.FIELDS.keys(), name
        for k, v in p.items():
            at = float(np.float32(v)) * (1 if isinstance(v, int) else 4096)
            assert abs(at - round(v * (1 if isinstance(v, int) else 4096))) < (1e-9 if isinstance(v, int) else 0.2), (name, k)
        assert len(udp.encode(p)) < 1472, "one Ethernet frame, although it never leaves the computer"


def test_nothing_of_a_person_goes_out(told):
    """Places on the canvas and what the lesson shows. No score, no side, no joint, no name, no text at all."""
    assert not [k for k in penumbra.FIELDS if re.search("score|side|joint|name|face|image|mirror", k)]
    assert all(isinstance(v, (int, float)) for p in told.values() for v in p.values())


# ---------------------------------------------------------------- what is said when
def test_what_is_absent_is_zero_and_a_flag_says_so(told):
    slot = {k: v for k, v in told["nobody"].items() if k[:2] in ("a_", "b_")}
    assert set(slot.values()) == {0} and told["nobody"]["hands"] == 0 and told["nobody"]["invite"] > 0
    one = told["one hand"]
    assert (one["hands"], one["a_on"], one["b_on"], one["invite"]) == (1, 1, 0, 0) and one["b_x"] == 0
    lessons = [k for k in penumbra.FIELDS if re.match("p_|q_|probe|grain|way|one|two|sum|say|opts|o[123]_|guess", k)]
    assert not any(one[k] for k in lessons) and not any(told["back"][k] for k in (*lessons, "mid_on", "mid_x", "staged_row"))
    assert told["the question"]["moving"] == 1 and told["the question"]["a_on"] == 1, "the lights go over to the two sources"
    for name in ("chosen", "equal"):
        assert not any(told[name][k] for k in (*slot, "moving")), "then they stand, and no source of a hand is left"


def test_hands_sources_and_strengths(told):
    p = told["two hands"]
    assert (p["hands"], p["a_on"], p["b_on"], p["fresh"], p["sample"]) == (2, 1, 1, 1, 1) and p["fresh_ms"] < 20
    assert p["a_turn"] * p["b_turn"] == -1 and p["a_age"] > p["b_age"] > 0.7
    q = told["one is stronger"]
    assert q["a_s"] > 2.0 and q["b_s"] == 1.0
    assert (q["a_x"], q["a_y"]) == pytest.approx((0.60, 0.50), abs=0.01)


def test_the_lesson_is_the_one_of_the_studio(told):
    ask, equal, twice, fly = (told[k] for k in ("the question", "equal", "one is twice as strong", "in flight"))
    assert (ask["state"], ask["opts"], ask["chosen"]) == (1, 3, 0) and told["chosen"]["chosen"] == 2
    assert (equal["state"], equal["page"], equal["still"], equal["sum_on"], equal["way_on"]) == (2, 0, 1, 0, 0) and equal["guess"] > 0
    long = [math.dist((p[f"{k}_x0"], p[f"{k}_y0"]), (p[f"{k}_x1"], p[f"{k}_y1"])) for p, k in ((equal, "one"), (equal, "two"), (twice, "one"),
                                                                                           (twice, "two"))]
    assert long[0] == pytest.approx(long[1], abs=0.001) and long[3] == pytest.approx(2 * long[2], abs=0.001)
    assert sorted((twice["p_s"], twice["q_s"])) == [1.0, 2.0] and twice["sum_on"] == 1 and twice["still"] == 0
    assert twice["grain_x"] > twice["probe_x"] + 0.05 and twice["way_x1"] == twice["grain_x"], "it goes to the stronger one, on the right"
    assert fly["still"] == 1 and fly["way_on"] == 1 and abs(fly["way_y1"] - fly["way_y0"]) > 0.05


def test_the_question_beside_the_middle_and_what_was_built_for_it(told):
    ask, go = told["the question beside the middle"], told["to the nearer one"]
    middle = [(ask[f"p_{k}"] + ask[f"q_{k}"]) / 2 for k in "xy"]
    assert ask["mid_on"] == 1 and [ask["mid_x"], ask["mid_y"]] == pytest.approx(middle, abs=0.001)
    assert math.dist((ask["probe_x"], ask["probe_y"]), middle) > 0.08 and told["the question"]["mid_on"] == 0
    near = min("pq", key=lambda s: math.dist((ask["probe_x"], ask["probe_y"]), (ask[f"{s}_x"], ask[f"{s}_y"])))
    a, b = (math.dist((go["grain_x"], go["grain_y"]), (go[f"{s}_x"], go[f"{s}_y"])) for s in (near, "q" if near == "p" else "p"))
    assert a < b and a < math.dist((ask["probe_x"], ask["probe_y"]), (ask[f"{near}_x"], ask[f"{near}_y"])) - 0.03, "it has gone there"
    assert go["mid_on"] == 1 and go["p_s"] == go["q_s"] == 1
    rows = penumbra.rows()
    assert ask["staged_row"] == 0 or rows[ask["staged_row"]].startswith("Ví dụ dựng lại: "), "nothing was changed, or it is said"
    assert rows[go["staged_row"]] == "Ví dụ dựng lại" or ask["staged_row"] == 0
    say = told["why"]["say"]
    assert "Vì sao?" in " ".join(rows[say:say + told["why"]["lines"]]) and rows[ask["say"]].startswith("Hai nguồn mạnh bằng nhau")


def test_the_way_of_the_grain_is_straight_so_two_ends_are_enough():
    """Between two equal sources, or on the line through both: symmetry keeps it on a line, wherever the hands were."""
    scene = field.Field(1, 0.1)
    for at in (((0.5, 0.5), (1.3, 0.5)), ((0.6, 0.3), (1.2, 0.7)), ((0.9, 0.25), (0.9, 0.75)), ((0.7, 0.7), (1.0, 0.4))):
        scene.last = list(at)
        aside = bool(scene.ask().snapshot["aside"])
        for page in (0 if aside else 1, 2):
            scene.explain(page)
            way = scene.lesson["path"]
            a, b = (np.array(p) for p in penumbra._ends(way))
            u = (b - a) / np.hypot(*(b - a))
            assert np.abs((way - a) @ [-u[1], u[0]]).max() < 1e-6
            along = (way - a) @ u
            assert along.min() > -1e-3 or page == 2, "and it never goes back behind its start"


def test_paused_black_and_goodbye(told):
    assert (told["paused"]["paused"], told["paused"]["dark"]) == (1, 0)
    assert told["black"]["dark"] == 1 and told["black"]["seq"] > told["paused"]["seq"]
    assert told["goodbye"]["end"] == 1 and told["goodbye"]["seq"] == told["black"]["seq"] + udp.FAREWELL


def test_a_new_beginning_is_a_new_epoch_and_the_time_only_goes_up(ear):
    clock, s = Clock(), Session("field", 1, LOW)
    HANDS.begin = 0.0
    with penumbra.Sender(ear.getsockname()[1], clock) as send:
        for act in ("", "", "reset", "", "next", "black", "black", "reset", "scene:field"):
            if act:
                s.do(act)
            s.advance(HANDS, 0.05, clock.now)
            clock.now += 0.05
            send.picture(s, clock.now)
        got = heard(ear)
    assert [p["epoch"] for p in got] == [1, 1, 2, 2, 2, 2, 2, 3, 4]
    assert [p["reset"] for p in got] == [1, 0, 1, 0, 0, 0, 0, 1, 1]
    assert [p["t_ms"] for p in got] == [50 * i for i in range(1, 10)] and [p["seq"] for p in got] == list(range(1, 10))


def test_numbers_that_go_round_and_numbers_that_are_none():
    p = penumbra.packet(session=udp.COUNT + 5, seq=udp.COUNT, epoch=3, t_ms=udp.COUNT - 1, a_x=math.nan, a_s=math.inf, bright=-3, state=2, p_y=0.1)
    assert (p["session"], p["seq"], p["t_ms"]) == (5, 0, udp.COUNT - 1) and wrong(p) == []
    assert (p["a_x"], p["a_s"], p["bright"], p["p_y"]) == (0, 0, 0, round(410 / 4096, 5))
    with pytest.raises(ValueError, match="no such field"):
        penumbra.packet(session=1, seq=1, epoch=1, name=3)


def test_a_hand_that_is_not_in_the_picture_pulls_nothing_there_either():
    s, told = Session("field", 1, LOW), []
    for i, seen in enumerate((True, True, False, True)):
        s.hub.take(Observation(i + 1, 50 + i / 30, 50 + i / 30, CAMERA, (Hand(1, (0.5, 0.5), seen=seen),)))
        s.advance(None, 1 / 30, 50 + i / 30 + .01)
        told.append(penumbra.tell(s, 50 + i / 30 + .01))
    assert [p["a_on"] for p in told] == [1] * 4 and [p["a_s"] > .9 for p in told] == [True, True, False, True] and told[2]["a_s"] == 0


def test_the_age_of_the_hands_is_the_age_of_the_answer():
    s = Session("field", 1, LOW)
    s.hub.take(Observation(1, 50.0, 50.03, CAMERA, (Hand(1, (0.5, 0.5)),)))
    s.advance(None, 1 / 60, 50.1)
    p = penumbra.tell(s, 50.1)
    assert p["fresh"] and p["fresh_ms"] == pytest.approx(70) and p["a_on"] and not p["sample"]
    s.advance(None, 1 / 60, 50.4)
    p = penumbra.tell(s, 50.4)
    assert not p["fresh"] and p["fresh_ms"] == pytest.approx(370) and not p["a_on"] and p["a_gone"] > 0 and p["hands"] == 0


def test_a_pinned_source_says_so():
    s = Session("field", 1, LOW)
    s.hub.take(Observation(1, 50.0, 50.0, MOUSE, (Hand(1, (0.5, 0.5)),)))
    s.advance(None, 1 / 60, 50.0)
    s.do("pin")
    s.advance(None, 1 / 60, 50.01)
    p = penumbra.tell(s, 50.01)
    assert {(p[f"{k}_on"], p[f"{k}_pin"]) for k in "ab" if p[f"{k}_on"]} == {(1, 1)}
    s.do("pin")
    s.advance(None, 1 / 60, 50.02)
    p = penumbra.tell(s, 50.02)
    assert not any(p[f"{k}_on"] and p[f"{k}_pin"] for k in "ab")


# ---------------------------------------------------------------- the words
def test_every_sentence_of_the_scene_is_on_the_sheet_and_the_sheet_is_up_to_date():
    done = subprocess.run([sys.executable, "tools/make_penumbra_words.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    rows = penumbra.rows()
    assert rows[1:7] == ("Chưa nhận được Studio", "Chuyển động mẫu", "tổng = 0", "×2", "Giơ tay để gọi ánh sáng", "giữa")
    assert not text.missing("".join(rows)) and len(rows) < 100
    assert penumbra.find("Hai nguồn mạnh bằng nhau. Ở chính giữa, một hạt đang đứng yên sẽ bắt đầu đi về đâu?")[1] == 2
    assert penumbra.find("Một câu không có ở đây") == penumbra.find("") == (0, 0), "no words, never wrong ones"


def test_the_sizes_in_the_shaders_are_those_of_the_studio():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import make_penumbra_words as sheet
    finally:
        sys.path.pop(0)

    def consts(name):
        code = (KIT / "project" / name).read_text(encoding="utf-8")
        return {k: eval(v, {"vec3f": lambda *a: a}) for k, v in re.findall(r"^const (\w+) = (.+?);", code, re.M)}
    w = consts("wall.wgsl")
    same = {k: getattr(lesson, k) for k in ("CAP", "SAFE", "PLATE_H", "PLATE_Y", "GUESS_CAP", "GUESS_Y", "STAGED_CAP", "STAGED_Y", "IVORY", "TURQUOISE", "MIST", "DARK")}
    same |= {"CORAL": field.CORAL, "CORE": field.CORE, "CAP_PX": sheet.CAP, "ROW_PX": sheet.ROW, "FOOT_PX": sheet.FOOT}
    assert {k: w[k] for k in same} == same and w["ASPECT"] == pytest.approx(ASPECT)
    for name, phrase in (("SAMPLE", "Chuyển động mẫu"), ("ZERO", "tổng = 0"), ("TWICE", "×2"), ("INVITE", field.Field.invite), ("MIDDLE", "giữa")):
        assert penumbra.find(phrase) == (w[name], 1)
    assert w["SAMPLE_W"] == pytest.approx(text.width("Chuyển động mẫu", 1), abs=0.01)
    assert consts("preview.wgsl") == {"ROW_PX": sheet.ROW, "ROW": penumbra.find("Chưa nhận được Studio")[0]}
    stars = consts("stars.wgsl")
    assert (stars["EPS"], stars["PULL"], stars["CORE"]) == (field.EPS, field.PULL, field.CORE), "one law of attraction"


def test_the_project_stays_on_this_computer_and_takes_no_screen_by_itself():
    """And its note has only letters that the editor of a Penumbra without the Inter typeface can draw: another one ends it."""
    code = (KIT / "project" / "project.ron").read_text(encoding="utf-8")
    nodes = {m[1]: m[0] for m in re.finditer(r'^        "/(\w+)": .*$', code, re.M)}
    assert '"lan": false' in nodes["packets"] and '"port": 7015' in nodes["packets"] and penumbra.PORT == 7015 != udp.PORT
    assert '"active": false' in nodes["projector"] and "display" not in nodes["projector"] and '"window": true' in nodes["preview"]
    assert nodes["about"].isascii() and "7015" in nodes["about"]
    assert not re.search(r"chan\.http|tex\.video|tex\.ndi|tex\.screen|script|C:\\\\|/home|/Users", code)
    files = {p.name for p in (KIT / "project").iterdir()}
    assert files == set(re.findall(r'"file": "([\w.]+)"', code)) | {"project.ron"}


# ---------------------------------------------------------------- the command
def _args(*more):
    p = argparse.ArgumentParser()
    cli.add_arguments(p)
    return p.parse_args([str(m) for m in more])


@pytest.mark.parametrize("more, why", [("--renderer penumbra --display 1", "bỏ --display"), ("--renderer penumbra --display-pos 0,0", "bỏ --display"),
                                       ("--port 7015", "--renderer penumbra"), ("--renderer penumbra --port 80", "1024"),
                                       ("--renderer penumbra --input pose", "Vũ điệu lực hút"),
                                       ("--renderer penumbra --input script --tour", "bỏ --tour")])
def test_what_does_not_go_together_is_refused_before_anything_opens(more, why, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_windows", lambda *a: pytest.fail("a window"))
    assert cli.main(_args(*more.split())) == 2 and why in capsys.readouterr().err


def test_it_asks_first_and_holds_the_projector_meanwhile(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", type("Desk", (), {"isatty": lambda self: True})())
    with pytest.raises(wall.Refused, match="Chưa lấy"):
        with wall.lent(ask=lambda q: ""):
            pass
    asked = []
    with wall.lent(ask=lambda q: asked.append(q) or "c"):
        with pytest.raises(projector_lock.Busy, match="studio --renderer penumbra"):
            with projector_lock.hold("calibrate"):
                pass
        with pytest.raises(wall.Refused, match="Một lệnh LiveWall khác"):
            with wall.taken(1):
                pass
    assert "Penumbra" in asked[0] and "`projector`" in capsys.readouterr().out
    with projector_lock.hold("calibrate"):
        pass
    monkeypatch.setattr(sys, "stdin", None)
    with pytest.raises(wall.Refused, match="gõ đồng ý"):
        with wall.lent(ask=lambda q: "c"):
            pass


def test_no_other_scene_while_penumbra_draws(ear):
    s, port = Session("field", 1, LOW), ear.getsockname()[1]
    with penumbra.Sender(port) as send:
        studio = app.Studio(s, Mouse(), Windows(), sender=send)
        studio.turn(studio.clock(), 1 / 60)
        scene = s.scene
        studio.do("scene:field")
        assert s.scene is scene and "chỉ có cảnh" in s.said
        assert studio._look(0.0).wall == f"Penumbra, cổng {port}"
    assert heard(ear)[0]["studio"] == penumbra.VERSION


def test_a_closed_port_does_not_stop_the_lesson_and_the_panel_says_it(ear):
    port = ear.getsockname()[1]
    ear.close()
    clock, s = Clock(), Session("field", 1, LOW)
    HANDS.begin = 0.0
    with penumbra.Sender(port, clock) as send:
        for _ in range(20):
            s.advance(HANDS, 0.05, clock.now)
            clock.now += 0.05
            send.picture(s, clock.now)
            state = send.status()
    if sys.platform != "win32":                               # Windows need not tell
        assert send.failed and state == "Penumbra chưa mở" and "bị từ chối" in send.words()
    assert send.seq >= 20


def test_the_replay_and_the_studio_do_not_take_each_others_packets():
    replay = json.loads((ROOT / "integrations/penumbra/fixtures/packets.jsonl").read_text(encoding="ascii").splitlines()[1])
    assert "v" in replay and "studio" not in replay and "v" not in penumbra.FIELDS
