"""Unit tests of `python -m livewall dot-check` (livewall/dotcheck.py). The camera here is a homography of its own and
blurs the projector's picture; where light lands is known without the calibration that is judged."""
import json
import math

import cv2
import numpy as np
import pytest

from livewall import dotcheck as dc, hardware
from livewall.__main__ import build_parser, main
from livewall.projector import PROJ_H, PROJ_W
from test_hardware import MARKS_M, Room, _patterns, _run, room_file, sim  # noqa: F401  (two are fixtures)

W, H = 960, 540
KEYSTONE = np.array([[0.62, 0.03, 70.0], [-0.02, 0.60, 55.0], [-3e-5, 2e-5, 1.0]])      # camera px <- projector px
PX_PER_M = 200.0                                                                       # of the wall, seen straight on


def _room(H_cam=KEYSTONE):
    """A calibration that says: light lands where H_cam puts it, and the camera sees PX_PER_M pixels for each metre."""
    s = PX_PER_M
    return {"H_cam_from_proj": np.asarray(H_cam).tolist(), "image_size": [W, H], "width_m": 3.0, "height_m": 1.5,
            "H_img_from_world": [[s, 0, 180.0], [0, -s, 420.0], [0, 0, 1.0]]}


def _camera(true=KEYSTONE, change=None, noise=1.0, light=170.0, size=(W, H)):
    """capture(pattern): 40 grey levels of room light, the projector's light on it. change(img, n): what else happens in
    picture n (0 is the white one, 1 the dark one)."""
    rng, n = np.random.default_rng(3), iter(range(1000))

    def capture(pattern):
        img = cv2.warpPerspective(pattern.astype(np.float32) / 255, true, size, flags=cv2.INTER_LINEAR)
        img = 40 + light * cv2.GaussianBlur(img, (0, 0), 1.2)
        if change:
            img = change(img, next(n))
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255)
        return cv2.cvtColor(np.rint(img).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return capture


def _shift(dx, dy):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])


def test_light_where_the_calibration_says():
    res = dc.check(_camera(), _room())
    assert (res["seen"], res["seen_in_quarters"], res["reason"]) == (24, [6, 6, 6, 6], None)
    assert res["mean_camera_err_px"] < 0.1 and res["of_seen_camera_err_px"]["max"] < 0.25
    text = "\n".join(dc.lines(res))
    assert "24 of 24 dots were seen" in text and "DIAGNOSTIC" in text and "Q-26" in text and "AGAIN" not in text
    assert res["status"].startswith("diagnostic")


def test_a_moved_camera_is_measured_in_all_three_units():
    """5 camera px to the right: 5 px, 2.5 cm on this wall, and in projector px by the size of its pixels there."""
    res = dc.check(_camera(_shift(3, 4) @ KEYSTONE), _room())
    assert res["mean_camera_err_px"] == pytest.approx(5, abs=0.05)
    assert res["mean_wall_err_cm"] == pytest.approx(100 * 5 / PX_PER_M, abs=0.03)
    want = [np.linalg.norm(cv2.perspectiveTransform(np.array([[np.array(d["expected_px"]) + (3, 4)]]),
                                                    np.linalg.inv(KEYSTONE))[0, 0] - d["projector_px"])
            for d in res["each"]]
    assert res["mean_projector_err_px"] == pytest.approx(np.mean(want), abs=0.1) and np.mean(want) > 7
    assert res["common_shift_px"] == pytest.approx([3, 4], abs=0.05)
    text = "\n".join(dc.lines(res))
    assert "CALIBRATE AGAIN: the dots are 5.0 camera px off, all in the same direction" in text


def test_a_far_dot_is_still_its_own_dot():
    """Off by more than half the way to the next dot: it is measured, not taken for the next one."""
    res = dc.check(_camera(_shift(80, 0) @ KEYSTONE), _room())
    assert res["mean_camera_err_px"] == pytest.approx(80, abs=0.2) and res["seen"] == 24


def test_an_error_that_is_no_shift_is_not_called_one():
    turn = np.array([[math.cos(0.02), -math.sin(0.02), 0], [math.sin(0.02), math.cos(0.02), 0], [0, 0, 1]])
    middle = _shift(W / 2, H / 2)
    res = dc.check(_camera(middle @ turn @ np.linalg.inv(middle) @ KEYSTONE), _room())
    text = "\n".join(dc.lines(res))
    assert "CALIBRATE AGAIN" in text and "same direction" not in text


def test_covered_dots_are_said_and_are_no_small_error():
    def cover(x0):
        def change(img, n):
            img[:, x0:] = 40
            return img
        return change
    res = dc.check(_camera(change=cover(740)), _room())
    assert res["seen"] == 20 and res["seen_in_quarters"] == [6, 4, 6, 4] and res["mean_camera_err_px"] < 0.1
    text = "\n".join(dc.lines(res))
    assert text.count("- not seen") == 4 and "projector px 1220,60: no new light" in text
    res = dc.check(_camera(change=cover(560)), _room())
    assert res["seen"] < 20 and res["reason"] == f"{res['seen']} of 24 dots were seen, 20 are needed"
    assert all(res[f"mean_{k}"] is None for k in ("camera_err_px", "projector_err_px", "wall_err_cm"))
    assert res["of_seen_camera_err_px"]["mean"] < 0.1                       # it is said, but not as the result
    text = "\n".join(dc.lines(res))
    assert "NOT a result" in text and "NO RESULT: " in text and "DIAGNOSTIC" not in text


def test_every_quarter_of_the_picture_counts():
    dots = [dc.Dot(tuple(p), (0.0, 0.0), None if i in (0, 1, 2) else (1.0, 0.0), "covered" if i < 3 else None, 1.0, 1.0,
                   1.0) for i, p in enumerate(dc.places().tolist())]
    res = dc.summary(dots, (W, H))
    assert res["seen"] == 21 and res["seen_in_quarters"] == [3, 6, 6, 6] and res["mean_camera_err_px"] is None
    assert res["reason"] == "only 3 dots were seen top left, 4 are needed in every quarter of the picture"


@pytest.mark.parametrize("what, why", [
    ("reflection", "more than one spot"), ("lamp", "room light changed"), ("half", "partly covered"),
    ("edge", "cut off"), ("nothing", "no new light")])
def test_a_spot_that_is_not_the_dot_alone_is_not_scored(what, why):
    dark = np.full((H, W), 40.0, np.float32)
    img = dark.copy()
    cv2.circle(img, (300, 200), 5, 200, -1)
    if what == "reflection":
        cv2.circle(img, (700, 300), 5, 160, -1)
    elif what == "lamp":
        img[:, 500:] += 80
    elif what == "half":
        img[:, 297:] = 40
    elif what == "edge":
        img = np.roll(img, -298, 1)
        img[:, 480:] = 40
    elif what == "nothing":
        img = dark + 5
    got, reason = dc.find_dot(img, dark, area=250.0 if what == "half" else 80.0)
    assert got is None and why in reason


def test_a_faint_reflection_and_another_exposure_do_not_matter():
    def change(img, n):
        return img * 0.8 + 6 if n % 2 and n > 1 else img      # 0 is the white picture, 1 the dark one
    ghost = _camera(change=change)
    res = dc.check(ghost, _room())
    assert res["seen"] == 24 and res["mean_camera_err_px"] < 0.1


def test_a_poster_edge_does_not_pull_the_dot_aside():
    """Half of every dot lies on paper that reflects three times as much light."""
    x = np.round([d["expected_px"][0] for d in dc.check(_camera(), _room())["each"]][:6]).astype(int)
    paper = np.ones((H, W), np.float32)
    for v in x:
        paper[:, v:v + 40] = 3

    def change(img, n):
        return 40 + (img - 40) * paper / 3
    res = dc.check(_camera(change=change), _room())
    assert res["seen"] == 24 and res["of_seen_camera_err_px"]["max"] < 0.35


def test_other_pixels_than_those_of_the_calibration_are_refused():
    with pytest.raises(ValueError, match="1280x720, the calibration was made at 960x540"):
        dc.check(_camera(size=(1280, 720)), _room())


def test_the_dots_are_not_what_the_calibration_used():
    at = dc.places()
    assert at.shape == (24, 2) and at.min() - dc.RADIUS > 0 and ((PROJ_W, PROJ_H) - at.max(0) > dc.RADIUS).all()
    lit = np.argwhere(dc.pattern(at[7]) > 127)
    assert lit.mean(0)[::-1] == pytest.approx(at[7], abs=0.01) and dc.pattern().max() == 0


# ---------------------------------------------------------------- the command
def test_the_command_measures_and_keeps_the_file(sim, room_file, monkeypatch, tmp_path, capsys):  # noqa: F811
    room, out = Room(monkeypatch, _patterns(sim)), tmp_path / "dots1.json"
    before = room_file.read_bytes()
    assert _run("dot-check", "--calib", str(room_file), "--display", "1", "--out", str(out)) == 0
    said, res = capsys.readouterr().out, json.loads(out.read_text())
    assert res["reason"] is None and res["mean_camera_err_px"] < 1 and "DIAGNOSTIC" in said and "Traceback" not in said
    truth = sim.cam_from_proj(np.array([d["projector_px"] for d in res["each"]]))
    assert np.abs(truth - [d["seen_px"] for d in res["each"]]).max() < 0.5        # the simulator knows where they are
    assert room.released == 1 and ("close", hardware.PROJECTOR) in room.events and room_file.read_bytes() == before
    m = json.loads((tmp_path / "dots1.json.manifest.json").read_text())
    assert m["kind"] == "dots" and m["complete"] and m["calibration"]["name"] == room_file.name
    assert _run("dot-check", "--calib", str(room_file), "--display", "1", "--out", str(out)) == 2     # not overwritten
    assert json.loads(out.read_text()) == res


def test_a_camera_that_stops_leaves_no_file(sim, room_file, monkeypatch, tmp_path, capsys):  # noqa: F811
    room, out = Room(monkeypatch, _patterns(sim), frames=200), tmp_path / "dots1.json"
    assert _run("dot-check", "--calib", str(room_file), "--display", "1", "--out", str(out)) == 1
    assert "the camera stopped" in capsys.readouterr().err and not list(tmp_path.iterdir()) and room.released == 1


def test_calibrate_does_not_call_its_fit_ac_6_1(sim, monkeypatch, tmp_path, capsys):  # noqa: F811
    Room(monkeypatch, _patterns(sim))
    px = ",".join(f"{v:.2f}" for v in sim.cam.to_img(MARKS_M).ravel())
    assert _run("calibrate", "--display", "1", "--out", str(tmp_path / "r.json"), "--marks-px", px) == 0
    said = capsys.readouterr().out
    assert "this is not AC-6.1" in said and "dot-check" in said and "reprojection error" not in said
    assert json.loads((tmp_path / "r.json").read_text())["reprojection_rms_px"] >= 0         # the key is still there


def test_parser(capsys):
    a = build_parser().parse_args(["dot-check", "--run", "last"])
    assert a.calib is None and a.settle_ms == 400 and a.webcam is None
    with pytest.raises(SystemExit) as e:
        main(["dot-check"])
    assert e.value.code == 2 and "--calib needs the file" in capsys.readouterr().err
