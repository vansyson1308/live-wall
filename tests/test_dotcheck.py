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


def _late(cam, *n, by=1):
    """For each n the camera shows picture n - by: the projector was not ready."""
    old = [np.full((H, W, 3), 40, np.uint8)] * by

    def capture(pattern):
        old.append(cam(pattern))
        i = len(old) - 1 - by
        return old[-1 - by if i in n else -1]
    return capture


def _wrong(res, true=KEYSTONE):
    """The dots with a distance that are not where their light is."""
    real = cv2.perspectiveTransform(np.array([[d["projector_px"] for d in res["each"]]]), true)[0]
    return [i for i, d in enumerate(res["each"]) if d["seen_px"] and np.linalg.norm(d["seen_px"] - real[i]) > 1]


def test_light_where_the_calibration_says():
    res = dc.check(_camera(), _room())
    assert (res["seen"], res["seen_in_quarters"], res["reason"]) == (24, [6, 6, 6, 6], None)
    assert res["mean_camera_err_px"] < 0.1 and res["of_seen_camera_err_px"]["max"] < 0.25
    text = "\n".join(dc.lines(res))
    assert "24 of 24 dots were seen" in text and "within the limit" in text and "MOVED" not in text
    assert "mean of 24 of 24 dots 0.0" in text and "far off" not in text and "NOT IN PLACE" not in text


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
    assert "MOVED: 24 of the 24 dots are off by about the same, 3.0 camera px to the right and 4.0 down" in text


def test_a_far_dot_is_still_its_own_dot():
    """Off by more than half the way to the next dot: it is measured, not taken for the next one."""
    res = dc.check(_camera(_shift(80, 0) @ KEYSTONE), _room())
    assert res["mean_camera_err_px"] == pytest.approx(80, abs=0.2) and res["seen"] == 24


def test_an_error_below_ours_is_not_worth_a_word_and_the_gate_does_not_decide_that():
    text = {dx: "\n".join(dc.lines(dc.check(_camera(_shift(dx, 0) @ KEYSTONE), _room()))) for dx in (0.3, 2.0, 2.5)}
    assert ["MOVED" in text[dx] for dx in text] == [False, True, True]
    assert ["OVER THE LIMIT" in text[dx] for dx in text] == [False, False, True]


@pytest.mark.parametrize("width, off, within", [(960, 2.2, True), (960, 2.3, False), (1280, 2.95, True),
                                                (1280, 3.05, False), (1920, 4.4, True), (1920, 4.6, False)])
def test_the_limit_of_ac_6_1_is_one_of_a_picture_1280_px_wide(width, off, within):
    """Q-26: the mean of the dots, camera px scaled to that width."""
    dots = [{"projector_px": at.tolist(), "expected_px": [100.0, 100.0], "seen_px": [100.0, 100.0 + off], "reason": None,
             "camera_err_px": off, "projector_err_px": off, "wall_err_cm": 1.0} for at in dc.places()]
    res = dc.summary(dots, (width, width * 9 // 16))
    assert res["ac_6_1"] == {"mean_px": pytest.approx(off * 1280 / width), "of_a_picture_px_wide": 1280, "limit_px": 3.0,
                             "within_limit": within}
    assert f"FOR AC-6.1: mean of 24 of 24 dots {off * 1280 / width:.2f} camera px" in "\n".join(dc.lines(res))
    res["ac_6_1"] |= {"mean_px": 3.0012, "within_limit": False}
    assert "24 dots 3.0012 camera px" in "\n".join(dc.lines(res))                       # not "3.00 ... OVER THE LIMIT"


def _dots(off, seen=(6, 6, 6, 6)) -> list[dict]:
    """All 24 dots, each `off` camera px beside its place; of each quarter (top left, top right, bottom left, bottom right) only
    the first `seen` were seen."""
    left, dots = list(seen), []
    for at in dc.places():
        q = int(at[0] > PROJ_W / 2) + 2 * int(at[1] > PROJ_H / 2)
        left[q] -= 1
        there = left[q] >= 0
        dots.append({"projector_px": at.tolist(), "expected_px": [100.0, 100.0], "seen_px": [100.0, 100.0 + off] if there else None,
                     "reason": None if there else "covered", **dict.fromkeys(dc.UNITS, off if there else None)})
    return dots


@pytest.mark.parametrize("width, off", [(960, 2.25), (1280, 3.0), (1920, 4.5)])
def test_ac_6_1_is_met_at_the_limit_itself_and_by_nothing_above_it(width, off):
    """The mean is compared as it is, not as it is printed. It says its own size and stands beside the scaled one."""
    size = (width, width * 9 // 16)
    res = dc.summary(_dots(off), size)
    assert (res["ac_6_1"]["mean_px"], res["ac_6_1"]["within_limit"]) == (3.0, True)
    assert (res["mean_camera_err_px"], res["image_size"]) == (off, list(size))
    assert res["of_seen_camera_err_px"] == {"mean": off, "median": off, "p95": off, "max": off}
    over = dc.summary(_dots(off * (1 + 1e-9)), size)["ac_6_1"]
    assert 3.0 < over["mean_px"] < 3.00000001 and over["within_limit"] is False
    text = "\n".join(dc.lines(dc.summary(_dots(off * 1.0001), size)))
    assert "24 dots 3.0003 camera px" in text and "OVER THE LIMIT" in text


@pytest.mark.parametrize("seen, why", [
    ((5, 5, 5, 4), "19 of 24 dots were seen, 20 are needed"),
    ((3, 5, 6, 6), "only 3 dots were seen top left, 4 are needed in every quarter"),
    ((5, 5, 5, 5), None),
    ((4, 4, 6, 6), None),
    ((0, 0, 0, 0), "0 of 24 dots were seen, 20 are needed")])
def test_too_few_dots_or_too_few_in_one_quarter_give_no_number_for_ac_6_1(seen, why):
    """An error of 1 px would pass by far. What was not seen gets no distance, and what is missing is never a pass."""
    res = dc.summary(_dots(1.0, seen), (1280, 720))
    assert (res["seen"], res["seen_in_quarters"]) == (sum(seen), list(seen))
    missed = [d for d in res["each"] if not d["seen_px"]]
    assert len(missed) == 24 - sum(seen)
    assert all(d["reason"] == "covered" and [d[k] for k in dc.UNITS] == [None] * 3 for d in missed)
    text = "\n".join(dc.lines(res))
    if why is None:
        assert res["reason"] is None and (res["ac_6_1"]["mean_px"], res["ac_6_1"]["within_limit"]) == (1.0, True)
        assert f"FOR AC-6.1: mean of {sum(seen)} of 24 dots 1.00 camera px" in text
    else:
        assert why in res["reason"] and [res["ac_6_1"][k] for k in ("mean_px", "within_limit")] == [None, None]
        assert [res[f"mean_{k}"] for k in dc.UNITS] == [None] * 3
        assert "NO RESULT: " in text and "FOR AC-6.1" not in text and "within the limit" not in text


@pytest.mark.parametrize("short", range(4))
def test_a_thin_quarter_is_named_whichever_it_is(short):
    seen = [6] * 4
    seen[short] = 3
    found = dc.summary(_dots(1.0, seen), (1280, 720))
    assert found["ac_6_1"]["mean_px"] is None and ("top left", "top right", "bottom left", "bottom right")[short] in found["reason"]


def test_ac_6_1_is_the_mean_of_unequal_errors_and_counts_the_width_of_every_shape():
    """Six dots 9 px off and eighteen 1 px: their mean is 3, their median 1, their root mean square 4.6."""
    dots = _dots(1.0)
    for d in dots[:6]:
        d.update(dict.fromkeys(dc.UNITS, 9.0), seen_px=[100.0, 109.0])
    assert dc.summary(dots, (1280, 960))["ac_6_1"] == {"mean_px": 3.0, "of_a_picture_px_wide": 1280, "limit_px": 3.0, "within_limit": True}
    assert dc.summary(dots, (640, 480))["ac_6_1"]["mean_px"] == 6.0


def test_the_same_error_in_the_room_gives_the_same_number_for_ac_6_1_at_every_size():
    def number(width):
        size, scale = (width, width * 9 // 16), np.diag([width / W, width / W, 1.0])
        room = _room(scale @ KEYSTONE) | {"image_size": list(size)}
        room["H_img_from_world"] = (scale @ np.array(room["H_img_from_world"])).tolist()
        cam = _camera(scale @ _shift(2.0, 0) @ KEYSTONE, size=size, change=lambda img, n: img + np.linspace(0, 40, width))
        return dc.check(cam, room)["ac_6_1"]["mean_px"]                              # brighter on the right, as in a room
    assert [number(w) for w in (960, 1280, 1920)] == pytest.approx([2.0 * 1280 / W] * 3, abs=0.03)


def test_one_wrong_dot_says_nothing_about_the_others():
    """A light as large and bright as a dot, in the place of one that is covered, passes for it: it is named."""
    x, y = np.round(cv2.perspectiveTransform(dc.places()[None, 3:4], KEYSTONE)[0, 0]).astype(int) + (90, 0)

    def change(img, n):
        if n == 5:                                             # the fourth dot
            img[:] = 40
            cv2.circle(img, (int(x), int(y)), 5, 210, -1)
        return img
    res = dc.check(_camera(change=change), _room())
    assert _wrong(res) == [3] and res["reason"] is None and res["of_seen_camera_err_px"]["median"] < 0.1
    text = "\n".join(dc.lines(res))
    u, v = res["each"][3]["projector_px"]
    assert f"far off, unlike the others: projector px {u:.0f},{v:.0f} by {res['each'][3]['camera_err_px']:.1f}" in text
    assert text.count("far off") == 1 and "MOVED" not in text and "NOT IN PLACE" not in text
    assert np.hypot(*res["common_shift_px"]) < 0.1


@pytest.mark.parametrize("pictures, others", [(15, 11), (10, 8)])
def test_a_bump_in_the_middle_of_the_check_is_asked_about(pictures, others):
    """11 of the 24 dots off is no light beside a dot: one question for all, not the same one eleven times. After an
    early bump the few are the 8 before it, which are in place: they are not called off, by 0.0 px."""
    before, after = _camera(), _camera(_shift(15, 12) @ KEYSTONE)
    n = iter(range(100))
    res = dc.check(lambda pattern: (before if next(n) < pictures else after)(pattern), _room())
    text = "\n".join(dc.lines(res))
    assert len(res["far_off"]) == others and text.count("\n- unlike the others: projector px") == others
    assert f"{others} dots are unlike the others." in text and "bumped during the check? Then run it again" in text
    assert "far off" not in text and "by 0.0" not in text
    assert "Another light" not in text and "MOVED" not in text


def test_dots_in_place_are_not_said_to_prove_the_metres():
    """The marks are 2.7 m apart and were calibrated as 3 m: every length is wrong by 11 %, and every dot is in place."""
    room = _room()
    room["H_img_from_world"] = (np.array(room["H_img_from_world"]) @ np.diag([0.9, 1, 1])).tolist()
    res = dc.check(_camera(), room)
    assert res["of_seen_wall_err_cm"]["max"] < 0.2 and res["reason"] is None
    text = dc.lines(res)
    i = next(i for i, line in enumerate(text) if line.endswith("cm on the wall"))
    assert text[i + 1].startswith("THE METRES ARE NOT CHECKED: ") and "wrong tape mark" in text[i + 1]
    assert "scale-check" in text[i + 1] and res["not_checked"] in text[i + 1]


@pytest.mark.parametrize("angle, within", [(0.02, False), (0.008, True)])
def test_an_error_that_is_no_shift_is_not_called_one_and_is_told_within_the_limit_too(angle, within):
    turn = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
    middle = _shift(W / 2, H / 2)
    res = dc.check(_camera(middle @ turn @ np.linalg.inv(middle) @ KEYSTONE), _room())
    text = "\n".join(dc.lines(res))
    assert res["ac_6_1"]["within_limit"] is within
    assert "NOT IN PLACE: half of the dots are more than" in text and "MOVED" not in text and "far off" not in text


def test_one_dot_far_off_counts_in_full_and_one_that_was_not_seen_has_no_distance():
    """The whole way from the pictures to the number: 23 dots, one of them 80 px off, the others a little."""
    def change(img, n):                                       # pictures 0 and 1 are the white and the dark one
        return np.roll(img, 80, axis=1) if n == 2 + 9 else 40 + 0 * img if n == 2 + 3 else img
    res = dc.check(_camera(_shift(0.3, 0) @ KEYSTONE, change=change), _room())
    off = [d["camera_err_px"] for d in res["each"]]
    assert res["seen"] == 23 and sorted(res["seen_in_quarters"]) == [5, 6, 6, 6]
    assert [i for i, x in enumerate(off) if x is None] == [3] and [res["each"][3][k] for k in dc.UNITS] == [None] * 3
    assert off[9] == pytest.approx(80.3, abs=0.2) and all(0.1 < x < 0.6 for x in off if x is not None and x != off[9])
    assert res["mean_camera_err_px"] == pytest.approx((80.3 + 22 * 0.3) / 23, abs=0.05), "the mean of the dots, not of the quarters"
    assert res["ac_6_1"]["mean_px"] == pytest.approx(res["mean_camera_err_px"] * 1280 / W) and not res["ac_6_1"]["within_limit"]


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
    assert text.count("mean of 20 of 24 dots") == 4 and "came late" not in text
    res = dc.check(_camera(change=cover(560)), _room())
    assert res["seen"] < 20 and res["reason"] == f"{res['seen']} of 24 dots were seen, 20 are needed"
    assert all(res[f"mean_{k}"] is None for k in ("camera_err_px", "projector_err_px", "wall_err_cm"))
    assert res["of_seen_camera_err_px"]["mean"] < 0.1                       # it is said, but not as the result
    text = "\n".join(dc.lines(res))
    assert "NOT a result" in text and "NO RESULT: " in text and "FOR AC-6.1" not in text
    assert res["ac_6_1"]["mean_px"] is None and res["ac_6_1"]["within_limit"] is None


def test_every_quarter_of_the_picture_counts():
    dots = [{"projector_px": p, "expected_px": [0.0, 0.0], "reason": None, "seen_px": [1.0, 0.0],
             **dict.fromkeys(dc.UNITS, 1.0)} for p in dc.places().tolist()]
    for d in [d for d in dots if d["projector_px"][0] < 640 and d["projector_px"][1] < 360][:3]:
        d.update(seen_px=None, reason="covered")
    res = dc.summary(dots, (W, H))
    assert res["seen"] == 21 and res["seen_in_quarters"] == [3, 6, 6, 6] and res["mean_camera_err_px"] is None
    assert res["reason"] == "only 3 dots were seen top left, 4 are needed in every quarter of the picture"


@pytest.mark.parametrize("what, why", [
    ("reflection", "more than one spot"), ("lamp", "room light changed"), ("half", "partly covered"),
    ("shirt before a black socket", "somebody is in the picture"),
    ("edge", "cut off"), ("nothing", "no new light")])
@pytest.mark.parametrize("room_light", [40, 8])
def test_a_spot_that_is_not_the_dot_alone_is_not_scored(what, why, room_light):
    """As the command does it: with a white picture. The projector's light ends in the picture and is weak before that,
    so a division by it makes something out of nothing there."""
    dark = np.full((H, W), room_light, np.float32)
    white = dark + 170 * np.interp(np.arange(W), [20, 200, 700, 870, 880], [0.1, 1, 1, 0.15, 0]).astype(np.float32)
    img, radius = dark.copy(), 9 if what == "half" else 5
    cv2.circle(img, (300, 200), radius, room_light + 160, -1)
    if what == "reflection":
        cv2.circle(img, (700, 300), 5, room_light + 120, -1)
    elif what == "lamp":
        img += 110 * np.exp(-((np.arange(W) - 860) / 160.0) ** 2).astype(np.float32)
    elif what == "shirt before a black socket":
        img[150:300, 400:500] += 90
        white[200:210, 440:450] = room_light + 30
    elif what == "half":
        img[:, 299:] = room_light
    elif what == "edge":
        img, white = np.roll(img, -298, 1), np.roll(white, -298, 1)
        img[:, 480:] = room_light
    elif what == "nothing":
        img = dark + 5
    got, reason = dc.find_dot(img, dark, math.pi * radius ** 2, white)
    assert got is None and why in reason


@pytest.mark.parametrize("change", ["lamp", "shirt"])
def test_other_light_is_never_scored_as_a_dot(change):
    """A lamp goes on at the seventh dot, or somebody in a light shirt walks through. The projector's light falls off
    towards the border of its picture."""
    yy, xx = np.mgrid[:H, :W]
    fall = np.exp(-(((xx - 370) / 330.0) ** 2 + ((yy - 260) / 260.0) ** 2) / 1.5)

    def light(img, n):
        img = 40 + (img - 40) * fall
        if change == "lamp" and n >= 8:
            return img + 90 * np.exp(-((xx - 700) ** 2 + (yy - 120) ** 2) / (2 * 160 ** 2))
        if change == "shirt" and 9 <= n < 13:
            left = 900 - 220 * (n - 9)
            img[150:, max(left, 0):left + 110] = 120
        return img
    res = dc.check(_camera(change=light), _room())
    assert _wrong(res) == [] and res["seen"] >= (6 if change == "lamp" else 20)
    assert res["of_seen_camera_err_px"]["max"] < 0.35 and res["seen"] < 24


@pytest.mark.parametrize("n, dx, by", [((2,), 0, 1), ((5,), 60, 1), ((3, 11, 20), 0, 1), ((5, 11, 17), 60, 3)])
def test_a_late_picture_is_no_large_error(n, dx, by):
    """It shows a dot from before, which was somewhere else: also with a camera that was moved."""
    true = _shift(dx, 0) @ KEYSTONE
    res = dc.check(_late(_camera(true), *n, by=by), _room(), "--settle-ms 500")
    assert _wrong(res, true) == [] and res["seen"] == 24 - len(n) and res["reason"] is None
    assert res["mean_camera_err_px"] == pytest.approx(dx, abs=0.2)
    why = [res["each"][i - 2]["reason"] for i in n]
    assert all("perhaps the picture came late, try --settle-ms 500" in w for w in why if n != (2,))
    assert all(res["each"][i - 2][k] is None for i in n for k in ("seen_px", *dc.UNITS)), "refused: it has no distance"
    assert n != (2,) or "no new light" in why[0]               # the first one shows the black picture


def test_when_all_pictures_are_late_the_option_is_named():
    everything = range(2, 26)
    res = dc.check(_late(_camera(), *everything), _room(), "--settle-ms 500")
    assert res["seen"] == 0 and res["mean_camera_err_px"] is None and res["reason"].endswith(
        "0 of 24 dots were seen, 20 are needed. Perhaps the pictures came late: try --settle-ms 500")
    dark = dc.check(_camera(change=lambda img, n: img if n < 2 else 40 + 0 * img), _room(), "--settle-ms 500")
    assert dark["seen"] == 0 and dark["reason"] == res["reason"]
    for n in ((0,), (1,), range(26)):                          # white and black look the same, or change places
        with pytest.raises(hardware.Refused, match="not brighter than the black one.* came late: try --settle-ms 500"):
            dc.check(_late(_camera(), *n), _room(), "--settle-ms 500")


def test_an_order_in_which_a_dot_is_far_from_those_before_it():
    at = dc.places()
    assert len(set(map(tuple, at))) == 24
    near = min(np.linalg.norm(at[i] - at[j]) for i in range(24) for j in range(max(i - dc.BEFORE, 0), i))
    assert near > 460                                          # so a dot may be off by 230 px and is still itself


def test_automatic_exposure_loses_no_dot():
    """The black pictures are taken with a longer exposure than the white one: at the border, white minus black is then
    nothing or less."""
    yy, xx = np.mgrid[:H, :W]
    fall = np.exp(-(((xx - 370) / 330.0) ** 2 + ((yy - 260) / 260.0) ** 2) / 1.5)
    x, y = np.round(cv2.perspectiveTransform(dc.places()[None], KEYSTONE)[0]).astype(int).T
    assert ((60 + 100 * fall) * 0.6 - 60 * 1.4)[y, x].min() < 0

    def change(img, n):
        return (60 + 100 * fall * (img - 40) / 170) * (0.6 if n == 0 else 1.4)
    res = dc.check(_camera(change=change), _room())
    assert res["seen"] == 24 and res["of_seen_camera_err_px"]["max"] < 0.35


def test_a_faint_reflection_and_another_exposure_do_not_matter():
    def change(img, n):
        return img * 0.8 + 6 if n % 2 and n > 1 else img      # 0 is the white picture, 1 the dark one
    ghost = _camera(change=change)
    res = dc.check(ghost, _room())
    assert res["seen"] == 24 and res["mean_camera_err_px"] < 0.1


def test_a_poster_edge_does_not_pull_the_dot_aside():
    """Half of every dot lies on paper that reflects three times as much light."""
    x = np.round([d["expected_px"][0] for d in dc.check(_camera(), _room())["each"]
                  if d["projector_px"][1] == dc.EDGE]).astype(int)
    paper = np.ones((H, W), np.float32)
    for v in x:
        paper[:, v:v + 40] = 3

    def change(img, n):
        return 40 + (img - 40) * paper / 3
    res = dc.check(_camera(change=change), _room())
    assert res["seen"] == 24 and res["of_seen_camera_err_px"]["max"] < 0.35


def test_a_dot_that_a_strip_of_tape_cuts_in_two_is_one_dot():
    x, y = np.round(cv2.perspectiveTransform(dc.places()[None, 6:7], KEYSTONE)[0, 0]).astype(int)

    def change(img, n):
        img[:, x - 1:x + 2] = 40 + (img[:, x - 1:x + 2] - 40) * 0.15
        return img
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
    assert res["reason"] is None and res["mean_camera_err_px"] < 1 and "FOR AC-6.1" in said and "Traceback" not in said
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


def test_a_projector_that_is_late_once_is_said_with_the_option(sim, room_file, monkeypatch, tmp_path, capsys):  # noqa
    """Through the command: one dot is 450 ms late, and the camera is asked after 400."""
    class Hiccup(Room):
        shown = 0

        def _show(self, name, img):
            self.gone.discard(name)
            if name == hardware.PROJECTOR:
                self.shown += 1
                self.wall.append((self.i / 60 + (0.45 if self.shown == 12 else 0.06), img.copy()))
    Hiccup(monkeypatch, _patterns(sim))
    out = tmp_path / "dots1.json"
    assert _run("dot-check", "--calib", str(room_file), "--display", "1", "--out", str(out)) == 0
    said, res = capsys.readouterr().out, json.loads(out.read_text())
    assert res["seen"] == 23 and res["mean_camera_err_px"] < 1 and "far off" not in said and "MOVED" not in said
    assert "nearer to a dot shown before it: perhaps the picture came late, try --settle-ms 500" in said


def test_a_new_visit_and_another_webcam_than_the_calibrations(sim, room_file, monkeypatch, tmp_path, capsys):  # noqa
    monkeypatch.chdir(tmp_path)
    for more, said in (((), False), (("--webcam", "2"), True)):
        room = Room(monkeypatch, _patterns(sim))
        assert _run("dot-check", "--calib", str(room_file), "--display", "1", "--run", "new", *more) == 0
        assert ("WARNING: webcam 2 is not the one of the calibration" in capsys.readouterr().out) == said
        assert ("camera", 2 if said else 0) in room.events
    assert len(list((tmp_path / "runs").glob("*/dots1.json"))) == 2


def test_a_camera_with_other_pixels_or_none_begins_no_visit(sim, room_file, monkeypatch, tmp_path, capsys):  # noqa
    """An empty visit would be `last` for the next command."""
    monkeypatch.chdir(tmp_path)
    see = _patterns(sim)
    for picture, frames, code, why in ((lambda *a: cv2.resize(see(*a), (640, 360)), 3000, 2, "delivers 640x360"),
                                       (see, 0, 1, "the camera stopped")):
        room = Room(monkeypatch, picture, frames=frames)
        assert _run("dot-check", "--calib", str(room_file), "--display", "1", "--run", "new") == code
        err = capsys.readouterr().err
        assert why in err and "no visit was begun" in err and room.released == 1 and not (tmp_path / "runs").exists()


def test_a_bug_is_not_called_a_refusal(sim, room_file, monkeypatch):  # noqa: F811
    Room(monkeypatch, _patterns(sim))
    monkeypatch.setattr(dc, "find_dot", lambda *a: (_ for _ in ()).throw(RuntimeError("a bug")))
    with pytest.raises(RuntimeError, match="a bug"):
        main(["dot-check", "--calib", str(room_file), "--display", "1"])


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
    with pytest.raises(SystemExit):
        main(["dot-check", "--help"])
    assert "width, px (default as calibrated)" in " ".join(capsys.readouterr().out.split())
