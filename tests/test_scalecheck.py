"""Unit tests of `python -m livewall scale-check` (livewall/scalecheck.py): A4 sheets on a wall seen by a pinhole camera
at an angle, with the marks of the calibration right or wrong."""
import json
import re

import cv2
import numpy as np
import pytest

from livewall import app, evidence, hardware, projector_lock, scalecheck as sc
from livewall.__main__ import build_parser, main
from livewall.geometry import WallCamera, apply_h, estimate_homography
from livewall.hardware import Refused

W, H = 1280, 720
RECT = np.array([[0, 0], [3, 0], [3, 1.5], [0, 1.5]], float)           # the marks, m
NEAR_MARKS = ((0.4, 0.3, True), (2.6, 1.2, False), (0.45, 1.2, False), (2.5, 0.35, True))


def _camera(at=(0.6, 1.1, 3.1), f=1100.0):
    """image <- wall (m) of a pinhole camera at `at` that looks at the middle of the marks."""
    at = np.array(at)
    z = [1.5, 0.75, 0] - at
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 1.0, 0])
    x /= np.linalg.norm(x)
    r = np.array([x, np.cross(z, x), z])
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]) @ np.c_[r[:, 0], r[:, 1], -r @ at]


P = _camera()


def _sheet_m(x, y, lying=True, turn=1.0, size=sc.A4_M):
    """Corners (m) of a sheet with its centre at x, y, turned by `turn` degrees."""
    w, h = size if lying else size[::-1]
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    return np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2 @ [[c, s], [-s, c]] + [x, y]


def _px(x, y, lying=True, **kw):
    return apply_h(P, _sheet_m(x, y, lying, **kw))


def _wall(marks=RECT, w=3.0, h=1.5):
    """The calibration of somebody who takes the marks for the corners of w x h m; they are really at `marks`."""
    return WallCamera(W, H, w, h, estimate_homography([[0, 0], [w, 0], [w, h], [0, h]], apply_h(P, marks)))


def _picture(sheets_px, paper=175.0, wall=150.0, noise=1.5, blur=0.8, seed=0):
    """Grey picture of the wall with sheets, drawn 4 times larger so that edges fall between pixels."""
    img = np.full((4 * H, 4 * W), wall, np.float32)
    for px in sheets_px:
        p = 4 * (sc.in_order(px) + 0.5)
        lo, hi = np.floor(p.min(0)).astype(int), np.ceil(p.max(0)).astype(int) + 1
        y, x = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]] + 0.5
        inside = np.ones(x.shape, bool)
        for a, b in zip(p, np.roll(p, -1, 0)):
            inside &= (b[0] - a[0]) * (y - a[1]) >= (b[1] - a[1]) * (x - a[0])
        img[lo[1]:hi[1], lo[0]:hi[0]][inside] = paper
    img = cv2.GaussianBlur(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), (0, 0), blur)
    return np.clip(img + np.random.default_rng(seed).normal(0, noise, img.shape), 0, 255).astype(np.uint8)


BLANK = np.full((H, W), 128, np.uint8)


def _paper(*sheets_px):
    """A picture good enough to see that there is paper, not for its edges: use it with corners that are given."""
    grey = BLANK.copy()
    for px in sheets_px:
        cv2.fillConvexPoly(grey, np.round(sc.in_order(px)).astype(np.int32), 160)
    return grey


def _read(wall, places=NEAR_MARKS, clicks=0.0, edges=True, seed=0, monkeypatch=None, zoom=1.0, **kw):
    """The sheets as read_sheet returns them, from the true corners. edges: as if found, else as clicks."""
    rng, out = np.random.default_rng(seed), []
    for x, y, lying in places:
        true = _px(x, y, lying, **kw)
        px = true + rng.normal(0, clicks, (4, 2)) if clicks else true
        monkeypatch.setattr(sc, "find_edges", (lambda g, p, r: (p, sc.EDGE_SD_PX)) if edges else (lambda g, p, r: None))
        out.append(sc.read_sheet(_paper(true), px, wall, zoom, out))
    return out


def _check(monkeypatch, marks=RECT, places=NEAR_MARKS, **kw):
    wall = _wall(marks)
    return sc.assess(_read(wall, places, monkeypatch=monkeypatch, **kw), wall)


# ---------------------------------------------------------------- one sheet
def test_corners_in_any_order_give_the_same_sheet(monkeypatch):
    monkeypatch.setattr(sc, "find_edges", lambda *a: None)
    px, up_px = _px(1.0, 0.6), _px(1.0, 0.6, lying=False)
    want = sc.read_sheet(_paper(px), px, _wall())
    assert want.size == pytest.approx(sc.A4_M, abs=1e-6) and want.at == pytest.approx([1.0, 0.6], abs=1e-3)
    assert want.lying and not want.found and abs(want.skew) < 1e-6 and want.loop_px < 1e-6
    rng = np.random.default_rng(3)
    for _ in range(20):
        s = sc.read_sheet(_paper(px), px[rng.permutation(4)], _wall())
        assert s.size == pytest.approx(want.size) and s.lying
    up = sc.read_sheet(_paper(up_px), up_px, _wall())
    assert up.size == pytest.approx(sc.A4_M, abs=1e-6) and not up.lying


def test_clicks_that_are_no_sheet_are_refused_with_the_reason(monkeypatch):
    px, wall = _px(1.0, 0.6), _wall()
    monkeypatch.setattr(sc, "find_edges", lambda *a: None)
    same = px.copy()
    same[1] = px[0] + 2
    dent = px.copy()
    dent[2] = px.mean(0)
    slip = px.copy()
    slip[3] += [14, 0]
    cut = px - [px[:, 0].min() - 1, 0]
    for bad, why in ((same, "two clicks on the same corner"), (dent, "not the corners of a sheet"),
                     (slip, "opposite sides differ"), (cut, "edge of the camera picture"),
                     (px + [2000, 0], "edge of the camera picture"), (px * [np.nan, 1], "not the corners"),
                     (_px(1.0, 0.6, turn=30), "askew"), ((px - px.mean(0)) / 3 + px.mean(0), "px wide in the picture")):
        with pytest.raises(Refused, match=why):
            sc.read_sheet(_paper(bad if np.isfinite(bad).all() else px), bad, wall)
    grey, nothing = _paper(px, _px(1.4, 0.6)), "not brighter between these corners"
    first = sc.read_sheet(grey, px, wall)
    with pytest.raises(Refused, match="this is sheet 1 again"):
        sc.read_sheet(grey, px + 3, wall, others=[first])
    assert sc.read_sheet(grey, _px(1.4, 0.6), wall, others=[first])
    monkeypatch.undo()
    rng = np.random.default_rng(0)
    slope = np.clip(np.linspace(60, 200, W) + rng.normal(0, 2, (H, W)), 0, 255).astype(np.uint8)         # an empty wall
    for empty in (BLANK, 0 * BLANK, slope, 255 - _paper(px)):
        with pytest.raises(Refused, match=nothing):
            sc.read_sheet(empty, px, wall)


# ---------------------------------------------------------------- edges
def test_edges_are_found_from_clicks_that_are_off():
    true = [_px(x, y, lying) for x, y, lying in NEAR_MARKS]
    grey, rng = _picture(true), np.random.default_rng(1)
    for px in true:                                                    # tape on two corners
        for c in px[:2]:
            cv2.circle(grey, (round(c[0]), round(c[1])), 4, 90, -1)
    clicked, found = [], []
    for px in true:
        px = sc.in_order(px)
        for _ in range(5):
            clicks = np.round(px + rng.normal(0, 1.25, (4, 2)))
            corners, sd = sc.find_edges(grey, clicks, 4.0)
            assert sd == sc.EDGE_SD_PX
            clicked.append(clicks - px)
            found.append(corners - px)
    assert np.std(clicked) > 1.0 and np.std(found) < 0.2 and np.abs(found).max() < 0.6
    s = sc.read_sheet(grey, true[0], _wall())
    assert s.found and s.size == pytest.approx(sc.A4_M, rel=0.01) and s.sd_px == sc.EDGE_SD_PX
    faint = sc.find_edges(_picture(true, paper=158, noise=0.6), sc.in_order(true[0]), 4.0)
    assert 1.2 * sc.EDGE_SD_PX < faint[1] < 3 * sc.EDGE_SD_PX              # found, but taken to be less exact


def test_an_edge_that_is_not_clear_leaves_the_clicks_alone():
    px = sc.in_order(_px(1.0, 0.6))
    grey = _picture([px])
    assert sc.find_edges(grey, px, 4.0) is not None
    assert sc.find_edges(BLANK, px, 4.0) is None                       # nothing there
    assert sc.find_edges(_picture([px], paper=152), px, 4.0) is None       # too faint
    assert sc.find_edges(grey, px + [6, 0], 4.0) is None               # two sides out of reach
    line = grey.copy()                                                 # a strong line 3-4 px outside of the upper side
    cv2.line(line, *[tuple(int(v) for v in np.round(p + [0, -5])) for p in px[:2]], 60, 2)
    assert sc.find_edges(line, px, 4.0) is None
    half = grey.copy()                                                 # half of the upper side is covered
    a, b = px[:2]
    cv2.line(half, tuple(int(v) for v in a), tuple(int(v) for v in (a + b) / 2), 128, 12)
    assert sc.find_edges(half, px, 4.0) is None
    def paint(t0, t1, y0, y1, v):                                      # a strip along the upper side of the paper
        g = grey.copy()
        strip = [a + t * (b - a) + [0, y] for t, y in ((t0, y0), (t1, y0), (t1, y1), (t0, y1))]
        cv2.fillConvexPoly(g, np.round(strip).astype(int), v)
        return g
    assert sc.find_edges(paint(-0.1, 1.1, -3, -1, 163), px, 4.0) is None   # two steps: a lighter strip above it
    assert sc.find_edges(paint(0.35, 0.65, -2, 14, 150), px, 4.0) is None  # a third of the side is not paper
    assert sc.find_edges(paint(0.03, 0.97, 3, 12, 100), px, 4.0) is None   # a dark bar printed 3 px from the edge
    assert sc.find_edges(_picture([px], paper=125), px, 4.0) is None       # darker than the wall: no white paper
    s = sc.read_sheet(line, px, _wall())
    assert not s.found and np.allclose(sc.in_order(s.px), px)


def test_overexposed_paper_is_refused():
    """Its edges move into the wall on all four sides: too large, and nothing else shows it."""
    px = sc.in_order(_px(1.0, 0.6))
    assert (sc.along_sides(_paper(px), px, 0.8) == 160).all() and (sc.along_sides(_paper(px), px, 1.3) == 128).all()
    bright = _picture([px], wall=140, paper=330)
    q = sc.find_edges(bright, px, 4.0)[0]
    grown = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1) / np.linalg.norm(np.roll(px, -1, 0) - px, axis=1)
    assert grown.min() > 1.006 and np.ptp(grown) < 0.007
    colour = cv2.cvtColor(_picture([px], wall=140, paper=210), cv2.COLOR_GRAY2BGR)
    assert sc.read_sheet(colour, px, _wall()).found
    colour[..., 2] = bright                                            # only the red is
    assert cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY).max() < sc.WHITE
    glare = _picture([px], wall=140, paper=210)                        # only the upper fifth of the sheet is
    a, b, c, d = px
    cv2.fillConvexPoly(glare, np.round([a, b, b + 0.2 * (c - b), a + 0.2 * (d - a)]).astype(int), 255)
    nearly, all_white = _picture([px], wall=140, paper=sc.WHITE + 4), np.full((H, W), 255, np.uint8)
    for picture in (bright, colour, glare, nearly, all_white):
        with pytest.raises(Refused, match="overexposed.*less light"):
            sc.read_sheet(picture, px, _wall())
    assert sc.read_sheet(_picture([px], wall=140, paper=sc.WHITE - 4), px, _wall()).found


def test_edges_never_move_a_corner_far():
    """Whatever the picture shows: a side ends at most `reach` px from the clicked one."""
    rng = np.random.default_rng(2)
    px, n = sc.in_order(_px(1.0, 0.6)), 0
    for _ in range(60):
        grey = BLANK.copy()
        for _ in range(2):
            a, b = px.mean(0) + rng.uniform(-80, 80, (2, 2))
            cv2.line(grey, tuple(int(v) for v in a), tuple(int(v) for v in b), int(rng.integers(0, 255)),
                     int(rng.integers(1, 9)))
        sheet = np.round(px + rng.uniform(-3.5, 3.5, (4, 2))).astype(np.int32)
        cv2.fillConvexPoly(grey, sheet, int(rng.integers(150, 255)))
        found = sc.find_edges(cv2.GaussianBlur(grey, (0, 0), 0.8), px, 4.0)
        if found is not None:
            n += 1
            assert np.abs(found[0] - px).max() < 4 * 1.6                  # the crossing of two sides, both moved
    assert n > 5


# ---------------------------------------------------------------- the scales
def test_a_right_calibration_is_ok(monkeypatch):
    c = _check(monkeypatch)
    assert c.verdict == "OK" and c.uneven is None and c.sd_px == sc.EDGE_SD_PX and not c.empty
    for s in c.scales.values():
        assert s.ratio == pytest.approx(1, abs=1e-4) and s.ci[0] < 1 < s.ci[1] and s.verdict == "within 2 %"
    assert c.scales["all edges"].ci[1] - 1 < 0.01
    rng = np.random.default_rng(5)                                     # marks clicked 1-2 px off: no alarm
    assert {_check(monkeypatch, RECT + rng.normal(0, 0.003, (4, 2))).verdict for _ in range(20)} == {"OK"}


def test_ok_needs_a_sheet_near_every_mark(monkeypatch):
    middle = [(1.5 + x, 0.75 + y, lying) for x, y, lying in ((-.27, -.24, True), (.27, .24, True), (-.27, .24, False),
                                                             (.27, -.24, False))]
    assert _check(monkeypatch, places=middle).empty == sc.MARKS        # in the right quarters, but far from the marks
    c = _check(monkeypatch, places=NEAR_MARKS[:2])
    assert all(s.verdict == "within 2 %" for s in c.scales.values())
    assert c.verdict == "CANNOT TELL" and c.empty == ("bottom right", "top left")


def test_marks_that_are_not_where_the_calibration_says_show_up(monkeypatch):
    for places in (NEAR_MARKS, NEAR_MARKS[:2]):
        c = _check(monkeypatch, RECT * [0.98, 1], places)              # 3.00 m that is 2.94 m
        across, up = c.scales["left to right"], c.scales["up and down"]
        assert across.ratio == pytest.approx(0.98, abs=1e-3) and up.ratio == pytest.approx(1, abs=1e-3)
        assert c.scales["all edges"].ratio == pytest.approx(0.99, abs=2e-3)
        assert c.verdict == "CHECK THE MARKS" and "do not have the same scale" in c.uneven
    c = _check(monkeypatch, RECT * 0.95)
    assert c.verdict == "NOT OK" and c.uneven is None
    assert all(s.ratio == pytest.approx(0.95, abs=1e-3) and s.verdict == "NOT within 2 %" for s in c.scales.values())
    for mark in range(4):                                              # one mark 5 cm off
        for by in ([0.05, 0], [0, 0.05], [-0.035, 0.035]):
            marks = RECT.copy()
            marks[mark] += by
            c = _check(monkeypatch, marks)
            assert c.verdict in ("CHECK THE MARKS", "NOT OK") and c.uneven, (mark, by)
    assert _check(monkeypatch, RECT - [[0, 0], [0, 0], [0, 0.05], [0, 0]]).uneven == sc.NOT_THE_SAME
    c = _check(monkeypatch, RECT + [[0, 0], [0, 0], [0.03, 0], [0.03, 0]])               # the rectangle leans
    assert c.verdict == "CHECK THE MARKS" and "not at right angles" in c.uneven
    c = _check(monkeypatch, RECT * [0.99, 1])                          # as much as marks clicked a few px off do
    assert c.verdict == "OK" and c.uneven is None


def test_the_sheets_scale_does_not_know_the_metres_of_the_marks(monkeypatch):
    """mm per px by the sheets is the same whatever size the rectangle is said to have."""
    def by_sheets(wall):
        s = sc.assess(_read(wall, monkeypatch=monkeypatch), wall).scales["all edges"]
        return s.mm_px * s.ratio, s.mm_px
    (a, cal_a), (b, cal_b) = by_sheets(_wall()), by_sheets(_wall(w=3.12, h=1.56))
    assert a == pytest.approx(b, rel=1e-6) and cal_b == pytest.approx(1.04 * cal_a, rel=1e-6)
    c, cal_c = by_sheets(_wall(w=3.06))
    assert c == pytest.approx(a, rel=5e-4) and cal_c > 1.009 * cal_a


def test_the_unit_given_to_estimate_scale_is_the_noise(monkeypatch):
    seen, real, wall = [], sc.estimate_scale, _wall()
    monkeypatch.setattr(sc, "estimate_scale", lambda r, c: (seen.append(list(r)), real(r, c))[1])
    s = _read(wall, NEAR_MARKS[:1], monkeypatch=monkeypatch)
    sc.assess(s, wall)
    assert [(r.category, round(r.length_px)) for r in seen[1]] == [("a4_long", round(s[0].size_px[0] / 0.3))] * 2
    assert {r.category for r in seen[0]} == {"a4_long", "a4_short"} and len(seen[0]) == 4
    assert {r.category for r in seen[2]} == {"a4_short"}


def test_clicks_alone_are_less_exact(monkeypatch):
    c = _check(monkeypatch, places=NEAR_MARKS[:2], edges=False)
    assert c.sd_px == sc.CLICK_SD_PX and c.scales["all edges"].ci[1] - 1 > 0.015
    assert [c.scales[g].verdict for g in sc.GROUPS[1:]] == ["cannot tell"] * 2
    shrunk = _check(monkeypatch, places=NEAR_MARKS[:2], edges=False, zoom=2.0)         # a picture shown at half size
    assert shrunk.sd_px == 2 * sc.CLICK_SD_PX and shrunk.scales["all edges"].ci[1] > c.scales["all edges"].ci[1]


def test_intervals_are_honest(monkeypatch):
    """The 95 % interval contains the truth."""
    for noise, edges, least in ((1.25, False, 0.9), (0.3, True, 0.95)):
        hits = []
        for seed in range(60):
            try:
                c = _check(monkeypatch, clicks=noise, edges=edges, seed=seed)
            except Refused:
                continue
            hits += [s.ci[0] <= 1 <= s.ci[1] for s in c.scales.values() if s.ratio]
        assert len(hits) > 150 and np.mean(hits) >= least, noise


def test_noise_is_measured_when_it_is_larger_than_assumed(monkeypatch):
    assert 0.35 < _check(monkeypatch, clicks=0.5, seed=4).sd_px < 0.7


def test_sheets_of_another_shape_are_refused(monkeypatch):
    letter = 0.2794, 0.2159
    with pytest.raises(Refused, match=r"sheet 1 \(279 x 216 mm\), sheet 2 .*US Letter") as e:
        _check(monkeypatch, size=letter)
    assert "one lying and one upright" not in str(e.value)
    lying = [p for p in NEAR_MARKS if p[2]]
    with pytest.raises(Refused, match="hang one sheet lying and one upright"):         # or is the wall 2.8 m wide?
        _check(monkeypatch, places=lying, size=letter)
    with pytest.raises(Refused, match="hang one sheet lying and one upright"):
        _check(monkeypatch, RECT * [2.8 / 3, 1], lying)
    c = _check(monkeypatch, RECT * [2.8 / 3, 1])                       # with both kinds it is the wall
    assert c.verdict == "NOT OK" and c.scales["left to right"].ratio == pytest.approx(2.8 / 3, abs=2e-3)
    good, bad = _read(_wall(), monkeypatch=monkeypatch), _read(_wall(), NEAR_MARKS[2:3], size=letter,
                                                               monkeypatch=monkeypatch)
    with pytest.raises(Refused, match=r": sheet 3 \(279 x 216 mm\)\."):
        sc.assess(good[:2] + bad + good[3:], _wall())


# ---------------------------------------------------------------- the command
@pytest.fixture
def files(tmp_path):
    """room.json and a still of the wall with four sheets; the rectangle of the marks is `marks`."""
    def make(marks=RECT, places=NEAR_MARKS):
        px = apply_h(P, marks)
        room = {"image_size": [W, H], "webcam": 3, "H_img_from_world": estimate_homography(RECT, px).tolist(),
                "width_m": 3.0, "height_m": 1.5, "marks_px": px.tolist(), "made": "2026-12-22 13:40",
                "H_cam_from_proj": (P @ [[4 / 1280, 0, -0.5], [0, -2.25 / 720, 1.9], [0, 0, 1]]).tolist()}
        (tmp_path / "room.json").write_text(json.dumps(room))
        corners = [_px(*p) for p in places]
        cv2.imwrite(str(tmp_path / "still.png"), cv2.cvtColor(_picture(corners), cv2.COLOR_GRAY2BGR))
        clicks = [np.round(c + np.random.default_rng(i).normal(0, 1, (4, 2))) for i, c in enumerate(corners)]
        return (["scale-check", "--calib", str(tmp_path / "room.json"), "--image", str(tmp_path / "still.png")], clicks)
    return make


def _text(clicks):
    return ",".join(f"{v:g}" for v in np.ravel(clicks))


def _run(args):
    with pytest.raises(SystemExit) as e:
        main(args)
    return e.value.code


def test_the_command_from_a_still(files, tmp_path, capsys):
    args, clicks = files()
    before = sorted(p.name for p in tmp_path.iterdir())
    assert _run([*args, "--sheets-px", _text(clicks)]) == 0
    out = capsys.readouterr().out
    assert "the edges of the paper were found" in out and "RESULT: OK." in out and out.count("within 2 %\n") == 3
    assert "sheet 4 at x 2.50, y 0.35 m, lying: 297 x 210 mm, by the calibration 29" in out
    line = [s for s in out.splitlines() if s.startswith("For reports/HW_<date>.md: ")][0]
    assert "2026-12-22 13:40" in line and "sheets: 4" in line
    assert "; OK; crosses on the marks: not asked; --sheets-px " in line
    assert "NOT CHECKED: are the crosses of the calibration on the marks? The corners were given" in out
    assert _run([*args, "--sheets-px", line.split("--sheets-px ")[1]]) == 0       # the line repeats the measurement
    assert "RESULT: OK." in capsys.readouterr().out
    assert sorted(p.name for p in tmp_path.iterdir()) == before                   # nothing is saved

    args, clicks = files(RECT * [0.98, 1])
    assert _run([*args, "--sheets-px", _text(clicks)]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "RESULT: CHECK THE MARKS. Left to right and up and down do not have the same scale" in out
    assert "is about 2.94 x 1.50 m, by the calibration 3.00 x 1.50 m" in out and "both diagonals" in out
    args, clicks = files(RECT * [0.7, 1])                              # refused at the end: the corners are not lost
    assert _run([*args, "--sheets-px", _text(clicks)]) == 1
    text = capsys.readouterr()
    assert "not the shape of A4" in text.err
    again = [line for line in text.out.splitlines() if "without clicking: --sheets-px " in line][0].split("-px ")[1]
    assert len(again.split(",")) == 4 * 8
    assert _run([*args, "--sheets-px", again]) == 1 and "not the shape of A4" in capsys.readouterr().err
    args, clicks = files(RECT * 0.95, NEAR_MARKS[:2])
    assert _run([*args, "--sheets-px", _text(clicks)]) == 0
    assert "RESULT: NOT OK. By the sheets" in capsys.readouterr().out


def test_the_numbers_are_kept_in_the_folder_of_the_visit(files, tmp_path, monkeypatch, capsys):
    """--run: the last calibration of the visit, a numbered result and its manifest. --out alone works too."""
    monkeypatch.chdir(tmp_path)
    args, clicks = files()
    visit = tmp_path / "runs" / "20261224T080000-abcdef"
    visit.mkdir(parents=True)
    still, px = ["--image", "still.png"], ["--sheets-px", _text(clicks)]
    assert _run(["scale-check", "--run", "last", *still, *px]) == 2
    assert "has no calibration yet" in capsys.readouterr().err and not any(visit.iterdir())
    (tmp_path / "room.json").rename(visit / "room2.json")
    (visit / "room1.json").write_text("an older one")
    assert _run(["scale-check", "--run", "last", *still, *px]) == 0
    out, r, m = capsys.readouterr().out, visit / "scale1.json", evidence.manifest_of(visit / "scale1.json")
    d = json.loads(r.read_text())
    assert f"saved runs/{visit.name}/scale1.json" in out and "room2.json has no manifest: unverified" in out
    assert d["verdict"] == m["verdict"] == "OK" and len(d["sheets"]) == 4 and d["sheets"][0]["edges_found"] is True
    all_ = d["scales"]["all edges"]
    assert all_["verdict"] == "within 2 %" and all_["ci95"][0] < all_["sheets_over_calibration"] < all_["ci95"][1]
    assert np.allclose(np.sort(np.ravel(d["sheets"][0]["corners_px"])), np.sort(np.ravel(clicks[0])), atol=4)
    assert (m["kind"], m["session"], m["still"]["name"]) == ("scale_check", visit.name, "still.png")
    assert m["calibration"] == evidence.describe(visit / "room2.json")
    assert m["settings"] == {"webcam": None, "picture": [W, H], "calibration_manifest": "unverified",
                             "corners": "given"}
    assert d["crosses"]["on_the_marks"] is None and "nobody was asked" in d["crosses"]["reason"]      # never "yes"
    assert np.allclose(d["crosses"]["px"], apply_h(P, RECT))
    calib = ["scale-check", "--calib", str(visit / "room2.json"), *still, *px]
    before = r.read_bytes()
    assert _run([*calib, "--out", str(r)]) == 2 and "is not overwritten" in capsys.readouterr().err
    assert _run([*calib, "--out", "b.json"]) == 0 and evidence.manifest_of("b.json") and r.read_bytes() == before
    monkeypatch.setattr(evidence, "write_new", lambda *a: (_ for _ in ()).throw(OSError(28, "No space left")))
    assert _run([*calib, "--out", "c.json"]) == 1                       # the numbers are on the screen all the same
    got = capsys.readouterr()
    assert "RESULT: OK." in got.out and "No space left" in got.err


def test_the_result_says_what_to_do_next(monkeypatch):
    def text(marks=RECT, places=NEAR_MARKS, edges=True):
        wall = _wall(marks)
        s = _read(wall, places, edges=edges, monkeypatch=monkeypatch)
        return " ".join(sc.report(s, sc.assess(s, wall), wall))
    assert "RESULT: OK. The metres of the calibration are right within 2 %, in both directions. This is one" in text()
    faint = text(places=NEAR_MARKS[:2], edges=False)
    assert "RESULT: CANNOT TELL. An interval reaches over 2 %." in faint and "more light" in faint
    assert "the edges of sheet 1, 2 were not found" in faint
    clicked = text(RECT * 0.99, edges=False)
    assert "What to do: put more light on the sheets, so" in clicked and "add more sheets" not in clicked
    two = text(places=NEAR_MARKS[:2])
    assert "RESULT: CANNOT TELL. No sheet hangs near these marks, within a third of the sides: bottom right," in two
    assert "4 or more sheets" in two and "more light" not in two and "both diagonals" not in two
    edge = text(RECT * 0.98)                                           # nothing wrong with the four sheets
    assert "RESULT: CANNOT TELL. An interval reaches over 2 %. What to do: add more sheets like these 4, or " in edge
    assert "both diagonals" in edge and "hang 4 or more" not in edge
    uneven = text(RECT - [[0, 0], [0, 0], [0, 0.05], [0, 0]])
    assert "not the same everywhere" in uneven and "By the sheets the rectangle" not in uneven


def test_what_estimate_scale_says_is_printed(monkeypatch):
    def lines(marks):
        wall = _wall(marks)
        s = _read(wall, monkeypatch=monkeypatch)
        return sc.report(s, sc.assess(s, wall), wall)
    assert not any("rulers" in line for line in lines(RECT))           # nothing refused, dropped or widened
    out = lines(RECT + [[0, 0], [0, 0], [0.08, 0], [0, 0]])
    row, = [line for line in out if line.startswith("up and down  ")]
    why, = [line for line in out if line.startswith("up and down: ")]
    assert row.endswith("cannot tell")                                 # a tie: which name is first is rounding
    assert re.fullmatch(r"up and down: rulers disagree \((a4_short vs a4_long|a4_long vs a4_short)\): "
                        "cannot tell which is wrong; remove or re-measure them", why)
    made = sc.estimate_scale
    monkeypatch.setattr(sc, "estimate_scale", lambda r, c: made([*r, sc.SimpleNamespace(category="a4_long",
                                                                                        length_px=9e3)], c))
    assert sum("; dropped 1 ruler(s)" in line for line in lines(RECT)) == 3


def test_sheets_of_another_size_of_the_same_shape_are_named(monkeypatch):
    for f, name in ((2 ** 0.5, "A3 (420 x 297 mm)"), (2 ** -0.5, "A5 (210 x 148 mm)"), (1.0, None), (1.05, None)):
        wall = _wall()
        s = _read(wall, monkeypatch=monkeypatch, size=np.array(sc.A4_M) * f)
        c = sc.assess(s, wall)
        text = " ".join(sc.report(s, c, wall))
        assert ("the numbers fit" in text) == bool(name) and (name or "") in text
        assert c.verdict == ("OK" if f == 1 else "NOT OK") and ("--marks-m W,H" in text) == (f != 1)


def test_ac_6_6_is_the_worse_direction_and_not_the_mean(monkeypatch):
    """Marks that are really 2.88 m apart and not 3: 4 % left to right, nothing up and down, 2 % over all edges."""
    def scales(all_, across, up):
        return dict(zip(sc.GROUPS, (sc.Scale(3.2, v, (v - 0.004, v + 0.004), "") for v in (all_, across, up))))
    c = sc.Check(scales(0.98, 0.96, 1.0), 0.3, None)
    rows = [line for line in sc.report(_read(_wall(), monkeypatch=monkeypatch), c, _wall()) if "(AC-6.6)" in line]
    assert c.worse == "left to right" and len(rows) == 1
    assert rows[0].startswith("left to right (AC-6.6)") and "-4.0" in rows[0]
    assert sc.Check(scales(1.0, 1.002, 0.985), 0.3, None).worse == "up and down"


def test_a_number_that_is_no_result_for_ac_6_6_is_not_called_one(monkeypatch):
    """It needs four sheets, one near every mark, and a verdict. Else the row stands there without the name."""
    def text(marks=RECT, places=NEAR_MARKS, edges=True):
        wall = _wall(marks)
        s = _read(wall, places, edges=edges, monkeypatch=monkeypatch)
        c = sc.assess(s, wall)
        return c.verdict, "\n".join(sc.report(s, c, wall)).split("RESULT")[0]
    assert [(v, "(AC-6.6)" in t) for v, t in (text(), text(RECT * 0.95))] == [("OK", True), ("NOT OK", True)]
    for verdict, out in (text(places=NEAR_MARKS[:1]), text(places=NEAR_MARKS[:3]), text(RECT * 0.98),
                         text(RECT - [[0, 0], [0, 0], [0, 0.05], [0, 0]])):
        assert verdict in ("CANNOT TELL", "CHECK THE MARKS", "NOT OK") and "up and down" in out
        assert ("AC-6.6" in out) == (verdict == "NOT OK")
    three = text(RECT * 0.9, NEAR_MARKS[:3])
    assert three[0] == "NOT OK" and "AC-6.6" not in three[1]           # wrong for certain, but not measured as asked


def test_a_scale_that_estimate_scale_refuses_is_shown_as_unknown():
    s = sc.Scale(3.2, None, None, "95% interval +-6.2% is wider than +-5%")
    assert s.verdict == "cannot tell"
    c = sc.Check(dict.fromkeys(sc.GROUPS, s), 0.3, None)
    assert c.verdict == "CANNOT TELL"
    out = "\n".join(sc.report([], c, _wall()))
    assert c.worse is None and "AC-6.6" not in out
    assert "all edges                 3.200 mm             -   -  " in out
    assert "\nleft to right: 95% interval +-6.2% is wider" in out


@pytest.mark.parametrize("change, code, why", [
    (lambda a, c: a + ["--sheets-px", _text([c[0], c[1][::-1], c[0] + 2])], 1, "sheet 3: this is sheet 1 again"),
    (lambda a, c: a + ["--sheets-px", _text(c)[:-6]], 2, "needs 8 numbers for each sheet separated by commas"),
    (lambda a, c: a + ["--sheets-px", "inf," + _text(c).split(",", 1)[1]], 2, "needs 8 numbers for each sheet"),
    (lambda a, c: a[:3] + ["--image", "nothing.png", "--sheets-px", _text(c)], 2, "cannot read the picture"),
    (lambda a, c: a[:2] + ["nothing.json"] + a[3:], 2, "cannot read calibration"),
    (lambda a, c: a, 2, "or give the corners with --sheets-px")])
def test_the_command_says_why_not(files, capsys, monkeypatch, change, code, why):
    monkeypatch.setattr(app, "gui_problem", lambda *a, **k: "no display")
    args, clicks = files()
    assert _run(change(args, clicks)) == code
    err = capsys.readouterr().err
    assert why.lower() in err.lower() and "Traceback" not in err


@pytest.mark.parametrize("damaged", ["x", [[1, 2], [3, 4]], [[1, 2]] * 3 + [[1, None]], {"a": 1}, [[1, 2], [3]]])
def test_damaged_marks_are_refused_before_anything_else(files, tmp_path, capsys, monkeypatch, damaged):
    args, clicks = files()
    room = json.loads((tmp_path / "room.json").read_text())
    desk = Desk(monkeypatch)
    for marks, code in ((damaged, 2), (None, 0)):                                # not there: no crosses, no more
        (tmp_path / "room.json").write_text(json.dumps({**room, "marks_px": marks}))
        assert _run([*args, "--sheets-px", _text(clicks)]) == code
        assert ('"marks_px" in the calibration must be 4 points' in capsys.readouterr().err) == bool(code)
    (tmp_path / "room.json").write_text(json.dumps({**room, "marks_px": damaged}))
    assert _run(args[:3]) == 2 and not desk.opened and not desk.shown            # with a window and a camera


# ---------------------------------------------------------------- with a window and a camera
class Desk:
    """Stands in for the windows, the mouse and the camera. todo: clicks (x, y), keys or their codes, and None for
    nothing, one for each waitKey(20). early: keys pressed while the camera opens. They wait for the next waitKey."""

    def __init__(self, monkeypatch, todo=(), picture=None, screens=((0, 0, 1920, 1080), (1920, 0, 1280, 720)),
                 frames=99, early=()):
        self.todo, self.picture, self.left, self.early, self.queue = list(todo), picture, frames, early, []
        self.shown, self.asked, self.opened, self.there, self.mouse, self.released = {}, {}, [], True, None, 0
        monkeypatch.setattr(app, "gui_problem", lambda *a, **k: None)
        monkeypatch.setattr(hardware, "displays", lambda: list(screens))
        for name, f in {"VideoCapture": self._open, "imshow": lambda n, i: self.shown.__setitem__(n, i.copy()),
                        "waitKey": self._key, "waitKeyEx": self._key, "namedWindow": lambda *a: None,
                        "destroyWindow": lambda *a: None,
                        "moveWindow": lambda *a: None, "setWindowProperty": lambda *a: None,
                        "resizeWindow": lambda *a: None, "getWindowProperty": lambda *a: float(self.there),
                        "setMouseCallback": lambda n, f: setattr(self, "mouse", f)}.items():
            monkeypatch.setattr(cv2, name, f)

    def _key(self, ms):
        if self.queue:
            return ord(self.queue.pop(0))
        if ms != 20:
            return -1
        step = self.todo.pop(0)
        if step is None or isinstance(step, int):
            return -1 if step is None else step
        if isinstance(step, str):
            self.there = step != "close"
            return ord(step) if self.there else -1
        self.mouse(cv2.EVENT_LBUTTONDOWN, *step, 0, None)
        return -1

    def _open(self, index):
        self.opened.append(index)
        self.queue = list(self.early)
        return self

    def isOpened(self):
        return True

    def set(self, prop, v):
        self.asked[prop] = v

    def get(self, prop):
        return 60.0

    def grab(self):
        self.left -= 1
        return self.left >= 0

    def retrieve(self):
        return True, self.picture.copy()

    def release(self):
        self.released += 1


def _points(clicks):
    return [tuple(int(v) for v in p) for p in clicks]


LOOK = [None] * (hardware.LOOK_MS // 20)                                         # the operator looks before he answers


def test_sheets_are_clicked_and_a_click_can_be_redone(monkeypatch):
    px = [np.round(_px(*p)) for p in NEAR_MARKS[:2]]
    grey = _picture([_px(*p) for p in NEAR_MARKS[:2]])
    picture = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    a, b = map(_points, px)
    desk = Desk(monkeypatch, [*a[:3], a[0], "\r", (5, 5), "u", a[3],             # the 4th click hits a corner twice
                              *b[2:], b[0], "\r", b[1], "u", *b, "\r"])          # sheet 2 is taken back, clicked again
    sheets = sc.click_sheets(picture, _wall(), [(100, 100)], 1.0)
    assert not desk.todo and [s.found for s in sheets] == [True, True] and [s.lying for s in sheets] == [True, False]
    assert (cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY) == grey).all()
    assert tuple(desk.shown[hardware.LAPTOP][100, 95]) == (0, 255, 255)          # where the marks were
    for todo, why in ((["q"], "^given up at the corners$"), ([*a[:3], a[0], "q"], "corners: two clicks on the same"),
                      (["x", "close"], "was closed")):
        desk.todo, desk.there = list(todo), True
        with pytest.raises(Refused, match=why):
            sc.click_sheets(picture, _wall(), [], 1.0)


def test_a_webcam_or_a_table_that_was_moved_is_never_ok(files, tmp_path, monkeypatch, capsys):
    """The sheets come out right all the same, so only somebody who looks at the marks can know it."""
    monkeypatch.chdir(tmp_path)
    args, clicks = files()
    visit, still = tmp_path / "runs" / "20261224T080000-abcdef", args[-1]
    visit.mkdir(parents=True)
    (tmp_path / "room.json").rename(visit / "room1.json")
    given = [p for c in clicks for p in _points(c)]
    run = ["scale-check", "--run", "last", "--image", still]
    desk = Desk(monkeypatch, [*LOOK, "n", *given])
    assert _run(run) == 0 and desk.todo == given                                 # no sheet is asked for any more
    out, d = " ".join(capsys.readouterr().out.split()), json.loads((visit / "scale1.json").read_text())
    assert "RESULT: NOT OK. The crosses are not on the marks: " in out and "calibrate again" in out
    assert ", NOT OK; crosses on the marks: no" in out
    assert d["verdict"] == evidence.manifest_of(visit / "scale1.json")["verdict"] == "NOT OK" and d["scales"] is None
    assert d["crosses"]["on_the_marks"] is False and np.allclose(d["crosses"]["px"], apply_h(P, RECT))
    Desk(monkeypatch, [*LOOK, "Y", *given, "\r"])                                # Caps Lock
    assert _run(run) == 0
    out, d = capsys.readouterr().out, json.loads((visit / "scale2.json").read_text())
    assert "RESULT: OK." in out and "; OK; crosses on the marks: yes; --sheets-px" in out and "NOT CHECKED" not in out
    assert d["verdict"] == "OK" and d["crosses"]["on_the_marks"] is True and d["crosses"]["reason"] is None


def test_only_y_and_n_answer_the_question_about_the_crosses(files, monkeypatch, capsys):
    args, _ = files()
    codes = 0x1008FF59, 0xFF51, 0xFE51              # X11: change the screen, arrow left, an accent: Y and Q in 8 bits
    others = [*LOOK, *(step for key in ("\r", "\n", " ", "u", "1", "a", "k", "\xff", *codes) for step in (key, *LOOK))]
    for end, why in ("q", "given up at the question about the crosses"), ("\x1b", "given up"), ("close", "was closed"):
        desk = Desk(monkeypatch, [*others, end])
        assert _run(args) == 1 and why in capsys.readouterr().err and not desk.todo


@pytest.mark.parametrize("early, held", [
    ("y", []), ("n", []), ("python", []), ("yq", []),
    ("y", [*[None] * 50, *["y", None] * 99]),                                    # held down: it repeats after 1 s
    ("", ["y"])])                                                                # nobody has read it that fast
def test_a_key_from_before_the_question_is_no_answer(files, monkeypatch, capsys, early, held):
    """Pressed while the camera opens, it waits in the queue. With a table that was pushed that was RESULT: OK."""
    args, clicks = files()
    picture, rest = cv2.imread(args[-1]), [*[p for c in clicks for p in _points(c)], "\r"]
    for answer, todo, result in ("n", [], "NOT OK. The crosses"), ("y", rest, "OK. The metres"):
        desk = Desk(monkeypatch, [*held, *LOOK, answer, *todo], picture, early=early)
        assert _run(args[:3]) == 0 and not desk.todo and not desk.queue
        assert f"RESULT: {result}" in capsys.readouterr().out


def test_the_question_shows_every_mark_from_near(monkeypatch):
    """Four parts of the camera's picture, as they lie on the wall, with the cross in the middle: a mark 5 px beside it
    is 20 px beside it."""
    px = np.array([[200, 600], [1100, 610], [1090, 100], [210, 90]], float)
    picture = np.full((H, W, 3), 90, np.uint8)
    for u, v in px.astype(int) + [5, 0]:
        picture[v - 2:v + 3, u - 1:u + 2] = 255
    Desk(monkeypatch, [*LOOK, "y"])
    shown = {}
    monkeypatch.setattr(cv2, "imshow", lambda n, img: shown.update({n: img.copy()}))
    assert sc.crosses_fit(picture, px)
    img = shown[hardware.LAPTOP]
    assert img.shape == (H + sc.TEXT_PX, W, 3)
    for name, (u, v) in zip(hardware.MARKS, ((320, 540), (960, 540), (960, 180), (320, 180))):
        assert ("right" in name, "top" in name) == (u > W / 2, v < H / 2)
        assert tuple(img[v + 1, u - 8]) == (0, 255, 255) and tuple(img[v + 3, u - 8]) == (0, 0, 0), name
        assert tuple(img[v + 6, u + 20]) == (255, 255, 255) and tuple(img[v + 6, u - 20]) == (90, 90, 90)


@pytest.mark.parametrize("w, h", [(960, 540), (1280, 720), (1920, 1080)])
def test_every_arm_of_a_cross_is_yellow_in_the_window(monkeypatch, w, h):
    """The window makes the picture smaller by leaving out pixels: an arm of 1 px was black, like black tape. 0.9 is
    for the window's own buttons."""
    Desk(monkeypatch, [*LOOK, "y"])
    shown = {}
    monkeypatch.setattr(cv2, "imshow", lambda n, img: shown.update({n: img.copy()}))
    sc.crosses_fit(np.full((h, w, 3), 90, np.uint8), apply_h(P, RECT) * [w / W, h / H])
    img = shown[hardware.LAPTOP]
    s = 0.9 * min(hardware.WINDOW_PX[0] / w, hardware.WINDOW_PX[1] / len(img))
    for shift in range(3):
        small = cv2.resize(img[shift:, shift:], None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        yellow = (small == (0, 255, 255)).all(2)
        for u, v in np.multiply([(1, 1), (3, 1), (1, 3), (3, 3)], (w / 4 * s, h / 4 * s)).astype(int):
            near, arm = yellow[v - 20:v + 20, u - 20:u + 20], range(8, 13)
            assert min(near[:, arm].sum(0)) >= 3 and min(near[arm].sum(1)) >= 3


def test_a_calibration_without_the_places_of_the_marks_asks_nothing_and_says_so(files, tmp_path, monkeypatch, capsys):
    args, clicks = files()
    room = json.loads((tmp_path / "room.json").read_text())
    (tmp_path / "room.json").write_text(json.dumps({**room, "marks_px": None}))
    Desk(monkeypatch, [p for c in clicks for p in _points(c)] + ["\r"])
    assert _run([*args, "--out", str(tmp_path / "a.json")]) == 0
    crosses = json.loads((tmp_path / "a.json").read_text())["crosses"]
    assert crosses["on_the_marks"] is None and "does not say where" in crosses["reason"] and crosses["px"] == []
    assert "NOT CHECKED: are the crosses" in capsys.readouterr().out


def test_the_command_with_the_camera(files, monkeypatch, capsys):
    args, clicks = files()
    picture = cv2.imread(args[-1])
    todo = [*LOOK, "y"] + [p for c in clicks for p in _points(c)] + ["\r"]
    desk = Desk(monkeypatch, todo, picture)
    assert _run(args[:3]) == 0
    out = capsys.readouterr().out
    assert "RESULT: OK." in out and desk.opened == [3] and desk.released == 1    # the calibration's camera and size
    assert (desk.asked[cv2.CAP_PROP_FRAME_WIDTH], desk.asked[cv2.CAP_PROP_FRAME_HEIGHT]) == (W, H)
    assert (desk.shown[hardware.PROJECTOR] == 255).all()                         # plain light, not the desktop
    assert 0 <= out.find("Sheets: plain white A4") < out.find("taking the picture") and "no sleeve" in out
    big = cv2.resize(picture, None, fx=1.25, fy=1.25)                            # a still of another size
    cv2.imwrite(args[-1], big)
    desk = Desk(monkeypatch, [p if not isinstance(p, tuple) else (1.25 * p[0], 1.25 * p[1]) for p in todo])
    assert _run(args) == 0 and "RESULT: OK." in capsys.readouterr().out
    for u, v in np.round(1.25 * apply_h(P, RECT)).astype(int):                   # the crosses are where the marks are
        assert tuple(desk.shown[hardware.LAPTOP][v, u]) == (0, 255, 255)
    desk = Desk(monkeypatch, todo, picture, screens=[(0, 0, 1920, 1080)])        # no projector: the room's light
    assert _run([*args[:3], "--webcam", "1"]) == 0 and desk.opened == [1] and hardware.PROJECTOR not in desk.shown
    assert "without the projector's light: there is no screen 1" in capsys.readouterr().out
    desk = Desk(monkeypatch, todo, picture, screens=[(0, 0, 1920, 1080)])
    assert _run([*args[:3], "--display", "1"]) == 2 and not desk.opened          # asked for, so it must be there
    Desk(monkeypatch, todo, picture, frames=0)
    assert _run(args[:3]) == 1 and "no frame from the camera" in capsys.readouterr().err
    Desk(monkeypatch, todo, picture[:, :960])
    assert _run(args[:3]) == 2 and "another aspect ratio" in capsys.readouterr().err


def test_the_projector_is_only_taken_if_it_is_free_and_needed(files, monkeypatch, capsys):
    """Busy is not "there is no projector": the picture of the other command would be on the sheets."""
    args, clicks = files()
    todo = [*LOOK, "y"] + [p for c in clicks for p in _points(c)] + ["\r"]
    with projector_lock.hold("replay"):
        desk = Desk(monkeypatch, todo, cv2.imread(args[-1]))
        assert _run(args[:3]) == 2 and not desk.opened and not desk.shown
        assert "the projector is in use by `livewall replay`" in capsys.readouterr().err
        assert _run([*args, "--sheets-px", _text(clicks)]) == 0                  # a still needs none
    assert _run(args[:3]) == 0 and hardware.PROJECTOR in desk.shown


def test_arguments():
    a = build_parser().parse_args("scale-check --calib room.json --display 1".split())
    assert (a.calib, a.webcam, a.image, a.sheets_px, a.display) == ("room.json", None, None, None, 1)
    a = build_parser().parse_args(["scale-check", "--calib", "r", "--sheets-px", _text(range(16))])
    assert a.sheets_px == tuple(range(16))
