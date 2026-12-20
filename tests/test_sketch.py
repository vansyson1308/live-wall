"""Unit tests of the rule-based sketch extractor (livewall.sketch, M4). Canvas px, y down."""
import numpy as np
import pytest

from livewall.sketch import SketchResult, clean_strokes, extract, readings_agree
from livewall.sketch import primitives as P
from livewall.sketch import structure as S


class St:
    def __init__(self, xy):
        self.xy = np.asarray(xy, float)
        self.t = np.linspace(0.0, 1.0, len(self.xy))


def seg(a, b, noise=0.0, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(8, int(np.linalg.norm(b - a) / 4))
    pts = a + np.linspace(0, 1, n)[:, None] * (b - a)
    if noise:
        pts = pts + np.random.default_rng(seed).normal(0, noise, pts.shape)
    return St(pts)


def circ(c, r, sweep=1.05, a0=0.3):
    th = a0 + np.linspace(0, 2 * np.pi * sweep, max(16, int(2 * np.pi * r / 4)))
    return St(np.asarray(c, float) + r * np.c_[np.cos(th), np.sin(th)])


def polar(p, length, deg):
    """Point at `length` from p, `deg` above the page horizontal (to the right)."""
    a = np.radians(deg)
    return np.asarray(p, float) + length * np.array([np.cos(a), -np.sin(a)])


def rotate(strokes, deg, centre=(500, 350)):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.asarray(centre, float)
    return [St((s.xy - c) @ R.T + c) for s in strokes]


def incline_strokes(ang=30.0, L=300.0, side=False, mirror=False):
    foot = np.array([300.0, 500.0])
    top = polar(foot, L, 180 - ang if mirror else ang)
    st = [seg((100, 500), (800, 500), 0.4, 1), seg(foot, top, 0.4, 2)]
    if side:
        st.append(seg(top, (top[0], 500), 0.4, 3))
    return st, top


# ---------- primitives ----------
def test_line_circle_other_primitives():
    line = P.classify_stroke(seg((100, 100), (400, 220), 0.5).xy, 0)
    assert line.kind == "line"
    assert S.acute_deg(line.d, np.array([300.0, 120.0]) / np.hypot(300, 120)) < 0.5
    assert abs(line.length - np.hypot(300, 120)) < 3
    c = P.classify_stroke(circ((300, 300), 25).xy, 1)
    assert c.kind == "circle" and np.allclose(c.center, (300, 300), atol=0.5) and abs(c.radius - 25) < 0.5
    th = np.linspace(0, 2 * np.pi / 3, 40)
    assert P.classify_stroke(np.c_[300 + 80 * np.cos(th), 300 + 80 * np.sin(th)], 2).kind == "other"
    zig = np.array([[40 * i, 40 * (i % 2)] for i in range(9)], float)
    assert P.classify_stroke(zig, 3).kind == "other"


def test_fit_line_and_circle_exact():
    xy = np.c_[np.arange(10.0), 2 * np.arange(10.0) + 1]
    c, d, w, r = P.fit_line(xy)
    assert w.all() and np.abs(r).max() < 1e-9 and S.acute_deg(d, np.array([1, 2]) / np.sqrt(5)) < 1e-6
    th = np.linspace(0, 2 * np.pi, 30, endpoint=False)
    cen, rad = P.fit_circle(np.c_[5 + 3 * np.cos(th), -2 + 3 * np.sin(th)])
    assert np.allclose(cen, (5, -2)) and rad == pytest.approx(3)
    assert P.arc_length(np.array([[0, 0], [3, 4], [3, 10]], float)) == pytest.approx(11)


def test_trim_hooks_cuts_end_hook_only():
    body = seg((100, 300), (220, 240)).xy
    d = (body[-1] - body[0]) / np.linalg.norm(body[-1] - body[0])
    n = np.array([-d[1], d[0]])
    hook = body[-1] + np.outer(np.arange(1, 5), 2.0 * n + 0.5 * d)
    xy = np.vstack([body, hook])
    assert len(P.trim_hooks(xy)) == len(body)
    assert len(P.trim_hooks(body)) == len(body)
    ln = P.classify_stroke(xy, 0)
    assert ln.kind == "line" and S.acute_deg(ln.d, d) < 0.3


def test_merge_collinear_joins_only_split_pieces():
    xy = seg((100, 400), (600, 380), 0.4).xy
    c = len(xy) // 2
    pieces = [P.classify_stroke(xy[:c + 1], 0), P.classify_stroke(xy[c - 1:], 1)]
    merged = P.merge_collinear(pieces)
    assert len(merged) == 1 and merged[0].kind == "line" and merged[0].strokes == [0, 1]
    parallel = [_line((100, 400), (600, 400)), _line((100, 430), (600, 430))]
    assert len(P.merge_collinear(parallel)) == 2
    corner = [_line((100, 400), (300, 400)), _line((300, 400), (450, 300))]
    assert len(P.merge_collinear(corner)) == 2
    assert len(P.find_primitives([St(xy[:c + 1]), St(xy[c - 1:])])) == 1


def test_prim_mid_and_length():
    ln = P.classify_stroke(seg((0, 0), (100, 0)).xy, 0)
    assert np.allclose(ln.mid, (50, 0), atol=1e-6) and ln.length == pytest.approx(100)
    ci = P.classify_stroke(circ((10, 20), 15).xy, 0)
    assert np.allclose(ci.mid, (10, 20), atol=0.5)


# ---------- structure helpers ----------
def _line(a, b):
    return P.classify_stroke(seg(a, b).xy, 0)


def test_geometry_helpers():
    assert S.acute_deg(np.array([1.0, 0]), np.array([-1.0, 0])) == pytest.approx(0, abs=1e-6)
    assert S.acute_deg(np.array([1.0, 0]), np.array([0, 1.0])) == pytest.approx(90)
    X = S.intersect(np.array([0.0, 0]), np.array([1.0, 0]), np.array([5.0, 5]), np.array([0, 1.0]))
    assert np.allclose(X, (5, 0))
    assert S.intersect(np.zeros(2), np.array([1.0, 0]), np.ones(2), np.array([1.0, 0])) is None
    g = _line((100, 500), (700, 520))
    assert S.is_base(g) and S.up_normal(g)[1] < 0
    assert not S.is_base(_line((100, 500), (300, 300)))


def test_fit_records_worst_ratio():
    f = S.Fit()
    assert f.within(2.0, 4.0) and f.within(-3.0, 4.0) and not f.within(5.0, 4.0)
    assert f.worst == pytest.approx(1.25)


def test_end_on_mixes_drawn_end_and_intersection():
    g = _line((0, 500), (1000, 500))
    wall = _line((400, 505), (400, 200))          # overshoots the ground by 5 px
    p = S.end_on(wall, np.array([400.0, 505]), g)
    assert p[1] == pytest.approx(502.5, abs=0.2)  # 90 deg: half way between end and intersection
    slope = _line((400, 505), polar((400, 505), 300, 10))
    p = S.end_on(slope, np.array([400.0, 505]), g)  # shallow: the intersection is ~29 px away
    assert np.linalg.norm(p - (400, 505)) < 2.0


def test_stands_and_rests_on():
    g = _line((100, 500), (800, 500))
    up = _line((300, 500), polar((300, 500), 300, 30))
    assert S.stands(up, g, +1, S.Fit()) is not None
    assert S.stands(up, g, -1, S.Fit()) is None
    hanging = _line((300, 500), (330, 750))
    assert S.stands(hanging, g, -1, S.Fit()) is not None and S.stands(hanging, g, +1, S.Fit()) is None
    floating = _line((300, 420), polar((300, 420), 200, 30))    # 80 px above the ground
    assert S.stands(floating, g, +1, S.Fit()) is None
    ball = P.classify_stroke(circ((500, 478), 20).xy, 0)
    assert S.rests_on(ball, g, S.up_normal(g), S.Fit())
    high = P.classify_stroke(circ((500, 380), 20).xy, 0)
    assert not S.rests_on(high, g, S.up_normal(g), S.Fit())


# ---------- extract: the closed library ----------
@pytest.mark.parametrize("rot", [-8.0, 0.0, 8.0])
@pytest.mark.parametrize("side", [False, True])
def test_incline_and_ramp_ball(rot, side):
    st, top = incline_strokes(30.0, 300.0, side)
    r = extract(rotate(st, rot))
    assert r.template == "incline", r.reason
    assert r.params["angle_deg"] == pytest.approx(30, abs=0.5)
    assert r.params["length"] == pytest.approx(0.3, rel=0.02)
    u = (top - (300, 500)) / 300.0
    n = np.array([u[1], -u[0]])                     # upper side of the slope
    ball = circ(top - 60 * u + 22 * n, 20)
    r = extract(rotate(st + [ball], rot))
    assert r.template == "ramp_ball", r.reason
    assert r.params["angle_deg"] == pytest.approx(30, abs=0.5)
    assert r.params["length"] == pytest.approx(0.3, rel=0.02)


def test_mirrored_incline():
    st, _ = incline_strokes(40.0, 250.0, mirror=True)
    r = extract(st)
    assert r.template == "incline" and r.params["angle_deg"] == pytest.approx(40, abs=0.5)


@pytest.mark.parametrize("phi", [-30.0, 15.0])
def test_pendulum(phi):
    a = np.radians(phi)
    top, L, rb = np.array([500.0, 150]), 320.0, 24.0
    u = np.array([np.sin(a), np.cos(a)])
    st = [seg((400, 150), (600, 150), 0.4, 1), seg(top, top + L * u, 0.4, 2), circ(top + (L + rb) * u, rb)]
    r = extract(st[::-1])
    assert r.template == "pendulum", r.reason
    assert r.params["angle_deg"] == pytest.approx(abs(phi), abs=0.5)
    assert r.params["length"] == pytest.approx(L / 1000, rel=0.02)


def test_projectile():
    foot = np.array([250.0, 520])
    tip = polar(foot, 110, 45)
    st = [seg((150, 520), (850, 520), 0.4, 1), seg(foot, tip, 0.3, 2)]
    v = np.array([np.cos(np.radians(45)), -np.sin(np.radians(45))]) * 350
    for t0 in np.linspace(0.15, 1.0, 6):
        tt = np.linspace(t0, t0 + 0.05, 5)
        st.append(St(np.c_[tip[0] + v[0] * tt, tip[1] + v[1] * tt + 300 * tt ** 2]))
    r = extract(st)
    assert r.template == "projectile", r.reason
    assert r.params["angle_deg"] == pytest.approx(45, abs=0.7) and "length" not in r.params


def test_wall():
    st = [seg((100, 500), (800, 500), 0.4, 1), seg((550, 500), (550, 250), 0.4, 2), circ((300, 478), 20)]
    r = extract(st)
    assert r.template == "wall", r.reason
    assert r.params["length"] == pytest.approx(0.25, rel=0.02) and "angle_deg" not in r.params


# ---------- extract: refusals ----------
def test_refuses_out_of_library_drawings():
    house = [seg((100, 500), (700, 500)), seg((250, 500), (250, 300)), seg((500, 500), (500, 300)),
             seg((250, 300), (500, 300)), seg((250, 300), (375, 200)), seg((375, 200), (500, 300))]
    tree = [seg((300, 500), (600, 500)), seg((450, 500), (450, 300)), circ((450, 230), 70)]
    sun = [circ((500, 300), 60)] + [seg((500, 300) + 75 * np.array([np.cos(a), np.sin(a)]),
                                        (500, 300) + 140 * np.array([np.cos(a), np.sin(a)]))
                                    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    scribble = [St(np.cumsum(np.random.default_rng(3).normal(0, 25, (40, 2)), 0) + 400)]
    for name, st in {"house": house, "tree": tree, "sun": sun, "scribble": scribble}.items():
        r = extract(st)
        assert r.template is None and r.reason, name


def test_refuses_partial_or_extra_parts():
    st, _ = incline_strokes()
    assert extract(st + [seg((600, 200), (700, 150))]).template is None        # a stray line
    hanging = [seg((400, 150), (600, 150)), seg((500, 150), (560, 450))]       # pendulum without a bob
    assert extract(hanging).template is None
    wall_no_ball = [seg((100, 500), (800, 500)), seg((550, 500), (550, 250))]  # 90 deg is not an incline
    assert extract(wall_no_ball).template is None


def _squiggle(c, size=15, seed=0):
    return St(np.asarray(c, float) + np.cumsum(np.random.default_rng(seed).normal(0, size / 4, (12, 2)), 0))


def test_projectile_needs_a_flight_path_from_the_tip():
    g = seg((100, 500), (850, 500))
    foot = np.array([250.0, 500])
    # (a) an incline with two short label-like marks above and beyond its top is not a projectile
    slope = seg(foot, polar(foot, 300, 30))
    labels = [seg((620, 250), (630, 240)), seg((650, 250), (660, 240))]
    r = extract([g, slope] + labels)
    assert r.template is None and r.reason
    # (b) a launcher with two scribbles ("birds") above it is not a projectile
    launcher = seg(foot, polar(foot, 110, 45))
    r = extract([g, launcher, _squiggle((500, 300), seed=1), _squiggle((600, 320), seed=2)])
    assert r.template is None and r.reason
    # marks below the ground or behind the launcher are no flight path either
    below = [seg((500, 540), (515, 530)), seg((600, 560), (612, 570))]
    assert extract([g, launcher] + below).template is None
    behind = [seg((150, 300), (165, 290)), seg((120, 330), (132, 340))]
    assert extract([g, launcher] + behind).template is None


def test_flight_path_checks_parabola_launch_and_dash_direction():
    g = _line((100, 500), (850, 500))
    foot, tip = np.array([250.0, 500]), polar((250, 500), 110, 45)
    v = np.array([np.cos(np.radians(45)), -np.sin(np.radians(45))]) * 350

    def dashes(gravity=300.0, turn=0.0):
        out = []
        for t0 in np.linspace(0.15, 1.0, 5):
            tt = np.linspace(t0, t0 + 0.05, 5)
            xy = np.c_[tip[0] + v[0] * tt, tip[1] + v[1] * tt + gravity * tt ** 2]
            if turn:                                  # rotate each dash about its midpoint
                a = np.radians(turn)
                R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                xy = (xy - xy.mean(0)) @ R.T + xy.mean(0)
            out.append(P.classify_stroke(xy, 0))
        return out

    assert S.flight_path(dashes(), foot, tip, g, S.Fit())
    assert not S.flight_path(dashes(gravity=-300.0), foot, tip, g, S.Fit())   # curves up: no gravity
    assert not S.flight_path(dashes(turn=60.0), foot, tip, g, S.Fit())        # dashes across the path
    steep_tip = polar((250, 500), 110, 80)                                    # launcher points elsewhere
    assert not S.flight_path(dashes(), foot, steep_tip, g, S.Fit())
    assert S._deg_between(170.0, -5.0) == pytest.approx(-5.0)


def test_dashed_line_is_not_merged_but_split_line_is():
    dashes = [P.classify_stroke(seg((100 + 30 * i, 300), (115 + 30 * i, 300)).xy, i) for i in range(5)]
    assert len(P.merge_collinear(dashes)) == 5
    a, b = _line((100, 300), (200, 300)), _line((196, 300), (300, 300))
    assert P._along_gap(a, b) == pytest.approx(-4, abs=0.5) and len(P.merge_collinear([a, b])) == 1


def test_short_stroke_with_end_hook_is_still_a_line():
    body = seg((300, 300), (300, 330)).xy                      # 8 points, 30 px
    hook = body[-1] + np.outer(np.arange(1, 5), np.array([-2.4, 0.45]))
    xy = np.vstack([body, hook])
    assert len(P.trim_hooks(xy)) == len(body)
    ln = P.classify_stroke(xy, 0)
    assert ln.kind == "line" and S.acute_deg(ln.d, np.array([0.0, 1.0])) < 2.0


def test_pendulum_with_bob_over_the_ceiling_is_refused():
    k, s = _line((400, 150), (600, 150)), _line((500, 150), (500, 156))   # 6 px string
    bob = P.classify_stroke(circ((500, 186), 40).xy, 0)
    # the bob sits at the string end within tolerance, but swallows the string: length <= 0
    tol = S.REST_REL * bob.radius + S.REST_ABS_PX + S.JUNC_REL * s.length
    assert abs((bob.center[1] - 156) - bob.radius) <= tol and bob.center[1] - 150 - bob.radius <= 0
    assert S.match_pendulum([k, s, bob]) == []


def test_invalid_input_is_refused_with_reason():
    for bad in ([], None, [St(np.full((5, 2), np.nan))], [St([[10, 10], [10, 10]])]):
        r = extract(bad)
        assert isinstance(r, SketchResult) and r.template is None and r.reason


def test_clean_strokes_and_readings_agree():
    out = clean_strokes([St([[0, 0], [np.nan, 1], [5, 5]]), St([[1, 1]]), np.array([[0, 0], [3, 4]])])
    assert len(out) == 2 and len(out[0]) == 2
    assert readings_agree({"angle_deg": 30.0, "length": 300.0}, {"angle_deg": 31.0, "length": 310.0})
    assert not readings_agree({"angle_deg": 30.0}, {"angle_deg": 40.0})
    assert not readings_agree({"length": 300.0}, {"length": 400.0})
    assert not readings_agree({"length": 5.0}, {"length": 0.0})
    assert readings_agree({"length": 0.0}, {"length": 0.0})


def test_generator_smoke_unseen_seed():
    """A few hand-drawn sketches of a seed the bench does not use: right template, params near truth."""
    from livewall.synth.sketches import make_sketch
    for k in range(40):
        sk = make_sketch(97, k)
        r = extract(sk.strokes)
        assert r.template == sk.template, (sk.sketch_id, r.reason)
        if sk.template and "angle_deg" in sk.params:
            assert abs(r.params["angle_deg"] - sk.params["angle_deg"]) < 4
        if sk.template and "length" in sk.params:
            assert abs(r.params["length"] / sk.params["length"] - 1) < 0.1


def test_matchers_are_exclusive_on_clean_templates():
    st, top = incline_strokes(25.0, 280.0, side=True)
    wall = [seg((100, 500), (800, 500)), seg((550, 500), (550, 250)), circ((300, 478), 20)]
    pend = [seg((400, 150), (600, 150)), seg((500, 150), (560, 450)), circ((566, 480), 30)]
    for name, strokes in {"incline": st, "wall": wall, "pendulum": pend}.items():
        prims = P.find_primitives(strokes)
        hits = {m: f(prims) for m, f in S.MATCHERS.items()}
        assert [m for m, r in hits.items() if r] == [name]
        assert all(0.0 <= r["fit"] <= 1.0 for r in hits[name])
    g, s = _line((100, 500), (800, 500)), _line((300, 500), (400, 400))
    assert S.junction_tol(g, s) == pytest.approx(S.JUNC_ABS_PX + S.JUNC_REL * (g.length + s.length))
