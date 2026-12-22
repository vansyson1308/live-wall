"""Frame-counter barcode: self-locating reader, sub-pixel frame fit, blend/erasure logic, refusals.
Warps here are built in the test (3-D tilt, rotation, area-integrated rendering), not the bench's."""
import cv2
import numpy as np
import pytest

from livewall.latency import glass2glass as g2g

SS = 4  # supersampling of the test renderer (area-integrated pixels)


def strip_to_px(scale=1.6, rot_deg=4.0, yaw_deg=15.0, centre=(320.0, 180.0)):
    """Homography strip units (edge convention) -> canvas px: strip plane yawed in 3-D, pinhole view."""
    W, H = g2g.STRIP_W, g2g.STRIP_H
    P = np.array([[0, 0], [W, 0], [W, H], [0, H]], float) - [W / 2, H / 2]
    y, r = np.radians(yaw_deg), np.radians(rot_deg)
    X = np.c_[P[:, 0] * np.cos(y), P[:, 1], -P[:, 0] * np.sin(y)]
    q = X[:, :2] * (2.0 * W) / (X[:, 2:3] + 2.0 * W)
    q = q @ np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]).T * scale + centre
    return cv2.getPerspectiveTransform(np.float32([[0, 0], [W, 0], [W, H], [0, H]]), q.astype(np.float32))


def render_scene(strip, Hm, shape=(360, 640), bg=35.0, blur=0.8, noise=6.0, seed=0):
    """Warp a rendered strip image (uint8/float, native pixels) into a canvas, area-integrated."""
    h, w = shape
    S = np.array([[SS, 0, (SS - 1) / 2], [0, SS, (SS - 1) / 2], [0, 0, 1.0]])
    T = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])
    big = np.full((h * SS, w * SS), bg, np.float32)
    cv2.warpPerspective(np.asarray(strip, np.float32), S @ Hm @ T, (w * SS, h * SS), big,
                        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_TRANSPARENT)
    img = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def cell_slice(i):
    p = g2g.PAD
    return np.s_[p:p + g2g.CELL_H, p + i * g2g.CELL_W: p + (i + 1) * g2g.CELL_W]


def strip_with(code, cells=None):
    """Rendered strip with some cells forced to a grey level {cell index: level}."""
    a = g2g.render_barcode(code).astype(np.float32)
    for i, v in (cells or {}).items():
        a[cell_slice(i)] = v
    return a


PAYLOAD0, PARITY = 3, 3 + g2g.N_BITS


# ---------- end to end ----------
@pytest.mark.parametrize("code,kw", [(0, {}), (12345, dict(rot_deg=-20, yaw_deg=-35)),
                                     (54321, dict(scale=1.0, yaw_deg=40)),
                                     (65534, dict(scale=2.2, rot_deg=12, centre=(360.0, 180.0)))])
def test_reads_warped_strip_and_finds_subpixel_corners(code, kw):
    Hm, shape = strip_to_px(**kw), (360, 720)             # 292 strip units x 2.2 do not fit in 640 px
    r = g2g.read_barcode(render_scene(g2g.render_barcode(code), Hm, shape=shape))
    assert r.code == code and r.reason == "ok" and r.ambiguous == ()
    true = cv2.perspectiveTransform(g2g._MODEL_OUTER.reshape(-1, 1, 2), Hm).reshape(4, 2)
    assert np.abs(r.corners - true).max() < 0.35
    bgr = cv2.cvtColor(render_scene(g2g.render_barcode(code), Hm, shape=shape), cv2.COLOR_GRAY2BGR)
    assert g2g.decode_barcode(bgr) == code


@pytest.mark.parametrize("bg", [0.0, 120.0, 230.0])
def test_background_level_does_not_matter(bg):
    Hm = strip_to_px()
    assert g2g.decode_barcode(render_scene(g2g.render_barcode(4242), Hm, bg=bg)) == 4242
    assert g2g.locate_barcode(render_scene(g2g.render_barcode(4242), Hm, bg=bg)) is not None


@pytest.mark.parametrize("code", [7, 1000, 32767, 65534])
def test_blend_of_consecutive_codes_reads_one_of_the_two(code):
    a = 0.5 * g2g.render_barcode(code).astype(np.float32) + 0.5 * g2g.render_barcode(code + 1).astype(np.float32)
    r = g2g.read_barcode(render_scene(a, strip_to_px(rot_deg=-6)))
    assert r.code in (code, code + 1) and r.reason == "blend" and PARITY in r.ambiguous
    # the dominant counter wins when the mix is uneven but still ambiguous
    a = 0.6 * g2g.render_barcode(code).astype(np.float32) + 0.4 * g2g.render_barcode(code + 1).astype(np.float32)
    assert g2g.decode_barcode(render_scene(a, strip_to_px())) == code
    assert g2g.read_barcode(a, locate=False).code == code


def test_greyed_payload_cell_and_parity_read_only_as_consecutive_counters():
    code = 12345                          # Gray bits that flip towards code-1 / code+1: the only cells that may blend
    g = g2g._gray(code)
    flips = {int(np.log2(g ^ g2g._gray(code + d))) for d in (-1, 1)}
    for k in range(g2g.N_BITS):
        cell = PAYLOAD0 + (g2g.N_BITS - 1 - k)
        r = g2g.read_barcode(render_scene(strip_with(code, {cell: 127.5, PARITY: 127.5}), strip_to_px()))
        if k in flips:
            assert r.code in (code - 1, code, code + 1) and r.reason == "blend"
        else:
            assert r.code is None and "not a blend of consecutive counters" in r.reason, k


def test_blend_of_codes_one_gray_bit_apart_but_not_consecutive_is_refused():
    assert bin(g2g._gray(0) ^ g2g._gray(3)).count("1") == 1          # 0 and 3 differ in one Gray bit
    a = 0.5 * g2g.render_barcode(0).astype(np.float32) + 0.5 * g2g.render_barcode(3).astype(np.float32)
    r = g2g.read_barcode(render_scene(a, strip_to_px()))
    assert r.code is None and "not a blend of consecutive counters" in r.reason
    assert g2g.read_barcode(a, locate=False).code is None


def test_blend_across_the_counter_wrap_reads_one_of_the_two():
    a = 0.5 * g2g.render_barcode(65535).astype(np.float32) + 0.5 * g2g.render_barcode(65536).astype(np.float32)
    assert g2g.read_barcode(a, locate=False).code in (65535, 0)


def test_blend_of_non_consecutive_codes_is_refused():
    code = 1000   # Gray(n) and Gray(n + 2) differ in two payload bits and share the parity
    a = 0.5 * g2g.render_barcode(code).astype(np.float32) + 0.5 * g2g.render_barcode(code + 2).astype(np.float32)
    r = g2g.read_barcode(render_scene(a, strip_to_px()))
    assert r.code is None and "2 ambiguous payload cells" in r.reason


def test_one_ambiguous_payload_cell_is_recovered_by_parity():
    code = 12345
    r = g2g.read_barcode(render_scene(strip_with(code, {PAYLOAD0 + 5: 127.5}), strip_to_px()))
    assert r.code == code and r.reason == "erasure" and r.ambiguous == (PAYLOAD0 + 5,)


def test_locate_false_reads_native_and_resized_strip():
    for code in (0, 1, 777, 65535):
        assert g2g.decode_barcode(g2g.render_barcode(code), locate=False) == code
        big = cv2.resize(g2g.render_barcode(code), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        assert g2g.decode_barcode(big, locate=False) == code


# ---------- refusals ----------
def test_refuses_empty_and_flat_images():
    assert g2g.read_barcode(np.zeros((180, 520), np.uint8)).reason == "no strip found"
    assert g2g.decode_barcode(np.full((180, 520), 200, np.uint8)) is None
    assert g2g.locate_barcode(np.zeros((24, 300), np.uint8)) is None


def test_refuses_strip_cut_by_the_image_border():
    Hm = strip_to_px(centre=(120.0, 180.0))   # left end outside the canvas
    assert g2g.decode_barcode(render_scene(g2g.render_barcode(99), Hm)) is None


def test_refuses_strip_tilted_beyond_max_tilt():
    # upright strip, long axis steeper than MAX_TILT_DEG: refused before any cell (or the mark) is read
    Hm = strip_to_px(scale=1.0, rot_deg=g2g.MAX_TILT_DEG + 15, yaw_deg=0)
    img = render_scene(g2g.render_barcode(99), Hm, shape=(480, 640))
    assert g2g.decode_barcode(img) is None


def test_refuses_three_ambiguous_payload_cells():
    a = strip_with(500, {PAYLOAD0 + 1: 127.5, PAYLOAD0 + 7: 127.5, PAYLOAD0 + 12: 127.5})
    r = g2g.read_barcode(render_scene(a, strip_to_px()))
    assert r.code is None and "3 ambiguous payload cells" in r.reason and r.corners is not None


def test_refuses_parity_cell_alone_ambiguous():
    r = g2g.read_barcode(render_scene(strip_with(500, {PARITY: 127.5}), strip_to_px()))
    assert r.code is None and "0 ambiguous payload cells, parity ambiguous" in r.reason


def test_refuses_wrong_parity():
    code = 500
    par = g2g.encode_bits(code)[PARITY]
    r = g2g.read_barcode(render_scene(strip_with(code, {PARITY: 255.0 * (1 - par)}), strip_to_px()))
    assert r.code is None and r.reason == "parity fails"


@pytest.mark.parametrize("cell,level", [(0, 0.0), (1, 255.0), (2, 0.0), (g2g.N_CELLS - 3, 255.0),
                                        (g2g.N_CELLS - 3, 127.5), (g2g.N_CELLS - 1, 127.5)])
def test_refuses_broken_guards(cell, level):
    r = g2g.read_barcode(render_scene(strip_with(500, {cell: level}), strip_to_px()))
    assert r.code is None and r.reason in ("guard cells wrong or ambiguous", "frame/margin levels do not match the guards")


def test_refuses_low_contrast_strip():
    a = 100 + 10 * g2g.render_barcode(321).astype(np.float32) / 255
    assert g2g.decode_barcode(render_scene(a, strip_to_px(), bg=100, noise=4)) is None
    assert g2g.read_barcode(a, locate=False).reason == "low contrast between guard cells"


def test_refuses_when_frame_does_not_match_guards():
    a = g2g.render_barcode(321).astype(np.float32)
    a[:g2g.FRAME, :] = a[-g2g.FRAME:, :] = 60          # dim frame, bright guards
    a[:, :g2g.FRAME] = a[:, -g2g.FRAME:] = 60
    assert g2g.read_barcode(a, locate=False).reason == "frame/margin levels do not match the guards"


def test_misplaced_cells_are_ambiguous_not_misread():
    # cells shifted by half a cell: every sampling window straddles two cells
    a = g2g.render_barcode(4321).astype(np.float32)
    p, half = g2g.PAD, g2g.CELL_W // 2
    a[p:p + g2g.CELL_H, p + half:-p] = a[p:p + g2g.CELL_H, p:-p - half].copy()
    r = g2g.read_barcode(a, locate=False)
    assert r.code is None


def test_refines_from_a_poor_initial_quad():
    Hm = strip_to_px(rot_deg=-8, yaw_deg=25)
    img = render_scene(g2g.render_barcode(2024), Hm).astype(np.float32)
    true_inner = cv2.perspectiveTransform(g2g._MODEL_INNER.reshape(-1, 1, 2), Hm).reshape(4, 2)
    rough = true_inner + np.random.default_rng(1).uniform(-2.0, 2.0, (4, 2))
    H, why = g2g._refine(img, rough)
    assert why == "" and np.abs(g2g._map(H, g2g._MODEL_INNER) - true_inner).max() < 0.25
    flat = np.full_like(img, 90.0)
    H, why = g2g._refine(flat, rough)
    assert H is None and why in ("frame edge not found", "frame edge not straight")


# ---------- helpers ----------
def test_fit_line_is_robust_and_refuses_too_few_points():
    x = np.linspace(0, 100, 60)
    pts = np.c_[x, 0.25 * x + 3 + np.random.default_rng(0).normal(0, 0.05, x.size)]
    pts[::10, 1] += 15                                     # 10% outliers
    line, rms, frac = g2g.fit_line(pts)
    a, b, c = line
    assert np.hypot(a, b) == pytest.approx(1)
    assert -a / b == pytest.approx(0.25, abs=2e-3) and -c / b == pytest.approx(3, abs=0.05)
    assert rms < 0.1 and frac == pytest.approx(0.9, abs=0.02)
    assert g2g.fit_line(pts[:2]) is None
    c0, n = g2g._tls(np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]))
    assert np.allclose(c0, [1, 1]) and abs(n[1]) == pytest.approx(1)


def test_meet_map_and_sample():
    assert np.allclose(g2g._meet(np.array([1.0, 0, -2]), np.array([0, 1.0, -3])), [2, 3])
    assert g2g._meet(np.array([1.0, 0, -2]), np.array([1.0, 0, -5])) is None   # parallel
    H = np.array([[2.0, 0, 1], [0, 3.0, -1], [0, 0, 1]])
    assert np.allclose(g2g._map(H, [[1, 1], [0, 0]]), [[3, 2], [1, -1]])
    img = np.array([[0, 100], [200, 300]], np.float32)
    assert g2g._sample(img, np.array([[0.5, 0.5], [1.0, 0.0]])) == pytest.approx([150, 100])


def test_order_quad_gives_tl_tr_br_bl_and_refuses_bad_shapes():
    quad = np.array([[10, 10], [300, 20], [298, 60], [12, 50]], float)
    for k in range(4):
        for q in (np.roll(quad, k, 0), np.roll(quad[::-1], k, 0)):
            assert np.allclose(g2g._order_quad(q), quad)
    assert g2g._order_quad(np.array([[0, 0], [50, 0], [50, 50], [0, 50]], float)) is None   # square
    c, s = np.cos(np.radians(75)), np.sin(np.radians(75))
    tilted = (quad - quad.mean(0)) @ np.array([[c, -s], [s, c]]).T
    assert g2g._order_quad(tilted) is None


def test_candidate_quads_and_outline_fit_find_the_inner_frame():
    Hm = strip_to_px(rot_deg=10)
    img = render_scene(g2g.render_barcode(31337), Hm).astype(np.float32)
    true_inner = cv2.perspectiveTransform(g2g._MODEL_INNER.reshape(-1, 1, 2), Hm).reshape(4, 2)
    quads = [q for qs in g2g._candidate_passes(img) for q in qs]
    assert quads and min(np.abs(q - true_inner).max() for q in quads) < 1.5
    # outline fit straightens a coarse polygon to the region's sides
    mask = np.zeros((360, 640), np.uint8)
    cv2.fillConvexPoly(mask, np.round(true_inner).astype(np.int32), 1)
    cnt = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    coarse = true_inner + [[3, -2], [-3, 2], [2, 3], [-2, -3]]
    assert np.abs(g2g._outline_quad(cnt, coarse) - true_inner).max() < 1.5
    assert list(g2g._candidate_passes(np.full((100, 100), 50, np.float32))) == []
    # a strip-shaped dark bar without holes (no white guard cells inside) is not a candidate
    bar = np.full((360, 640), 200, np.float32)
    cv2.fillConvexPoly(bar, np.round(true_inner).astype(np.int32), 20.0)
    assert list(g2g._candidate_passes(bar)) == []


def test_model_samples_lie_inside_their_cells_and_rings():
    cells, frame, margin, ends, beside = g2g._model_samples()
    assert cells.shape[0] == g2g.N_CELLS
    for i in range(g2g.N_CELLS):
        u = cells[i, :, 0]
        assert u.min() > g2g.PAD + i * g2g.CELL_W and u.max() < g2g.PAD + (i + 1) * g2g.CELL_W
    strip = g2g.render_barcode(0).astype(np.float32)
    H = np.array([[1.0, 0, -0.5], [0, 1.0, -0.5], [0, 0, 1]])
    assert g2g._sample(strip, g2g._map(H, frame)).min() == 255
    assert g2g._sample(strip, g2g._map(H, margin)).max() == 0
    assert g2g._sample(strip, g2g._map(H, ends)).min() == 255
    assert g2g._sample(strip, g2g._map(H, beside)).max() == 0


def test_read_cells_reports_levels():
    strip = g2g.render_barcode(4).astype(np.float32)
    r = g2g._read_cells(strip, np.array([[1.0, 0, -0.5], [0, 1.0, -0.5], [0, 0, 1]]))
    assert isinstance(r, g2g.BarcodeRead) and r.code == 4
    assert np.allclose(r.levels, g2g.encode_bits(4))


def test_straight_allows_noise_but_not_a_bend_or_an_imprecise_line():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 300, 300)
    fpx = 6.0                                                    # frame thickness in px
    noisy = np.c_[t, 50 + rng.normal(0, 1.0, t.size)]          # 1 px scatter: straight, allowed
    assert g2g._straight(noisy, g2g.fit_line(noisy)[0], t, fpx)
    bends = {"sag of 1.5 frame thicknesses": 1.5 * fpx * (2 * t / 300 - 1) ** 2,
             "last quarter stepped by 1 frame thickness": np.where(t > 225, fpx, 0.0),
             "last quarter ramps to 2 frame thicknesses": np.where(t > 225, (t - 225) / 75 * 2 * fpx, 0.0)}
    for name, y in bends.items():
        e = np.c_[t, 50 + y + rng.normal(0, 0.3, t.size)]
        assert not g2g._straight(e, g2g.fit_line(e)[0], t, fpx), name
    few = noisy[::30]                                            # 10 points, 1 px scatter: offset SE 0.3 px
    assert g2g._straight(few, g2g.fit_line(few)[0], t[::30], fpx=6.0)
    assert not g2g._straight(few, g2g.fit_line(few)[0], t[::30], fpx=2.0)


def test_cell_edge_mistaken_for_the_frame_is_refused():
    # what a white cell's right edge taken for the frame's inner edge looks like: a "frame" column
    # that is white beside the cells but dark level with the margin rows
    a = g2g.render_barcode(20480).astype(np.float32)
    F, M = g2g.FRAME, g2g.MARGIN
    a[F:F + M, :F] = a[-F - M:-F, :F] = 0
    H = np.array([[1.0, 0, -0.5], [0, 1.0, -0.5], [0, 0, 1]])
    r = g2g._read_cells(a, H)
    assert r.code is None and r.reason == "frame/margin levels do not match the guards"
    # a grey artefact's edge taken for it: a sharp grey "frame" end (no blur light beside it)
    a = g2g.render_barcode(20480).astype(np.float32)
    a[:, :F] = 128
    assert g2g._read_cells(a, H).reason == "frame/margin levels do not match the guards"
    # end to end: a grey occluder over the start of the strip never yields a wrong code
    rng = np.random.default_rng(3)
    for i in range(30):
        code = int(rng.integers(0, 65535))
        b = g2g.render_barcode(code).astype(np.float32)
        x0 = int(rng.integers(8, 40))
        b[:, x0:x0 + 18] = 128
        assert g2g.decode_barcode(render_scene(b, strip_to_px(rot_deg=float(rng.uniform(-5, 5))), seed=i)) in (None, code)


def test_horizontal_motion_blur_does_not_cost_clean_reads():
    # a 7 px horizontal smear dims the FRAME-wide short sides of the frame well below the long ones;
    # the per-side check must only refuse a margin-dark end, not a dimmed one
    rng = np.random.default_rng(5)
    k = np.full((1, 7), 1 / 7, np.float32)
    for i in range(12):
        code = int(rng.integers(0, 65535))
        Hm = strip_to_px(scale=float(rng.uniform(1.0, 1.3)), rot_deg=float(rng.uniform(-10, 10)),
                         yaw_deg=float(rng.uniform(-20, 20)))
        img = render_scene(g2g.render_barcode(code), Hm, blur=0, noise=0).astype(np.float32)
        img = cv2.GaussianBlur(cv2.filter2D(img, -1, k), (0, 0), 0.8)
        img = np.clip(img + np.random.default_rng(i).normal(0, 6, img.shape), 0, 255).astype(np.uint8)
        r = g2g.read_barcode(img)
        assert r.code == code, (i, r.reason)


def test_two_strips_with_different_codes_are_refused():
    canvas = np.full((480, 640), 35.0, np.float32)
    one = render_scene(g2g.render_barcode(111), strip_to_px(scale=1.0, yaw_deg=0, rot_deg=0, centre=(320, 120)),
                       shape=(480, 640), noise=0)
    two = render_scene(g2g.render_barcode(222), strip_to_px(scale=1.0, yaw_deg=0, rot_deg=0, centre=(320, 340)),
                       shape=(480, 640), noise=0)
    both = np.maximum(one, two)
    r = g2g.read_barcode(both)
    assert r.code is None and r.reason == "strips with different codes in one frame"
    same = np.maximum(one, render_scene(g2g.render_barcode(111), strip_to_px(scale=1.0, yaw_deg=0, rot_deg=0,
                                                                              centre=(320, 340)), shape=(480, 640), noise=0))
    assert g2g.decode_barcode(same) == 111
    assert canvas.shape == both.shape


# ---------- orientation mark (AC-3.9, Q-12) ----------
MARK_W, MARK_D = 2, g2g.N_CELLS - 3       # always white / always dark; they swap places in a mirrored view
PARITY_1, PARITY_0 = 12345, 12346          # one counter of each parity: before the mark, parity 1 read backwards


def mirrored(a):
    return a[:, ::-1]


def turned(a):
    return a[::-1, ::-1]


def test_guards_never_match_their_own_mirror_image_whatever_the_counter():
    assert MARK_W + MARK_D == g2g.N_CELLS - 1
    assert g2g.STOP_GUARD != g2g.START_GUARD[::-1]
    for code in range(1 << g2g.N_BITS):
        bits = g2g.encode_bits(code)
        back = bits[::-1]
        assert len(bits) == g2g.N_CELLS and (bits[MARK_W], bits[MARK_D]) == (1, 0)
        assert (back[MARK_W], back[MARK_D]) == (0, 1)          # both cells of the mark read wrong
    assert [g2g.encode_bits(c)[PARITY] for c in (PARITY_1, PARITY_0)] == [1, 0]


@pytest.mark.parametrize("code", [PARITY_1, PARITY_0, 0, 65535])
@pytest.mark.parametrize("flip", [mirrored, turned])
def test_reversed_strip_is_refused_with_its_reason(code, flip):
    a = flip(g2g.render_barcode(code))
    r = g2g.read_barcode(a, locate=False)
    assert r.code is None and r.reason == g2g.REVERSED and r.corners is None
    for i, kw in enumerate([{}, dict(rot_deg=-20, yaw_deg=-35), dict(scale=1.0, yaw_deg=40)]):
        img = render_scene(a, strip_to_px(**kw), seed=i)
        r = g2g.read_barcode(img)
        assert r.code is None and r.reason == g2g.REVERSED, (kw, r.reason)
        assert g2g.decode_barcode(img) is None and g2g.locate_barcode(img) is None


def test_mirrored_equals_turned_and_flipped_top_to_bottom_equals_upright():
    # the strip is symmetric top to bottom, so there are only two views to tell apart
    for code in (PARITY_1, PARITY_0):
        a = g2g.render_barcode(code)
        assert np.array_equal(mirrored(a), turned(a)) and not np.array_equal(mirrored(a), a)
        both = mirrored(turned(a))                                     # mirrored AND turned = flipped vertically
        assert np.array_equal(both, a)
        assert g2g.decode_barcode(render_scene(both, strip_to_px())) == code   # the right counter: read it


@pytest.mark.parametrize("rot_deg,reason", [(180.0, g2g.REVERSED), (150.0, g2g.REVERSED), (-140.0, g2g.REVERSED),
                                            (100.0, None)])
def test_strip_rotated_past_the_tilt_limit_is_never_read_backwards(rot_deg, reason):
    for code in (PARITY_1, PARITY_0):
        Hm = strip_to_px(scale=1.0, rot_deg=rot_deg, yaw_deg=10, centre=(320, 240))
        r = g2g.read_barcode(render_scene(g2g.render_barcode(code), Hm, shape=(480, 640)))
        assert r.code is None and (reason is None or r.reason == reason), (code, r.reason)


def test_blends_leave_the_mark_alone_upright_read_reversed_refused():
    for code in (PARITY_1, PARITY_0, 32767, 65535):                    # 65535 -> 0: the counter wraps
        nxt = (code + 1) % (1 << g2g.N_BITS)
        for w in (0.5, 0.6, 0.35):
            a = w * g2g.render_barcode(code).astype(np.float32) + (1 - w) * g2g.render_barcode(code + 1).astype(np.float32)
            r = g2g.read_barcode(render_scene(a, strip_to_px()))
            assert r.code in (code, nxt) and r.reason == "blend", (code, w, r.reason)
            assert w == 0.5 or r.code == (code if w > 0.5 else nxt)
            assert r.levels[MARK_W] > 0.9 and r.levels[MARK_D] < 0.1
            for flip in (mirrored, turned):
                r = g2g.read_barcode(render_scene(flip(a), strip_to_px()))
                assert r.code is None and r.reason == g2g.REVERSED, (code, w, r.reason)


def test_one_artefact_on_a_reversed_strip_never_makes_it_read():
    # the mark needs two opposite changes 18 cells apart; one cell or one patch can give only one
    for code in (PARITY_1, PARITY_0):
        for i in range(g2g.N_CELLS):
            for level in (0.0, 127.5, 255.0):
                a = mirrored(strip_with(code, {i: level}))
                assert g2g.read_barcode(a, locate=False).code is None, (code, i, level)
        for width in (3, 8, 15):
            for first in range(0, g2g.N_CELLS - width + 1, 3):
                for level in (0.0, 127.5, 255.0):
                    a = mirrored(strip_with(code, dict.fromkeys(range(first, first + width), level)))
                    assert g2g.read_barcode(a, locate=False).code is None, (code, first, width, level)


def test_upright_strip_is_read_next_to_its_mirrored_copy():
    # e.g. a mirrored camera preview on a laptop inside the phone's view
    kw = dict(scale=1.0, yaw_deg=0, rot_deg=0)
    up = render_scene(g2g.render_barcode(PARITY_1), strip_to_px(centre=(320, 120), **kw), shape=(480, 640), noise=0)
    rev = render_scene(mirrored(g2g.render_barcode(PARITY_1)), strip_to_px(centre=(320, 340), **kw),
                       shape=(480, 640), noise=0)
    assert g2g.decode_barcode(np.maximum(up, rev)) == PARITY_1


def test_refusal_reports_the_most_telling_strip():
    tells = [g2g._tells(r) for r in (g2g.BarcodeRead(None, "frame edge not found"), g2g.BarcodeRead(None, g2g.REVERSED),
                                     g2g.BarcodeRead(None, "parity fails", corners=np.zeros((4, 2))))]
    assert tells == sorted(tells) and len(set(tells)) == 3
    # a reversed strip next to one whose guards are painted over: the reversed one is reported
    kw = dict(scale=1.0, yaw_deg=0, rot_deg=0)
    for first, second in ((120, 340), (340, 120)):
        bad = render_scene(strip_with(PARITY_1, {1: 255.0}), strip_to_px(centre=(320, first), **kw), shape=(480, 640), noise=0)
        rev = render_scene(mirrored(g2g.render_barcode(PARITY_0)), strip_to_px(centre=(320, second), **kw),
                           shape=(480, 640), noise=0)
        r = g2g.read_barcode(np.maximum(bad, rev))
        assert r.code is None and r.reason == g2g.REVERSED


def test_counter_range_covers_a_session_and_wraps():
    # 15 min is our own margin, not a spec value: docs/LATENCY_MEASUREMENT.md asks for >= 50 events, >= 0.5 s
    # apart, in each of 3 conditions, i.e. at least 75 s of recording
    assert (1 << g2g.N_BITS) / 60.0 > 15 * 60                           # seconds at 60 fps before it wraps
    assert g2g.encode_bits(1 << g2g.N_BITS) == g2g.encode_bits(0)
