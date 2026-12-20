"""Unit tests of the projector bridge (livewall/projector.py): structured-light calibration."""
import cv2
import numpy as np
import pytest

from livewall import projector as P
from livewall.geometry import make_wall_camera
from livewall.metrics.projector import reproj_mean_px, static_registration_cm
from livewall.synth.projcam import MAX_CAPTURES, PROJ_H, PROJ_W, ProjectorCameraSim


def _grid_err(H_est, H_true):
    u, v = np.meshgrid(np.linspace(40, PROJ_W - 40, 20), np.linspace(40, PROJ_H - 40, 12))
    g = np.c_[u.ravel(), v.ravel(), np.ones(u.size)]
    a, b = g @ np.asarray(H_est).T, g @ np.asarray(H_true).T
    return float(np.mean(np.linalg.norm(a[:, :2] / a[:, 2:] - b[:, :2] / b[:, 2:], axis=1)))


# ---------- patterns ----------
def test_n_bits_addresses_every_stripe():
    assert P.n_bits(1280) == 6 and P.n_bits(720) == 5            # 40 and 23 stripes of 32 px
    assert P.n_bits(32) == 1 and P.n_bits(33) == 1 and P.n_bits(65) == 2


def test_gray_code_roundtrip():
    s = np.arange(4096)
    assert np.array_equal(P._gray_to_binary(P._gray(s)), s)
    flips = P._gray(s[1:]) ^ P._gray(s[:-1])                       # neighbours differ in one bit
    assert np.all((flips > 0) & ((flips & (flips - 1)) == 0))


@pytest.mark.parametrize("n_px", [1280, 720])
def test_stripe_profile_complement_is_the_mirror_image_about_every_edge(n_px):
    for bit in range(P.n_bits(n_px)):
        p = P.stripe_profile(n_px, bit).astype(int)
        b = (P._gray(np.arange(n_px) // P.STRIPE_PX) >> bit) & 1
        edges = np.nonzero(b[:-1] != b[1:])[0]                    # edge between e and e+1
        assert len(edges) > 0
        for e in edges:
            n = np.arange(min(10, e + 1, n_px - e - 1))
            assert np.array_equal(p[e + 1 + n], 255 - p[e - n])     # complement == mirror
            assert (p[e] > 127) != (p[e + 1] > 127)
        far = np.ones(n_px, bool)
        for e in edges:
            far[max(0, e - 12):e + 14] = False
        assert np.array_equal(p[far], 255 * b[far])               # binary away from the edges


def test_patterns_fit_the_capture_budget():
    seq = P.patterns()
    assert len(seq) == 2 + 2 * (P.n_bits(PROJ_W) + P.n_bits(PROJ_H)) == 24 <= MAX_CAPTURES
    assert all(p.shape == (PROJ_H, PROJ_W) and p.dtype == np.uint8 for _, p in seq)
    names = [n for n, _ in seq]
    assert len(set(names)) == len(names)
    d = dict(seq)
    assert np.array_equal(d["u3~"], 255 - d["u3"]) and np.array_equal(d["v2~"], 255 - d["v2"])


# ---------- decoding ----------
def _render_axis(n_px, scale, offset, shape=(40, 500), gamma=2.2):
    """Camera rows see projector u = scale * x + offset; returns (pattern - complement) per bit."""
    h, w = shape
    M = np.array([[scale, 0, offset], [0, 1, 0]], np.float64)     # camera -> projector (inverse map)
    diffs = []
    for j in range(P.n_bits(n_px)):
        prof = P.stripe_profile(n_px, j).astype(np.float32)
        img_p = np.tile(((prof / 255) ** gamma)[None, :], (h, 1)).astype(np.float32)
        img_n = np.tile((((255 - prof) / 255) ** gamma)[None, :], (h, 1)).astype(np.float32)
        warp = lambda im: cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        diffs.append(100 * (cv2.GaussianBlur(warp(img_p), (0, 0), 1.0) - cv2.GaussianBlur(warp(img_n), (0, 0), 1.0)))
    return diffs


def test_decode_axis_reads_the_stripe_index():
    diffs = _render_axis(1280, 1.6, 10.3)
    stripe, ok = P.decode_axis(diffs, np.full(diffs[0].shape, 100.0, np.float32))
    x = np.arange(diffs[0].shape[1])
    u = 1.6 * x + 10.3
    truth = (np.round(u).astype(int) // P.STRIPE_PX)
    far = np.abs(((u + 0.5) % P.STRIPE_PX) - P.STRIPE_PX / 2) < P.STRIPE_PX / 2 - 8   # away from edges
    assert ok[:, far].all() and np.array_equal(stripe[0, far], truth[far])


def test_edge_points_are_sub_pixel_and_labelled():
    scale, off = 1.6, 10.3
    diffs = _render_axis(1280, scale, off)
    rng = np.full(diffs[0].shape, 100.0, np.float32)
    stripe, ok = P.decode_axis(diffs, rng)
    x, y, k = P.edge_points(diffs, stripe, ok, rng > P.MIN_RANGE, 40)
    assert len(x) > 0 and set(np.unique(k)) == set(range(1, 26))  # every edge inside 10..810 px
    x_true = (P.STRIPE_PX * k - 0.5 - off) / scale
    assert np.abs(x - x_true).max() < 0.05                       # camera px, despite gamma 2.2


def test_clean_line_rejects_outliers():
    rng = np.random.default_rng(0)
    y = np.arange(200.0)
    pts = np.c_[0.1 * y + 50 + rng.normal(0, 0.05, 200), y]
    pts[::17, 0] += 5.0
    keep = P.clean_line(pts)
    assert not keep[::17].any() and keep.sum() >= 200 - 12 - 5


def test_fit_proj_from_cam_recovers_a_known_homography():
    sim = ProjectorCameraSim(5)
    H_cp = sim.H_cam_from_proj
    rng = np.random.default_rng(1)
    cam, tgt, ax = [], [], []
    for a, n_px in ((0, PROJ_W), (1, PROJ_H)):
        for k in range(1, n_px // P.STRIPE_PX):
            t = P.STRIPE_PX * k - 0.5
            s = np.linspace(0, PROJ_H if a == 0 else PROJ_W, 60)
            uv = np.c_[np.full(60, t), s] if a == 0 else np.c_[s, np.full(60, t)]
            q = np.c_[uv, np.ones(60)] @ H_cp.T
            cam.append(q[:, :2] / q[:, 2:] + rng.normal(0, 0.05, (60, 2)))
            tgt.append(np.full(60, t))
            ax.append(np.full(60, a))
    G, res = P.fit_proj_from_cam(np.concatenate(cam), np.concatenate(tgt), np.concatenate(ax))
    assert _grid_err(np.linalg.inv(G), H_cp) < 0.02
    assert np.sqrt(np.mean(res ** 2)) < 0.2                       # 0.05 camera px ~ 0.08 projector px


# ---------- end to end on the simulated projector-camera ----------
def test_calibrate_recovers_the_simulated_room():
    sim = ProjectorCameraSim(7)                                   # not a bench room
    rep = P.calibrate_report(sim.capture)
    assert rep.H_cam_from_proj is not None, rep.reason
    assert rep.captures == 24 == sim.captures
    assert rep.n_lines_u >= 30 and rep.n_lines_v >= 18 and rep.rms_proj_px < P.MAX_RMS_PROJ_PX
    assert reproj_mean_px(sim, rep.H_cam_from_proj) < 0.1
    w = sim.world_from_proj(np.random.default_rng(0).uniform([100, 80], [1180, 640], (50, 2)))
    assert static_registration_cm(sim, w, P.proj_from_world(rep.H_cam_from_proj, sim.cam, w)) < 0.1


def test_calibrate_resolves_orientation_of_a_rotated_projector():
    sim = ProjectorCameraSim(8)
    flip = np.array([[-1, 0, PROJ_W - 1], [0, -1, PROJ_H - 1], [0, 0, 1.0]])   # mounted upside down
    H = P.calibrate(lambda p: sim.capture(np.ascontiguousarray(p[::-1, ::-1])))
    assert H is not None and _grid_err(H, sim.H_cam_from_proj @ flip) < 0.1


def test_calibrate_refuses_with_a_reason():
    rep = P.calibrate_report(lambda p: np.full((540, 960), 80, np.uint8))         # projector unseen
    assert rep.H_cam_from_proj is None and "not seen" in rep.reason
    noise = np.random.default_rng(0)
    rep = P.calibrate_report(lambda p: noise.integers(0, 256, (540, 960)).astype(np.uint8))
    assert rep.H_cam_from_proj is None and "too few" in rep.reason
    sim = ProjectorCameraSim(9)
    for _ in range(MAX_CAPTURES - 5):
        sim.capture(np.zeros((PROJ_H, PROJ_W), np.uint8))
    rep = P.calibrate_report(sim.capture)                         # budget runs out mid-sequence
    assert rep.H_cam_from_proj is None and "budget" in rep.reason
    assert P.calibrate(lambda p: np.full((540, 960), 80, np.uint8)) is None


def test_calibrate_refuses_a_wall_that_is_not_one_plane():
    sim = ProjectorCameraSim(4)
    yy, xx = np.mgrid[0:540, 0:960].astype(np.float32)
    mx, my = xx + 6 * np.sin(yy / 25), yy + 6 * np.sin(xx / 25)  # wavy surface: lines are not straight

    def cap(p):
        return cv2.remap(sim.capture(p), mx, my, cv2.INTER_LINEAR)
    rep = P.calibrate_report(cap)
    assert rep.H_cam_from_proj is None and rep.reason


def test_proj_from_world_uses_the_estimated_h_and_the_wall_camera():
    sim = ProjectorCameraSim(3)
    w = np.array([[1.0, 1.0], [2.5, 0.6], [3.0, 1.8]])
    uv = P.proj_from_world(sim.H_cam_from_proj, sim.cam, w)
    assert np.abs(sim.world_from_proj(uv) - w).max() < 1e-9
    assert P.proj_from_world(None, make_wall_camera(), w) is None
    assert P.proj_from_world(np.full((3, 3), np.nan), make_wall_camera(), w) is None
