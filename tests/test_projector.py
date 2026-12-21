"""Unit tests of the projector bridge (livewall/projector.py): structured-light calibration and the
motion-to-photon predictor."""
import math
import re
import time

import cv2
import numpy as np
import pytest

from livewall import projector as P
from livewall.geometry import make_wall_camera
from livewall.metrics.projector import reproj_mean_px, static_registration_cm
from livewall.synth.projcam import (MAX_CAPTURES, MOTION_TO_PHOTON_S, PROJ_H, PROJ_W, ProjectorCameraSim,
                                    flight_paths)
from livewall.synth.scenes import default_scenes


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


# ---------- Predictor ----------
MTP = MOTION_TO_PHOTON_S


class _Quadratic:
    """Control: least-squares quadratic through the last 8 samples, extrapolated."""

    def __init__(self):
        self.t, self.x = [], []

    def push(self, t, xy):
        self.t.append(t)
        self.x.append(xy)

    def predict(self, tt):
        t = np.array(self.t[-8:])
        return np.array([np.polyval(np.polyfit(t - t[-1], x, 2), tt - t[-1]) for x in np.array(self.x[-8:]).T])


def _times(duration, fps=60.0):
    return np.arange(int(duration * fps)) / fps


def _errors_cm(pred, fn, t, noise=0.0015, seed=0, skip=9):
    """Feed fn(t) + noise; error of each prediction 60 ms ahead (cm, nan = None), from sample `skip` on."""
    r = np.random.default_rng(seed)
    out = []
    for k, tk in enumerate(t):
        pred.push(float(tk), fn(np.array([tk]))[0] + r.normal(0, noise, 2))
        p = pred.predict(float(tk) + MTP) if k >= skip else None
        if k >= skip:
            out.append(np.nan if p is None else 100 * float(np.linalg.norm(p - fn(np.array([tk + MTP]))[0])))
    return np.array(out)


def _const_acc(a, v=(1.5, 1.0), p=(0.5, 1.0)):
    a, v, p = np.array(a, float), np.array(v, float), np.array(p, float)
    return lambda t: p + v * np.asarray(t)[:, None] + 0.5 * a * np.asarray(t)[:, None] ** 2


def _bounce(t, tb=0.5, vx=0.8, v_down=4.0, e=0.75, y=0.12):
    """Free flight hitting the floor line at tb, leaving with e x the vertical speed."""
    u = np.asarray(t, float) - tb
    return np.stack([1.0 + vx * u, y + np.where(u < 0, -v_down, e * v_down) * u - 4.905 * u ** 2], 1)


def test_predictor_removes_the_lag_on_flights_and_rolls():
    errs, last = [], []
    for s in range(20, 26):
        for k, (t, _, fn) in enumerate(flight_paths(s)):
            errs.append(_errors_cm(P.Predictor(), fn, t, noise=0.003, seed=100 * s + k, skip=6))
            last.append(100 * np.linalg.norm(fn(t + MTP) - fn(t), axis=1))
    errs = np.concatenate(errs)
    assert np.percentile(np.concatenate(last), 95) > 15            # what showing the last value costs
    assert np.isnan(errs).mean() < 0.02 and np.nanpercentile(errs, 95) < 2.0


@pytest.mark.parametrize("acc", [(0, 0), (0, -9.81), (0, -11.0), (0, 9.81), (3, 0), (-3, -3), (6, -4)])
def test_predictor_assumes_no_particular_acceleration(acc):
    """Gravity is one hypothesis: any constant acceleration is predicted better than by a free quadratic."""
    e, q = [], []
    for s in range(6):
        e.append(_errors_cm(P.Predictor(), _const_acc(acc), _times(0.8), seed=s))
        q.append(_errors_cm(_Quadratic(), _const_acc(acc), _times(0.8), seed=s))
    e, q = np.concatenate(e), np.concatenate(q)
    assert not np.isnan(e).any()
    assert np.percentile(e, 95) < min(1.0, np.percentile(q, 95))


@pytest.mark.parametrize("scene", ["incline", "pendulum"])
def test_predictor_follows_motion_that_is_not_free_flight(scene):
    e, q = [], []
    for s in range(30, 34):
        sc = default_scenes(s)[scene]
        t = _times(sc.duration - MTP)
        e.append(_errors_cm(P.Predictor(), sc.pos, t, seed=s))
        q.append(_errors_cm(_Quadratic(), sc.pos, t, seed=s))
    e, q = np.concatenate(e), np.concatenate(q)
    assert not np.isnan(e).any()
    assert np.percentile(e, 95) < min(1.7, np.percentile(q, 95))


def test_predictor_beliefs_name_the_motion():
    assert P.Predictor().beliefs() == {}
    for acc, name in (((0, 0), "rest or roll"), ((0, -9.81), "free flight"), ((5, 5), "swing or ramp")):
        pr = P.Predictor()
        _errors_cm(pr, _const_acc(acc), _times(0.4))
        b = pr.beliefs()
        assert abs(sum(b.values()) - 1) < 1e-9 and max(b, key=b.get) == name and b[name] > 0.5


def test_predictor_measures_the_noise():
    for noise in (0.0007, 0.0015, 0.004):
        pr = P.Predictor()
        assert pr.noise_sd() == P.NOISE_PRIOR_M                    # nothing measured yet
        _errors_cm(pr, _const_acc((0, -9.81)), _times(2.0), noise=noise)
        assert abs(pr.noise_sd() / noise - 1) < 0.3


def test_predictor_sd_is_honest():
    """About 95% of the errors lie within the p95 radius that sd_m states (2.45 SD)."""
    z = []
    for s in range(40, 44):
        for t, _, fn in flight_paths(s):
            pr, r = P.Predictor(), np.random.default_rng(s)
            for tk in t:
                pr.push(tk, fn(tk)[0] + r.normal(0, 0.003, 2))
                p = pr.predict(tk + MTP)
                if p is not None:
                    assert 0 < pr.sd_m <= pr.max_sd_m and pr.reason is None
                    z.append(np.linalg.norm(p - fn(tk + MTP)[0]) / pr.sd_m)
    assert np.mean(np.array(z) < 2.45) > 0.92


def test_predictor_relearns_the_velocity_after_a_bounce():
    t = _times(0.8)
    wrong, late = [], []
    for s in range(20):
        jitter = s / 20 / 60                                       # phase of the impact between frames
        e = _errors_cm(P.Predictor(), _bounce, t + jitter, seed=s, skip=0)
        k = np.round((t + jitter - 0.5) * 60, 6)                   # frames since the impact
        wrong.append(e[(k >= 2)])                                  # two frames show the new motion
        late.append(e[(k >= 5) & (k < 9)])
    wrong, late = np.concatenate(wrong), np.concatenate(late)
    assert np.nanmax(wrong) < 5.0                                  # refuse, but never show the old path
    assert np.isnan(wrong).mean() < 0.15
    assert not np.isnan(late).any() and np.percentile(late, 95) < 2.5


@pytest.mark.parametrize("off_m, may_refuse", [((0.3, 0.8), False), ((0.02, 0.3), True)])
def test_predictor_does_not_follow_a_single_false_position(off_m, may_refuse):
    """Far off: predicted through it. Close enough to be a bounce: it may refuse, never follow."""
    fn = _const_acc((0, -9.81), v=(2.0, 4.0))
    refused = 0
    for s in range(20):
        pr, r = P.Predictor(), np.random.default_rng(s)
        for k, tk in enumerate(_times(0.8)):
            p = fn(np.array([tk]))[0] + r.normal(0, 0.0015, 2)
            if k == 25:
                ang = r.uniform(0, 2 * np.pi)
                p = p + r.uniform(*off_m) * np.array([np.cos(ang), np.sin(ang)])
            pr.push(tk, p)
            q = pr.predict(tk + MTP)
            if k >= 24:
                refused += q is None
                assert q is None or np.linalg.norm(q - fn(np.array([tk + MTP]))[0]) < 0.05
    assert refused <= (20 * 3 if may_refuse else 0)


def test_predictor_moves_to_a_track_that_jumped():
    pr, r = P.Predictor(), np.random.default_rng(1)
    for k in range(60):
        x = np.array([1 + 0.02 * k, 1.0]) if k < 40 else np.array([3 - 0.02 * (k - 40), 0.5])
        pr.push(k / 60, x + r.normal(0, 0.0015, 2))
        p = pr.predict(k / 60 + MTP)
        if k >= 41:                                                # second sample at the new place
            assert p is None or np.linalg.norm(p - x - [-0.072, 0]) < 0.05
        if k == 41:                                                # it knows that this has just started
            assert ", 0 ms after the motion started or changed" in pr.reason
        if k >= 45:
            assert p is not None


def _fed(n=30, t0=0.0, fn=None):
    fn = fn or _const_acc((0, 0))
    pr, r = P.Predictor(), np.random.default_rng(0)
    for tk in _times(n / 60 + 1e-9):
        pr.push(t0 + tk, fn(np.array([tk]))[0] + r.normal(0, 0.0015, 2))
    return pr, t0 + (n - 1) / 60


def test_predictor_refuses_a_target_far_beyond_the_data():
    pr, t = _fed()
    assert pr.predict(t) is not None and pr.predict(t + 0.11) is not None
    for tt in (t + 0.12, t + 1.0, t + 1e9, 1e300):
        assert pr.predict(tt) is None and "no usable position" in pr.reason
    assert pr.predict(t + MTP) is not None and pr.reason is None     # predicting changes nothing
    for tt in (t - 0.01, float("nan"), float("inf"), -float("inf"), None, "abc", [t, t], 10 ** 400):
        assert pr.predict(tt) is None and "target time" in pr.reason and pr.sd_m is None
    assert P.Predictor(max_horizon_s=0.03).max_horizon_s == 0.03


def test_predictor_coasts_over_missed_frames_only_briefly():
    pr, t = _fed()
    shown = []
    for k in range(1, 9):                                          # the tracker has lost the ball
        pr.push(t + k / 60, None)
        shown.append(pr.predict(t + k / 60 + MTP) is not None)
    assert shown == [True] * 3 + [False] * 5                       # 50 ms, as LiveKinematics' gap


def test_predictor_does_not_coast_through_false_positions():
    """Samples that no fit explains do not count as data: the horizon runs from the last good one."""
    pr, t = _fed()
    r = np.random.default_rng(3)
    shown = []
    for k in range(1, 30):                                         # the track is now anywhere on the wall
        pr.push(t + k / 60, r.uniform((0, 0), (4, 2.25)))
        shown.append(pr.predict(t + k / 60 + MTP) is not None)
    assert not any(shown[3:]) and pr.reason


def test_predictor_restarts_after_a_gap_or_a_clock_jump():
    for dt in (0.2, -5.0):
        pr, t = _fed()
        noise = pr.noise_sd()
        pr.push(t + dt, [3.0, 0.5])
        assert pr.predict(t + dt + MTP) is None and ", 0 ms after the motion started" in pr.reason
        assert abs(pr.noise_sd() - noise) < 1e-12                  # the camera is still the same
        for k in range(1, 8):
            pr.push(t + dt + k / 60, [3.0, 0.5])
        p = pr.predict(t + dt + 7 / 60 + MTP)
        assert np.linalg.norm(p - [3.0, 0.5]) < 0.005              # nothing left of the old motion


def test_predictor_ignores_invalid_samples():
    bad = [None, float("nan"), [np.nan, 1.0], [None, None], [1.0, np.inf], [1.0], [1.0, 2.0, 3.0], "x", [1e9, 0.0],
           [10 ** 400, 0.0]]
    a, b = P.Predictor(), P.Predictor()
    fn, r = _const_acc((0, -9.81), v=(2, 4)), np.random.default_rng(0)
    for x in bad:
        b.push(0.0, x)
    assert b.predict(0.0) is None and b.reason == "no position yet"
    for k, tk in enumerate(_times(0.6)):
        x = fn(np.array([tk]))[0] + r.normal(0, 0.0015, 2)
        a.push(tk, x)
        b.push(tk, x)
        b.push(tk + 0.001, bad[k % len(bad)])                      # no position in this frame
        b.push(tk, x + 0.3)                                        # repeated time
        b.push(tk + 1e-9, x + 0.3)                                 # repeated, up to rounding
        b.push(tk - 0.01, x + 0.3)                                 # late
        b.push(float("nan"), x)
        b.push(None, x)
        b.push(10 ** 400, x)
        pa, pb = a.predict(tk + MTP), b.predict(tk + MTP)
        assert (pa is None) == (pb is None) and (pa is None or np.array_equal(pa, pb))


def test_predictor_does_not_keep_the_callers_array():
    """A caller that reuses one buffer for every frame gets the same answers and the same noise."""
    fn, r = _const_acc((0, 0), v=(0, 0)), np.random.default_rng(0)
    a, b, buf = P.Predictor(), P.Predictor(), np.zeros(2)
    for tk in _times(5.0):
        x = fn(np.array([tk]))[0] + r.normal(0, 0.003, 2)
        buf[:] = x
        a.push(tk, x.copy())
        b.push(tk, buf)
        pa, pb = a.predict(tk + MTP), b.predict(tk + MTP)
        assert (pa is None) == (pb is None) and (pa is None or np.array_equal(pa, pb))
    assert abs(b.noise_sd() / 0.003 - 1) < 0.3
    pb[:] = 0                                                      # nor does the caller hold ours
    assert np.linalg.norm(b.predict(tk + MTP) - [0.5, 1.0]) < 0.01


def _batch_gauss(t, x, tt, var, a0, acc_sd, q):
    """Position at tt given all samples at once, for one motion type: x(t) = first sample (noise var) + v u +
    a u^2 / 2 + triple-integrated white jerk (density q). Returns (mean (2,), variance per axis)."""
    def cov(u, w):                                                 # u, w: seconds since the first sample
        m, d = np.minimum(u, w), np.abs(u - w)                     # q int_0^m (u-s)^2 (w-s)^2 / 4 ds
        jerk = q / 4 * (m ** 5 / 5 + d * m ** 4 / 2 + d ** 2 * m ** 3 / 3)
        return var + P.KINK_SPEED_MPS ** 2 * u * w + acc_sd ** 2 * u ** 2 * w ** 2 / 4 + jerk

    def mean(u):
        return x[0] + np.asarray(a0) * np.asarray(u)[..., None] ** 2 / 2

    u, h = t[1:] - t[0], tt - t[0]
    K = cov(u[:, None], u[None, :]) + var * np.eye(len(u))
    k = np.linalg.solve(K, cov(u, h))
    return mean(h) + k @ (x[1:] - mean(u)), cov(h, h) - k @ cov(u, h)


@pytest.mark.parametrize("motion", P.MOTIONS, ids=[m[0] for m in P.MOTIONS])
def test_predictor_filter_equals_the_batch_gaussian_solution(monkeypatch, motion):
    """With one motion type, no kinks and no false positions the answer is a plain Gaussian posterior: the
    recursive filter must give the mean and the SD of the batch solution, at any frame timing."""
    monkeypatch.setattr(P, "MOTIONS", (motion,))
    monkeypatch.setattr(P, "KINK_RATE_HZ", 0.0)
    monkeypatch.setattr(P, "FALSE_RATE", 0.0)
    monkeypatch.setattr(P.Predictor, "noise_sd", lambda self: 0.002)
    _, a0, acc_sd, jerk = motion
    r = np.random.default_rng(0)
    t = np.cumsum(r.uniform(1 / 70, 1 / 25, 30))
    x = _const_acc((1.0, -4.0))(t) + r.normal(0, 0.002, (30, 2))
    pr = P.Predictor(max_sd_m=10.0)
    for n in range(30):
        pr.push(t[n], x[n])
        for h in (0.0, 0.03, 0.06, 0.11):
            m, v = _batch_gauss(t[:n + 1], x[:n + 1], t[n] + h, 0.002 ** 2, a0, acc_sd, jerk ** 2 * P.JERK_TIME_S)
            assert np.abs(pr.predict(t[n] + h) - m).max() < 1e-7
            assert abs(pr.sd_m / math.sqrt(v) - 1) < 1e-5


def test_predictor_stale_fits_have_no_say():
    """A fit that explained no sample for longer than the horizon is left out of the mean, even if it still
    holds 40% of the belief."""
    pr, t = _fed()
    pr._w[:] = 0.0
    pr._w[0, 1], pr._w[1, 1] = 0.6, 0.4
    pr._state[1, 1, 0] += 0.02                                     # it says 2 cm to the side ...
    both = pr.predict(t + MTP)
    pr._seen[1, 1] -= 0.07                                         # ... on samples 70 ms older
    alone = pr.predict(t + MTP)
    pr._w[0, 1], pr._w[1, 1] = 1.0, 0.0
    assert np.array_equal(alone, pr.predict(t + MTP)) and np.abs(both - alone).min() > 0.005


def test_predictor_says_when_precision_is_what_fails():
    """A 1 m swing from 60 deg with 3 mm noise, 80 ms ahead: refused for as long as it lasts, not because it
    just started. The reason gives the SD, above the limit, and how long the motion has been followed."""
    from scipy.integrate import solve_ivp
    sol = solve_ivp(lambda t, s: [s[1], -9.81 * math.sin(s[0])], (0, 2.2), [math.radians(60), 0], dense_output=True,
                    rtol=1e-8).sol
    pr, r = P.Predictor(max_horizon_s=0.13), np.random.default_rng(0)
    told, why = [], re.compile(r"not precise enough: SD ([\d.]+) cm per axis (\d+) ms ahead, (\d+) ms after "
                               r".*up to ([\d.]+) cm")
    for tk in _times(2.0):
        a = float(sol(tk)[0])
        pr.push(tk, [2 + math.sin(a), 2.1 - math.cos(a)] + r.normal(0, 0.003, 2))
        if pr.predict(tk + 0.08) is None and tk > 0.5:
            sd, h, age, lim = (float(v) for v in why.search(pr.reason).groups())
            assert lim <= sd < 3.0 and h == 80 and pr.sd_m is None
            told.append(age)
    assert len(told) > 60 and max(told) > 1500 and np.median(told) > 500


def test_predictor_starts_with_none_then_a_defensible_value():
    pr = P.Predictor()
    assert pr.predict(0.0) is None and pr.reason == "no position yet"
    fn = _const_acc((0, -9.81), v=(2.0, 2.5))
    first = None
    for k, tk in enumerate(_times(0.3)):
        pr.push(tk, fn(np.array([tk]))[0])
        p = pr.predict(tk + MTP)
        if p is None:
            assert first is None and pr.reason
        else:
            first = k if first is None else first
            assert np.linalg.norm(p - fn(np.array([tk + MTP]))[0]) < 0.05
    assert first is not None and 2 <= first <= 5
    pr.reset()
    assert pr.predict(0.36) is None and pr.noise_sd() == P.NOISE_PRIOR_M and pr.beliefs() == {}


def test_predictor_handles_irregular_30_to_60_fps_timestamps():
    fn = _const_acc((0, -9.81), v=(2.0, 4.0))
    e, q = [], []
    for s in range(8):
        r = np.random.default_rng(s)
        t = np.cumsum(r.uniform(1 / 65, 1 / 28, 24))
        e.append(_errors_cm(P.Predictor(), fn, t, seed=s, skip=6))
        q.append(_errors_cm(_Quadratic(), fn, t, seed=s, skip=8))
    e = np.concatenate(e)
    assert not np.isnan(e).any()
    assert np.percentile(e, 95) < min(1.0, np.percentile(np.concatenate(q), 95))


def test_predictor_stays_sound_over_a_long_session():
    """Two minutes of a swinging ball at a large monotonic time: finite, positive definite, bounded."""
    pr, r = P.Predictor(), np.random.default_rng(0)
    t0 = 1e6
    for k in range(7200):
        u = k / 60
        pr.push(t0 + u, [2 + 0.5 * math.sin(2.7 * u), 1.0] + r.normal(0, 0.0015, 2))
    p = pr.predict(t0 + u + MTP)
    assert np.linalg.norm(p - [2 + 0.5 * math.sin(2.7 * (u + MTP)), 1.0]) < 0.03
    C = (pr._cov + pr._cov.swapaxes(-1, -2)) / 2
    assert np.isfinite(pr._state).all() and np.linalg.eigvalsh(C).min() > 0
    assert len(pr._w) == P.MAX_KINK_TIMES and abs(pr._w.sum() - 1) < 1e-9


def test_predictor_is_cheap():
    pr, r = P.Predictor(), np.random.default_rng(0)
    cost = []
    for k in range(600):
        t = k / 60 + r.uniform(-1e-3, 1e-3)                        # jittered: nothing repeats
        a = time.thread_time_ns()
        pr.push(t, [1 + t / 10, 1.0] + r.normal(0, 0.0015, 2))
        pr.predict(t + MTP)
        cost.append((time.thread_time_ns() - a) / 1e6)
    assert np.median(cost) < 1.0                                   # ms; about 0.13 on the run machine
