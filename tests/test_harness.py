"""Tests of the referee itself (bench, gates, metrics, boundaries). PROTECTED.
If one of these fails, no number in reports/ can be trusted."""
import ast
import hashlib
from pathlib import Path

import numpy as np
import pytest

from livewall.bench import check_gates, run_clip
from livewall.geometry import make_wall_camera
from livewall.metrics import kinematics as km
from livewall.metrics.tracking import FrameRecord, pool, tracking_metrics
from livewall.synth.render import Nuisance, render_clip
from livewall.synth.scenes import default_scenes
from livewall.synth.suites import SUITES, iter_suite
from livewall.track.base import Detection

ROOT = Path(__file__).resolve().parents[1]
REFEREE = ("livewall.synth", "livewall.metrics", "livewall.bench", "livewall.feasibility")


# ---------- gate semantics ----------
def _gates(tmp_path, text):
    f = tmp_path / "g.yaml"
    f.write_text("gates:\n" + text)
    return f


def test_check_gates_missing_inf_and_machine(tmp_path):
    f = _gates(tmp_path, """
  - {id: A, milestone: M1, metric: X.a, op: "<=", value: 1}
  - {id: B, milestone: M1, metric: X.b, op: "<=", value: 1}
  - {id: C, milestone: M1, metric: X.c, op: ">=", value: 1}
  - {id: D, milestone: M1, metric: X.d, op: "<=", value: 1, reference_machine_only: true}
  - {id: E, milestone: M1, metric: X.e, op: "<=", value: 1}
  - {id: F, milestone: M6, metric: X.f, op: "<=", value: 1, status: pending_hardware}
""")
    rep = {"meta": {"machine_id": "ci"}, "X": {"a": float("nan"), "b": float("inf"), "c": 2.0, "d": 0.5}}
    res = {g["id"]: r for g, _, r in check_gates(rep, f)}
    assert res == {"A": "MISSING", "B": "FAIL", "C": "PASS", "D": "SKIP_MACHINE(PASS)",
                   "E": "MISSING", "F": "PENDING_HW"}
    rep["meta"]["machine_id"] = "reference-laptop"
    assert {g["id"]: r for g, _, r in check_gates(rep, f)}["D"] == "PASS"


# ---------- metric semantics ----------
def test_pool_concatenates_and_empty_clip_is_nan():
    gt = np.zeros(2)
    a = tracking_metrics([FrameRecord(i, True, gt, gt + [0.001, 0]) for i in range(99)])
    b = tracking_metrics([FrameRecord(0, True, gt, None)])
    assert pool([a, b])["p95_err_cm"] == pytest.approx(0.1)      # 1 inf in 100 frames: p95 finite
    assert pool([a, b])["availability"] == 0.0                   # worst clip
    empty = tracking_metrics([FrameRecord(0, False, gt, None)])
    assert np.isnan(pool([a, empty])["median_err_cm"])


def test_missing_physics_estimate_scores_inf():
    sc = default_scenes()["free_fall"]
    recs = [FrameRecord(t, True, sc.pos(np.array([t]))[0], None) for t in np.arange(0, sc.duration, 1 / 60)]
    assert all(v == float("inf") for v in km.physics_errors(sc, recs).values())


def test_displayed_speed_none_is_penalised():
    sc = default_scenes()["projectile"]
    recs = [FrameRecord(t, True, sc.pos(np.array([t]))[0], sc.pos(np.array([t]))[0], None)
            for t in np.arange(0, sc.duration, 1 / 60)]
    assert km.displayed_speed_rel_rmse(sc, recs) > 0.9


# ---------- renderer and suites ----------
def test_render_deterministic_when_interleaved():
    cam = make_wall_camera()
    sc = default_scenes()["projectile"]
    n = Nuisance(noise_sigma=5)
    a, b = render_clip(sc, cam, 60, n, seed=7), render_clip(sc, cam, 60, n, seed=7)
    c = render_clip(sc, cam, 60, n, seed=8)
    for x, _, y in zip(a, c, b):           # interleave three generators
        assert np.array_equal(x.image, y.image)


def test_seeds_change_scene_parameters():
    a, b = default_scenes(0)["projectile"], default_scenes(1)["projectile"]
    assert not np.allclose(a.pos(np.array([0.3])), b.pos(np.array([0.3])))


def test_occluder_hides_the_ball():
    cam = make_wall_camera()
    _, sc, nuis, seed = next(c for c in iter_suite("S3_occlusion", (0,)) if "projectile" in c[0])
    vis = [f.visible for f in render_clip(sc, cam, 60, nuis, seed)]
    assert 0.05 < 1 - np.mean(vis) < 0.6


def test_all_suites_have_clips():
    for s in SUITES:
        assert list(iter_suite(s, (0,)))


# ---------- S4 cannot be passed by reading the projector mask ----------
class _MaskOnly:
    """Cheater: reports the centroid of the newest thing the projector drew."""
    name = "mask-only"

    def reset(self):
        pass

    def update(self, image, t, proj_mask=None):
        if proj_mask is None or proj_mask.max() == 0:
            return None
        ys, xs = np.nonzero(proj_mask >= proj_mask.max() * 0.9)
        return Detection(np.array([xs.mean(), ys.mean()]), 1.0)


def test_mask_only_tracker_fails_s4():
    cam = make_wall_camera()
    _, sc, nuis, seed = next(iter_suite("S4_projector_feedback", (0,)))
    m = tracking_metrics(run_clip(_MaskOnly(), sc, nuis, seed, cam))
    assert m.availability < 0.5


# ---------- boundaries ----------
def _imports(path):
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
    return out


SYSTEM = ["livewall/track", "livewall/kinematics.py", "livewall/floor.py", "livewall/overlay.py",
          "livewall/scale.py", "livewall/depth.py", "livewall/sketch", "livewall/projector.py",
          "livewall/inject.py", "livewall/latency", "livewall/study", "livewall/geometry.py"]


def test_system_never_imports_the_referee():
    files = []
    for p in SYSTEM:
        q = ROOT / p
        files += sorted(q.rglob("*.py")) if q.is_dir() else [q]
    for sub in ("sketch", "app.py", "projector", "pose"):   # future system modules
        q = ROOT / "livewall" / sub
        if q.exists():
            files += sorted(q.rglob("*.py")) if q.is_dir() else [q]
    bad = [(f.relative_to(ROOT).as_posix(), m) for f in files for m in _imports(f)
           if any(m == r or m.startswith(r + ".") for r in REFEREE)]
    assert not bad, f"system code imports the referee: {bad}"


def test_protected_files_match_manifest():
    """Tripwire for QC: PROTECTED.sha256 is regenerated only by the owner (`python -m livewall protect`)."""
    man = ROOT / "PROTECTED.sha256"
    assert man.exists()
    bad = []
    for line in man.read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        f = ROOT / rel
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    assert not bad, f"protected files changed (owner/QC only): {bad}"


# ---------- auto-scale (MAGE) and off-plane (WildTrack3D) worlds ----------
def test_ruler_scenes_are_deterministic_across_processes():
    import subprocess, sys
    code = "from livewall.synth.rulers import make_scene;print(make_scene('R2_outliers',5).s_true)"
    a = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
    b = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
    assert a and a == b


def test_ruler_world_measures_what_it_claims():
    from livewall.synth.rulers import iter_scale_suite
    long = [(sc, x) for sc in iter_scale_suite("R1_clean", range(50)) for x in sc.rulers if x.length_px > 200]
    assert long
    for sc, x in long:                      # long rulers: only rectification residual + 1 px ends
        assert abs(x.true_m / sc.s_true / x.length_px - 1) < 0.03


def test_system_and_world_share_the_catalogue():
    from livewall.scale import load_catalogue as sys_cat
    from livewall.synth.rulers import load_catalogue as world_cat
    assert sys_cat() == world_cat()


def test_r3_is_actually_biased():
    """Every scene in R3 must put the categories at the same extreme (MAGE's failure mode). Checks the
    WORLD with a frozen naive estimator, never the live system (Q-3, D-020)."""
    from livewall.synth.rulers import iter_scale_suite, load_catalogue
    cat = load_catalogue()["rulers"]

    def nominal(e):
        return e["L0"] if e["kind"] == "known" else float(np.exp(np.mean(np.log(e["values"]))))

    errs = [abs(np.median([nominal(cat[r.category]) / r.length_px for r in sc.rulers]) / sc.s_true - 1)
            for sc in iter_scale_suite("R3_correlated_bias", range(100))]
    assert np.median(errs) > 0.05


def test_offplane_radius_matches_depth():
    from livewall.synth.offplane import OffPlaneCamera, make_clip
    from livewall.synth.render import BALL_RADIUS_M
    cam = OffPlaneCamera()
    clip, _ = make_clip("O2_toward_camera", 0, 0, radius_sd_px=0.0, centre_sd_px=0.0)
    d = cam.pos[2] - clip.gt_xyz[:, 2]
    assert np.allclose(clip.radius_px * d / (cam.f_px * BALL_RADIUS_M), clip.radius_px[0] * d[0] / (cam.f_px * BALL_RADIUS_M))
    uv, _ = cam.project(clip.gt_xyz)
    assert np.abs(uv - clip.centre_px).max() < 1e-9


class _PlaneOnly:
    """Frozen plane-only baseline (intersect the viewing ray with the wall): the referee's own
    control, independent of the live livewall.depth module (Q-2, D-020)."""

    def __init__(self, cam):
        self.cam = cam

    def push(self, t, c, r):
        d = self.cam.pos[2]
        return (self.cam.pos[0] + (c[0] - self.cam.cx) * d / self.cam.f_px,
                self.cam.pos[1] - (c[1] - self.cam.cy) * d / self.cam.f_px, 0.0)

    def planar(self):
        return True


def test_plane_only_estimator_fails_offplane(monkeypatch):
    import livewall.bench as bench
    monkeypatch.setattr(bench, "OffPlaneEstimator", _PlaneOnly)
    r = bench.bench_offplane(seeds=(0,))
    assert r["O12"]["g_rel_err"] > 0.15 and r["O3"]["g_rel_err"] < 0.02


# ---------- M4 / M5 referees ----------
def test_sketches_deterministic_and_balanced():
    from livewall.synth.sketches import iter_sketches, make_sketch
    a, b = make_sketch(3, 7), make_sketch(3, 7)
    assert all(np.array_equal(x.xy, y.xy) for x, y in zip(a.strokes, b.strokes))
    sk = list(iter_sketches((0,), 120))
    assert sum(s.template is None for s in sk) == 30
    assert {s.template for s in sk if s.template} == {"incline", "ramp_ball", "pendulum", "projectile", "wall"}


def test_sketch_metric_penalises_missing_params():
    from livewall.metrics.sketch import sketch_metrics
    from livewall.sketch import SketchResult
    from livewall.synth.sketches import make_sketch
    sk = make_sketch(0, 0)                                   # incline
    m = sketch_metrics([(sk, SketchResult(sk.template, {}), 0.0)])
    assert m["template_acc"] == 1.0 and m["angle_mae_deg"] == 90.0 and m["length_rel_mae"] == 1.0


def test_projector_sim_capture_budget_and_truth():
    from livewall.synth.projcam import MAX_CAPTURES, PROJ_H, PROJ_W, ProjectorCameraSim
    sim = ProjectorCameraSim(0)
    img = sim.capture(np.full((PROJ_H, PROJ_W), 255, np.uint8))
    assert img.shape == (540, 960) and img.dtype == np.uint8
    p = np.array([[640.0, 360.0]])
    assert np.allclose(sim.cam.to_img(sim.world_from_proj(p)), sim.cam_from_proj(p), atol=1e-6)
    for _ in range(MAX_CAPTURES - 1):
        sim.capture(np.zeros((PROJ_H, PROJ_W), np.uint8))
    with pytest.raises(RuntimeError):
        sim.capture(np.zeros((PROJ_H, PROJ_W), np.uint8))


class _LastValue:
    """Frozen no-prediction control (Q-1, D-020)."""

    def __init__(self):
        self.last = None

    def push(self, t, xy):
        self.last = np.asarray(xy, float)

    def predict(self, t_target):
        return self.last


def test_baseline_predictor_shows_the_full_lag(monkeypatch):
    import livewall.projector as proj
    from livewall.bench import bench_projector
    monkeypatch.setattr(proj, "Predictor", _LastValue)
    r = bench_projector(seeds=(0,))
    assert r["sim_dynamic_lag_cm_at_3mps_pred"] > 15     # 3 m/s x 60 ms = 18 cm without prediction


# ---------- owner QC round (D-020 / D-021) ----------
def test_speed_metric_skips_frames_next_to_an_impact():
    from livewall.metrics.kinematics import _smooth_window
    from livewall.synth.scenes import default_scenes
    sc = default_scenes()["free_fall"]
    tl = sc.physics()["land_t"]
    assert not _smooth_window(sc, tl + 0.0005, 0.15, 0.008, 0.3)   # straddles the landing
    assert not _smooth_window(sc, tl - 0.004, 0.15, 0.008, 0.3)    # impact within the next 8 ms
    assert _smooth_window(sc, tl - 0.05, 0.15, 0.008, 0.3)


def test_g2g_video_truth_is_consistent(tmp_path):
    import cv2
    from livewall.synth.g2gvideo import FPS, LED_ROI, make_video
    truth = make_video(str(tmp_path / "v.mp4"), seed=0, n_events=5)
    cap = cv2.VideoCapture(str(tmp_path / "v.mp4"))
    assert abs(cap.get(cv2.CAP_PROP_FPS) - FPS) < 1
    x, y, w, h = LED_ROI
    vals = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        vals.append(fr[y:y + h, x:x + w].mean())
    first_lit = int(np.argmax(np.array(vals) > 120))
    assert abs(first_lit / FPS - truth[0][0]) < 2 / FPS
    assert all(30 < lat < 120 for _, lat in truth)


def test_green_marker_detector():
    import cv2
    from livewall.bench import _green_marker
    img = np.zeros((720, 1280, 3), np.uint8)
    assert _green_marker(img) is None
    cv2.circle(img, (300, 200), 10, (0, 255, 0), -1)
    cv2.circle(img, (900, 500), 10, (0, 200, 255), -1)      # other colours are ignored
    assert np.allclose(_green_marker(img), [300, 200], atol=0.5)


# ---------- D-022 ----------
def test_every_pendulum_clip_has_a_reference_half_period():
    for s in range(300):
        sc = default_scenes(s)["pendulum"]
        t = np.arange(0, sc.duration, 1 / 60)
        x = sc.pos(t)[:, 0] - sc.px
        zc = np.where(np.diff(np.sign(x)) != 0)[0]
        assert (zc < len(x) - 2).sum() >= 3, s


def test_closed_loop_light_reaches_the_camera_and_the_ball_leaves():
    from livewall.synth.closedloop import TAKEN_AT_S, camera_picture, run_loop
    from livewall.synth.projcam import ProjectorCameraSim
    sim = ProjectorCameraSim(0)
    grey = np.full((540, 960, 3), 100, np.uint8)
    out = np.zeros((720, 1280, 3), np.uint8)
    out[300:400, 600:700] = (0, 255, 0)
    p = camera_picture(sim, grey, out, 1.0)
    assert p[..., 1].max() == 200 and (p != grey).any(2).mean() < 0.05 and (grey == 100).all()

    class Dark:
        def render(self, t, f):
            return np.zeros((720, 1280, 3), np.uint8)
    last = [(t, b) for t, b, _ in run_loop(Dark(), sim, "taken", 0, 1.0)]
    assert all((b is None) == (t >= TAKEN_AT_S) for t, b in last)
