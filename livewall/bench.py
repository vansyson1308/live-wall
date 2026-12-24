"""`python -m livewall bench` — run every benchmark and check acceptance.yaml. PROTECTED.

Output: reports/bench.json (all numbers) and reports/BENCH.md (gate table). Numbers in any report
or PR come from here, never typed by hand (AGENTS.md rule 3).

The system under test is: TRACKERS[name] + LiveKinematics + FloorMapper + glass2glass analyzer +
Staircase. Everything else here (clip generation, closed-loop projection, scoring) is the referee.
"""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from livewall.floor import FloorMapper
from livewall.geometry import make_wall_camera
from livewall.kinematics import LiveKinematics
from livewall.latency import glass2glass as g2g
from livewall.latency.timing import StageTimer
from livewall.metrics import kinematics as kin_metrics
from livewall.metrics.tracking import FrameRecord, pool, tracking_metrics
from livewall.overlay import Overlay
from livewall.study.staircase import TARGET_P_1UP3DOWN, SimulatedObserver, run_simulated
from livewall.synth.keypoints import PinholeCamera, floor_marks, walker_keypoints
from livewall.synth.projector import ClosedLoopProjector
from livewall.synth.render import BALL_RADIUS_M, render_clip
from livewall.synth.scenes import Walker
from livewall.synth.suites import SUITES, iter_suite
from livewall.floor import WalkEstimator
from livewall.track import REGISTRY as TRACKERS, make_tracker, wall_radius
from livewall import scale as scale_sys
from livewall.depth import OffPlaneEstimator
from livewall.metrics.offplane import clip_metrics as offplane_clip_metrics, pool_offplane
from livewall.metrics.scale import scale_metrics
from livewall.synth.offplane import OffPlaneCamera, iter_offplane
from livewall.synth.rulers import SCALE_SUITES, iter_scale_suite, load_catalogue as load_ruler_world

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_MACHINE = "reference-laptop"   # set LIVEWALL_MACHINE_ID on the owner's laptop


def run_clip(tracker, scene, nuis, seed, cam, timer: StageTimer | None = None):
    """One clip through the system. Returns FrameRecords of what the wall SHOWS."""
    tracker.reset()
    live = LiveKinematics()
    ov = Overlay(cam.to_img)
    proj = ClosedLoopProjector(cam, seed) if nuis.projection else None
    recs = []
    for fr in render_clip(scene, cam, 60.0, nuis, seed, projector=proj):
        if timer:
            timer.start()
        det = tracker.update(fr.image, fr.t, fr.proj_mask)
        if timer:
            timer.lap("track")
        shown_m = None if det is None else cam.to_world(det.px[None])[0]
        shown_v = None
        if det is not None and not det.predicted:
            shown_v = live.push(fr.t, shown_m)
        if timer:
            timer.lap("kinematics")
        if shown_m is not None:
            ov.push(fr.t, shown_m, shown_v)
        ov.draw(fr.image)
        if timer:
            timer.lap("overlay")
            timer.stop()
        if proj is not None:
            proj.record(fr.index, shown_m)
        recs.append(FrameRecord(fr.t, fr.visible, fr.gt_m, shown_m, shown_v,
                                real=det is not None and not det.predicted))
    return recs


def bench_tracking(tracker_name="baseline", seeds=(0, 1), quiet=False):
    cam = make_wall_camera()
    radius_px = wall_radius(cam.H_img_from_world, BALL_RADIUS_M)      # as the app has it after `calibrate` (Q-24, D-023)
    out, timer, all_ms = {}, StageTimer(), []
    for suite in SUITES:
        ms, phys, speed = [], {}, []
        for clip_id, scene, nuis, seed in iter_suite(suite, seeds):
            recs = run_clip(make_tracker(tracker_name, radius_px), scene, nuis, seed, cam, timer)
            m = tracking_metrics(recs)
            ms.append(m)
            for k, v in kin_metrics.physics_errors(scene, recs).items():
                phys[k] = max(phys.get(k, 0.0), float(v))
            sp = kin_metrics.displayed_speed_rel_rmse(scene, recs)
            speed.append(sp if np.isfinite(sp) else float("inf"))
            if not quiet:
                print(f"  {clip_id:40s} med={m.median_err_cm:7.2f}cm p95={m.p95_err_cm:7.2f}cm "
                      f"avail={m.availability:.3f} false={m.false_lock_rate:.3f} "
                      f"loss={m.max_loss_run} reacq={m.max_reacquire_frames} speed={sp:.3f}")
        all_ms += ms
        out[suite] = pool(ms) | {"phys_rel_err": phys, "speed_rel_rmse": max(speed) if speed else None}
    out["ALL"] = pool(all_ms)
    out["LATENCY"] = timer.summary_ms()
    return out


def bench_walk(seeds=range(5), settle_s=0.3, fps=30.0):
    """Walk-the-graph: displayed floor position and velocity vs the true position (midpoint of the two
    heels' floor contacts, SPEC §5.2). Nothing shown = 1 m position error; no velocity = |v_true| error."""
    cam = PinholeCamera()
    img_pts, floor_pts = floor_marks(cam)
    fm = FloorMapper.from_marks(img_pts, floor_pts)
    pos_err, vel_err = [], []
    for s in seeds:
        w = Walker("walk", duration=0)
        est = WalkEstimator(fm)          # system side (agent-owned): keypoints -> (position, velocity)
        shown = None
        for t, kp, sc, gx in walker_keypoints(w, cam, fps=fps, seed=s):
            p, v = est.push(t, kp, sc)
            if p is not None:
                shown = np.asarray(p, float)
            pos_err.append(1.0 if shown is None else shown[0] - gx)   # nothing shown = 1 m error
            if t < settle_s:   # initial fill of the estimator; ramps afterwards are scored (realistic accel.)
                continue
            vgt = (w.pos(np.array([t + 1e-3]))[0, 0] - w.pos(np.array([t - 1e-3]))[0, 0]) / 2e-3
            vel_err.append(abs(vgt) if v is None else float(np.asarray(v, float).ravel()[0]) - vgt)
    pe, ve = np.array(pos_err), np.array(vel_err)
    return {"pos_rmse_cm": float(np.sqrt(np.mean(pe ** 2)) * 100),
            "vel_rmse_mps": float(np.sqrt(np.mean(ve ** 2)))}


def bench_scale(seed_start=0, n=400):
    """Auto-scale from accidental rulers (MAGE). The system reads the same protected catalogue."""
    cat = scale_sys.load_catalogue()
    assert cat == load_ruler_world(), "system and world must read the same ruler catalogue"
    out = {}
    for suite in SCALE_SUITES:
        pairs = [(sc, scale_sys.estimate_scale(sc.rulers, cat))
                 for sc in iter_scale_suite(suite, range(seed_start * 1000, seed_start * 1000 + n))]
        out[suite.split("_")[0]] = scale_metrics(pairs)
    return out


def bench_offplane(seeds=(0, 1, 2, 3)):
    """Off-plane 3D flights (WildTrack3D-inspired; depth from the known ball size)."""
    cam = OffPlaneCamera()
    rows = {"O1_planar_offset": [], "O2_toward_camera": [], "O3_on_wall": []}
    for suite in rows:
        for clip, fl in iter_offplane(suite, seeds):
            est = OffPlaneEstimator(cam)
            shown = []
            for t, c, r in zip(clip.t, clip.centre_px, clip.radius_px):
                p = est.push(float(t), c, float(r))
                shown.append([np.nan] * 3 if p is None else list(p))
            rows[suite].append(offplane_clip_metrics(clip, fl, np.array(shown, float), est.planar()))
    return {"O12": pool_offplane(rows["O1_planar_offset"] + rows["O2_toward_camera"]),
            "O3": pool_offplane(rows["O3_on_wall"]),
            "flag_acc": pool_offplane(sum(rows.values(), []))["flag_acc"]}


def _system(modname):
    """Import an agent-owned module; missing module -> None (its gates are MISSING)."""
    import importlib
    try:
        return importlib.import_module(modname)
    except ModuleNotFoundError as e:
        if e.name == modname:
            return None
        raise


def bench_sketch(seeds=(0, 1, 2, 3)):
    """M4: pen strokes -> template + params (RealitySketch input)."""
    from livewall.metrics.sketch import sketch_metrics
    from livewall.synth.sketches import iter_sketches
    sk_sys = _system("livewall.sketch")
    if sk_sys is None:
        return None
    rows = []
    for sk in iter_sketches(seeds):
        strokes = [type(st)(st.xy.copy(), st.t.copy()) for st in sk.strokes]   # system cannot touch truth
        t0 = time.perf_counter()
        try:
            r = sk_sys.extract(strokes)
        except NotImplementedError:
            return None
        rows.append((sk, r, time.perf_counter() - t0))
    return sketch_metrics(rows)


def bench_projector(seeds=(0, 1, 2), n_pts=50):
    """M5: projector-camera calibration, static registration, attached-overlay lag with prediction."""
    from livewall.metrics.projector import lag_p95_cm, reproj_mean_px, static_registration_cm
    from livewall.synth.projcam import MOTION_TO_PHOTON_S, ProjectorCameraSim, flight_paths
    proj = _system("livewall.projector")
    if proj is None:
        return None
    reproj, static = [], []
    for s in seeds:
        sim = ProjectorCameraSim(s)
        try:
            H = proj.calibrate(sim.capture)
        except (NotImplementedError, RuntimeError):
            H = None
        reproj.append(reproj_mean_px(sim, H))
        rng = np.random.default_rng(1000 + s)
        w = sim.world_from_proj(np.c_[rng.uniform(100, 1180, n_pts), rng.uniform(80, 640, n_pts)])
        uv = proj.proj_from_world(H, sim.cam, w) if H is not None else np.full((n_pts, 2), np.nan)
        static.append(static_registration_cm(sim, w, uv))
    errs = []
    for s in seeds:
        rng = np.random.default_rng(2000 + s)
        for t, xy, fn in flight_paths(s):
            pr = proj.Predictor()
            for k in range(len(t)):
                pr.push(float(t[k]), xy[k] + rng.normal(0, 0.003, 2))
                if t[k] < 0.1:
                    continue
                tt = float(t[k]) + MOTION_TO_PHOTON_S
                p = pr.predict(tt)
                errs.append(float("inf") if p is None else float(np.linalg.norm(np.asarray(p, float) - fn(tt)[0])))
    worst = lambda v: float("nan") if any(np.isnan(v)) else float(max(v))
    return {"sim_reproj_mean_px": worst(reproj), "sim_static_registration_cm": worst(static),
            "sim_dynamic_lag_cm_at_3mps_pred": lag_p95_cm(errs)}


def bench_study(seeds=(0, 1, 2)):
    """M5: session replay is byte-identical; the injected delay a child saw is the one requested."""
    import hashlib
    from livewall.inject import DelayLine
    runner = _system("livewall.study.runner")
    out = {}
    canon = lambda log: hashlib.sha256(json.dumps(log, sort_keys=True, default=float).encode()).hexdigest()
    try:
        ok = True
        for s in seeds:
            cfg = {"seed": s, "conditions": [
                {"name": "delay", "variable": "delay_ms", "start": 250.0, "max_trials": 40},
                {"name": "error", "variable": "error_cm", "start": 10.0, "max_trials": 40}]}

            def make_responder(seed=s):
                obs = {"delay": SimulatedObserver(alpha=90.0, beta=2.5, seed=seed),
                       "error": SimulatedObserver(alpha=3.0, beta=2.5, seed=seed + 7)}
                return lambda trial: obs[trial["condition"]].respond(trial["level"])

            a = runner.run_session(cfg, make_responder())
            b = runner.run_session(cfg, make_responder())
            c = runner.replay(json.loads(json.dumps(a, default=float)), cfg)
            need = {"trial", "condition", "level", "response"}
            counts = {cd["name"]: sum(1 for e in a if e.get("condition") == cd["name"]) for cd in cfg["conditions"]}
            ok &= (bool(a) and all(need <= set(e) for e in a) and min(counts.values()) >= 20
                   and canon(a) == canon(b) == canon(c))
        out["replay_identical"] = 1.0 if ok else 0.0
    except (NotImplementedError, AttributeError):
        out["replay_identical"] = None
    # injected delay: camera 60 fps (0.4 ms timestamp jitter), display 59.94 Hz with a random phase
    errs = []
    for s in seeds:
        rng = np.random.default_rng(3000 + s)
        cam_t = np.arange(0, 10, 1 / 60) + rng.normal(0, 0.0004, 600)
        disp_t = rng.uniform(0, 1 / 60) + np.arange(0, 9.5, 1 / 59.94)
        for d_ms in (33.3, 66.7, 100.0, 133.3, 200.0, 300.0):
            dl = DelayLine(d_ms / 1000)
            ev = sorted([(t, 0, i) for i, t in enumerate(cam_t)] + [(t, 1, i) for i, t in enumerate(disp_t)])
            for t, kind, i in ev:
                if kind == 0:
                    dl.push(float(t), i)
                else:
                    r = dl.read_with_t(float(t))
                    if r is not None and t > 0.5:
                        errs.append(abs((t - cam_t[r[1]]) * 1000 - d_ms))
    out["injected_delay_abs_err_ms_p95"] = float(np.percentile(errs, 95)) if errs else None
    return out


def bench_app(n_frames=90):
    """M5: the demo app runs headless on a synthetic clip, draws an overlay on (almost) every frame."""
    app = _system("livewall.app")
    if app is None:
        return None
    cam = make_wall_camera()
    from livewall.synth.scenes import default_scenes
    from livewall.synth.suites import CLEAN
    fr = list(render_clip(default_scenes(0)["projectile"], cam, 60.0, CLEAN, 0))[:n_frames]
    src = [(f.t, f.image.copy()) for f in fr]
    n_frames = len(src)
    try:
        st = app.run(iter(src), headless=True, max_frames=n_frames)
    except NotImplementedError:
        return None
    outs = st.get("out_frames") or []
    # a frame counts as drawn only if the overlay changed pixels next to the TRUE ball (Q-8, D-020):
    # a graph panel or HUD alone does not count
    yy, xx = np.mgrid[0:cam.height_px, 0:cam.width_px]
    drawn = []
    for f, (_, i), o in zip(fr, src, outs):
        if not f.visible:
            continue
        if o is None or o.shape != i.shape:
            drawn.append(False)
            continue
        near = (xx - f.gt_px[0]) ** 2 + (yy - f.gt_px[1]) ** 2 <= 25 ** 2
        drawn.append(int(np.count_nonzero(np.any(o != i, axis=2) & near)) >= 15)
    ms = st.get("frame_ms") or []
    return {"frames_ok": 1.0 if len(outs) == n_frames and drawn and np.mean(drawn) >= 0.9 else 0.0,
            "near_ball_drawn_rate": float(np.mean(drawn)) if drawn else 0.0,
            "p95_frame_ms": float(np.percentile(ms, 95)) if ms else None}


def _green_marker(img):
    """Centroid of the ball marker in a projector frame: pure green BGR (0,255,0), contract in SPEC §4.2."""
    if img is None or img.ndim != 3:
        return None
    m = (img[:, :, 1] >= 250) & (img[:, :, 0] <= 30) & (img[:, :, 2] <= 30)
    if np.count_nonzero(m) < 20:
        return None
    ys, xs = np.nonzero(m)
    return np.array([xs.mean(), ys.mean()])


def bench_app_projector(seeds=(0, 1)):
    """M5 end to end in simulation: calibrate the simulated projector with the system's own
    calibrate(), then the app's ProjectorRenderer turns each camera frame into a projector frame. The
    green ball marker is mapped through the TRUE projector->wall homography and compared with where
    the ball really is when the light arrives (frame time + 60 ms motion-to-photon)."""
    from livewall.metrics.kinematics import _smooth_window
    from livewall.synth.projcam import MOTION_TO_PHOTON_S, ProjectorCameraSim
    from livewall.synth.scenes import default_scenes
    from livewall.synth.suites import CLEAN
    app, proj = _system("livewall.app"), _system("livewall.projector")
    if app is None or proj is None or not hasattr(app, "ProjectorRenderer"):
        return None
    errs, present = [], []
    for s in seeds:
        sim = ProjectorCameraSim(s)
        try:
            H = proj.calibrate(sim.capture)
        except (NotImplementedError, RuntimeError):
            H = None
        if H is None:
            return {"marker_present_rate": 0.0, "marker_err_cm_p95": float("inf")}
        for name in ("projectile", "free_fall"):
            sc = default_scenes(s)[name]
            rend = app.ProjectorRenderer(H, sim.cam)
            for f in render_clip(sc, sim.cam, 60.0, CLEAN, s):
                out = rend.render(f.t, f.image.copy())
                ta = f.t + MOTION_TO_PHOTON_S
                if not (f.visible and f.t >= 0.15 and ta < sc.duration
                        and _smooth_window(sc, ta, MOTION_TO_PHOTON_S + 0.15, 0.008, 0.3)):
                    continue
                c = _green_marker(out)
                present.append(c is not None)
                if c is not None:
                    w = sim.world_from_proj(c[None])[0]
                    errs.append(float(np.linalg.norm(w - sc.pos(np.array([ta]))[0]) * 100))
                else:
                    errs.append(100.0)
    return {"marker_present_rate": float(np.mean(present)) if present else 0.0,
            "marker_err_cm_p95": float(np.percentile(errs, 95)) if errs else float("inf"),
            "marker_err_cm_median": float(np.median(errs)) if errs else float("inf")}


def bench_closed_loop(seeds=(0, 1), renderer=None):
    """Projector mode with our own light in the camera picture (Q-17, D-022): synth/closedloop.py.
    Each seed: the resting ball at all three light levels, the other scenes at one level each."""
    from livewall.synth.closedloop import LIGHTS, SCENES, TAKEN_AT_S, run_loop
    from livewall.synth.projcam import ProjectorCameraSim
    app, proj = _system("livewall.app"), _system("livewall.projector")
    if app is None or proj is None or not hasattr(app, "ProjectorRenderer"):
        return None
    make = renderer or app.ProjectorRenderer
    shown = off = n = ghosts = gap = 0
    worst = 0.0
    for s in seeds:
        sim = ProjectorCameraSim(s)
        H = proj.calibrate(sim.capture)
        jobs = [("rest", k) for k in LIGHTS] + [(c, LIGHTS[(s + i) % 3]) for i, c in enumerate(SCENES[1:])]
        for scene, k in jobs:
            run = 0
            for t, ball, out in run_loop(make(H, sim.cam), sim, scene, s, k):
                c = _green_marker(out)
                if ball is None:                                  # the hand has taken the ball away
                    ghosts += c is not None and t > TAKEN_AT_S + 0.3
                    continue
                if t < 0.3 or (scene == "taken" and t > TAKEN_AT_S - 0.5):    # start-up; the hand arrives
                    continue
                n += 1
                run = 0 if c is not None else run + 1
                gap = max(gap, run)
                if c is not None:
                    shown += 1
                    e = float(np.linalg.norm(sim.world_from_proj(c[None])[0] - ball) * 100)
                    worst, off = max(worst, e), off + (e > 2.0)
    return {"marker_present_rate": shown / n, "off_rate": off / max(shown, 1) if shown else 1.0,
            "max_gap_frames": int(gap), "ghost_frames": int(ghosts), "worst_err_cm": worst}


def bench_g2g_video(seed=0):
    """The owner's actual tool: latency from a 240 fps phone video (synthetic, known truth)."""
    import tempfile
    from livewall.synth.g2gvideo import LED_ROI, WALL_ROI, make_video
    vid = _system("livewall.latency.video")
    if vid is None:
        return None
    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/g2g.mp4"
        truth = make_video(path, seed)
        try:
            res = vid.analyze_video(path, LED_ROI, WALL_ROI)
        except NotImplementedError:
            return None
    ev = (res or {}).get("events") or []
    errs, found = [], 0
    for t0, lat in truth:
        m = [e for e in ev if abs(float(e["t_event_s"]) - t0) < 0.02]
        if m:
            found += 1
            errs.append(abs(float(m[0]["latency_ms"]) - lat))
        else:
            errs.append(float("inf"))
    extra = max(0, len(ev) - found)
    return {"per_event_p95_abs_err_ms": float(np.percentile(errs, 95, method="higher")),
            "detect_rate": found / len(truth), "spurious_events": int(extra)}


def bench_app_g2g_mode(seed=0, n=600):
    """The app's latency-test mode: when the LED the camera sees turns on, the projector frame must
    light the response patch on that same frame (software adds no frame), and only then."""
    app = _system("livewall.app")
    if app is None or not hasattr(app, "G2GResponder"):
        return None
    rng = np.random.default_rng(4000 + seed)
    led = (120, 200, 30, 30)
    resp = app.G2GResponder(led_roi=led)
    on = np.zeros(n, bool)
    t0 = 20
    while t0 < n - 20:
        d = int(rng.integers(6, 12))
        on[t0:t0 + d] = True
        t0 += d + int(rng.integers(15, 40))
    late, false_on, onsets = [], 0, 0
    lit_prev = False
    for i in range(n):
        fr = np.full((540, 960, 3), 60, np.uint8)
        fr += rng.integers(0, 6, fr.shape, dtype=np.uint8)
        if on[i]:
            x, y, w, h = led
            fr[y:y + h, x:x + w] = (230, 240, 255)
        out = resp.render(i / 60.0, fr)
        lit = out is not None and out.ndim == 3 and float(out.mean()) > 20
        if on[i] and not on[i - 1]:
            onsets += 1
            late.append(0 if lit else 1)
        if lit and not on[i]:
            false_on += 1
        lit_prev = lit
    return {"same_frame_rate": float(1 - np.mean(late)) if late else 0.0, "false_on_frames": int(false_on)}


def bench_g2g(seed=0):
    """Simulated 240 fps phone recording. Event LED: fast rise (~1 ms), full brightness. Response
    (projector patch): slower rise (~8 ms), 60% brightness, appears at the next 60 Hz refresh after
    a processing delay ~ N(70, 8) ms. True latency = response onset - event onset (start of rise).
    Gate: per-event P95 absolute error (errors cannot cancel)."""
    rng = np.random.default_rng(seed)
    fps_rec, n_ev = 240.0, 60
    ev_t = 0.5 + np.arange(n_ev) * 0.7 + rng.uniform(0, 0.05, n_ev)
    resp_t = np.ceil((ev_t + rng.normal(0.070, 0.008, n_ev)) * 60) / 60
    t = np.arange(0, ev_t[-1] + 1.0, 1 / fps_rec)
    expo = 1 / fps_rec

    def sig(onsets, rise, amp, width=0.2):
        # exposure-integrated linear ramp from onset to onset+rise
        s = np.zeros_like(t)
        for o in onsets:
            lo, hi = t - expo / 2, t + expo / 2
            ramp = lambda x: np.clip((x - o) / rise, 0, 1)
            # average of ramp over exposure (trapezoid, fine grid)
            xs = np.linspace(0, 1, 9)
            s += amp * np.mean([ramp(lo + (hi - lo) * k) for k in xs], 0) * (t < o + width)
        return s + rng.normal(0, 0.02, t.size)

    lat = g2g.paired_latencies(t, sig(ev_t, 0.001, 1.0), sig(resp_t, 0.008, 0.6))
    truth = resp_t - ev_t
    if len(lat) != n_ev:
        per_event = float("inf")
    else:
        per_event = float(np.percentile(np.abs(lat - truth) * 1000, 95))

    ok = blend_bad = 0
    trials = 300
    for i in range(trials):
        code = int(rng.integers(0, (1 << g2g.N_BITS) - 1))
        a = g2g.render_barcode(code).astype(np.float32)
        frame_img = a
        blended = i % 3 == 0  # every 3rd frame: the projector refreshed mid-exposure
        if blended:
            frame_img = 0.5 * a + 0.5 * g2g.render_barcode(code + 1).astype(np.float32)
        canvas = np.full((180, 520), 35, np.float32)
        h, w = frame_img.shape
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[50, 50], [470, 58], [466, 115], [48, 108]]) + rng.uniform(-8, 8, (4, 2)).astype(np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        cv2.warpPerspective(frame_img, M, (520, 180), canvas, borderMode=cv2.BORDER_TRANSPARENT)
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0.8) + rng.normal(0, 8, canvas.shape)
        got = g2g.decode_barcode(np.clip(canvas, 0, 255).astype(np.uint8))   # decoder locates the strip
        if blended:
            blend_bad += got is not None and got not in (code, code + 1)
        else:
            ok += got == code
    n_clean = trials - (trials + 2) // 3
    # a strip seen mirrored (camera preview, front lens) or turned 180 deg must be refused, never read
    # as another counter value (Q-12, D-020)
    rev_ok, n_rev = 0, 120
    for i in range(n_rev):
        code = int(rng.integers(0, (1 << g2g.N_BITS) - 1))
        a = g2g.render_barcode(code).astype(np.float32)
        a = a[:, ::-1] if i % 2 == 0 else a[::-1, ::-1]
        canvas = np.full((180, 520), 35, np.float32)
        h, w = a.shape
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[50, 50], [470, 58], [466, 115], [48, 108]]) + rng.uniform(-8, 8, (4, 2)).astype(np.float32)
        cv2.warpPerspective(a, cv2.getPerspectiveTransform(src, dst), (520, 180), canvas, borderMode=cv2.BORDER_TRANSPARENT)
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0.8) + rng.normal(0, 8, canvas.shape)
        rev_ok += g2g.decode_barcode(np.clip(canvas, 0, 255).astype(np.uint8)) is None
    return {"per_event_p95_abs_err_ms": per_event, "n_paired": int(len(lat)),
            "barcode_decode_rate": ok / n_clean, "blend_wrong_rate": blend_bad / ((trials + 2) // 3),
            "reversed_reject_rate": rev_ok / n_rev}


def bench_staircase(n_obs=200, seed=0):
    rng = np.random.default_rng(seed)
    errs, trials = [], []
    for _ in range(n_obs):
        alpha = float(rng.uniform(40, 200))
        obs = SimulatedObserver(alpha=alpha, beta=float(rng.uniform(1.8, 3.5)), seed=int(rng.integers(1 << 30)))
        truth = obs.level_at(TARGET_P_1UP3DOWN)
        est, n = run_simulated(obs, start=truth * float(rng.uniform(2.0, 4.0)))
        errs.append((est - truth) / truth)
        trials.append(n)
    errs = np.array(errs)
    return {"median_rel_abs_err": float(np.median(np.abs(errs))), "median_rel_bias": float(np.median(errs)),
            "abs_median_bias": float(abs(np.median(errs))),
            "p90_rel_abs_err": float(np.percentile(np.abs(errs), 90)), "median_trials": float(np.median(trials))}


def get_path(d, path):
    cur = d
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur or cur[k] is None:
            return None
        cur = cur[k]
    return cur


def check_gates(report, gates_file=ROOT / "acceptance.yaml"):
    """PASS/FAIL per gate. None or NaN -> MISSING (counts as not passed). inf -> compared (FAIL).
    Gates marked reference_machine_only are SKIP_MACHINE unless LIVEWALL_MACHINE_ID matches."""
    gates = yaml.safe_load(Path(gates_file).read_text())["gates"]
    machine = report.get("meta", {}).get("machine_id")
    rows = []
    for g in gates:
        if g.get("status") == "pending_hardware":
            rows.append((g, None, "PENDING_HW"))
            continue
        v = get_path(report, g["metric"])
        if v is None or (isinstance(v, float) and np.isnan(v)):
            rows.append((g, v, "MISSING"))
            continue
        ok = v <= g["value"] if g["op"] == "<=" else v >= g["value"]
        res = "PASS" if ok else "FAIL"
        if g.get("reference_machine_only") and machine != REFERENCE_MACHINE:
            res = f"SKIP_MACHINE({res})"
        rows.append((g, v, res))
    return rows


def write_reports(report, rows, out_dir=ROOT / "reports"):
    out_dir.mkdir(exist_ok=True)
    (out_dir / "bench.json").write_text(json.dumps(report, indent=2, default=float))
    m = report["meta"]
    lines = ["# LiveWall bench", "",
             f"- generated: {m['generated']}  |  seeds: {m['seeds']}  |  tracker: {m['tracker']}",
             f"- machine: {m['machine']}  |  machine_id: {m['machine_id']}", "",
             "| Gate | Metric | Target | Measured | Result |", "|---|---|---|---|---|"]
    for g, v, res in rows:
        mv = "—" if v is None else (f"{v:.4g}" if isinstance(v, (int, float)) else str(v))
        lines.append(f"| {g['id']} | `{g['metric']}` | {g['op']} {g['value']} | {mv} | {res} |")
    keys = ("PASS", "FAIL", "MISSING", "PENDING_HW")
    c = {k: sum(1 for *_, r in rows if r == k) for k in keys}
    c["SKIP_MACHINE"] = sum(1 for *_, r in rows if r.startswith("SKIP_MACHINE"))
    lines += ["", f"**{c['PASS']} pass, {c['FAIL']} fail, {c['MISSING']} missing, "
                  f"{c['SKIP_MACHINE']} skipped (not reference machine), {c['PENDING_HW']} pending hardware.**"]
    (out_dir / "BENCH.md").write_text("\n".join(lines) + "\n")
    return c


def main(tracker="baseline", quiet=False, seeds=(0, 1), write=True):
    t0 = time.time()
    report = {"meta": {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "tracker": tracker,
                       "seeds": list(seeds),
                       "machine": f"{platform.system()} {platform.machine()} {platform.processor() or ''}".strip(),
                       "machine_id": os.environ.get("LIVEWALL_MACHINE_ID", "unknown"),
                       "python": platform.python_version()}}
    if not quiet:
        print("tracking suites:")
    report |= bench_tracking(tracker, seeds=seeds, quiet=quiet)
    report["WALK"] = bench_walk()
    report["SCALE"] = bench_scale(seed_start=seeds[0])
    report["OFFPLANE"] = bench_offplane(seeds=tuple(seeds[0] * 1000 + k for k in range(4)) if seeds[0] else (0, 1, 2, 3))
    report["SKETCH"] = bench_sketch(seeds=tuple(seeds[0] * 1000 + k for k in range(4)) if seeds[0] else (0, 1, 2, 3))
    report["PROJ"] = bench_projector(seeds=tuple(seeds[0] * 1000 + k for k in range(3)) if seeds[0] else (0, 1, 2))
    report["STUDY"] = bench_study(seeds=tuple(seeds[0] * 1000 + k for k in range(3)) if seeds[0] else (0, 1, 2))
    report["APP"] = bench_app()
    report["APP_PROJ"] = bench_app_projector(seeds=tuple(seeds[0] * 1000 + k for k in range(2)) if seeds[0] else (0, 1))
    report["G2G"] = bench_g2g()
    report["LOOP"] = bench_closed_loop(seeds=tuple(seeds[0] * 1000 + k for k in range(2)) if seeds[0] else (0, 1))
    report["G2G_VIDEO"] = bench_g2g_video(seed=seeds[0])
    report["APP_G2G"] = bench_app_g2g_mode(seed=seeds[0])
    report["STAIR"] = bench_staircase()
    report["meta"]["seconds"] = round(time.time() - t0, 1)
    rows = check_gates(report)
    if write:
        c = write_reports(report, rows)
        print(f"\n{c['PASS']} pass, {c['FAIL']} fail, {c['MISSING']} missing, {c['SKIP_MACHINE']} skipped-machine, "
              f"{c['PENDING_HW']} pending hw -> reports/BENCH.md ({report['meta']['seconds']} s)")
    else:   # hidden-seed runs: print the gate table, write nothing
        for g, v, res in rows:
            mv = "-" if v is None else (f"{v:.4g}" if isinstance(v, (int, float)) else str(v))
            print(f"  {g['id']:7s} {g['metric']:45s} {g['op']} {g['value']:<8} {mv:>10} {res}")
    return report, rows
