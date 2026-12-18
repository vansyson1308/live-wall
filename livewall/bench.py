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
from livewall.synth.render import render_clip
from livewall.synth.scenes import Walker
from livewall.synth.suites import SUITES, iter_suite
from livewall.floor import WalkEstimator
from livewall.track import REGISTRY as TRACKERS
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
    out, timer, all_ms = {}, StageTimer(), []
    for suite in SUITES:
        ms, phys, speed = [], {}, []
        for clip_id, scene, nuis, seed in iter_suite(suite, seeds):
            recs = run_clip(TRACKERS[tracker_name](), scene, nuis, seed, cam, timer)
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
    return {"per_event_p95_abs_err_ms": per_event, "n_paired": int(len(lat)),
            "barcode_decode_rate": ok / n_clean, "blend_wrong_rate": blend_bad / ((trials + 2) // 3)}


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
    report["G2G"] = bench_g2g()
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
