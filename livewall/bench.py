"""`python -m livewall bench` — run every benchmark and check acceptance.yaml.

Output: reports/bench.json (all numbers) and reports/BENCH.md (gate table). Numbers in any
report or PR come from here, never typed by hand (AGENTS.md rule 3).
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import yaml

from livewall import kinematics
from livewall.floor import FloorMapper
from livewall.geometry import make_wall_camera
from livewall.latency import glass2glass as g2g
from livewall.latency.timing import StageTimer, summarize_ms
from livewall.metrics.tracking import FrameRecord, pool, tracking_metrics
from livewall.overlay import Overlay
from livewall.study.staircase import TARGET_P_1UP3DOWN, SimulatedObserver, run_simulated
from livewall.synth.keypoints import PinholeCamera, floor_marks, walker_keypoints
from livewall.synth.render import render_clip
from livewall.synth.scenes import Walker
from livewall.synth.suites import SUITES, iter_suite
from livewall.track.base import BaselineColorTracker

ROOT = Path(__file__).resolve().parents[1]
TRACKERS = {"baseline": BaselineColorTracker}


def run_clip(tracker, scene, nuis, seed, cam, timer: StageTimer | None = None):
    tracker.reset()
    ov = Overlay(cam.to_img)
    recs, ts, xys = [], [], []
    for fr in render_clip(scene, cam, 60.0, nuis, seed):
        if timer:
            timer.start()
        det = tracker.update(fr.image, fr.t, fr.proj_mask)
        if timer:
            timer.lap("track")
        det_m = None if det is None else cam.to_world(det.px[None])[0]
        v = None
        if det is not None and not det.predicted:
            ts.append(fr.t)
            xys.append(det_m)
            if len(ts) >= 9:
                v = kinematics.velocity(np.array(ts[-9:]), np.array(xys[-9:]))[-1]
        if timer:
            timer.lap("kinematics")
        if det_m is not None:
            ov.push(fr.t, det_m, v)
        ov.draw(fr.image)
        if timer:
            timer.lap("overlay")
            timer.stop()
        recs.append(FrameRecord(fr.t, fr.visible, fr.gt_m, det_m, det.predicted if det else False))
    return recs, np.array(ts), np.array(xys).reshape(-1, 2)


def bench_tracking(tracker_name="baseline", suites=None, seeds=(0, 1), quiet=False):
    cam = make_wall_camera()
    out, timer, all_ms = {}, StageTimer(), []
    for suite in suites or SUITES:
        ms, phys, speed = [], {}, []
        for clip_id, scene, nuis, seed in iter_suite(suite, seeds):
            tr = TRACKERS[tracker_name]()
            recs, ts, xys = run_clip(tr, scene, nuis, seed, cam, timer if suite in ("S1_clean", "S2_hard") else None)
            m = tracking_metrics(recs)
            ms.append(m)
            if len(ts) >= 10:
                for k, v in kinematics.physics_errors(scene, ts, xys).items():
                    phys[k] = max(phys.get(k, 0.0), float(v))
                sp = kinematics.speed_rel_rmse(scene, ts, xys)
                if np.isfinite(sp):
                    speed.append(sp)
            if not quiet:
                print(f"  {clip_id:42s} med={m.median_err_cm:6.2f}cm p95={m.p95_err_cm:6.2f}cm "
                      f"avail={m.availability:.3f} false={m.false_lock_rate:.3f} run={m.max_loss_run}")
        all_ms += ms
        out[suite] = pool(ms) | {"phys_rel_err": phys, "speed_rel_rmse": max(speed) if speed else None}
    out["ALL"] = pool(all_ms)
    out["LATENCY"] = timer.summary_ms()
    return out


def bench_walk(seeds=range(5)):
    cam = PinholeCamera()
    img_pts, floor_pts = floor_marks(cam)
    fm = FloorMapper.from_marks(img_pts, floor_pts)
    pos_err, vel_err = [], []
    for s in seeds:
        w = Walker("walk", duration=0)
        t_, x_, gt_ = [], [], []
        for t, kp, sc, gx in walker_keypoints(w, cam, seed=s):
            p = fm.feet_position(kp, sc)
            if p is not None:
                t_.append(t), x_.append(p[0]), gt_.append(gx)
        t_, x_, gt_ = map(np.array, (t_, x_, gt_))
        pos_err.append(x_ - gt_)
        v = kinematics.velocity(t_, x_[:, None], window=11)[:, 0]
        vgt = (w.pos(t_ + 1e-3)[:, 0] - w.pos(t_ - 1e-3)[:, 0]) / 2e-3
        keep = np.ones(len(t_), bool)
        keep[:5] = keep[-5:] = False
        vel_err.append((v - vgt)[keep])
    pe, ve = np.concatenate(pos_err), np.concatenate(vel_err)
    return {"pos_rmse_cm": float(np.sqrt(np.mean(pe ** 2)) * 100),
            "vel_rmse_mps": float(np.sqrt(np.mean(ve ** 2)))}


def bench_g2g(seed=0):
    """Simulated 240 fps phone recording: LED events, response after a known latency
    (processing ~ N(70, 8) ms quantised to a 60 Hz display)."""
    rng = np.random.default_rng(seed)
    fps_rec, n_ev = 240.0, 60
    ev_t = 0.5 + np.arange(n_ev) * 0.7 + rng.uniform(0, 0.05, n_ev)
    true_lat = rng.normal(0.070, 0.008, n_ev)
    resp_t = np.ceil((ev_t + true_lat) * 60) / 60  # appears at next display refresh
    t = np.arange(0, ev_t[-1] + 1.0, 1 / fps_rec)

    def sig(onsets, width=0.2):
        s = np.zeros_like(t)
        for o in onsets:
            # exposure integrates the step: linear ramp over one recording frame
            s += np.clip((t - o) * fps_rec, 0, 1) * (t < o + width)
        return np.clip(s + rng.normal(0, 0.03, t.size), 0, 1)

    lat = g2g.paired_latencies(t, sig(ev_t), sig(resp_t))
    truth = resp_t - ev_t
    err_ms = abs(lat.mean() - truth.mean()) * 1000 if len(lat) == n_ev else float("inf")

    ok = 0
    trials = 400
    import cv2
    for i in range(trials):
        code = int(rng.integers(0, 1 << g2g.N_BITS))
        strip = g2g.render_barcode(code)
        canvas = np.full((120, 400), 40, np.uint8)
        h, w = strip.shape
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        jitter = rng.uniform(-6, 6, (4, 2)).astype(np.float32)
        dst = np.float32([[60, 40], [340, 45], [338, 85], [58, 80]]) + jitter
        M = cv2.getPerspectiveTransform(src, dst)
        cv2.warpPerspective(strip, M, (400, 120), canvas, borderMode=cv2.BORDER_TRANSPARENT)
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0.8)
        canvas = np.clip(canvas + rng.normal(0, 8, canvas.shape), 0, 255).astype(np.uint8)
        ok += g2g.decode_barcode(canvas, dst) == code
    return {"sim_mean_abs_err_ms": float(err_ms), "n_paired": int(len(lat)),
            "barcode_decode_rate": ok / trials}


def bench_staircase(n_obs=200, seed=0):
    rng = np.random.default_rng(seed)
    biases, trials = [], []
    for i in range(n_obs):
        alpha = float(rng.uniform(40, 200))   # e.g. latency threshold in ms
        obs = SimulatedObserver(alpha=alpha, beta=float(rng.uniform(1.8, 3.5)), seed=int(rng.integers(1 << 30)))
        truth = obs.level_at(TARGET_P_1UP3DOWN)
        est, n = run_simulated(obs, start=truth * float(rng.uniform(2.0, 4.0)))
        biases.append(abs(est - truth) / truth)
        trials.append(n)
    return {"median_rel_bias": float(np.median(biases)), "p90_rel_bias": float(np.percentile(biases, 90)),
            "median_trials": float(np.median(trials))}


def get_path(d, path):
    cur = d
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur or cur[k] is None:
            return None
        cur = cur[k]
    return cur


def check_gates(report, gates_file=ROOT / "acceptance.yaml"):
    gates = yaml.safe_load(Path(gates_file).read_text())["gates"]
    rows = []
    for g in gates:
        if g.get("status") == "pending_hardware":
            rows.append((g, None, "PENDING_HW"))
            continue
        v = get_path(report, g["metric"])
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            rows.append((g, v, "MISSING"))
            continue
        ok = v <= g["value"] if g["op"] == "<=" else v >= g["value"]
        rows.append((g, v, "PASS" if ok else "FAIL"))
    return rows


def write_reports(report, rows, out_dir=ROOT / "reports"):
    out_dir.mkdir(exist_ok=True)
    (out_dir / "bench.json").write_text(json.dumps(report, indent=2, default=float))
    lines = ["# LiveWall bench", "",
             f"- generated: {report['meta']['generated']}",
             f"- machine: {report['meta']['machine']}",
             f"- tracker: {report['meta']['tracker']}", "",
             "| Gate | Metric | Target | Measured | Result |", "|---|---|---|---|---|"]
    for g, v, res in rows:
        mv = "—" if v is None else (f"{v:.4g}" if isinstance(v, (int, float)) else str(v))
        lines.append(f"| {g['id']} | `{g['metric']}` | {g['op']} {g['value']} | {mv} | {res} |")
    c = {k: sum(1 for *_, r in rows if r == k) for k in ("PASS", "FAIL", "MISSING", "PENDING_HW")}
    lines += ["", f"**{c['PASS']} pass, {c['FAIL']} fail, {c['MISSING']} missing, {c['PENDING_HW']} pending hardware.**"]
    (out_dir / "BENCH.md").write_text("\n".join(lines) + "\n")
    return c


def main(tracker="baseline", quiet=False, seeds=(0, 1)):
    t0 = time.time()
    report = {"meta": {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "tracker": tracker,
                       "machine": f"{platform.system()} {platform.machine()} {platform.processor() or ''}".strip(),
                       "python": platform.python_version()}}
    if not quiet:
        print("tracking suites:")
    report |= bench_tracking(tracker, seeds=seeds, quiet=quiet)
    report["WALK"] = bench_walk()
    report["G2G"] = bench_g2g()
    report["STAIR"] = bench_staircase()
    report["meta"]["seconds"] = round(time.time() - t0, 1)
    rows = check_gates(report)
    c = write_reports(report, rows)
    print(f"\n{c['PASS']} pass, {c['FAIL']} fail, {c['MISSING']} missing, {c['PENDING_HW']} pending hw "
          f"-> reports/BENCH.md ({report['meta']['seconds']} s)")
    return report, rows
