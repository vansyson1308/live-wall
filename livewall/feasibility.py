"""Gate feasibility: every software gate must be reachable by a simple reference implementation.
PROTECTED (owner/QC). Run: python -m livewall feasibility  -> reports/FEASIBILITY.md

A gate that no reasonable implementation can meet only teaches the agent to game the bench; a gate
that the oracle meets with a huge margin measures nothing. Rule (D-009): each value is set at
>= 1.1x what a *simple* reference reaches here, and that reference is not shipped to the agent.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from livewall.geometry import apply_h
from livewall.latency import glass2glass as g2g
from livewall.metrics import kinematics as km
from livewall.metrics.tracking import FrameRecord
from livewall.study.staircase import TARGET_P_1UP3DOWN, SimulatedObserver, Staircase
from livewall.synth.keypoints import PinholeCamera, floor_marks, walker_keypoints
from livewall.synth.scenes import Walker
from livewall.synth.suites import iter_suite
from livewall.floor import FloorMapper

ROOT = Path(__file__).resolve().parents[1]


class _Quad:
    """Causal quadratic fit over the last `w` samples; derivative at the newest sample."""

    def __init__(self, w):
        self.q = deque(maxlen=w)

    def push(self, t, xy):
        self.q.append((t, *xy))
        if len(self.q) < self.q.maxlen:
            return None
        a = np.array(self.q)
        tt = a[:, 0] - t
        return np.array([np.polyfit(tt, a[:, k], 2)[1] for k in (1, 2)])


def speed_reference(suite, noise_m, window=13, seeds=(0, 1)):
    rng, worst = np.random.default_rng(0), 0.0
    for _, sc, _, _ in iter_suite(suite, seeds):
        k, recs = _Quad(window), []
        for i in range(int(sc.duration * 60)):
            t = i / 60
            gt = sc.pos(np.array([t]))[0]
            p = gt + rng.normal(0, noise_m, 2)
            recs.append(FrameRecord(t, True, gt, p, k.push(t, p)))
        worst = max(worst, km.displayed_speed_rel_rmse(sc, recs))
    return worst


def walk_reference(q=1.0, r=0.04 ** 2, seeds=range(5)):
    """CV Kalman on the midpoint of the two mapped heels (hold the last heel if one drops out)."""
    cam = PinholeCamera()
    fm = FloorMapper.from_marks(*floor_marks(cam))
    pe, ve, dt = [], [], 1 / 30
    F = np.array([[1, dt], [0, 1]])
    Q = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    H = np.array([[1.0, 0]])
    for s in seeds:
        w, last, x, P = Walker("walk", duration=0), {}, None, None
        for t, kp, sc, gx in walker_keypoints(w, cam, fps=30, seed=s):
            for j in (24, 25):
                if sc[j] >= 0.3:
                    last[j] = apply_h(fm.H_floor_from_img, kp[[j]])[0]
            z = np.mean(list(last.values()), 0)[0] if last else None
            if x is None and z is not None:
                x, P = np.array([z, 0.0]), np.diag([r, 1.0])
            elif x is not None:
                x, P = F @ x, F @ P @ F.T + Q
                if z is not None:
                    S = H @ P @ H.T + r
                    K = P @ H.T / S
                    x = x + (K * (z - H @ x)).ravel()
                    P = (np.eye(2) - K @ H) @ P
            pe.append(1.0 if x is None else x[0] - gx)
            if t < 0.3:
                continue
            vg = (w.pos(np.array([t + 1e-3]))[0, 0] - w.pos(np.array([t - 1e-3]))[0, 0]) / 2e-3
            ve.append(abs(vg) if x is None else x[1] - vg)
    return float(np.sqrt(np.mean(np.square(pe))) * 100), float(np.sqrt(np.mean(np.square(ve))))


def barcode_reference(trials=300, seed=0):
    """Decode with the TRUE strip corners (what a perfect locator gives): isolates the gate from
    the locator so we know AC-3.4/3.7 are reachable."""
    rng, ok, bad, nb = np.random.default_rng(seed), 0, 0, 0
    for i in range(trials):
        code = int(rng.integers(0, (1 << g2g.N_BITS) - 1))
        a = g2g.render_barcode(code).astype(np.float32)
        blended = i % 3 == 0
        img = 0.5 * a + 0.5 * g2g.render_barcode(code + 1).astype(np.float32) if blended else a
        canvas = np.full((180, 520), 35, np.float32)
        h, w = img.shape
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[50, 50], [470, 58], [466, 115], [48, 108]]) + rng.uniform(-8, 8, (4, 2)).astype(np.float32)
        cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (520, 180), canvas,
                            borderMode=cv2.BORDER_TRANSPARENT)
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0.8) + rng.normal(0, 8, canvas.shape)
        u = np.clip(canvas, 0, 255).astype(np.uint8)
        got = g2g.decode_barcode(cv2.warpPerspective(u, cv2.getPerspectiveTransform(dst, src), (w, h)), locate=False)
        if blended:
            nb += 1
            bad += got is not None and got not in (code, code + 1)
        else:
            ok += got == code
    return ok / (trials - nb), bad / nb


def staircase_reference(n_obs=200, seed=0, max_trials=80):
    """14 reversals, average the last 10, hard cap at 80 trials."""
    rng, errs = np.random.default_rng(seed), []
    for _ in range(n_obs):
        obs = SimulatedObserver(alpha=float(rng.uniform(40, 200)), beta=float(rng.uniform(1.8, 3.5)),
                                seed=int(rng.integers(1 << 30)))
        truth = obs.level_at(TARGET_P_1UP3DOWN)
        s = Staircase(start=truth * float(rng.uniform(2.0, 4.0)), max_reversals=14, use_last_reversals=10)
        while not s.done and len(s.history) < max_trials:
            s.update(obs.respond(s.level))
        errs.append(s.threshold() / truth - 1)
    e = np.array(errs)
    return float(np.median(np.abs(e))), float(abs(np.median(e)))


def onset_reference(seed=0):
    """Onset = start of the rise, by extrapolating a line through the 10-90% samples to zero."""
    def onsets(t, s):
        s = (s - np.median(s)) / (np.percentile(s, 99.5) - np.median(s))
        out, armed = [], True
        for i in range(1, len(s)):
            if armed and s[i - 1] < 0.5 <= s[i]:
                j0 = i
                while j0 > 0 and s[j0 - 1] > 0.1:
                    j0 -= 1
                j1 = i
                while j1 < len(s) - 1 and 0.9 > s[j1 + 1] > s[j1]:
                    j1 += 1
                idx = np.arange(j0, j1 + 1)
                if len(idx) >= 2:
                    a, b = np.polyfit(t[idx], s[idx], 1)
                    out.append(-b / a)
                else:
                    out.append(t[i - 1] + (0.5 - s[i - 1]) / (s[i] - s[i - 1]) * (t[i] - t[i - 1]))
                armed = False
            elif not armed and s[i] < 0.2:
                armed = True
        return np.array(out)

    from livewall import bench
    saved = g2g.paired_latencies

    def paired(t, e, r, max_latency_s=1.0, thresholds=None):
        ev, rs, lat = onsets(t, e), onsets(t, r), []
        for x in ev:
            a = rs[(rs > x) & (rs <= x + max_latency_s)]
            if len(a):
                lat.append(a[0] - x)
        return np.array(lat)

    try:
        g2g.paired_latencies = paired
        return bench.bench_g2g(seed)["per_event_p95_abs_err_ms"]
    finally:
        g2g.paired_latencies = saved


def main():
    rows = [
        ("AC-2.5", "S1 speed rel RMSE", 0.05, speed_reference("S1_clean", 0.001, window=9), "quad w9, 1 mm noise (baseline tracker: 0.035)"),
        ("AC-2.6", "S2 speed rel RMSE", 0.12, speed_reference("S2_hard", 0.004), "quad w13, 4 mm noise"),
    ]
    pos, vel = walk_reference()
    rows += [("AC-2.7", "WALK pos RMSE cm", 5.0, pos, "CV-Kalman, heel midpoint"),
             ("AC-2.8", "WALK vel RMSE m/s", 0.15, vel, "CV-Kalman, heel midpoint")]
    rows.append(("AC-3.3", "G2G per-event p95 ms", 4.2, onset_reference(), "10-90% line extrapolated to 0"))
    dec, blend = barcode_reference()
    rows += [("AC-3.4", "barcode decode rate", 0.995, dec, "true corners (perfect locator)"),
             ("AC-3.7", "blend wrong rate", 0.0, blend, "true corners (perfect locator)")]
    mae, bias = staircase_reference()
    rows += [("AC-3.5", "STAIR median |rel err|", 0.10, mae, "14 reversals, last 10, <= 80 trials"),
             ("AC-3.8", "STAIR |median bias|", 0.05, bias, "same")]
    lines = ["# Gate feasibility (reference implementations, not shipped to the agent)", "",
             "| Gate | Metric | Gate value | Reference reaches | Reference |", "|---|---|---|---|---|"]
    for gid, name, gv, ref, how in rows:
        lines.append(f"| {gid} | {name} | {gv} | {ref:.4g} | {how} |")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "FEASIBILITY.md").write_text("\n".join(lines) + "\n")
    (ROOT / "reports" / "feasibility.json").write_text(json.dumps({r[0]: r[3] for r in rows}, indent=2))
    print("\n".join(lines))
    return rows


if __name__ == "__main__":
    main()
