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
from scipy.stats import t as student
from livewall.depth import BALL_RADIUS_M
from livewall.metrics.offplane import clip_metrics, pool_offplane
from livewall.metrics.scale import scale_metrics
from livewall.scale import ScaleEstimate, load_catalogue
from livewall.synth.offplane import OffPlaneCamera, iter_offplane
from livewall.synth.rulers import iter_scale_suite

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


# ---------- MAGE-style auto-scale reference (log-space Student-t, per-category shared size, RANSAC,
# 6001-point grid posterior, refusal when the 95% interval is wider than +-5%) ----------

def prior(entry, cat):
    if entry["kind"] == "known":
        d = cat["known_defaults"]
        return np.log(entry["L0"]), entry.get("lambda0", d["lambda0"]), d["nu0"]
    v = np.log(np.asarray(entry["values"], float)); M = len(v); mu = v.mean()
    lam2 = (M + 1) / (M * (M - 1)) * np.sum((v - mu) ** 2)
    return mu, np.sqrt(lam2), M - 1

def mage_reference(rulers, cat, max_halfwidth=0.05, endpoint_sd=1.0, resid=0.004):
    groups = {}
    for r in rulers:
        if r.category in cat["rulers"] and r.length_px > 2:
            groups.setdefault(r.category, []).append(r.length_px)
    if not groups:
        return ScaleEstimate(None, reason="no rulers")
    comps = []   # (category, ybar, sd, mu, lam, nu, n)
    for c, ys in groups.items():
        ly = np.log(ys); sd_i = np.sqrt((np.sqrt(2) * endpoint_sd / np.asarray(ys)) ** 2 + resid ** 2)
        med = np.median(ly)
        keep = np.abs(ly - med) <= np.maximum(3 * sd_i, 0.03)       # same size inside a category
        if keep.sum() < max(1, len(ly) / 2):
            keep = np.ones_like(keep)
        w = 1 / sd_i[keep] ** 2
        ybar = float(np.sum(w * ly[keep]) / w.sum()); sd = float(np.sqrt(1 / w.sum()))
        mu, lam, nu = prior(cat["rulers"][c], cat)
        comps.append((c, ybar, sd, mu, lam, nu, int(keep.sum())))
    # RANSAC over categories: theta_c = mu_c - ybar_c
    th = np.array([c[3] - c[1] for c in comps]); sc = np.array([np.hypot(c[4], c[2]) for c in comps])
    best, best_key = None, None
    for i in range(len(comps)):
        inl = np.abs(th - th[i]) <= 3 * np.hypot(sc, sc[i])
        key = (inl.sum(), -np.sum(sc[inl]))
        if best_key is None or key > best_key:
            best, best_key = inl, key
    support = best.sum()
    if len(comps) >= 2 and support == 1:
        return ScaleEstimate(None, reason="rulers disagree, no consensus")
    if support < len(comps) - support:
        return ScaleEstimate(None, reason="no majority")
    use = [c for c, k in zip(comps, best) if k]
    grid = np.linspace(th[best].min() - 0.5, th[best].max() + 0.5, 6001)
    lp = np.zeros_like(grid)
    for (_, ybar, sd, mu, lam, nu, n) in use:
        lp += student.logpdf(grid + ybar, df=nu, loc=mu, scale=np.hypot(lam, sd))
    p = np.exp(lp - lp.max()); p /= p.sum(); cdf = np.cumsum(p)
    lo, hi = grid[np.searchsorted(cdf, 0.025)], grid[np.searchsorted(cdf, 0.975)]
    s = float(np.exp(grid[np.argmax(p)]))
    if (np.exp(hi) - np.exp(lo)) / 2 / s > max_halfwidth:
        return ScaleEstimate(None, (float(np.exp(lo)), float(np.exp(hi))), sum(u[6] for u in use), "interval too wide")
    return ScaleEstimate(s, (float(np.exp(lo)), float(np.exp(hi))), sum(u[6] for u in use))


def scale_reference(n=400):
    cat = load_catalogue()
    return {sname: scale_metrics([(sc, mage_reference(sc.rulers, cat)) for sc in iter_scale_suite(sname, range(n))])
            for sname in ("R1_clean", "R2_outliers", "R3_correlated_bias", "R4_unsolvable")}


# ---------- off-plane reference: depth from the known ball size ----------
class RefOffPlane:
    """Causal. Depth from apparent radius (the kit ball is an accidental ruler), smoothed by a causal
    linear fit of 1/r; snaps to the wall plane while the mean depth so far is statistically
    indistinguishable from it (allowing a 1.5% radius bias)."""
    def __init__(self, cam, win=40, bias=0.015):
        self.cam, self.win, self.bias, self.h = cam, win, bias, []
    def push(self, t, c, r):
        self.h.append((t, 1.0 / max(r, 1e-3)))
        a = np.array(self.h[-self.win:])
        k = self.cam.f_px * BALL_RADIUS_M
        inv = np.polyfit(a[:, 0] - t, a[:, 1], 1)[1] if len(a) >= 6 else a[:, 1].mean()
        Z = k * inv
        allz = k * np.array(self.h)[:, 1]
        D = self.cam.pos[2]
        se = allz.std(ddof=1) / np.sqrt(len(allz)) if len(allz) > 2 else 0.1 * D
        if abs(allz.mean() - D) < 2.5 * se + self.bias * D and allz.std() < 0.12 * D:
            Z = D
        u, v = c
        return (self.cam.pos[0] + (u - self.cam.cx) * Z / self.cam.f_px,
                self.cam.pos[1] - (v - self.cam.cy) * Z / self.cam.f_px, self.cam.pos[2] - Z)
    def planar(self):
        a = np.array(self.h); Z = self.cam.f_px * BALL_RADIUS_M * a[:, 1]
        k = np.polyfit(a[:, 0], Z, 1)
        return bool(abs(k[0]) * (a[-1, 0] - a[0, 0]) < 0.15)


def offplane_reference(seeds=(0, 1, 2, 3)):
    cam, rows = OffPlaneCamera(), {}
    for suite in ("O1_planar_offset", "O2_toward_camera", "O3_on_wall"):
        rows[suite] = []
        for c, fl in iter_offplane(suite, seeds):
            e = RefOffPlane(cam)
            shown = np.array([e.push(t, cc, r) for t, cc, r in zip(c.t, c.centre_px, c.radius_px)], float)
            rows[suite].append(clip_metrics(c, fl, shown, e.planar()))
    return {"O12": pool_offplane(rows["O1_planar_offset"] + rows["O2_toward_camera"]),
            "O3": pool_offplane(rows["O3_on_wall"]),
            "flag_acc": pool_offplane(sum(rows.values(), []))["flag_acc"]}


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
    sr = scale_reference()
    rows += [("AC-2.9", "SCALE R1 median rel err", 0.01, sr["R1_clean"]["median_rel_err"], "MAGE-style MAP + category sharing"),
             ("AC-2.10", "SCALE R1 p95 (accepted)", 0.02, sr["R1_clean"]["p95_rel_err_accepted"], "same"),
             ("AC-2.11", "SCALE R1 refuse rate", 0.02, sr["R1_clean"]["refuse_rate"], "same"),
             ("AC-2.12", "SCALE R1 coverage95", 0.90, sr["R1_clean"]["coverage95"], "same"),
             ("AC-2.13", "SCALE R2 p95 (accepted)", 0.05, sr["R2_outliers"]["p95_rel_err_accepted"], "same + RANSAC"),
             ("AC-2.14", "SCALE R2 refuse rate", 0.10, sr["R2_outliers"]["refuse_rate"], "same"),
             ("AC-2.15", "SCALE R2 coverage95", 0.88, sr["R2_outliers"]["coverage95"], "same"),
             ("AC-2.21", "SCALE R3 honest rate", 0.90, sr["R3_correlated_bias"]["honest_rate"], "same"),
             ("AC-2.22", "SCALE R4 refuse rate", 0.95, sr["R4_unsolvable"]["refuse_rate"], "same")]
    orf = offplane_reference()
    rows += [("AC-2.16", "OFFPLANE O1+O2 pos3d RMSE cm", 6.0, orf["O12"]["pos3d_rmse_cm"], "size-depth, causal 1/r fit, plane snap"),
             ("AC-2.17", "OFFPLANE O1+O2 g rel err", 0.10, orf["O12"]["g_rel_err"], "same"),
             ("AC-2.18", "OFFPLANE O1+O2 speed scale err", 0.12, orf["O12"]["speed_scale_err"], "same"),
             ("AC-2.19", "OFFPLANE flag accuracy", 0.95, orf["flag_acc"], "depth trend over the clip < 15 cm"),
             ("AC-2.20", "OFFPLANE O3 g rel err", 0.02, orf["O3"]["g_rel_err"], "same"),
             ("AC-2.23", "OFFPLANE O3 speed scale err", 0.03, orf["O3"]["speed_scale_err"], "same")]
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
