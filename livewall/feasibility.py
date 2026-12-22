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


# ======================= M4 / M5 references (not shipped to the agent) =======================
import sys as _sys
import types as _types
from livewall.sketch import SketchResult
from livewall.study.staircase import Staircase

# ---- sketch: stroke primitives + template rules ----


def _prims(strokes):
    lines, circles, dashes, other = [], [], [], []
    for st in strokes:
        p = np.asarray(st.xy, float)
        ext = np.linalg.norm(p.max(0) - p.min(0))
        path = np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))
        closed = np.linalg.norm(p[0] - p[-1]) < 0.35 * ext + 6
        if closed and path > 40:
            A = np.c_[2 * p, np.ones(len(p))]
            b = (p ** 2).sum(1)
            cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
            r = np.sqrt(c + cx ** 2 + cy ** 2)
            res = np.abs(np.linalg.norm(p - [cx, cy], axis=1) - r)
            if res.mean() < 0.15 * r + 1.5:
                circles.append((np.array([cx, cy]), r))
                continue
        m = p.mean(0)
        u, s, vt = np.linalg.svd(p - m, full_matrices=False)
        d = vt[0]
        proj = (p - m) @ d
        perp = (p - m) @ vt[1]
        L = proj.max() - proj.min()
        if L < 45:
            dashes.append(p)
            continue
        # robust line: drop up to 6 points at each end (hooks), refit on the core
        core = p[3:-3] if len(p) > 16 else p
        mc = core.mean(0)
        _, _, vt2 = np.linalg.svd(core - mc, full_matrices=False)
        d2 = vt2[0]
        rms = np.sqrt(np.mean(((core - mc) @ vt2[1]) ** 2))
        if rms / L < 0.035:
            dev = np.abs((p - mc) @ vt2[1])
            t = ((p - mc) @ d2)[dev < 3 * rms + 2.5]      # all points on the line, hooks excluded
            lines.append([mc + t.min() * d2, mc + t.max() * d2])
        else:
            other.append(p)
    return lines, circles, dashes, other


def _dirang(a, b):
    v = b - a
    return np.degrees(np.arctan2(v[1], v[0]))


def _acute(l1, l2):
    a = abs(_dirang(*l1) - _dirang(*l2)) % 180
    return min(a, 180 - a)


def _merge(lines):
    lines = [np.array(l, float) for l in lines]
    changed = True
    while changed:
        changed = False
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                a, b = lines[i], lines[j]
                if _acute(a, b) > 5:
                    continue
                gap = min(np.linalg.norm(x - y) for x in a for y in b)
                d = (a[1] - a[0]) / np.linalg.norm(a[1] - a[0])
                n = np.array([-d[1], d[0]])
                off = max(abs((b[0] - a[0]) @ n), abs((b[1] - a[0]) @ n))
                if gap < 35 and off < 10:
                    pts = np.vstack([a, b])
                    t = (pts - a[0]) @ d
                    lines[i] = np.array([a[0] + t.min() * d, a[0] + t.max() * d])
                    lines.pop(j)
                    changed = True
                    break
            if changed:
                break
    return lines


def _len(l):
    return float(np.linalg.norm(l[1] - l[0]))


def _dist_to_seg(p, l):
    a, b = l
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return float(np.linalg.norm(p - (a + t * (b - a)))), float(t)


def _stands_on(l, g, tol=18):
    """Returns the endpoint of l lying on the interior of g (or None)."""
    for e in (0, 1):
        d, t = _dist_to_seg(l[e], g)
        if d < tol and 0.02 < t < 0.98:
            return e
    return None


def sketch_reference(strokes):
    lines, circles, dashes, other = _prims(strokes)
    lines = _merge(lines)
    if other:
        return SketchResult(None, reason="unrecognised stroke")
    nL, nC, nD = len(lines), len(circles), len(dashes)
    # find a ground: a line that the others stand on
    def ground_for(cands):
        best, bk = None, None
        for g in cands:
            k = sum(_stands_on(l, g) is not None for l in cands if l is not g)
            key = (k, _len(g))
            if k and (bk is None or key > bk):
                best, bk = g, key
        if best is None:
            return None, None
        return best, [l for l in cands if l is not best]

    if nD >= 3 and nC == 0 and nL == 2:
        g, rest = ground_for(lines)
        if g is not None:
            la = rest[0]
            a = _acute(la, g)
            if 10 < a < 85:
                return SketchResult("projectile", {"angle_deg": a})
        return SketchResult(None, reason="projectile pattern incomplete")
    if nD:
        return SketchResult(None, reason="stray dashes")
    if nC == 1 and nL == 2:
        c, r = circles[0]
        # pendulum: string touches a short ceiling line at one end and the bob at the other, bob below
        for ceil, st in ((lines[0], lines[1]), (lines[1], lines[0])):
            e = _stands_on(st, ceil, tol=20)
            if e is None:
                continue
            far = st[1 - e]
            if abs(np.linalg.norm(far - c) - r) < 0.6 * r + 15:
                n = ceil[1] - ceil[0]
                n = np.array([-n[1], n[0]]) / np.linalg.norm(n)
                side = np.sign((c - ceil[0]) @ n)
                if side * n[1] > 0:     # bob below the ceiling (y down)
                    a = 90 - _acute(st, ceil)
                    return SketchResult("pendulum", {"angle_deg": a, "length": _len(st) / 1000})
                break
        # wall: vertical line standing on the ground, ball resting on the ground on the same side
        g, rest = ground_for(lines)
        if g is not None:
            w = rest[0]
            if 70 < _acute(w, g) <= 90:
                d, t = _dist_to_seg(c, g)
                e = _stands_on(w, g)
                top = w[1 - e]
                n = g[1] - g[0]
                n = np.array([-n[1], n[0]]) / np.linalg.norm(n)
                if abs(d - r) < 0.5 * r + 8 and np.sign((c - g[0]) @ n) == np.sign((top - g[0]) @ n):
                    return SketchResult("wall", {"length": _len(w) / 1000})
    if nC <= 1 and nL in (2, 3):
        g, rest = ground_for(lines)
        if g is None:
            return SketchResult(None, reason="no ground")
        slope = rest[0]
        if nL == 3:
            # the other two: slope + vertical side; slope is the one not ~perpendicular to ground
            cand = sorted(rest, key=lambda l: abs(90 - _acute(l, g)), reverse=True)
            slope, side = cand[0], cand[1]
            if _acute(side, g) < 70:
                return SketchResult(None, reason="third line not a vertical side")
        if _stands_on(slope, g) is None:
            return SketchResult(None, reason="slope not on ground")
        a = _acute(slope, g)
        if not 8 < a < 70:
            return SketchResult(None, reason="angle out of range")
        if nC == 0:
            return SketchResult("incline", {"angle_deg": a, "length": _len(slope) / 1000})
        c, r = circles[0]
        d, t = _dist_to_seg(c, slope)
        if abs(d - r) < 0.6 * r + 10 and t > 0.4:
            return SketchResult("ramp_ball", {"angle_deg": a, "length": _len(slope) / 1000})
    return SketchResult(None, reason="no template matches")

# ---- projector: checkerboard calibration + quadratic predictor ----
PW, PH = 1280, 720

def ref_calibrate(capture, cols=16, rows=9, margin=80):
    black = capture(np.zeros((PH, PW), np.uint8)).astype(np.float32)
    white = capture(np.full((PH, PW), 255, np.uint8)).astype(np.float32)
    sq = min((PW - 2 * margin) / cols, (PH - 2 * margin) / rows)
    x0, y0 = (PW - sq * cols) / 2, (PH - sq * rows) / 2
    pat = np.zeros((PH, PW), np.uint8)
    pat[:] = 0
    for i in range(rows):
        for j in range(cols):
            if (i + j) % 2 == 0:
                cv2.rectangle(pat, (int(x0 + j * sq), int(y0 + i * sq)), (int(x0 + (j + 1) * sq) - 1, int(y0 + (i + 1) * sq) - 1), 255, -1)
    pat[:int(y0), :] = 255; pat[int(y0 + rows * sq):, :] = 255; pat[:, :int(x0)] = 255; pat[:, int(x0 + cols * sq):] = 255
    cb = capture(pat).astype(np.float32)
    norm = np.clip((cb - black) / np.maximum(white - black, 5) * 255, 0, 255).astype(np.uint8)
    ok, corners = cv2.findChessboardCornersSB(norm, (cols - 1, rows - 1), cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok:
        return None
    corners = corners.reshape(-1, 2)
    gx, gy = np.meshgrid(x0 + sq * np.arange(1, cols), y0 + sq * np.arange(1, rows))
    proj = np.c_[gx.ravel(), gy.ravel()].astype(np.float32)
    # disambiguate ordering with one dot
    dot = np.zeros((PH, PW), np.uint8); cv2.circle(dot, (200, 150), 18, 255, -1)
    d = capture(dot).astype(np.float32) - black
    yx = np.unravel_index(np.argmax(cv2.GaussianBlur(d, (0, 0), 3)), d.shape)
    seen = np.array([yx[1], yx[0]], float)
    best = None
    for c in (corners, corners[::-1]):
        H, _ = cv2.findHomography(proj, c, 0)
        p = H @ [200, 150, 1]; p = p[:2] / p[2]
        e = np.linalg.norm(p - seen)
        if best is None or e < best[0]:
            best = (e, H)
    return best[1]

class RefPredictor:
    def __init__(self, n=8):
        self.h = deque(maxlen=n)
    def push(self, t, xy):
        self.h.append((t, *xy))
    def predict(self, tt):
        if not self.h: return None
        a = np.array(self.h)
        if len(a) < 4: return a[-1, 1:]
        return np.array([np.polyval(np.polyfit(a[:, 0] - tt, a[:, k], 2), 0) for k in (1, 2)])

# ---- study runner: interleaved staircases, replay from logged responses ----

def _session(config, answer):
    rng = np.random.default_rng(int(config["seed"]))
    st = {c["name"]: Staircase(start=float(c["start"])) for c in config["conditions"]}
    left = {c["name"]: int(c["max_trials"]) for c in config["conditions"]}
    var = {c["name"]: c["variable"] for c in config["conditions"]}
    log, k = [], 0
    while any(left[n] > 0 and not st[n].done for n in st):
        names = [n for n in st if left[n] > 0 and not st[n].done]
        n = names[int(rng.integers(len(names)))]
        trial = {"trial": k, "condition": n, "variable": var[n], "level": round(float(st[n].level), 6)}
        r = bool(answer(trial, k))
        st[n].update(r)
        left[n] -= 1
        log.append(trial | {"response": r})
        k += 1
    return log

def ref_run_session(config, responder):
    return _session(config, lambda trial, k: responder(trial))

def ref_replay(log, config):
    return _session(config, lambda trial, k: log[k]["response"])

# ---- injected delay: nearest captured frame ----

class NearestDelayLine:
    """Shows the frame whose capture time is nearest to (now - delay), among frames already captured."""
    def __init__(self, delay_s):
        self.delay_s, self.buf, self.current = delay_s, deque(), None
    def push(self, t, v):
        self.buf.append((t, v))
    def read_with_t(self, t_now):
        target = t_now - self.delay_s
        while len(self.buf) >= 2 and abs(self.buf[1][0] - target) <= abs(self.buf[0][0] - target) and self.buf[1][0] <= t_now:
            self.buf.popleft()
        if self.buf and self.buf[0][0] <= t_now:
            self.current = self.buf[0]
        return self.current
    def read(self, t_now):
        r = self.read_with_t(t_now)
        return None if r is None else r[1]


def _ref_app_run(source, headless=True, max_frames=None):
    import time as _t
    from livewall.geometry import make_wall_camera as _mk
    from livewall.overlay import Overlay
    from livewall.track.base import BaselineColorTracker
    cam = _mk()
    trk, ov, outs, ms = BaselineColorTracker(), Overlay(cam.to_img), [], []
    for t, img in source:
        t0 = _t.perf_counter()
        det = trk.update(img, t)
        if det is not None:
            ov.push(t, cam.to_world(det.px[None])[0], None)
        out = img.copy()
        ov.draw(out)
        outs.append(out)
        ms.append((_t.perf_counter() - t0) * 1000)
    return {"frames": len(outs), "out_frames": outs, "frame_ms": ms}


def m45_reference():
    """Swap the agent-owned M4/M5 modules for the references, run the protected bench sections."""
    from livewall import bench, inject
    import livewall.projector as P
    import livewall.sketch as S
    import livewall.study.runner as R
    saved = (S.extract, P.calibrate, P.Predictor, R.run_session, R.replay, inject.DelayLine,
             _sys.modules.get("livewall.app"))
    try:
        S.extract, P.calibrate, P.Predictor = sketch_reference, ref_calibrate, RefPredictor
        R.run_session, R.replay, inject.DelayLine = ref_run_session, ref_replay, NearestDelayLine
        app = _types.ModuleType("livewall.app")
        app.run = _ref_app_run
        _sys.modules["livewall.app"] = app
        return {"SKETCH": bench.bench_sketch(), "PROJ": bench.bench_projector(),
                "STUDY": bench.bench_study(), "APP": bench.bench_app()}
    finally:
        (S.extract, P.calibrate, P.Predictor, R.run_session, R.replay, inject.DelayLine, app0) = saved
        if app0 is None:
            _sys.modules.pop("livewall.app", None)
        else:
            _sys.modules["livewall.app"] = app0


# ---- barcode orientation: sentinel payload bits ----
from livewall.latency import glass2glass as _g

def orientation_reference():
    """Counter in the middle bits; payload MSB fixed to 1 and the two lowest payload bits equal, so
    the Gray bits keep one-bit steps between consecutive counters (blends stay safe) while a
    reversed read always has MSB 0 and is refused."""
    from livewall import bench
    R, D, N = _g.render_barcode, _g.decode_barcode, _g.N_BITS

    def rr(c, *a, **k):
        _g.N_BITS = N
        try:
            return R((1 << (N - 1)) | (int(c) << 1) | (int(c) & 1), *a, **k)
        finally:
            _g.N_BITS = N - 2

    def dd(img, locate=True):
        _g.N_BITS = N
        try:
            v = D(img, locate=locate)
        finally:
            _g.N_BITS = N - 2
        if v is None or not (v >> (N - 1)) & 1 or (v & 1) != ((v >> 1) & 1):
            return None
        return (v - (1 << (N - 1))) >> 1

    try:
        _g.render_barcode, _g.decode_barcode, _g.N_BITS = rr, dd, N - 2
        return bench.bench_g2g()
    finally:
        _g.render_barcode, _g.decode_barcode, _g.N_BITS = R, D, N


# ---- phone-video glass-to-glass ----
def ref_analyze_video(path, led_roi, wall_roi):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 240.0
    a, b = [], []
    while True:
        ok, fr = cap.read()
        if not ok: break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        for roi, out in ((led_roi, a), (wall_roi, b)):
            x, y, w, h = roi; out.append(g[y:y + h, x:x + w].mean())
    cap.release()
    t = (np.arange(len(a)) + 0.5) / fps          # frame value = mean over its exposure
    def onsets(s, frame_avg):
        lo, hi = np.percentile(s, 5), np.percentile(s, 99.5)
        s = (s - lo) / max(hi - lo, 1e-6)
        out, armed = [], True
        for i in range(1, len(s)):
            if armed and s[i] >= 0.5 and s[i - 1] < 0.5:
                j0 = i
                while j0 > 0 and s[j0 - 1] > 0.05: j0 -= 1
                if frame_avg:     # step faster than a frame: partial frame -> fraction lit
                    k = j0
                    frac = np.clip(s[k], 0, 1)
                    out.append((k + 1) / fps - frac / fps)
                else:
                    j1 = i
                    while j1 < len(s) - 1 and 0.9 > s[j1 + 1] > s[j1]: j1 += 1
                    idx = np.arange(j0, j1 + 1)
                    if len(idx) >= 2:
                        p = np.polyfit(t[idx], s[idx], 1); out.append(-p[1] / p[0])
                    else:
                        out.append(t[i])
                armed = False
            elif not armed and s[i] < 0.2:
                armed = True
        return np.array(out)
    ea, eb = onsets(np.array(a), True), onsets(np.array(b), False)
    ev = []
    for x in ea:
        r = eb[(eb > x) & (eb < x + 0.3)]
        if len(r): ev.append({"t_event_s": float(x), "latency_ms": float((r[0] - x) * 1000)})
    return {"events": ev}


def g2g_video_reference(seeds=(0, 1, 2000)):
    import livewall.latency.video as V
    from livewall import bench
    saved = V.analyze_video
    try:
        V.analyze_video = ref_analyze_video
        rs = [bench.bench_g2g_video(s) for s in seeds]
    finally:
        V.analyze_video = saved
    return {"per_event_p95_abs_err_ms": max(r["per_event_p95_abs_err_ms"] for r in rs),
            "detect_rate": min(r["detect_rate"] for r in rs),
            "spurious_events": max(r["spurious_events"] for r in rs)}


# ---- end-to-end projector renderer ----
class RefProjectorRenderer:
    """Reference: colour tracker -> wall metres -> quadratic predictor (+60 ms) -> projector pixels."""
    def __init__(self, H_cam_from_proj, cam, lead_s=0.060):
        from livewall.track.base import BaselineColorTracker
        from livewall import projector as P
        self.H, self.cam, self.lead = H_cam_from_proj, cam, lead_s
        self.trk, self.pred = BaselineColorTracker(), RefPredictor()
        self.P = P
    def render(self, t, frame):
        out = np.zeros((720, 1280, 3), np.uint8)
        d = self.trk.update(frame, t)
        if d is not None and not getattr(d, "predicted", False):
            self.pred.push(t, self.cam.to_world(np.asarray(d.px, float)[None])[0])
        p = self.pred.predict(t + self.lead)
        if p is not None:
            uv = self.P.proj_from_world(self.H, self.cam, np.asarray(p)[None])[0]
            cv2.circle(out, (int(round(uv[0])), int(round(uv[1]))), 10, (0, 255, 0), -1)
        return out


def app_projector_reference():
    import livewall.app as A
    import livewall.projector as P
    from livewall import bench
    had = hasattr(A, "ProjectorRenderer")
    saved = (P.calibrate, getattr(A, "ProjectorRenderer", None))
    try:
        P.calibrate, A.ProjectorRenderer = ref_calibrate, RefProjectorRenderer
        a, b = bench.bench_app_projector((0, 1)), bench.bench_app_projector((2000, 2001))
    finally:
        P.calibrate = saved[0]
        if had:
            A.ProjectorRenderer = saved[1]
        else:
            del A.ProjectorRenderer
    return {"marker_present_rate": min(a["marker_present_rate"], b["marker_present_rate"]),
            "marker_err_cm_p95": max(a["marker_err_cm_p95"], b["marker_err_cm_p95"])}


class RefG2GResponder:
    """Reference latency-test mode: LED ROI brighter than its running baseline + 60 -> white frame."""

    def __init__(self, led_roi):
        self.r, self.base = led_roi, None

    def render(self, t, fr):
        x, y, w, h = self.r
        v = float(fr[y:y + h, x:x + w].mean())
        if self.base is None:
            self.base = v
        elif v < self.base + 40:
            self.base = min(self.base * 0.99 + v * 0.01, v)
        out = np.zeros((720, 1280, 3), np.uint8)
        if v > self.base + 60:
            out[:] = 255
        return out


def app_g2g_reference():
    import livewall.app as A
    from livewall import bench
    had, saved = hasattr(A, "G2GResponder"), getattr(A, "G2GResponder", None)
    try:
        A.G2GResponder = RefG2GResponder
        rs = [bench.bench_app_g2g_mode(s) for s in (0, 2000)]
    finally:
        if had:
            A.G2GResponder = saved
        else:
            del A.G2GResponder
    return {"same_frame_rate": min(r["same_frame_rate"] for r in rs), "false_on_frames": max(r["false_on_frames"] for r in rs)}


# ---- closed loop: a ring round the ball, the ball itself stays unlit (D-022) ----
from livewall import projector as P
from livewall.track import REGISTRY as _REG


class RefRingRenderer:
    """Ring around the ball; the ball itself stays unlit. No light model, no dark looks."""
    inner, outer = 1.7, 2.3
    def __init__(s,H,cam): s.H,s.cam,s.tr,s.p,s.n=H,cam,_REG["baseline"](),P.Predictor(),0
    def render(s,t,fr):
        out=np.zeros((720,1280,3),np.uint8); d=s.tr.update(fr,t,None)
        if d is None: s.p=P.Predictor(); return out
        if not getattr(d,"predicted",False): s.p.push(t,s.cam.to_world(np.asarray(d.px,float)[None])[0])
        q=s.p.predict(t+0.06)
        if q is None: return out
        a=np.linspace(0,2*np.pi,48,endpoint=False); c=np.c_[np.cos(a),np.sin(a)]
        for r,col in ((s.outer,(0,255,0)),(s.inner,(0,0,0))):
            uv=P.proj_from_world(s.H,s.cam,np.asarray(q)+0.033*r*c)
            cv2.fillPoly(out,[np.round(uv).astype(np.int32)],col)
        return out


def closed_loop_reference():
    from livewall import bench
    rs = [bench.bench_closed_loop(s, renderer=RefRingRenderer) for s in ((0, 1), (2000, 2001))]
    return {k: (min if k == "marker_present_rate" else max)(r[k] for r in rs) for k in rs[0]}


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
             ("AC-2.10", "SCALE R1 p95 (accepted)", 0.025, sr["R1_clean"]["p95_rel_err_accepted"], "same"),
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
    m = m45_reference()
    rows += [("AC-4.1", "SKETCH template accuracy", 0.95, m["SKETCH"]["template_acc"], "stroke primitives + template rules"),
             ("AC-4.2", "SKETCH angle MAE deg", 3.0, m["SKETCH"]["angle_mae_deg"], "same"),
             ("AC-4.3", "SKETCH length rel MAE", 0.05, m["SKETCH"]["length_rel_mae"], "same"),
             ("AC-4.4", "SKETCH unsupported reject", 0.95, m["SKETCH"]["unsupported_reject_rate"], "same"),
             ("AC-4.5", "SKETCH p95 latency s", 3.0, m["SKETCH"]["p95_latency_s"], "same"),
             ("AC-5.1", "PROJ reprojection px", 1.0, m["PROJ"]["sim_reproj_mean_px"], "white/black-normalised checkerboard, 4 captures"),
             ("AC-5.2", "PROJ static registration cm", 1.0, m["PROJ"]["sim_static_registration_cm"], "same"),
             ("AC-5.3", "PROJ lag p95 cm at 3 m/s", 5.0, m["PROJ"]["sim_dynamic_lag_cm_at_3mps_pred"], "quadratic fit of last 8 frames"),
             ("AC-5.4", "STUDY replay identical", 1, m["STUDY"]["replay_identical"], "seeded interleaving, replay from logged answers"),
             ("AC-5.5", "STUDY injected delay p95 ms", 9.0, m["STUDY"]["injected_delay_abs_err_ms_p95"], "nearest captured frame"),
             ("AC-5.6", "APP headless frames ok", 1, m["APP"]["frames_ok"], "baseline tracker + overlay loop"),
             ("AC-5.7", "APP p95 frame ms (ref machine)", 33.0, m["APP"]["p95_frame_ms"], "same (this machine)")]
    o = orientation_reference()
    rows.append(("AC-3.9", "G2G reversed strip refused", 0.99, o["reversed_reject_rate"],
                 "MSB fixed to 1, two lowest bits equal (decode %.3f, blend wrong %.3f)" % (o["barcode_decode_rate"], o["blend_wrong_rate"])))
    gv = g2g_video_reference()
    rows += [("AC-3.10", "G2G video per-event p95 ms", 2.0, gv["per_event_p95_abs_err_ms"], "ROI means, partial-frame LED onset, rise line for the wall"),
             ("AC-3.11", "G2G video detect rate", 0.98, gv["detect_rate"], "same"),
             ("AC-3.12", "G2G video spurious events", 0, gv["spurious_events"], "same")]
    ap = app_projector_reference()
    rows += [("AC-5.8", "APP_PROJ marker present", 0.95, ap["marker_present_rate"], "colour tracker + quadratic predictor + checkerboard calibration"),
             ("AC-5.9", "APP_PROJ marker err p95 cm", 2.0, ap["marker_err_cm_p95"], "same")]
    ag = app_g2g_reference()
    rows += [("AC-5.10", "APP latency mode same-frame rate", 1, ag["same_frame_rate"], "ROI brightness over a running baseline"),
             ("AC-5.11", "APP latency mode false frames", 0, ag["false_on_frames"], "same")]
    cl = closed_loop_reference()
    rows += [("AC-5.12", "LOOP markers > 2 cm off", 0.005, cl["off_rate"], "ring 1.7-2.3 ball radii, shipped tracker, no light model"),
             ("AC-5.13", "LOOP marker present", 0.97, cl["marker_present_rate"], "same"),
             ("AC-5.14", "LOOP longest gap, frames", 1, cl["max_gap_frames"], "same"),
             ("AC-5.15", "LOOP ghost frames", 0, cl["ghost_frames"], "same")]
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
