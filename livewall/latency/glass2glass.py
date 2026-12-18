"""Glass-to-glass (motion-to-photon) latency tools for the hardware phase.

Method (docs/LATENCY_MEASUREMENT.md): a phone films at >=240 fps, seeing both a physical
event (an LED switched on, or the ball crossing a taped line) and the projected response
(LiveWall flips a response patch when *it* sees the event). Latency = response onset -
event onset, per trial. A frame-counter barcode in the projected image additionally tells
which camera frame each response came from, so the end-to-end delay can be split into
camera+capture vs processing vs display.

Everything here is testable now on simulated recordings (tests/test_units.py, bench G2G).
"""
from __future__ import annotations

import cv2
import numpy as np

N_BITS = 16


# ---------- frame-counter barcode ----------
def _gray(n: int) -> int:
    return n ^ (n >> 1)


def _ungray(g: int) -> int:
    n = 0
    while g:
        n ^= g
        g >>= 1
    return n


def encode_bits(counter: int) -> list[int]:
    g = _gray(counter % (1 << N_BITS))
    bits = [(g >> (N_BITS - 1 - i)) & 1 for i in range(N_BITS)]
    parity = sum(bits) % 2
    return [1, 0, 1] + bits + [parity, 0, 1]  # start guard, payload, parity, stop guard


FRAME = 4   # white quiet-frame thickness (px at native scale) so the strip can be located
MARGIN = 4  # dark gap between frame and cells


def render_barcode(counter: int, cell: int = 12, height: int = 24) -> np.ndarray:
    """Cells inside a white frame: [frame][margin][cells][margin][frame]."""
    bits = encode_bits(counter)
    w_cells = cell * len(bits)
    pad = FRAME + MARGIN
    img = np.zeros((height + 2 * pad, w_cells + 2 * pad), np.uint8)
    img[:FRAME, :] = img[-FRAME:, :] = 255
    img[:, :FRAME] = img[:, -FRAME:] = 255
    for i, b in enumerate(bits):
        if b:
            img[pad:pad + height, pad + i * cell: pad + (i + 1) * cell] = 255
    return img


def locate_barcode(gray: np.ndarray) -> np.ndarray | None:
    """Find the white frame of the strip; returns its 4 outer corners TL,TR,BR,BL or None."""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    n = len(encode_bits(0))
    want = (n * 12 + 2 * (FRAME + MARGIN)) / (24 + 2 * (FRAME + MARGIN))
    best, best_score = None, 0.0
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 500:
            continue
        rect = cv2.minAreaRect(c)
        (w, h) = rect[1]
        if min(w, h) < 5:
            continue
        ar = max(w, h) / min(w, h)
        score = a / (1 + abs(ar - want))
        if score > best_score:
            best, best_score = c, score
    if best is None:
        return None
    approx = cv2.approxPolyDP(best, 0.02 * cv2.arcLength(best, True), True)
    if len(approx) != 4:
        approx = cv2.boxPoints(cv2.minAreaRect(best))
    p = np.asarray(approx, np.float32).reshape(4, 2)
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    return np.float32([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]])


def decode_barcode(img: np.ndarray, locate: bool = True) -> int | None:
    """Decode a (possibly warped, blurred, noisy) barcode somewhere in `img`. The strip is located
    by its white frame (locate=False: img is exactly the rendered strip). None if not found or
    guards/parity fail. A frame blending two consecutive codes decodes to one of them or None
    (Gray code: consecutive counters differ in one bit)."""
    n = len(encode_bits(0))
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pad = FRAME + MARGIN
    W, H = n * 12 + 2 * pad, 24 + 2 * pad
    if locate:
        corners = locate_barcode(g)
        if corners is None:
            return None
        M = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
        g = cv2.warpPerspective(g, M, (W, H))
    g = g[pad:-pad, pad:-pad]
    h, w = g.shape
    row = g[h // 4: 3 * h // 4].mean(0)
    centres = ((np.arange(n) + 0.5) * w / n).astype(int)
    vals = np.array([row[max(0, c - 2): c + 3].mean() for c in centres])
    thr = (vals.max() + vals.min()) / 2
    bits = (vals > thr).astype(int).tolist()
    if bits[:3] != [1, 0, 1] or bits[-2:] != [0, 1]:
        return None
    payload, parity = bits[3:3 + N_BITS], bits[3 + N_BITS]
    if sum(payload) % 2 != parity:
        return None
    gcode = 0
    for b in payload:
        gcode = (gcode << 1) | b
    return _ungray(gcode)


# ---------- onset-pair latency analysis ----------
# A recorded edge is the emitter's rise (assumed linear: from `onset` to `onset + rise`) averaged over
# the camera exposure (a box of `exposure` seconds centred on the frame time). A fixed threshold
# crosses a slow or dim rise later than a fast, bright one, so latency = threshold(response) -
# threshold(event) is biased by the difference of the two rise shapes. Instead, every edge is
# normalised by its own baseline and plateau and the exposed-ramp model is fitted to its rising
# samples; the reported onset is the posterior mean of the START of the rise. The rise time is a
# property of the emitter, so it is pooled over all edges of one signal (empirical Bayes: a
# non-parametric prior on the rise time, learnt by EM from the edges' likelihoods). This resolves
# fast edges whose rise hides inside one exposure, without knowing which signal is fast or slow.
# Only rising (dark -> bright) edges are timed. Non-finite samples (dropped frames) are skipped by
# the detector; an edge whose fitted samples include one is refused.

MIN_SNR = 10.0        # edge height / noise SD below which edges are refused: at 10 SD the 0.5
                      # detection level is 5 noise SD from both levels (~1 false edge per 3e6 frames)
LEVEL_SAMPLES = 8     # samples (median) for the local baseline and plateau of each edge
MAX_RISE_SAMPLES = 32  # rises whose tau..1-tau part spans more frames are refused ("rise_too_slow"):
                       # such fades are not linear rises and the fit cost grows with the window
_TAU_MIN = 0.1        # baseline / plateau band of an edge (normalised), widened to 3 noise SD
_O_STEPS_PER_FRAME = 64   # finest onset-grid step (per frame interval) ...
_O_MAX = 768              # ... with at most this many onset-grid points per edge
_R_STEPS_PER_FRAME = 16   # rise-grid step (per frame interval) ...
_R_MIN, _R_MAX = 121, 401  # ... with this many rise-grid points (0 .. longest possible rise)
_CHUNK_ELEMENTS = 1 << 20  # model values evaluated at once (bounds memory per edge)
_EM_ITER = 200


def _crossing_indices(z: np.ndarray, hi: float, lo: float) -> list[int]:
    """Indices i with z[i-1] < hi <= z[i], re-armed only after z drops below lo (hysteresis)."""
    out, armed = [], True
    for i in range(1, len(z)):
        if armed and z[i - 1] < hi <= z[i]:
            out.append(i)
            armed = False
        elif not armed and z[i] < lo:
            armed = True
    return out


def onsets(t: np.ndarray, signal: np.ndarray, hi: float, lo: float) -> np.ndarray:
    """Threshold-crossing times (absolute levels) with hysteresis; sub-frame by linear
    interpolation at `hi`. This is where the edge crosses `hi`, NOT where it starts: use
    `rise_onsets` for latency."""
    t, s = np.asarray(t, float), np.asarray(signal, float)
    out = []
    for i in _crossing_indices(s, hi, lo):
        f = (hi - s[i - 1]) / (s[i] - s[i - 1])
        out.append(t[i - 1] + f * (t[i] - t[i - 1]))
    return np.array(out)


def two_levels(signal: np.ndarray) -> tuple[float, float]:
    """(low, high) level of a two-state signal: medians of the two classes of a 1-D Otsu split.
    Non-finite samples are ignored; (nan, nan) if no finite sample."""
    v = np.asarray(signal, float)
    v = np.sort(v[np.isfinite(v)])
    n = len(v)
    if n < 2:
        m = float(v[0]) if n else float("nan")
        return m, m
    c = np.cumsum(v)
    k = np.arange(1, n)
    m1, m2 = c[:-1] / k, (c[-1] - c[:-1]) / (n - k)
    j = int(np.argmax(k * (n - k) * (m1 - m2) ** 2))
    return float(np.median(v[:j + 1])), float(np.median(v[j + 1:]))


def noise_sd(signal: np.ndarray) -> float:
    """Robust white-noise SD from first differences (edges are rare outliers of the differences).
    Non-finite samples are skipped; nan if fewer than two finite samples."""
    v = np.asarray(signal, float)
    d = np.diff(v[np.isfinite(v)])
    if len(d) == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def exposed_ramp(t, onset, rise, exposure) -> np.ndarray:
    """Mean over [t - exposure/2, t + exposure/2] of clip((x - onset) / rise, 0, 1) (broadcasts).
    rise = 0 is a step; exposure <= 0 samples the ramp instantaneously."""
    t, onset = np.asarray(t, float), np.asarray(onset, float)
    rise = np.maximum(np.asarray(rise, float), 1e-12)
    if exposure <= 0:
        return np.clip((t - onset) / rise, 0.0, 1.0)

    def integral(x):  # integral of the ramp from -inf to x
        u = np.clip(x - onset, 0.0, rise)
        return u * u / (2 * rise) + np.maximum(x - onset - rise, 0.0)

    return (integral(t + exposure / 2) - integral(t - exposure / 2)) / exposure


def _finite_median(x: np.ndarray) -> tuple[float, int]:
    x = x[np.isfinite(x)]
    return (float(np.median(x)) if len(x) else float("nan")), len(x)


def _edge_samples(t, s, i, i_prev, prev_end, pulse_end, sd):
    """Normalised samples around the rise that crosses the detection level between the finite
    samples i_prev and i: ((t_k, y_k, noise_sd_normalised, tau), None) or (None, reason).
    prev_end: first index after the previous pulse; pulse_end: first index after this pulse."""
    lo_lvl, n_gap = _finite_median(s[prev_end:i])
    hi_lvl, n_pulse = _finite_median(s[i:pulse_end])
    if n_gap < 2:
        return None, "no_baseline"
    if n_pulse < 2:
        return None, "no_plateau"
    a = b = i
    tau = _TAU_MIN
    for _ in range(2):  # refine the local levels from the samples nearest the rise
        if not hi_lvl - lo_lvl >= MIN_SNR * sd:
            return None, "low_snr"
        z = (s - lo_lvl) / (hi_lvl - lo_lvl)
        tau = max(_TAU_MIN, 3 * sd / (hi_lvl - lo_lvl))
        a = i_prev
        while a > prev_end and z[a] > tau:  # NaN stops the walk; the window check refuses it
            a -= 1
        b = i
        while b < pulse_end - 1 and z[b] < 1 - tau:
            b += 1
        if b - a + 1 > MAX_RISE_SAMPLES:
            return None, "rise_too_slow"
        if z[a] > tau:
            return None, "no_baseline"
        if z[b] < 1 - tau:
            return None, "no_plateau"
        # a linear rise spends tau/(1-2tau) of its tau..1-tau span in each of its toe (0..tau) and
        # shoulder (1-tau..1): keep those (and one exposure) out of the levels, but in the fit
        skip = int(np.ceil((b - a) * tau / (1 - 2 * tau))) + 1
        b0, b1 = max(prev_end, a - skip - LEVEL_SAMPLES + 1), max(prev_end, a - skip + 1)
        p0, p1 = min(pulse_end, b + skip), min(pulse_end, b + skip + LEVEL_SAMPLES)
        lo_lvl, n_base = _finite_median(s[b0:b1])
        hi_lvl, n_plat = _finite_median(s[p0:p1])
        if n_base < 2:
            return None, "no_baseline"
        if n_plat < 2:
            return None, "no_plateau"
    if not hi_lvl - lo_lvl >= MIN_SNR * sd:
        return None, "low_snr"
    w0, w1 = max(a - skip, prev_end), min(b + skip + 1, pulse_end)
    tk, sk = t[w0:w1], s[w0:w1]
    if not (np.all(np.isfinite(tk)) and np.all(np.isfinite(sk))):
        return None, "non_finite"
    scale = hi_lvl - lo_lvl
    return (tk, (sk - lo_lvl) / scale, sd / scale, tau), None


def _edge_likelihood(tk, yk, sz, tau, r_grid, expo, dt):
    """Likelihood of (onset, rise) on a grid, reduced over the onset: per rise value, the
    marginal likelihood and its onset-weighted sum (posterior mean onset = ratio after the prior)."""
    o_lo, o_hi = tk[0] - expo - dt - tau * r_grid[-1], tk[-1]
    n_o = int(min(_O_MAX, np.ceil((o_hi - o_lo) * _O_STEPS_PER_FRAME / dt))) + 1
    o_grid = np.linspace(o_lo, o_hi, n_o)
    sse = np.empty((n_o, len(r_grid)))
    chunk = max(1, _CHUNK_ELEMENTS // (n_o * len(tk)))
    for c in range(0, len(r_grid), chunk):
        rr = r_grid[c:c + chunk]
        m = exposed_ramp(tk[None, None, :], o_grid[:, None, None], rr[None, :, None], expo)
        sse[:, c:c + len(rr)] = ((m - yk) ** 2).sum(-1)
    like = np.exp(-(sse - sse.min()) / (2 * sz * sz))
    return like.sum(0), o_grid @ like


def analyse_rises(t, signal, exposure_s: float | None = None, thresholds=(0.5, 0.3)) -> dict:
    """Start-of-rise times of every rising edge of `signal` (one emitter filmed by one camera).

    Edges are found with hysteresis at `thresholds` = (hi, lo) as FRACTIONS of the signal's own
    low->high range (so dim and bright emitters are treated alike); non-finite samples (t or
    signal) are skipped. Each edge is then fitted with `exposed_ramp` (exposure = `exposure_s`,
    default one frame interval) on its own normalised samples; the onset is the posterior mean of
    the ramp start, with the rise time's prior pooled over the signal's edges (see the section
    comment). Memory and time per edge are bounded (MAX_RISE_SAMPLES, _O_MAX, _R_MAX).

    Returns {"onsets": array (NaN where the start of a detected rise cannot be estimated),
    "crossings": detection-level crossing times of the same edges, "reasons": per-edge None or why
    it was refused (no_baseline, no_plateau, low_snr, rise_too_slow, non_finite), "rise_s": pooled
    mean rise time or None, "reason": None or why the whole signal was refused}.
    """
    t, s = np.asarray(t, float), np.asarray(signal, float).copy()
    empty = {"onsets": np.array([]), "crossings": np.array([]), "reasons": [], "rise_s": None}
    if t.shape != s.shape or t.ndim != 1:
        return {**empty, "reason": "shape_mismatch"}
    ok = np.isfinite(t) & np.isfinite(s)
    s[~ok] = np.nan
    fin = np.flatnonzero(ok)
    if len(fin) < 3:
        return {**empty, "reason": "non_finite" if len(t) >= 3 else "too_short"}
    dt = float(np.median(np.diff(t[fin])))
    if not dt > 0:
        return {**empty, "reason": "bad_time"}
    expo = dt if exposure_s is None else float(exposure_s)
    hi, lo = thresholds
    low, high = two_levels(s[fin])
    sd = noise_sd(s[fin])
    if not high - low >= MIN_SNR * sd or not high > low:
        return {**empty, "reason": "low_snr"}
    sd = max(sd, 1e-3 * (high - low))  # numerical floor for noiseless (synthetic) signals
    z = (s - low) / (high - low)  # NaN where not finite: never above, below or crossing
    jj = np.array(_crossing_indices(z[fin], hi, lo), int)
    idx, idx_prev = fin[jj], fin[jj - 1]
    cross = t[idx_prev] + (hi - z[idx_prev]) / (z[idx] - z[idx_prev]) * (t[idx] - t[idx_prev])
    below = np.flatnonzero(z < lo)
    above = np.flatnonzero(z >= hi)
    edges, reasons = [], []
    for i, i_prev in zip(idx, idx_prev):
        k = np.searchsorted(above, i)  # previous pulse: last sample >= hi before i
        prev_end = int(above[k - 1]) + 1 if k > 0 else 0
        k = np.searchsorted(below, i)
        pulse_end = int(below[k]) if k < len(below) else len(s)
        e, why = _edge_samples(t, s, int(i), int(i_prev), prev_end, pulse_end, sd)
        edges.append(e)
        reasons.append(why)
    out = np.full(len(idx), np.nan)
    valid = [k for k, e in enumerate(edges) if e is not None]
    if not valid:
        return {"onsets": out, "crossings": cross, "reasons": reasons, "rise_s": None, "reason": None}
    # longest rise any edge can have: its tau..1-tau window stretched to 0..1, plus one exposure
    r_max = max((e[0][-1] - e[0][0]) / (1 - 2 * e[3]) for e in (edges[k] for k in valid)) + expo
    n_r = int(np.clip(np.ceil(r_max * _R_STEPS_PER_FRAME / dt) + 1, _R_MIN, _R_MAX))
    r_grid = np.linspace(0.0, r_max, n_r)
    marg = np.empty((len(valid), n_r))
    wsum = np.empty((len(valid), n_r))
    for row, k in enumerate(valid):
        tk, yk, sz, tau = edges[k]
        marg[row], wsum[row] = _edge_likelihood(tk, yk, sz, tau, r_grid, expo, dt)
    prior = np.full(n_r, 1.0 / n_r)
    for _ in range(_EM_ITER):  # NPMLE of the rise-time distribution of this emitter
        post = marg * prior
        post /= post.sum(1, keepdims=True)
        new = post.mean(0)
        if np.abs(new - prior).max() < 1e-9:
            prior = new
            break
        prior = new
    out[valid] = (wsum @ prior) / (marg @ prior)
    return {"onsets": out, "crossings": cross, "reasons": reasons,
            "rise_s": float((prior * r_grid).sum()), "reason": None}


def rise_onsets(t, signal, exposure_s: float | None = None, thresholds=(0.5, 0.3)) -> np.ndarray:
    """Start-of-rise time of every rising edge (NaN where it cannot be estimated)."""
    return analyse_rises(t, signal, exposure_s, thresholds)["onsets"]


def pair_events(t, event_sig, response_sig, max_latency_s=1.0, thresholds=(0.5, 0.3),
                exposure_s: float | None = None) -> dict:
    """Pair each event rise with the first response rise that follows it (start of rise to start
    of rise, see `analyse_rises`). Returns {"pairs": [{"event", "response", "latency", "reason"}
    per detected event; None where not estimated, with the reason], "event_reason",
    "response_reason": why a whole signal was refused, else None}. An event whose next response
    cannot be timed gets no latency: it is never paired with a later response instead."""
    ev = analyse_rises(t, event_sig, exposure_s, thresholds)
    rs = analyse_rises(t, response_sig, exposure_s, thresholds)
    r_on = rs["onsets"]
    r_pos = np.where(np.isfinite(r_on), r_on, rs["crossings"]) if len(r_on) else r_on
    pairs = []
    for k, e in enumerate(ev["onsets"]):
        p = {"event": None, "response": None, "latency": None, "reason": None}
        if not np.isfinite(e):
            p["reason"] = "event_" + ev["reasons"][k]
        else:
            p["event"] = float(e)
            j = np.flatnonzero((r_pos > e) & (r_pos <= e + max_latency_s))
            if not len(j):
                p["reason"] = "response_" + rs["reason"] if rs["reason"] else "no_response"
            elif not np.isfinite(r_on[j[0]]):
                p["reason"] = "response_" + rs["reasons"][j[0]]
            else:
                p["response"] = float(r_on[j[0]])
                p["latency"] = float(r_on[j[0]] - e)
        pairs.append(p)
    return {"pairs": pairs, "event_reason": ev["reason"], "response_reason": rs["reason"]}


def paired_latencies(t, event_sig, response_sig, max_latency_s=1.0, thresholds=(0.5, 0.3),
                     exposure_s: float | None = None) -> np.ndarray:
    """Latencies of the events that could be paired and timed (see `pair_events` for the
    per-event reasons of the others); `thresholds` are fractions of each signal's own range."""
    res = pair_events(t, event_sig, response_sig, max_latency_s, thresholds, exposure_s)
    return np.array([p["latency"] for p in res["pairs"] if p["latency"] is not None])
