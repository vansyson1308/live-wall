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

from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

N_BITS = 16   # frame counter 0 .. 65535: wraps after 2^16 / 60 fps = 18.2 min


# ---------- frame-counter barcode ----------
# Strip (render_barcode) in "strip units" = pixels of the native rendering, origin at the strip's
# outer top-left edge (rendered pixel (r, c) covers [c, c+1) x [r, r+1)):
#   [FRAME white][MARGIN dark][N_CELLS cells of CELL_W x CELL_H][MARGIN dark][FRAME white]
# Cells: start guard 1,0,1 | 16 Gray-coded payload bits | even parity | stop guard 0,0,1. Consecutive
# counters (mod 2^N_BITS) differ in exactly one payload bit and therefore also in the parity cell: a
# frame that blends two consecutive codes has exactly two half-level cells, one payload cell and the
# parity. The guards are the same in every counter, so no blend changes them.
#
# Orientation. Cell 2 is always white and the cell that takes its place in a mirrored view, cell
# N_CELLS-3, is always dark (the stop guard is not the mirror image of the start guard). Seen the
# other way round, both read the opposite level whatever the counter, and the guards fail. One
# artefact cannot fake the mark: a reversed strip reads only if one of these cells turns dark and
# the other, 18 cells away, white, each past the ambiguous band (two patches, one on each, can do
# it). The strip looks the same top to bottom, so:
#   - mirrored left-right (camera preview, front lens) = turned 180 deg, the same image: refused
#     with the reason REVERSED. It is refused, not read backwards: the regions drawn round the LED
#     and the response patch would be on the wrong side too, so the recording has to be fixed.
#   - mirrored AND turned = flipped top to bottom: the same image as an upright strip. It is read,
#     and the counter is right. The flip moves the regions drawn round the LED and the response patch
#     as well, but the strip cannot detect it: a counter that reads does not prove the view upright.
#
# Reading (read_barcode) never takes corners from outside:
# 1. Locate. The geometric reference is the INNER edge of the white frame (frame -> dark margin):
#    white-to-black by design whatever surrounds the screen, unlike the outer edge. Candidates are
#    dark connected regions (a few global thresholds; then the same on a lightly smoothed copy
#    if nothing read) with at least two holes (the always-white guard cells) whose outline is a
#    convex quadrilateral of a plausible aspect, i.e. the margin plus the dark cells, bounded by
#    that inner edge. Two strips reading different codes in one pass are refused.
# 2. Refine. Lines are fitted to the region's outline, then to sub-pixel edge points measured on
#    the grey levels (centroid of the bright-to-dark gradient along each side's normal, profiles
#    averaged over 3 neighbouring sample lines, robust total-least-squares line, two passes). The
#    corners are the lines' intersections; a homography maps strip units to pixels. A side with
#    too little edge support, an imprecise line or a bend refuses.
# 3. Sample. Each cell is averaged over its central CELL_SAMPLE region. Levels are normalised by
#    the strip's own references: white = the guard cells that are always white, dark = the guard
#    cells that are always dark (cell-sized, so blur and optics act on them as on the data cells).
#    The dark cell of the orientation mark is not a reference. Of the references only cell 2 changes
#    in a reversed strip (white to dark), and the median of the white ones drops it: in even light
#    the levels stay the same and the strip is recognised as reversed instead of failing on contrast.
#    In uneven light the white level then comes from the dimmer end, so the levels shift.
#    The white frame and the dark margin must agree with these levels (structure check), and so
#    must each short side of the frame, level with the margin rows where the frame column runs on
#    past the cells: a cell edge or a grey artefact's edge mistaken for the frame's inner edge puts
#    a dark or grey "frame" there. That column is only FRAME wide, so a horizontal blur dims it; the
#    light it loses lands in the margin beside it and is credited back (a sharp grey end gets none).
# 4. Classify each cell 0 / 1 / ambiguous (normalised level within LEVEL_MARGIN of neither end, or
#    a window that is not uniform). Guards must be unambiguous and right. Payload + parity: no
#    ambiguous cell -> parity must hold; one ambiguous payload cell -> erasure recovered by the
#    parity; one ambiguous payload cell AND the parity cell -> a blend only if the two readings
#    of that cell are consecutive counters (n, n+1: the Gray bit that flips), then the cell is
#    rounded (either answer is one of the two); anything else -> None with the reason.
# Limits. The counter wraps every 2^N_BITS frames (18.2 min at 60 fps): compare counters modulo
# 2^N_BITS. The decoder reads left to right and refuses a long axis tilted beyond MAX_TILT_DEG: a
# strip turned by more than that either way is refused, not turned back. An artefact that greys the
# parity cell together with the payload cell of a Gray bit that flips between n and n+-1 is
# indistinguishable from a blend and reads n+-1; the least significant Gray bit (payload cell
# N_BITS+2) is such a bit for every n and sits next to the parity cell, so a smudge across those two
# adjacent cells can read +-1. The short-side frame check credits back blur light only beside the
# frame: a grey artefact with a soft edge can still pass it, and a horizontal smear much longer than
# the frame is wide in px (about 2x) dims those sides beyond the credit and refuses (7 px at 1 px per
# strip unit reads, 9 px often does not).
# Cost: every pass is a global threshold over the whole image; a frame with no strip, or only a
# reversed one, makes all 2 x 4 passes (about 0.03-0.2 s at 1080p). For long recordings, crop to the
# previous strip.
CELL_W, CELL_H = 12, 24   # render_barcode's default cell; the decoder assumes these proportions
FRAME = 4    # white quiet-frame thickness (px at native scale) so the strip can be located
MARGIN = 4   # dark gap between frame and cells
PAD = FRAME + MARGIN
START_GUARD = (1, 0, 1)
STOP_GUARD = (0, 0, 1)    # differs from START_GUARD[::-1] in one cell: the orientation mark
N_CELLS = len(START_GUARD) + N_BITS + 1 + len(STOP_GUARD)   # guards, payload, parity
STRIP_W, STRIP_H = N_CELLS * CELL_W + 2 * PAD, CELL_H + 2 * PAD

CELL_SAMPLE = (0.5, 0.6)  # sampled central fraction of a cell's width and height
LEVEL_MARGIN = 0.3        # normalised level <= this: 0; >= 1 - this: 1; in between: ambiguous
MAX_CELL_SPREAD = 0.25    # SD inside a cell's window beyond noise, / contrast: straddles an edge
MIN_CONTRAST = 20.0       # grey levels between white and dark guard cells ...
MIN_CONTRAST_SNR = 6.0    # ... and in units of the noise SD inside the cells
MIN_CELL_PX = 2.5         # narrowest cell (px) that is sampled at all
MAX_TILT_DEG = 60.0       # long axis vs image horizontal
# A side's fit is judged in units of the local frame thickness (FRAME strip units, in px), so the
# same rules hold at every scale; scatter of the edge points from noise is allowed, a bent or
# poorly supported side is not.
MIN_EDGE_SUPPORT = 0.5    # fraction of a side's sample lines that must show the bright-to-dark edge
MIN_EDGE_INLIERS = 0.6    # fraction of those edge points the robust line fit keeps (bends: MAX_BOW)
MAX_LINE_SE = 0.1         # standard error of the fitted line's offset (frame thicknesses)
MAX_BOW = 0.2             # largest median residual of a quarter of the side, beyond noise (frame thicknesses)
FRAME_MIN_LEVEL = 0.6     # normalised level the white frame must reach
MARGIN_MAX_LEVEL = 0.4    # normalised level the dark margin must stay below
REVERSED = "strip reversed: seen mirrored or turned 180 deg"   # BarcodeRead.reason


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
    return [*START_GUARD, *bits, parity, *STOP_GUARD]


def render_barcode(counter: int, cell: int = CELL_W, height: int = CELL_H) -> np.ndarray:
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


@dataclass
class BarcodeRead:
    """Outcome of read_barcode. `code` is None when refused; `reason` says why (or how it was read:
    "ok", "erasure" = one ambiguous payload cell recovered by parity, "blend" = two consecutive
    counters mixed, rounded to the dominant one). REVERSED: a sound strip seen the wrong way round."""
    code: int | None
    reason: str
    corners: np.ndarray | None = None   # outer strip corners TL, TR, BR, BL (px) once the structure checked out
    levels: np.ndarray | None = None    # normalised cell levels (0 = dark guards, 1 = white guards)
    ambiguous: tuple[int, ...] = ()     # cells read as ambiguous


_MODEL_INNER = np.float32([[FRAME, FRAME], [STRIP_W - FRAME, FRAME],
                           [STRIP_W - FRAME, STRIP_H - FRAME], [FRAME, STRIP_H - FRAME]])
_MODEL_OUTER = np.float32([[0, 0], [STRIP_W, 0], [STRIP_W, STRIP_H], [0, STRIP_H]])
_MODEL_INWARD = np.float32([[0, 1], [-1, 0], [0, -1], [1, 0]])   # side k = corner k -> k+1


def _map(H: np.ndarray, pts) -> np.ndarray:
    """Points (..., 2) through the homography H."""
    p = np.asarray(pts, np.float64)
    q = p.reshape(-1, 2) @ H[:, :2].T + H[:, 2]
    return (q[:, :2] / q[:, 2:3]).reshape(p.shape)


def _sample(g: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear grey levels at pixel-centre coordinates pts (..., 2)."""
    p = np.asarray(pts, np.float32)
    flat = p.reshape(-1, 2)
    n, cols = len(flat), 1024                    # cv2.remap needs map sides < 32767
    grid = np.zeros((-(-n // cols) * cols, 2), np.float32)
    grid[:n] = flat
    grid = grid.reshape(-1, cols, 2)
    out = cv2.remap(g, np.ascontiguousarray(grid[..., 0]), np.ascontiguousarray(grid[..., 1]),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.ravel()[:n].reshape(p.shape[:-1])


def _tls(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centroid and unit normal of the total-least-squares line through Nx2 points."""
    c0 = p.mean(0)
    d = p - c0
    return c0, np.linalg.eigh(d.T @ d)[1][:, 0]


def fit_line(pts: np.ndarray, iters: int = 5):
    """Robust total-least-squares line through Nx2 points: (a, b, c) with a*x + b*y + c = 0 and
    a^2 + b^2 = 1, the RMS distance of the inliers and the inlier fraction; None if < 3 points."""
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    if len(p) < 3:
        return None
    keep = np.ones(len(p), bool)
    for _ in range(iters):
        c0, n = _tls(p[keep])
        r = (p - c0) @ n
        sd = 1.4826 * np.median(np.abs(r[keep]))
        new = np.abs(r) <= max(3.0 * sd, 0.3)
        if new.sum() < 3 or (new == keep).all():
            break
        keep = new
    c0, n = _tls(p[keep])
    rms = float(np.sqrt(np.mean(((p[keep] - c0) @ n) ** 2)))
    return np.array([n[0], n[1], -n @ c0]), rms, float(keep.mean())


def _meet(l1: np.ndarray, l2: np.ndarray) -> np.ndarray | None:
    x = np.cross(l1, l2)
    return None if abs(x[2]) < 1e-9 else x[:2] / x[2]


def _order_quad(q: np.ndarray) -> np.ndarray | None:
    """Cyclic convex quad -> TL, TR, BR, BL of a strip read left to right (long axis = cells);
    None if the long axis is tilted beyond MAX_TILT_DEG or the aspect is implausible."""
    q = np.asarray(q, np.float64).reshape(4, 2)
    ln = [np.linalg.norm(q[(k + 1) % 4] - q[k]) for k in range(4)]
    k0 = 0 if ln[0] + ln[2] >= ln[1] + ln[3] else 1          # long sides: k0 and k0 + 2
    long_len, short_len = (ln[k0] + ln[k0 + 2]) / 2, (ln[k0 + 1] + ln[(k0 + 3) % 4]) / 2
    if short_len <= 0 or not 2.5 <= long_len / short_len <= 30:
        return None
    s1, s2 = (q[k0], q[k0 + 1]), (q[k0 + 2], q[(k0 + 3) % 4])
    a = (s1[1] + s2[0]) / 2 - (s2[1] + s1[0]) / 2               # one short side's midpoint to the other
    a = a if a[0] >= 0 else -a
    if np.degrees(np.arctan2(abs(a[1]), a[0])) > MAX_TILT_DEG:
        return None
    a /= np.linalg.norm(a)
    up = np.array([a[1], -a[0]])                                # image y points down
    top, bot = (s1, s2) if (s1[0] + s1[1]) @ up > (s2[0] + s2[1]) @ up else (s2, s1)
    tl, tr = sorted(top, key=lambda p: p @ a)
    bl, br = sorted(bot, key=lambda p: p @ a)
    return np.array([tl, tr, br, bl])


def _outline_quad(contour: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Re-fit the 4 sides of a coarse cyclic quad to the outline points near each side."""
    p = contour.reshape(-1, 2).astype(np.float64)
    ts, ds = [], []
    for k in range(4):
        A, B = quad[k], quad[(k + 1) % 4]
        d = B - A
        L2 = float(d @ d)
        ts.append((p - A) @ d / L2)
        ds.append(np.abs(d[0] * (p[:, 1] - A[1]) - d[1] * (p[:, 0] - A[0])) / np.sqrt(L2))
    near = np.argmin(ds, 0)
    tol = max(2.0, 0.1 * min(np.linalg.norm(quad[(k + 1) % 4] - quad[k]) for k in range(4)))
    lines = []
    for k in range(4):
        sel = (near == k) & (ts[k] > 0.15) & (ts[k] < 0.85) & (ds[k] < tol)
        f = fit_line(p[sel]) if sel.sum() >= 5 else None
        if f is None:
            return quad
        lines.append(f[0])
    out = [_meet(lines[k - 1], lines[k]) for k in range(4)]
    return quad if any(c is None for c in out) else np.array(out)


def _candidate_passes(g: np.ndarray) -> Iterator[list[np.ndarray]]:
    """Coarse inner-frame quads (TL, TR, BR, BL), one list per pass: outlines of dark regions at a
    few thresholds, then the same on a lightly smoothed copy. Lazy: the next pass is only made if
    nothing in the earlier ones read. Cheap tests come first: size, not touching the border, at
    least two holes (the always-white guard cells 0 and N_CELLS-1 are islands in the dark region),
    elongated bounding box; then convexity, a 4-vertex outline and the oriented aspect."""
    lo, hi = np.percentile(g, (1, 99.9))
    if hi - lo < MIN_CONTRAST:
        return
    otsu, _ = cv2.threshold(np.clip(g, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    levels = []
    for t in (otsu, lo + 0.5 * (hi - lo), lo + 0.3 * (hi - lo), lo + 0.7 * (hi - lo)):
        if all(abs(t - u) > 0.05 * (hi - lo) for u in levels):
            levels.append(t)
    min_long = (STRIP_W - 2 * FRAME) / CELL_W * MIN_CELL_PX
    h, w = g.shape
    quads: list[np.ndarray] = []
    for k in range(2 * len(levels)):
        if k == len(levels):        # nothing read: noise may have broken the thin bands of the binary image
            g = cv2.GaussianBlur(g, (0, 0), 1.0)
        t = levels[k % len(levels)]
        cnts, hier = cv2.findContours((g < t).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        parent = hier[0][:, 3]
        holes = np.bincount(parent[parent >= 0], minlength=len(cnts))
        found = []
        for i in np.flatnonzero((parent == -1) & (holes >= 2)):
            c = cnts[i]
            area = cv2.contourArea(c)
            if area < 0.5 * min_long * min_long / 30:   # below a quad of min_long at aspect 30, with slack
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:
                continue                # touches the image border: no complete frame around it
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            if min(rw, rh) <= 0 or max(rw, rh) / min(rw, rh) < 2.0:
                continue
            hull = cv2.convexHull(c)
            if area < 0.85 * cv2.contourArea(hull):
                continue
            peri = cv2.arcLength(hull, True)
            ap = None
            for eps in (0.005, 0.01, 0.02, 0.03, 0.05):
                ap = cv2.approxPolyDP(hull, eps * peri, True)
                if len(ap) <= 4:
                    break
            if ap is None or len(ap) != 4:
                continue
            q = _order_quad(_outline_quad(c, ap.reshape(4, 2).astype(np.float64)))
            if q is None or (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2 < min_long:
                continue
            if any(np.abs(q - u).max() < 2.0 for u in quads):
                continue
            quads.append(q)
            found.append(q)
        if found:
            yield found


def _straight(e: np.ndarray, line: np.ndarray, t: np.ndarray, fpx: float) -> bool:
    """Edge points e (in order along the side, positions t) support `line`: its offset is precise
    (standard error <= MAX_LINE_SE frame thicknesses) and no quarter of the side bows away from it
    by more than MAX_BOW frame thicknesses beyond what the scatter explains. The scatter is taken
    from differences of neighbouring points, which a smooth bend barely changes."""
    r = e @ line[:2] + line[2]
    d = np.diff(r)
    sd = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2) if len(d) else 0.0
    if sd / np.sqrt(len(r)) > MAX_LINE_SE * fpx:
        return False
    q = np.minimum((4 * (t - t.min()) / max(np.ptp(t), 1e-9)).astype(int), 3)
    for j in range(4):           # all points: a bend must not hide among the line fit's outliers
        rj = r[q == j]
        if len(rj) == 0 or abs(np.median(rj)) - 3 * 1.25 * sd / np.sqrt(len(rj)) > MAX_BOW * fpx:   # 3 SE of a median
            return False
    return True


def _refine(g: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray | None, str]:
    """Sub-pixel inner-frame corners from grey-level edge points; (homography strip units -> px, "")
    or (None, reason)."""
    c = np.asarray(corners, np.float64)
    for rfac in (0.9, 0.6):
        H = cv2.getPerspectiveTransform(_MODEL_INNER, c.astype(np.float32))
        centre = _map(H, [STRIP_W / 2, STRIP_H / 2])
        lines = []
        for k in range(4):
            A, B = _MODEL_INNER[k], _MODEL_INNER[(k + 1) % 4]
            a, b = _map(H, A), _map(H, B)
            side = float(np.linalg.norm(b - a))
            ts = np.linspace(0.12, 0.88, int(np.clip(side, 8, 300)))
            pm = A + ts[:, None] * (B - A)
            pts = _map(H, pm)
            nrm = np.array([a[1] - b[1], b[0] - a[0]]) / side
            if (centre - a) @ nrm < 0:
                nrm = -nrm                                          # points into the strip
            fpx = float(np.median(np.abs((_map(H, pm - FRAME * _MODEL_INWARD[k]) - pts) @ nrm)))
            r = float(np.clip(rfac * fpx, 1.0, 6.0))
            offs = np.arange(-r, r + 1e-9, 0.25)
            prof = _sample(g, pts[:, None, :] + offs[None, :, None] * nrm).astype(np.float32)
            prof = cv2.blur(prof, (1, 3), borderType=cv2.BORDER_REPLICATE)   # 3 neighbouring sample lines
            drop = prof[:, :-1] - prof[:, 1:]                       # > 0: bright -> dark going inward
            mids = (offs[:-1] + offs[1:]) / 2
            pk = drop.argmax(1)
            hw = int(round(np.clip(0.45 * fpx, 0.75, 2.0) / 0.25))
            idx = pk[:, None] + np.arange(-hw, hw + 1)[None, :]
            inside = (idx >= 0) & (idx < len(mids))
            idx = np.clip(idx, 0, len(mids) - 1)
            wts = np.where(inside, np.maximum(np.take_along_axis(drop, idx, 1), 0), 0)
            tot = wts.sum(1)
            strength = drop[np.arange(len(pk)), pk]
            ok = (tot > 0) & (pk > 0) & (pk < len(mids) - 1) & (strength > 0.5 * np.median(strength))
            pos = (wts * mids[idx]).sum(1) / np.where(tot > 0, tot, 1)
            if ok.sum() < max(6, MIN_EDGE_SUPPORT * len(ok)):
                return None, "frame edge not found"
            e = (pts + pos[:, None] * nrm)[ok]
            line, _, frac = fit_line(e)
            if frac < MIN_EDGE_INLIERS or not _straight(e, line, ts[ok], fpx):
                return None, "frame edge not straight"
            lines.append(line)
        new = [_meet(lines[k - 1], lines[k]) for k in range(4)]   # corner k: sides k-1 and k
        if any(p is None for p in new):
            return None, "frame edges do not meet"
        c = np.array(new)
    return cv2.getPerspectiveTransform(_MODEL_INNER, c.astype(np.float32)), ""


def _model_samples():
    fw, fh = CELL_SAMPLE
    nu, nv = 6, 8
    fu = (1 - fw) / 2 + (np.arange(nu) + 0.5) / nu * fw
    fv = (1 - fh) / 2 + (np.arange(nv) + 0.5) / nv * fh
    uu, vv = np.meshgrid(fu, fv)
    cells = np.stack([np.stack([PAD + (i + uu.ravel()) * CELL_W, PAD + vv.ravel() * CELL_H], 1)
                      for i in range(N_CELLS)])

    def ring(d):   # closed loop at inset d from the outer edge (centreline of the frame or margin band)
        u, v = np.linspace(d, STRIP_W - d, 60), np.linspace(d, STRIP_H - d, 8)
        return np.concatenate([np.stack([u, np.full_like(u, d)], 1), np.stack([u, np.full_like(u, STRIP_H - d)], 1),
                               np.stack([np.full_like(v, d), v], 1), np.stack([np.full_like(v, STRIP_W - d), v], 1)])
    # short sides of the frame, level with the margin rows: the frame column runs on past the
    # cells there; a cell edge or a grey artefact's edge mistaken for the frame's inner edge does not
    v = np.r_[FRAME + np.linspace(0.75, MARGIN - 0.75, 3), STRIP_H - FRAME - np.linspace(0.75, MARGIN - 0.75, 3)]

    def column(u):
        return np.stack([np.full_like(v, u), v], 1)
    ends = np.stack([column(FRAME / 2), column(STRIP_W - FRAME / 2)])
    beside = np.stack([column(FRAME + MARGIN / 2), column(STRIP_W - FRAME - MARGIN / 2)])   # margin next to them
    return cells, ring(FRAME / 2), ring(FRAME + MARGIN / 2), ends, beside


_CELLS, _FRAME_RING, _MARGIN_RING, _FRAME_ENDS, _BESIDE_ENDS = _model_samples()


def _read_cells(g: np.ndarray, H: np.ndarray) -> BarcodeRead:
    """Sample, normalise and classify the cells of the strip mapped by H (strip units -> px)."""
    corners = _map(H, _MODEL_OUTER).astype(np.float32)
    vals = _sample(g, _map(H, _CELLS))
    m, s = vals.mean(1), vals.std(1)
    white, dark = float(np.median(m[[0, 2, N_CELLS - 1]])), float(np.mean(m[[1, N_CELLS - 2]]))
    contrast, noise = white - dark, float(np.median(s))
    if contrast < max(MIN_CONTRAST, MIN_CONTRAST_SNR * noise):
        return BarcodeRead(None, "low contrast between guard cells")
    lv = (m - dark) / contrast
    frame = (float(np.median(_sample(g, _map(H, _FRAME_RING)))) - dark) / contrast
    margin = (float(np.median(_sample(g, _map(H, _MARGIN_RING)))) - dark) / contrast
    ends = (np.median(_sample(g, _map(H, _FRAME_ENDS)), axis=1) - dark) / contrast   # left, right
    beside = (np.median(_sample(g, _map(H, _BESIDE_ENDS)), axis=1) - dark) / contrast
    ends = ends + np.maximum(beside - margin, 0)     # light a horizontal blur moved into the margin
    if frame < FRAME_MIN_LEVEL or margin > MARGIN_MAX_LEVEL or ends.min() < FRAME_MIN_LEVEL:
        return BarcodeRead(None, "frame/margin levels do not match the guards", levels=lv)
    spread = np.sqrt(np.maximum(s ** 2 - noise ** 2, 0)) / contrast
    state = np.where(lv >= 1 - LEVEL_MARGIN, 1, np.where(lv <= LEVEL_MARGIN, 0, -1))
    state[spread > MAX_CELL_SPREAD] = -1
    amb = tuple(int(i) for i in np.flatnonzero(state < 0))
    start, stop = tuple(state[:len(START_GUARD)].tolist()), tuple(state[-len(STOP_GUARD):].tolist())
    if start == STOP_GUARD[::-1] and stop == START_GUARD[::-1]:
        return BarcodeRead(None, REVERSED, levels=lv, ambiguous=amb)
    if start != START_GUARD or stop != STOP_GUARD:
        return BarcodeRead(None, "guard cells wrong or ambiguous", levels=lv, ambiguous=amb)
    payload, par = state[3:3 + N_BITS].copy(), int(state[3 + N_BITS])
    amb_p = np.flatnonzero(payload < 0)
    if len(amb_p) == 0 and par >= 0:
        if int(payload.sum()) % 2 != par:
            return BarcodeRead(None, "parity fails", corners, lv, amb)
        reason = "ok"
    elif len(amb_p) == 1 and par >= 0:
        payload[amb_p[0]] = (par - int(payload[payload >= 0].sum())) % 2
        reason = "erasure"
    elif len(amb_p) == 1 and par < 0:
        # a blend of counters n and n+1 greys exactly one payload cell (the Gray bit that flips) and
        # the parity; any other payload cell greyed together with the parity is not such a blend
        k = amb_p[0]
        cand = []
        for b in (0, 1):
            payload[k] = b
            cand.append(_counter(payload))
        if (cand[1] - cand[0]) % (1 << N_BITS) not in (1, (1 << N_BITS) - 1):
            return BarcodeRead(None, "ambiguous payload and parity cells are not a blend of consecutive counters",
                               corners, lv, amb)
        return BarcodeRead(cand[int(lv[3 + k] >= 0.5)], "blend", corners, lv, amb)
    else:
        return BarcodeRead(None, f"{len(amb_p)} ambiguous payload cells, parity {'ambiguous' if par < 0 else 'clear'}",
                           corners, lv, amb)
    return BarcodeRead(_counter(payload), reason, corners, lv, amb)


def _counter(payload) -> int:
    """Counter of a sequence of N_BITS Gray-coded payload bits (MSB first)."""
    gcode = 0
    for b in payload:
        gcode = (gcode << 1) | int(b)
    return _ungray(gcode)


def _tells(r: BarcodeRead) -> int:
    """How much a refusal says about the strip (read_barcode reports the most telling one): an upright
    strip that does not read > a reversed strip > anything that need not be a strip."""
    return 2 if r.corners is not None else int(r.reason == REVERSED)


def read_barcode(img: np.ndarray, locate: bool = True) -> BarcodeRead:
    """Find and read the strip in `img` (grey or BGR); locate=False: img is exactly the rendered
    strip (any size, same proportions). Returns a code only when the frame, margin, guards and
    the cell rules above all agree; otherwise None with the reason. Two strips that read different
    codes in the same pass are refused (a second strip only visible at another threshold is not
    looked for). A strip seen mirrored or turned by 180 deg is refused with the reason REVERSED; it does
    not stop an upright strip in the same image from being read."""
    g = (img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    if not locate:
        h, w = g.shape
        return _read_cells(g, np.array([[w / STRIP_W, 0, -0.5], [0, h / STRIP_H, -0.5], [0, 0, 1]]))
    best = None
    for quads in _candidate_passes(g):
        reads = []
        for q in quads:
            H, why = _refine(g, q)
            r = _read_cells(g, H) if H is not None else BarcodeRead(None, why)
            if r.code is not None:
                reads.append(r)
            elif best is None or _tells(r) > _tells(best):
                best = r
        if reads:
            if len({r.code for r in reads}) > 1:
                return BarcodeRead(None, "strips with different codes in one frame")
            return reads[0]
    return best if best is not None else BarcodeRead(None, "no strip found")


def locate_barcode(gray: np.ndarray) -> np.ndarray | None:
    """Outer corners TL, TR, BR, BL (px) of the strip whose frame, margin and guards check out, or None."""
    return read_barcode(gray).corners


def decode_barcode(img: np.ndarray, locate: bool = True) -> int | None:
    """Decode a (possibly warped, blurred, noisy) barcode somewhere in `img`. The strip is located
    by its white frame (locate=False: img is exactly the rendered strip). None if not found,
    guards/parity fail or too many cells are ambiguous. A frame blending two consecutive codes
    decodes to one of them or None (Gray code: consecutive counters differ in one payload bit
    and in the parity). None for a strip seen mirrored or turned by 180 deg, unless artefacts turn
    one cell of its orientation mark dark and the other white: then it can read as another counter
    (see Orientation above). read_barcode gives the reason."""
    return read_barcode(img, locate).code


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


def analyse_rises(t, signal, exposure_s: float | None = None, thresholds=(0.5, 0.3),
                  min_noise: float = 1e-3) -> dict:
    """Start-of-rise times of every rising edge of `signal` (one emitter filmed by one camera).

    Edges are found with hysteresis at `thresholds` = (hi, lo) as FRACTIONS of the signal's own
    low->high range (so dim and bright emitters are treated alike); non-finite samples (t or
    signal) are skipped. Each edge is then fitted with `exposed_ramp` (exposure = `exposure_s`,
    default one frame interval) on its own normalised samples; the onset is the posterior mean of
    the ramp start, with the rise time's prior pooled over the signal's edges (see the section
    comment). Memory and time per edge are bounded (MAX_RISE_SAMPLES, _O_MAX, _R_MAX).
    `min_noise` (fraction of the low->high range) is the least noise SD the fit assumes. The measured
    SD can be far too small: a compressed video repeats a still region exactly, so its noise reads 0
    while its levels are still off by up to about a grey level.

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
    sd = max(sd, min_noise * (high - low))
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
