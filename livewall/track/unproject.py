"""See the real ball under our own projected light: what the projection cannot explain.

The projector draws ball-coloured graphics (the trail of the positions the wall showed, a virtual
ball) on the wall the camera watches (docs/SPEC.md §4.3). The system knows WHERE it projected
(`proj_mask`, in camera pixels), not how that light looks to the camera. Blanking the mask hides the
ball whenever it is under our own trail, which is exactly where a slow ball is (start of a free fall,
turning points of a pendulum, top of a throw): the trail is drawn on positions shown a few frames ago.

**Model** (learnt from the stream). Gain-normalised, per colour channel c, a pixel under the full
projected light is an affine function of what is there without the projection:

    y_c = q_c * X_c + P_c

Alpha compositing (`(1 - a) X + a L`) and a real projector adding light to a matte wall
(`X (1 + E_proj / E_ambient)`) are both of this form. A clean view of the wall, B, is remembered
wherever nothing is projected and the ball is not; the model is fitted on mask pixels whose B is
known, away from the ball. Light varies across the mask: its rim gets less (anti-aliasing, a mask
drawn wider than the light, camera shake), so a pixel there lies between B and the full-light
appearance. The light per depth level (distance to the mask edge) is measured from the same samples:
the fit uses the levels that carry the full light, and an outer band measured to carry none is
returned to the caller as plain camera pixels.

**Residual test.** Where the wall is known, a pixel under any amount of our light lies between B
(no light) and the full-light prediction `q * B + P`, widened by the fit's noise and by the
uncertainty of its prediction at that wall colour. Where the fit extrapolates (a wall colour it has
not seen), physics bounds it: in every channel a wall darker than the sampled one looks no brighter
under our light than the sampled one does, and a brighter one no darker. A pixel inside that range is
our projection over the wall. The real ball adds a residual pointing from the wall towards the ball's
own colour (learnt by the tracker from clean views); the test is one-sided along that direction, on
3x3 means (the ball is far larger than a pixel, pixel noise is not), against the noise of the fit.
A saturated channel carries no evidence; where nothing bounds the appearance, nothing is claimed
(rule 7). The slope q itself is often poorly determined (the projection may only have crossed a
uniform patch of wall), so the scene is never reconstructed by inverting q.

Where the clean wall was never seen (where the ball sat before it was tracked), B is filled in from
the wall seen around it, and the spread of that wall is carried as the uncertainty of the fill (a
coherent error, which a window mean does not average out). The test is evaluated only where the
caller asks (the tracker's gate around its prediction): a ball recovered from under our light is
believed only as the continuation of a track, never as a fresh detection.

System code: sees only camera images and the projector mask (never the referee).
"""
from __future__ import annotations

import cv2
import numpy as np


def depth_levels_roi(mask: np.ndarray, max_level: int):
    """(levels, x0, y0) over the bounding box of the mask (None if the mask is empty): 0 outside the
    mask, else the Euclidean distance in pixels (rounded up) to the nearest pixel outside it, capped
    at max_level. The image border does not count as the mask edge (what lies beyond it is not known
    to be dark)."""
    x, y, w, h = cv2.boundingRect(mask)
    if w == 0 or h == 0:
        return None
    x0, y0 = max(x - 1, 0), max(y - 1, 0)
    x1, y1 = min(x + w + 1, mask.shape[1]), min(y + h + 1, mask.shape[0])
    roi = (mask[y0:y1, x0:x1] > 0).astype(np.uint8)
    pad = cv2.copyMakeBorder(roi, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    d = cv2.distanceTransform(pad, cv2.DIST_L2, 3)[1:-1, 1:-1]
    lev = np.minimum(np.ceil(d), max_level).astype(np.uint8)
    lev[roi == 0] = 0
    return lev, x0, y0


def depth_levels(mask: np.ndarray, max_level: int) -> np.ndarray:
    """`depth_levels_roi` as a full-size image."""
    out = np.zeros(mask.shape, np.uint8)
    r = depth_levels_roi(mask, max_level)
    if r is not None:
        lev, x0, y0 = r
        out[y0:y0 + lev.shape[0], x0:x0 + lev.shape[1]] = lev
    return out


def robust_line(x: np.ndarray, y: np.ndarray, iters: int = 4, rng=None, groups=None, start=None):
    """Fit y = q x + p robustly (Theil-Sen start, or `start` = (q, p), then Tukey-biweight IRLS).

    Returns (q, p, s, xm, sxx, n): s = robust SD of the residuals, the mean and spread (sum of
    squared deviations) of the inliers' x, and their effective count, for the prediction uncertainty
    `s * sqrt(1/n + (x - xm)^2 / sxx)`. `groups` (one id per sample, e.g. the pixel it came from):
    repeated samples of one group are not independent, so n counts distinct groups and sxx is
    scaled by the same factor."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    n = len(x)
    if start is None:
        rng = np.random.default_rng(0) if rng is None else rng
        i, j = rng.integers(0, n, 600), rng.integers(0, n, 600)
        dx = x[i] - x[j]
        ok = np.abs(dx) > 1e-6 + 1e-3 * float(np.ptp(x))
        q = float(np.median((y[i] - y[j])[ok] / dx[ok])) if ok.sum() >= 5 else 0.0
        p = float(np.median(y - q * x))
    else:
        q, p = start
    s, w = 1.0, np.ones(n)
    for _ in range(iters):
        r = y - (q * x + p)
        s = max(1.4826 * float(np.median(np.abs(r))), 0.5)
        u = r / (4.685 * s)
        w = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0.0)
        sw = w.sum()
        if sw < 3:
            break
        mx, my = (w * x).sum() / sw, (w * y).sum() / sw
        vx = (w * (x - mx) ** 2).sum()
        if vx > 1e-9:
            q = float((w * (x - mx) * (y - my)).sum() / vx)
        p = float(my - q * mx)
    inl = w > 0
    if not inl.any():
        inl = np.ones(n, bool)
    xm = float(x[inl].mean())
    sxx = float(((x[inl] - xm) ** 2).sum())
    m = int(inl.sum())
    n_eff = m if groups is None else len(np.unique(np.asarray(groups)[inl]))
    return q, p, s, xm, sxx * n_eff / m, n_eff


class ProjectionModel:
    """How our own projected light changes the wall's appearance, and what it cannot explain.

    step: grid spacing (px) of the samples taken for the fit.
    max_level: depth levels (px from the mask edge) told apart; deeper pixels share the last level.
    buf: samples kept (the most recent; the projector's light is constant over a session).
    min_fit: samples at full-light levels needed before the model is used.
    min_per_level: samples a depth level needs before its light is measured.
    z: one-sided significance (in SDs) of a residual towards the ball's colour.
    dark_frac: an outer depth level is read as it is only if fewer of its samples than this received
        any light (1 in 200: what stale memory and noise give on a level that gets none).
    clip: camera value above which a channel is saturated and carries no evidence (8-bit sensor).
    """

    def __init__(self, step: int = 2, max_level: int = 6, buf: int = 3000, min_fit: int = 24,
                 min_per_level: int = 12, z: float = 4.0, dark_frac: float = 0.005, clip: float = 250.0):
        self.step, self.max_level, self.buf = step, max_level, buf
        self.min_fit, self.min_per_level, self.z = min_fit, min_per_level, z
        self.dark_frac, self.clip = dark_frac, clip
        self.reset()

    def reset(self):
        self.B = None                 # uint8 HxWx3: the wall seen without projection (gain-normalised)
        self.valid = None             # uint8 HxW, 255 where B was seen
        self.lev = np.zeros(0, np.uint8)
        self.pix = np.zeros(0, np.int64)     # which pixel each sample came from
        self.xb = np.zeros((0, 3), np.float32)
        self.yb = np.zeros((0, 3), np.float32)
        self.fit = None               # per channel (q, p, s, xm, sxx, n)
        self.full_levels: set[int] = set()   # depth levels carrying the full projected light
        self.dark_levels: set[int] = set()   # outer levels measured to carry no light at all
        self.noise = None             # running median of sum|change| of a clean wall pixel per frame
        self._rng = np.random.default_rng(1)
        self._lv_key = None
        self._lv = None
        self._fresh = 0               # samples added since the last fit

    @property
    def ready(self) -> bool:
        return self.fit is not None

    def _levels(self, mask):
        if self._lv_key is not mask:
            self._lv, self._lv_key = depth_levels_roi(mask, self.max_level), mask
        return self._lv

    def levels_in(self, mask, box) -> np.ndarray:
        """Depth levels of the mask inside box (x0, y0, x1, y1)."""
        x0, y0, x1, y1 = box
        out = np.zeros((y1 - y0, x1 - x0), np.uint8)
        r = self._levels(mask)
        if r is None:
            return out
        lev, lx, ly = r
        a0, b0 = max(x0, lx), max(y0, ly)
        a1, b1 = min(x1, lx + lev.shape[1]), min(y1, ly + lev.shape[0])
        if a1 > a0 and b1 > b0:
            out[b0 - y0:b1 - y0, a0 - x0:a1 - x0] = lev[b0 - ly:b1 - ly, a0 - lx:a1 - lx]
        return out

    # ------------------------------------------------------------------ learning
    def observe(self, image: np.ndarray, g: float, proj_mask: np.ndarray | None, exclude=()):
        """Learn from one frame. `exclude`: boxes (x0, y0, x1, y1) where the ball is or may be."""
        norm = cv2.convertScaleAbs(image, alpha=1.0 / g)
        h, w = norm.shape[:2]
        if self.B is None or self.B.shape != norm.shape:
            self.B = norm.copy()
            self.valid = np.zeros((h, w), np.uint8)
        if proj_mask is None:
            keep = np.full((h, w), 255, np.uint8)
        else:
            keep = cv2.compare(proj_mask, 0, cv2.CMP_EQ)
        boxes = [(max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)) for (x0, y0, x1, y1) in exclude]
        if proj_mask is not None and self._levels(proj_mask) is not None:
            self._sample(image, g, proj_mask, boxes)
        for (x0, y0, x1, y1) in boxes:
            if x1 > x0 and y1 > y0:
                keep[y0:y1, x0:x1] = 0
        k, v = keep[::8, ::8] > 0, self.valid[::8, ::8] > 0
        old = k & v
        if old.any():
            d = np.abs(norm[::8, ::8][old].astype(np.int16) - self.B[::8, ::8][old]).sum(1)
            med = float(np.median(d))
            self.noise = med if self.noise is None else 0.9 * self.noise + 0.1 * med
        cv2.copyTo(norm, keep, self.B)
        cv2.bitwise_or(self.valid, keep, dst=self.valid)

    def _sample(self, image, g, proj_mask, boxes):
        """Samples (depth level, remembered wall, observed) on a grid of the mask, away from the ball."""
        lev, lx, ly = self._levels(proj_mask)
        s = self.step
        ox, oy = (-lx) % s, (-ly) % s          # keep the grid aligned with the image
        sub = lev[oy::s, ox::s]
        sel = sub > 0
        if not sel.any():
            return
        gy, gx = np.nonzero(sel)
        gy, gx = gy * s + oy + ly, gx * s + ox + lx
        ok = self.valid[gy, gx] > 0
        for (x0, y0, x1, y1) in boxes:
            ok &= ~((gx >= x0) & (gx < x1) & (gy >= y0) & (gy < y1))
        if not ok.any():
            return
        gy, gx = gy[ok], gx[ok]
        self._add(sub[sel][ok], gy * image.shape[1] + gx, self.B[gy, gx],
                  image[gy, gx].astype(np.float32) / g)
        self._fresh += int(ok.sum())
        if not self.ready or self._fresh >= self.buf // 10:   # the light is constant: refit now and then
            self._refit()

    def _add(self, lev, pix, xb, yb):
        self.lev = np.concatenate([self.lev, lev.astype(np.uint8)])[-self.buf:]
        self.pix = np.concatenate([self.pix, pix.astype(np.int64)])[-self.buf:]
        self.xb = np.concatenate([self.xb, xb.astype(np.float32)])[-self.buf:]
        self.yb = np.concatenate([self.yb, yb.astype(np.float32)])[-self.buf:]

    def _refit(self):
        """Light per depth level, then the affine model on the levels that carry the full light
        (warm-started from the previous fit: the projector's light does not change)."""
        if self.noise is None:
            return
        added = np.abs(self.yb - self.xb).sum(1)
        tau = 3.0 * self.noise          # more than a clean wall pixel changes between frames
        stats = {}
        for L in range(1, self.max_level + 1):
            a = added[self.lev == L]
            if len(a) >= self.min_per_level:
                stats[L] = (float(np.median(a)), float(np.mean(a > tau)))
        if not stats:
            return
        plateau = max(m for m, _ in stats.values())
        if plateau <= tau:
            return                     # no visible projected light yet: nothing to explain
        full = {L for L, (m, _) in stats.items() if m >= 0.75 * plateau}
        # an outer band is dark only if (nearly) none of its samples received light, and so is every
        # level outside it; otherwise it is treated as lit (never read as it is)
        dark = set()
        for L in range(1, self.max_level + 1):
            if L in stats and stats[L][1] < self.dark_frac:
                dark.add(L)
            else:
                break
        sel = np.isin(self.lev, sorted(full))
        if sel.sum() < self.min_fit:
            return
        x, y, pix = self.xb[sel], self.yb[sel], self.pix[sel]
        self._fresh = 0
        warm = self.fit
        self.fit = [robust_line(x[:, c], y[:, c], rng=self._rng, groups=pix,
                                iters=4 if warm is None else 2,
                                start=None if warm is None else warm[c][:2]) for c in range(3)]
        self.full_levels, self.dark_levels = full, dark

    # ------------------------------------------------------------------ explanation
    def _wall(self, ys, xs, fill_sigma):
        """Clean wall at the given pixels, and its uncertainty (SD per channel). Where it was never
        seen (the ball sat there before it was tracked, or the tracker kept the ball's zone out of the
        memory), it is filled in from the wall seen around it (normalised Gaussian convolution,
        widened until it reaches a seen pixel), with the SD of that seen wall as its uncertainty; NaN
        where nothing was seen at all."""
        Bh = self.B[ys, xs].astype(np.float32)
        sd = np.zeros_like(Bh)
        miss = self.valid[ys, xs] == 0
        sig = float(fill_sigma)
        for _ in range(4):
            if not miss.any():
                break
            my, mx = ys[miss], xs[miss]
            pad = int(3 * sig) + 1
            y0, y1 = max(int(my.min()) - pad, 0), min(int(my.max()) + pad + 1, self.B.shape[0])
            x0, x1 = max(int(mx.min()) - pad, 0), min(int(mx.max()) + pad + 1, self.B.shape[1])
            v = (self.valid[y0:y1, x0:x1] > 0).astype(np.float32)
            b = self.B[y0:y1, x0:x1].astype(np.float32) * v[..., None]
            num = cv2.GaussianBlur(b, (0, 0), sig)[my - y0, mx - x0]
            num2 = cv2.GaussianBlur(b * b, (0, 0), sig)[my - y0, mx - x0]
            den = cv2.GaussianBlur(v, (0, 0), sig)[my - y0, mx - x0]
            got = den > 0.05
            idx = np.flatnonzero(miss)[got]
            mean = num[got] / den[got][:, None]
            Bh[idx] = mean
            sd[idx] = np.sqrt(np.maximum(num2[got] / den[got][:, None] - mean * mean, 0.0))
            miss[idx] = False
            sig *= 2.0
        Bh[miss] = np.nan
        return Bh, sd

    def ball_residual(self, image: np.ndarray, g: float, proj_mask: np.ndarray, ball_bgr, box=None,
                      fill_sigma: float = 8.0, looks_like_ball=None):
        """(ball, plain): uint8 masks over `box` (x0, y0, x1, y1; default the whole image). `ball` = mask
        pixels our projection cannot explain and whose residual points towards the ball's colour
        `ball_bgr` (gain-normalised BGR); `plain` = mask pixels measured to receive no projected light
        (the caller may read them as they are). `looks_like_ball(bgr Nx3 uint8) -> bool N`: where the
        remembered wall itself looks like the ball (a same-coloured poster, or the ball remembered where
        it rested), "towards the ball's colour" means nothing, so nothing is claimed there.
        None while the model is not ready."""
        if not self.ready:
            return None
        if box is None:
            box = (0, 0, image.shape[1], image.shape[0])
        x0, y0, x1, y1 = box
        lev = self.levels_in(proj_mask, box)
        ball = np.zeros(lev.shape, np.uint8)
        plain = np.zeros(lev.shape, np.uint8)
        if self.dark_levels:
            dk = np.isin(lev, sorted(self.dark_levels))
            plain[dk] = 1
            lev[dk] = 0
        ry, rx = np.nonzero(lev)
        if not len(ry):
            return ball, plain
        ys, xs = ry + y0, rx + x0
        y = image[ys, xs].astype(np.float32) / g
        Bh, Bsd = self._wall(ys, xs, fill_sigma)
        known = ~np.isnan(Bh).any(1)
        if looks_like_ball is not None and known.any():
            known[known] = ~np.asarray(looks_like_ball(np.clip(Bh[known] * g, 0, 255).astype(np.uint8)), bool)
        ry, rx, y, Bh, Bsd = ry[known], rx[known], y[known], Bh[known], Bsd[known]
        q, p, s, xm, sxx, n = (np.array([f[k] for f in self.fit], np.float32) for k in range(6))
        sxx, n = np.maximum(sxx, 1e-6), np.maximum(n, 1.0)
        z = self.z
        # full light over this wall: the fit's prediction band ...
        full = q * Bh + p
        half = z * s * np.sqrt(1.0 / n + (Bh - xm) ** 2 / sxx) + z * np.abs(q) * Bsd
        lo, hi = full - half, full + half
        # ... and physics: in every channel a brighter wall looks brighter under our light (alpha blend
        # and added light alike), so a wall darker than the sampled one cannot look brighter than our
        # light over the sampled wall does, whatever the slope (and vice versa)
        y_ref = q * xm + p
        m0 = z * s / np.sqrt(n)
        mono_hi = np.where(Bh + z * Bsd <= xm, y_ref + m0, np.inf)
        mono_lo = np.where(Bh - z * Bsd >= xm, y_ref - m0, -np.inf)
        lo2, hi2 = np.maximum(lo, mono_lo), np.minimum(hi, mono_hi)
        empty = lo2 > hi2                      # the fitted slope contradicts physics there: trust physics
        lo = np.where(empty, mono_lo, lo2)
        hi = np.where(empty, mono_hi, hi2)
        # part of a pixel may get less than the full light (anti-aliased rim, misalignment): anything
        # between no light and the full light is explained
        lo, hi = np.minimum(lo, Bh - z * Bsd), np.maximum(hi, Bh + z * Bsd)
        # an open side (physics bounds only one side) is the range a pixel can show at all, so that one
        # such pixel loosens the 3x3 mean below instead of making it infinite
        lo, hi = np.maximum(lo, 0.0), np.minimum(hi, 255.0 / g)
        # a saturated channel (observed, or where our full light saturates it) is not linear in the
        # light any more: it carries no evidence either way
        lin = ((y * g < self.clip) & (full * g < self.clip)).astype(np.float32)
        u = np.asarray(ball_bgr, np.float32)[None, :] - Bh
        # the ball is far larger than a pixel: decide on 3x3 means (pixel noise averages out; a mean of
        # explained pixels stays inside the mean of their intervals, so averaging adds no bias)
        shape = lev.shape

        def wsum(v):                           # 3x3 sums over the tested pixels
            m = np.zeros(shape + v.shape[1:], np.float32)
            m[ry, rx] = v
            return cv2.boxFilter(m, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)[ry, rx]
        C = wsum(np.ones(len(ry), np.float32))
        C3 = C[:, None]
        Ym, LOm, HIm, Um = wsum(y) / C3, wsum(lo) / C3, wsum(hi) / C3, wsum(u) / C3
        ok = (wsum(lin) >= C3 - 0.5).astype(np.float32)       # channel linear in the whole window
        r = (Ym - np.clip(Ym, LOm, HIm)) * ok
        Um = Um * ok
        Um /= np.maximum(np.linalg.norm(Um, axis=1, keepdims=True), 1e-6)
        noise = np.sqrt((Um * Um * (s * s)[None, :]).sum(1)) / np.sqrt(C)
        hit = (ok.sum(1) > 0) & ((r * Um).sum(1) >= z * noise)
        ball[ry[hit], rx[hit]] = 1
        return ball, plain
