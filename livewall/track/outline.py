"""OutlineTracker: `BallTracker` that also finds a ball which is partly hidden, or touches something of its colour,
when it is first seen.

`BallTracker` acquires only what is a disc. A ball that an arm cuts, or that lies against an orange poster, from its
first frame on is no disc, and there is no model of it yet. With the size of the ball known from the calibration of the
wall (`wall_radius`) it can still be told: the free part of its edge is an arc of the known radius (`ball_outline`).

- `BallTracker` itself is told one thing of the size on the wall: which first view shows less than the whole ball
  (`_is_part`), so that it does not take the width of that part for the size of the ball.
- Whatever `BallTracker` shows is shown, unchanged. The outline is asked only while it shows nothing and has no live
  track. The ball found so is followed by a second tracker, which is dropped as soon as the first one shows something:
  the first one never learns of it.
- Clearly more than half a circle is enough where something visibly covers all of the rest (no wall is seen there: a
  cut-off sticker has nothing over it). Where the ball merges with a poster, all but a neck must be free (else a corner
  or a bar would do).
- A blob is judged so when it appears, and again each time a tenth more of it is seen than ever before: a ball that
  comes out slowly from behind an arm appears as a sliver, and is the same blob when enough of its edge is free. Never
  if that place looked the same before (the round end of a bar, when an arm covers the rest).
"""
from __future__ import annotations

import cv2
import numpy as np

from livewall.track.ball import BallTracker, Candidate, _LocalBackground, measure_component
from livewall.track.base import Detection

_K3 = np.ones((3, 3), np.uint8)
_CROWD = 30                   # with more ball-coloured things in view (a wooden wall) an outline would take too long
_GROWN = 1.1                  # a blob that has grown so much since its outline was looked for is looked at again
_DIFFERS = 24                 # sum|BGR - colour| from which two colours are not the same surface
_OUTLINE_R = 14.0             # an outline is measured in a picture scaled so that the ball has this radius (px)
_RAYS = 48                    # and in this many directions
_RAY = np.stack([np.cos(np.arange(_RAYS) * 2 * np.pi / _RAYS), np.sin(np.arange(_RAYS) * 2 * np.pi / _RAYS)])


def wall_radius(H_img_from_wall, radius_m: float):
    """The radius (px) that a ball of `radius_m` metres on the wall has in the picture, as a function of its place
    (x, y) there. From the wall calibration alone: it is the wall's scale along the direction in which the wall
    does not come nearer (a ball, unlike the wall, is not foreshortened when the camera looks from the side)."""
    H = np.asarray(H_img_from_wall, float)
    n = np.hypot(H[2, 0], H[2, 1])
    level = np.array([H[2, 1], -H[2, 0]]) / n if n > 0 else np.array([1.0, 0.0])
    k = (np.linalg.inv(H)[2] * radius_m * np.linalg.norm(H[:2, :2] @ level)).tolist()     # 1 / depth, times that
    return lambda xy: max(float(abs(k[0] * xy[0] + k[1] * xy[1] + k[2])), 1.0)


def _outline_kernel() -> np.ndarray:
    """High where a ring just inside the ball's edge is ball coloured and a ring just outside it is not."""
    n = int(_OUTLINE_R) + 3
    d = np.hypot(*np.mgrid[-n:n + 1, -n:n + 1])
    inner, outer = (d <= _OUTLINE_R - 1) & (d >= 0.6 * _OUTLINE_R), (d >= _OUTLINE_R + 1) & (d <= n)
    return inner / inner.sum() - outer / outer.sum()


_OUTLINE_KERNEL = _outline_kernel()


def ball_outline(mask: np.ndarray, clear: np.ndarray):
    """The circle of about the radius `_OUTLINE_R` that the edge of `mask` (uint8, 1 = ball coloured) follows
    furthest: (centre, radius, length of its longest unbroken arc in degrees), or None. An edge counts only
    where the pixels beyond it can be judged (`clear`, uint8)."""
    m = mask.astype(np.float32)
    score = cv2.filter2D(m, -1, _OUTLINE_KERNEL, borderType=cv2.BORDER_CONSTANT)
    c, r = np.array(cv2.minMaxLoc(score, mask)[3], float), _OUTLINE_R
    steps, rays = np.arange(0.6 * r, 1.5 * r, 0.25, np.float32), np.arange(_RAYS)
    for tol in (0.25 * r, 0.13 * r, 0.1 * r):                     # fit a circle to the arc, look again from its centre
        x, y = (c[:, None, None] + _RAY[..., None] * steps).astype(np.float32)
        on = cv2.remap(m, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) >= 0.5
        seen = cv2.remap(clear, x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        out = np.minimum((~on).argmax(1), len(steps) - 1)         # first step beyond the edge
        edge = steps[out] - 0.125
        ok = on[:, 0] & (np.abs(edge - r) <= tol)
        for k in range(5):                                        # and nothing ball coloured for one more pixel
            beyond = np.minimum(out + k, len(steps) - 1)
            ok &= ~on[rays, beyond] & seen[rays, beyond]
        run, whole = rays, ok | np.roll(ok, 1) & np.roll(ok, -1)  # noise may break it at a single ray
        if not whole.all():                                       # the longest run of rays, round the clock
            ends = np.flatnonzero(~whole)
            gap = np.diff(np.r_[ends, ends[0] + _RAYS])
            k = int(gap.argmax())
            run = (ends[k] + 1 + np.arange(gap[k] - 1)) % _RAYS
        if len(run) < _RAYS // 4:
            return None
        on_it = run[ok[run]]
        r, *move = np.linalg.lstsq(np.c_[np.ones(len(on_it)), _RAY[:, on_it].T], edge[on_it], rcond=None)[0]
        c = c + np.clip(move, -0.4 * _OUTLINE_R, 0.4 * _OUTLINE_R)
    return c, float(r), 360.0 * len(run) / _RAYS


def outlined(image, hsv, cmask, proj, lo, hi, b: Candidate, wall_r, near=None):
    """The ball in the blob `b`, known by its outline (`near`: only about that place), as (candidate, box, its pixels
    in the box); None if there is none. `proj`: what we projected, or None; `lo`, `hi`: the ball's colour."""
    at = b.centre if near is None else near
    r = wall_r(at)
    if r < 4.5 or b.area < 1.5 * r * r or b.lit >= 0.5:
        return None
    x0, y0, x1, y1 = box = BallTracker._box(b, r + 4, cmask.shape)
    if near is not None:
        zone = BallTracker._ball_zone(at, 2.5 * r + 4, cmask.shape)
        x0, y0, x1, y1 = box = max(x0, zone[0]), max(y0, zone[1]), min(x1, zone[2]), min(y1, zone[3])
        if x1 - x0 < 2 * r or y1 - y0 < 2 * r:
            return None
    part, on = image[y0:y1, x0:x1], cmask[y0:y1, x0:x1] > 0
    size = (round((x1 - x0) * _OUTLINE_R / r), round((y1 - y0) * _OUTLINE_R / r))
    fine = cv2.cvtColor(cv2.resize(part, size, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2HSV)
    mask = cv2.morphologyEx(cv2.inRange(fine, lo, hi), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    clear = np.ones_like(mask)
    if proj is not None:
        clear = np.uint8(cv2.resize(proj[y0:y1, x0:x1], size, interpolation=cv2.INTER_NEAREST) == 0)
    found = ball_outline(np.uint8(mask > 0) & clear, clear)
    if found is None or not 0.85 <= found[1] / _OUTLINE_R <= 1.2:
        return None
    centre, r, arc = (found[0] + 0.5) * r / _OUTLINE_R - 0.5 + (x0, y0), found[1] * r / _OUTLINE_R, found[2]
    dy, dx = np.mgrid[y0:y1, x0:x1] - centre[::-1, None, None]
    far = np.hypot(dx, dy)
    disc = on & (far <= r + 1)
    if disc.sum() < 0.9 * b.area:                # it touches something of its colour: all but a neck is free
        if arc < 270:
            return None
    else:                                        # something hides a part: all of that part, no wall is seen there
        to_arc = dx * (b.centre[0] - centre[0]) + dy * (b.centre[1] - centre[1]) > 0
        hidden = (far <= r - 1) & (cv2.dilate(np.uint8(on), _K3) == 0)
        wall = (far >= r + 2) & (far <= r + 4) & ~on & to_arc
        if arc < 205 or hidden.sum() < 3 or wall.sum() < 3:
            return None
        other = np.abs(cv2.blur(part, (3, 3))[hidden] - np.median(part[wall], 0)).sum(1) >= _DIFFERS
        if other.mean() < 0.9:
            return None
    c = measure_component(disc.astype(np.uint8), x0, y0, hsv[y0:y1, x0:x1, 1])
    if c is None:
        return None
    c.centre, c.cut = centre, True
    return c, box, disc


class _Around(_LocalBackground):
    """What ball-coloured things look like while the ball is not there."""

    def knows(self, image, g, roi, on) -> bool:
        """Do the pixels `on` (bool mask) of the roi look as they did when this place was learnt?"""
        self._alloc(image.shape)
        x0, y0, x1, y1 = roi
        diff = np.abs(image[y0:y1, x0:x1][on].astype(np.float32) / g - self.B[y0:y1, x0:x1][on]).sum(1)
        return bool(((diff <= self.tau()) & (self.valid[y0:y1, x0:x1][on] > 0)).mean() >= 0.8)


class _HalfSeen(BallTracker):
    """Follows a ball that was found by its outline (`c`), and looks for the outline first in every frame."""

    def __init__(self, first: "OutlineTracker", c: Candidate, t, around: _Around, **kw):
        super().__init__(**kw)
        self.wall_r, self.bg = first.wall_r, around
        around.ref = first.bg.ref.copy()            # the brightness that `around` was learnt at
        self.frame_size, self.prev_cands, self.prev_all = first.frame_size, first.prev_cands, first.prev_all
        self.r = self.r0 = self.wall_r(c.centre)
        self._accept(t, c)

    def _associate(self, image, hsv, cmask, g, pred, dt, cands, big, D, t=None):
        p = pred[0][:2]
        near = [found[0] for b in cands + big if (found := outlined(image, hsv, cmask, self._proj, self.lo, self.hi, b,
                                                                    self.wall_r, p)) is not None]
        near = [c for c in near if c.sat >= self.sat_learned_frac * self.sat_ball]
        if near:                       # the ball itself, not the part of it that differs from what it touches
            return min(near, key=lambda c: np.linalg.norm(c.centre - p))
        return super()._associate(image, hsv, cmask, g, pred, dt, cands, big, D, t)


class OutlineTracker(BallTracker):
    """wall_radius_px: the radius of a ball on the wall, a number or a function of the place in the picture
    (`wall_radius`: a camera beside the projector sees the near end of the wall up to 1.6 times larger than the
    middle). The other arguments are those of `BallTracker`."""

    def __init__(self, wall_radius_px, **kw):
        self.wall_r = wall_radius_px if callable(wall_radius_px) else lambda xy: wall_radius_px
        self._kw = kw
        super().__init__(**kw)

    def reset(self):
        super().reset()
        self.half = None               # the `_HalfSeen` that follows a ball found by its outline
        self.around = _Around()
        self._view = None              # what `BallTracker` saw in this frame

    def _is_part(self, c):
        """Clearly smaller than a ball on the wall. A ball can be in front of the wall (larger) but not behind it, so
        only a part of it is seen, and the width says nothing about its size."""
        return c.width / 2 < 0.75 * self.wall_r(c.centre)

    def _candidates(self, image, proj_mask, g, patch=None):
        seen = super()._candidates(image, proj_mask, g, patch)
        self._view = (image, g, *seen)
        return seen

    def update(self, image, t, proj_mask=None):
        self._view = None
        found = super().update(image, t, proj_mask)
        if self._view is None:         # the frame was not looked at
            return found
        image, g, _, cmask, cands, big = self._view
        if len(cands) + len(big) > _CROWD:
            self.half = None
            return found
        ball, r = None, None
        if found is not None or self.locked and self.misses < self.max_coast:
            self.half, ball, r = None, self.kf.x[:2], self.r
        elif self.half is not None:
            found = self.half.update(image, t, proj_mask)
            if self.half.locked:
                return found
            if t - self.half.model_last[3] > self.cut_keep_s:         # it would not know the ball again
                self.half = None
        if ball is None:
            c = self._first_sight(t)
            if c is not None:
                self.half = _HalfSeen(self, c, t, self.around, **self._kw)
                found, ball, r = Detection(c.centre.copy(), conf=1.0), c.centre, self.half.r
        exclude = [] if ball is None else [self._ball_zone(ball, 2 * r + 4, cmask.shape)]
        for b in big + [c for c in cands if c.elong > 1.4 and c.born < t]:       # a ball's streak does not stay
            self.around.update(image, g, self._box(b, 2 * self.wall_r(b.centre) + 4, cmask.shape), exclude)
        return found

    def _first_sight(self, t):
        """The ball in a blob that has just appeared or grown, known by its outline, or None. A fist in a sleeve has such an
        outline too, but is paler, also in warm light. So the ball must be as saturated as the one that was here
        before it, and clearly more than `BallTracker` asks of a whole disc."""
        image, g, hsv, cmask, cands, big = self._view
        kept = [m.model_last[1::2] for m in (self, self.half) if m is not None and m.model_last is not None]
        if self.sat_ball is not None:
            kept.append((self.sat_ball, self.t_meas))
        seen_before = [v for v, seen in kept if t - seen <= self.cut_keep_s]
        sat = max(self.sat_prior / self.sat_learned_frac, self.sat_learned_frac * max(seen_before, default=0))
        for b in cands + big:
            if b.born != t and not 0 < _GROWN * b.asked <= b.area:       # noise makes no blob grow again and again
                continue
            b.asked = b.area
            found = outlined(image, hsv, cmask, self._proj, self.lo, self.hi, b, self.wall_r)
            if found is not None and found[0].sat >= sat and not self.around.knows(image, g, *found[1:]):
                return found[0]
        return None
