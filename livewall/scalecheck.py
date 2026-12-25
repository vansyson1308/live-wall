"""`python -m livewall scale-check --calib room.json`: are the metres of a calibration right? Agent-owned.
It gives one of the three rooms of AC-6.6, which counts the worse of the two directions (D-023).

A4 sheets hang flat on the wall, some lying, some upright, one near each tape mark and none over it. The user clicks
their corners in one camera picture (or gives them with --sheets-px, and a still with --image). Exit codes as in
hardware.py; 0 means measured, whatever the result. --out FILE, or --run with a visit, keeps the numbers (no picture);
the last line of the output is for reports/HW_<date>.md.

First the operator is asked: are the four crosses, drawn where the marks were clicked, on the marks? After a webcam was
turned by a degree, or a table was pushed 20 cm along the wall, every sheet still has its right size, and the positions
are wrong by 8 or 20 cm (simulated). Only somebody who looks can tell: the place of a tape mark in the picture is known
to nobody else. n ends the check, NOT OK. y is what the operator said and no measurement. Without clicks there is no
window and no question: then it is not known, and that is said and kept, never a yes.

What comes from where. The size of the paper is the only length used (ISO 216, through scale.estimate_scale). Of the
calibration only its mapping from the picture to wall metres is used, and that is what is being checked: the corners
go through it, and a sheet must come out as 297 x 210 mm. So the scale by the sheets does not know the metres of the
four tape marks. It does use the shape of the perspective, which undoes the slant of the camera.

A wrong mapping of the marks does not make everything too large by one factor. A rectangle that is 2.94 m wide and not
3 m stretches only left to right (2 %, and 1 % on average); one mark 5 cm off is up to 3 % too long on one side of the
wall, 3 % too short on the other and 0 on average. So there are three scales (all edges, left to right, up and down),
and a test that all sides and right angles of all sheets fit one scale. OK needs all of it, and a sheet near every
mark (NEAR).

Corners. A click is off by a pixel or two (CLICK_SD_PX). With 1280 px across 4 m of wall that gives +-2.8 % (95 %) for
one sheet and +-1.5 % for four: hardly enough to judge 2 %. So the four edges of the paper are looked for near the
clicked sides (find_edges) and crossed: +-1.3 % and +-0.8 %, most of it the 1 % that scale.py allows for a wall that
is not a perfect plane in a perfect lens. Only the middle part of an edge is used: tape and a bent corner do not
matter. An edge can move by EDGE_REACH_PX at most, and if one of the four is weak, broken or has a rival (print, a
line on the wall, another sheet), the clicks of that sheet stay as they are. Two opposite sides must match, whatever
the calibration says: what is left between them gives the real noise, and the intervals follow it if it is larger than
assumed.

What the interval does not contain: errors that all sheets have in common. Tape or a clear sleeve along all edges
makes every sheet look larger, a lens that bends straight lines stretches the outer part of the picture, and
overexposed paper grows into the wall on all four sides. The last one is seen in the picture and refused
(overexposed); the clicks would not help, because the eye sees the same edge. The others are for the user to avoid
(SHEETS in __main__.py). The thin shadow that a sheet throws on the wall is worth 0.2 to 0.5 %.
"""
from __future__ import annotations

import math
import textwrap
import time
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np
from scipy import stats

from livewall import app, evidence, hardware
from livewall.hardware import LAPTOP, MARKS, PROJECTOR, Refused
from livewall.projector import PROJ_H, PROJ_W
from livewall.scale import FIX_HINT, estimate_scale, load_catalogue

A4_M = 0.297, 0.210
LIMIT = 0.02                 # AC-6.6, for the worse direction (D-023)
CLICK_SD_PX = 1.25           # a click on a corner, across and down, in px of the window: mostly 1-2 px off
EDGE_SD_PX = 0.3             # a corner where two found edges cross, camera px ...
CLEAR_EDGE = 10.0            # ... if the paper is this many grey levels brighter 1 px inside than 1 px outside. In a
                             # fainter one noise and a thin shadow count for more: the SD grows by the same factor
EDGE_REACH_PX = 4            # an edge is looked for this far on both sides of the clicked one, px of the window
EDGE_PART = 0.12, 0.88       # the part of an edge that is used
MIN_EDGE = 3.0               # with less there is no edge, and no paper
MIN_SIDE_PX = 25             # short side of a sheet
WHITE = 235                  # brighter paper, in any colour, is refused as overexposed. A camera that compresses bright
                             # tones shows it too large before it is all white: 0.5 % at 235, 0.9 % at 245
BORDER_PX = 2                # a corner nearer to the border of the picture may be cut off
SLIP = 3.7                   # opposite sides differ by this many SD: 1 in 1000 by chance
MAX_TILT = 0.35              # a sheet turned by more than 20 degrees says little about left to right
SHAPE_TOL = 0.04             # a sheet this far from 297 : 210 is not A4, or not flat. US Letter: 9 %
NEAR = 1 / 3                 # near a mark: the centre of the sheet at most this share of the rectangle's sides away
UNEVEN_P = 0.01              # chance of each of the three reasons in _uneven when nothing is wrong ...
MARK_SD = 0.004              # ... but a mark clicked a pixel or two off: that far from one scale is no reason
SETTLE_FRAMES = 60           # the camera's exposure settles ...
AVERAGE = 15                 # ... and the picture is the mean of the last of them: less noise, faint edges are found
TEXT_PX = 122                # a strip for the text below the picture: a sheet may hang in every corner of it
CLOSE = 4                    # the marks are shown this many times as large for the question about the crosses
GROUPS = "all edges", "left to right", "up and down"
MEASURE = ("measure the four sides and both diagonals of the marks' rectangle with the tape (the diagonals must be "
           "equal, or a mark must move)")
NOT_THE_SAME = "the scale is not the same everywhere on the wall, compare the sheets above: one mark may be wrong"
LIGHT = "put more light on the sheets, so that their edges are found, with nothing printed near them"
CROSSES_OFF = ("the crosses are not on the marks: since the calibration the webcam moved, perhaps with its table, or a "
               "mark did, or a mark was not clicked exactly")
HANG = "hang 4 or more sheets flat on the wall, one near each mark, half of them lying and half upright"


@dataclass(frozen=True)
class Sheet:
    """One sheet. px: its corners in the camera picture, in order; from the first to the second is a long side."""
    px: np.ndarray
    found: bool              # px are crossings of found edges, not clicks
    sd_px: float             # how exact they are
    at: np.ndarray           # centre, m
    size: np.ndarray         # (long, short) in the calibration's metres
    size_px: np.ndarray      # the same in camera px
    lying: bool
    skew: float              # cosine of the angle between the long and the short sides
    loop_px: float           # by how much opposite sides differ


def in_order(px) -> np.ndarray:
    """Four clicks in the order round the sheet, wherever they started and in whatever order."""
    px = np.asarray(px, float)
    d = px - px.mean(0)
    return px[np.argsort(np.arctan2(d[:, 1], d[:, 0]))]


def find_edges(grey, px, reach: float):
    """(corners, SD in px): the crossings of the four edges of the paper; None if one of them is not clearly there. For
    each side all straight lines within `reach` px of its two ends are tried; the best has the largest mean step from
    the darker wall to the white paper. A step the other way near it is print on the paper or a line on the wall."""
    grey, lines, weakest = grey.astype(np.float32), [], np.inf
    for a, b in zip(px, np.roll(px, -1, 0)):
        length = np.linalg.norm(b - a)
        d = (b - a) / length
        n = np.array([-d[1], d[0]])
        s = np.arange(EDGE_PART[0] * length, EDGE_PART[1] * length)
        off = np.arange(-reach - 1, reach + 1.01, 0.25)
        at = (a + s[:, None, None] * d + off[None, :, None] * n).astype(np.float32)
        v = cv2.remap(grey, at, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        step = v[:, 8:] - v[:, :-8]                           # from 1 px outside to 1 px inside
        off, m = off[4:-4], step.shape[1]
        p, q = np.mgrid[:m, :m]                               # the line's offset at a and at b
        k = np.rint(p[..., None] + (q - p)[..., None] * s / length).astype(int)
        mean = step[np.arange(len(s)), k].mean(-1)
        best = np.unravel_index(np.argmax(mean), mean.shape)
        top = mean[best]
        rival = np.abs(p + q - sum(best)) * 0.125 >= 2.5      # another line, 2.5 px or more away on average
        if (top < MIN_EDGE or max(mean[rival].max(initial=0), -mean.min()) > top / 2 or min(best) < 2
                or max(best) > m - 3 or (step[np.arange(len(s)), k[best]] > top / 4).mean() < 0.8):
            return None
        weakest = min(weakest, top)
        w = np.maximum(mean - 0.9 * top, 0)
        o = [float((w * off[i]).sum() / w.sum()) for i in (p, q)]
        lines.append(np.cross([*(a + o[0] * n), 1], [*(b + o[1] * n), 1]))
    x = np.array([np.cross(before, line) for before, line in zip(np.roll(lines, 1, 0), lines)])
    return x[:, :2] / x[:, 2:], EDGE_SD_PX * max(1.0, CLEAR_EDGE / weakest)


def along_sides(img, px, size: float) -> np.ndarray:
    """Brightness along the four sides (columns) of the clicked corners, drawn `size` times as large."""
    a = px.mean(0) + size * (px - px.mean(0))
    at = a + np.linspace(0.1, 0.9, 33)[:, None, None] * (np.roll(a, -1, 0) - a)
    u, v = np.clip(at, 0, np.array(img.shape[::-1]) - 1).astype(int).transpose(2, 0, 1)
    return img[v, u]


def overexposed(picture, px) -> bool:
    """Is the paper white without detail along one of its sides, in any colour? Its blurred edge then lies further out
    than the paper ends, for the eye too: up to 5 % too large, and opposite sides still match."""
    brightest = picture if picture.ndim == 2 else picture.max(2)
    return bool(np.median(along_sides(brightest, px, 0.8), axis=0).max() >= WHITE)


def read_sheet(picture, px, wall, zoom: float = 1.0, others=()) -> Sheet:
    """One sheet from its four clicks in the picture (BGR or grey), or Refused with the reason. zoom: camera px in one
    px of the window."""
    grey = picture if picture.ndim == 2 else cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    px, size = in_order(px), np.array(grey.shape[::-1])
    after = np.roll(px, -1, 0) - px
    if np.linalg.norm(px[:, None] - px[None], axis=-1)[np.triu_indices(4, 1)].min() < MIN_SIDE_PX / 2:
        raise Refused("two clicks on the same corner")
    turn = after[:, 0] * np.roll(after[:, 1], -1) - after[:, 1] * np.roll(after[:, 0], -1)
    if not turn.min() > 0:                                    # also for nan
        raise Refused("these four points are not the corners of a sheet")
    if (px < BORDER_PX).any() or (px > size - 1 - BORDER_PX).any():
        raise Refused("a corner is at the edge of the camera picture: the sheet must be in it completely")
    if overexposed(picture, px):
        raise Refused("the paper is overexposed, its edges look too far out. Take a new picture with less light on it "
                      "(cover the projector's lens and light the whole room), or with a shorter exposure of the camera")
    edges = find_edges(grey, px, EDGE_REACH_PX * zoom)
    if edges is None and along_sides(grey, px, 0.8).mean() - along_sides(grey, px, 1.3).mean() < MIN_EDGE:
        raise Refused("no white paper here: the picture is not brighter between these corners than around them. If "
                      "there is a sheet, give it more light or another place on the wall")
    corners, sd = edges or (px, CLICK_SD_PX * zoom)
    q = wall.to_world(corners)
    side, side_px = np.roll(q, -1, 0) - q, np.linalg.norm(np.roll(corners, -1, 0) - corners, axis=1)
    length = np.linalg.norm(side, axis=1)
    if length[0] + length[2] < length[1] + length[3]:         # start with a long side
        corners, q, side, side_px, length = (np.roll(v, -1, 0) for v in (corners, q, side, side_px, length))
    loop_px = np.linalg.norm(q[0] - q[1] + q[2] - q[3]) * side_px.sum() / length.sum()
    if loop_px > SLIP * 2 * sd:
        raise Refused("opposite sides differ: one corner was not hit, the sheet is not flat, or a line next to it was "
                      "taken for its edge")
    long, short = side[0] - side[2], side[1] - side[3]
    long, short = long / np.linalg.norm(long), short / np.linalg.norm(short)
    if side_px.min() < MIN_SIDE_PX:
        raise Refused(f"the sheet is only {side_px.min():.0f} px wide in the picture: too small, put the camera nearer")
    if min(abs(long)) > MAX_TILT:
        raise Refused("the sheet hangs askew: hang it straight, lying or upright")
    s = Sheet(corners, edges is not None, sd, q.mean(0), (length[:2] + length[2:]) / 2, (side_px[:2] + side_px[2:]) / 2,
              bool(abs(long[0]) > abs(long[1])), float(long @ short), float(loop_px))
    for i, o in enumerate(others):
        if np.linalg.norm(px.mean(0) - o.px.mean(0)) < o.size_px[1] / 2:
            raise Refused(f"this is sheet {i + 1} again")
    return s


def not_a4(sheets, sd_px: float) -> str | None:
    """Why the sheets cannot be flat A4 sheets. A calibration that is wrong in width or height makes lying sheets longer
    and upright ones shorter (or the other way round), a sheet of another shape does not: with both kinds on the wall
    the two can be told apart."""
    d = np.array([np.log(s.size / A4_M) @ (1, -1) for s in sheets])
    turn = np.array([1 if s.lying else -1 for s in sheets])
    both = abs(turn.sum()) < len(turn)
    own = d - turn * np.median(d * turn) * both
    tol = [max(SHAPE_TOL, 3.5 * sd_px * np.hypot(*(1 / s.size_px))) for s in sheets]
    bad = [f"sheet {i + 1} ({1000 * s.size[0]:.0f} x {1000 * s.size[1]:.0f} mm)"
           for i, s in enumerate(sheets) if abs(own[i]) > tol[i]]
    if not bad:
        return None
    return (f"by the calibration this is not the shape of A4, 297 x 210 mm: {', '.join(bad)}. Is it A4 and not US "
            "Letter (279 x 216 mm)? Does it hang flat? Were its corners hit? If so, the calibration's marks are wrong: "
            + ("" if both else "hang one sheet lying and one upright to tell the two apart, and ") + MEASURE)


@dataclass(frozen=True)
class Scale:
    """One group of edges: mm per camera px by the calibration, and what the sheets make of it."""
    mm_px: float
    ratio: float | None      # length by the sheets / length by the calibration
    ci: tuple | None
    reason: str = ""         # what estimate_scale says

    @property
    def verdict(self) -> str:
        if self.ratio is None:
            return "cannot tell"
        lo, hi = (v - 1 for v in self.ci)
        return "within 2 %" if max(-lo, hi) <= LIMIT else "NOT within 2 %" if max(lo, -hi) > LIMIT else "cannot tell"


@dataclass(frozen=True)
class Check:
    scales: dict             # one Scale for each of GROUPS
    sd_px: float             # noise of a corner
    uneven: str | None       # why one scale does not fit all sheets
    empty: tuple = ()        # marks without a sheet near them: one that is off goes unnoticed

    @property
    def verdict(self) -> str:
        v = [s.verdict for s in self.scales.values()]
        if "NOT within 2 %" in v:
            return "NOT OK"
        return "CHECK THE MARKS" if self.uneven else "CANNOT TELL" if "cannot tell" in v or self.empty else "OK"

    @property
    def worse(self) -> str | None:
        """The direction that AC-6.6 is about: the one that is further off (D-023), or None if one is not known."""
        off = {g: self.scales[g].ratio for g in GROUPS[1:]}
        return None if None in off.values() else max(off, key=lambda g: abs(np.log(off[g])))


def assess(sheets, wall) -> Check:
    """Compare the sheets with the calibration `wall` they were measured with. Refused if they cannot be A4 sheets."""
    catalogue = load_catalogue()
    seen = np.sqrt(np.sum([s.loop_px ** 2 for s in sheets]) / (8 * len(sheets)))      # two numbers of SD 2 sd_px each
    sd = max(seen, *(s.sd_px for s in sheets))
    if why := not_a4(sheets, sd):
        raise Refused(why)
    edges = [(k, s.lying == (k == 0), s.size[k], s.size_px[k]) for s in sheets for k in (0, 1)]     # k 0: the long side
    scales = {}
    for group, across in zip(GROUPS, (None, True, False)):
        e = [x for x in edges if across in (None, x[1])]
        px_m = np.exp(np.mean([np.log(n / m) for _, _, m, n in e]))
        # Lengths in units of the noise: estimate_scale takes the end of a ruler to be right to 1 px. Every side is
        # there twice, both times with the mean of the two. So the 1 % for wall and lens shrinks with 2 n and not n
        # sheets: fine for errors that differ from side to side, none for what all sheets have in common.
        rulers = [SimpleNamespace(category=("a4_long", "a4_short")[k], length_px=m * px_m / sd) for k, _, m, _ in e]
        r = estimate_scale(2 * rulers, catalogue)
        f = px_m / sd
        scales[group] = Scale(1000 / px_m, None if r.scale is None else r.scale * f,
                              None if r.scale is None else tuple(v * f for v in r.ci95),
                              r.reason.removesuffix(f": {FIX_HINT}"))
    rect = np.array([wall.width_m, wall.height_m])
    away = {m: [abs(s.at / rect - ("right" in m, "top" in m)).max() for s in sheets] for m in MARKS}
    rel_sd = np.hypot(MARK_SD, catalogue["known_defaults"]["lambda0"])
    return Check(scales, float(sd), _uneven(sheets, edges, sd, rel_sd),
                 tuple(m for m, d in away.items() if min(d) > NEAR))


def _uneven(sheets, edges, sd: float, rel_sd: float) -> str | None:
    """Why the wall mapping has not one scale and right angles everywhere, or None. rel_sd: what the paper
    and the clicks on the marks add to the noise sd of the corners. Three tests: left to right against up and down, the
    angle that all sheets have in common, what differs between places."""
    v = np.array([np.log(m / A4_M[k]) for k, _, m, _ in edges])
    w = np.array([1 / ((sd / n) ** 2 + rel_sd ** 2) for *_, n in edges])
    across = np.array([x[1] for x in edges])
    skew = np.array([s.skew if s.lying else -s.skew for s in sheets])
    wk = np.array([1 / (sd ** 2 * np.sum(1 / s.size_px ** 2) + rel_sd ** 2) for s in sheets])

    def misfit(x, w):
        return np.sum(w * (x - np.average(x, weights=w)) ** 2)
    apart, bent = misfit(v[across], w[across]) + misfit(v[~across], w[~across]), misfit(skew, wk)
    chance, why = min([
        (stats.chi2.sf(misfit(v, w) - apart, 1), "left to right and up and down do not have the same scale"),
        (stats.chi2.sf(np.sum(wk * skew ** 2) - bent, 1), "left to right and up and down are not at right angles")]
        + [(stats.chi2.sf(apart + bent, 3 * len(sheets) - 3), NOT_THE_SAME)] * (len(sheets) > 1))
    return why if chance < UNEVEN_P else None


# ---------------------------------------------------------------- the command
def report(sheets, c: Check, wall, made: str = "?", crosses: dict | None = None) -> list[str]:
    """What the user reads: the sheets, the three scales, the result and what to do next, and a line for the report.
    crosses: of ask_crosses."""
    def percent(s):
        return "-" if s.ratio is None else "{:+.1f} % ({:+.1f} to {:+.1f})".format(
            *(100 * (v - 1) for v in (s.ratio, *s.ci)))
    out = [f"{len(sheets)} A4 sheet{'s' * (len(sheets) > 1)}. The corners are taken to be right to {c.sd_px:.1f} px: "
           + ("the edges of the paper were found" if all(s.found for s in sheets) else "clicks, the edges of sheet "
              + ", ".join(str(i + 1) for i, s in enumerate(sheets) if not s.found) + " were not found")]
    out += [f"sheet {i + 1} at x {s.at[0]:.2f}, y {s.at[1]:.2f} m, {'lying' if s.lying else 'upright'}: 297 x 210 mm, "
            "by the calibration {:.0f} x {:.0f} mm, corners {:.1f} degrees off square".format(
                *1000 * s.size, np.degrees(np.arcsin(abs(s.skew)))) for i, s in enumerate(sheets)]
    out += ["", f"{'1 px on the wall is':20}{'calibration':>14}{'A4 sheets':>14}   difference (95 % interval)"]
    room = not c.empty and c.verdict in ("OK", "NOT OK")           # one near every mark: at least the 4 sheets it needs
    for name, s in c.scales.items():
        by = "-" if s.ratio is None else f"{s.mm_px * s.ratio:.3f} mm"
        name += " (AC-6.6)" * (room and name == c.worse)
        out.append(f"{name:24}{s.mm_px:7.3f} mm{by:>14}   {percent(s):26}{s.verdict}")
    out += [f"{name}: {s.reason}" for name, s in c.scales.items() if s.ratio is None or ";" in s.reason]
    whole = c.scales[GROUPS[0]].ratio
    k = 2 * np.log2(whole or 1)                               # A3, A4 and A5 have one shape, sqrt(2) apart
    other = {-1: "A3 (420 x 297 mm)", 1: "A5 (210 x 148 mm)"}.get(round(k)) if abs(k - round(k)) < 0.15 else None
    x, y = (c.scales[g].ratio for g in GROUPS[1:])
    size = "" if x is None or y is None or c.uneven == NOT_THE_SAME else (
        f"By the sheets the rectangle of the marks is about {x * wall.width_m:.2f} x {y * wall.height_m:.2f} m, "
        f"by the calibration {wall.width_m:.2f} x {wall.height_m:.2f} m. ")
    wrong = ((f"{c.uneven[0].upper()}{c.uneven[1:]}. " if c.uneven else "") + size + "What to do: "
             + f"look at the paper first, the numbers fit {other} and not A4. If it is A4: " * bool(other) + MEASURE
             + ". Then calibrate again with the measured size (--marks-m W,H) and click the marks exactly. If they are "
               "right: does every sheet hang flat, has the camera moved, does the lens bend straight lines?")
    steps = [HANG] * bool(c.empty) + [LIGHT] * (not all(s.found for s in sheets))
    steps = steps or [f"add more sheets like these {len(sheets)}, or {MEASURE}"]
    todo = {"OK": "The metres of the calibration are right within 2 %, in both directions. This is one room: AC-6.6 "
                  "asks for three classrooms, and for the worse direction in each.",
            "CANNOT TELL": "An interval reaches over 2 %. " * ("cannot tell" in [s.verdict for s in c.scales.values()])
            + (f"No sheet hangs near these marks, within a third of the sides: {', '.join(c.empty)}. If one of them is "
               "off, nothing here shows it. " if c.empty else "")
            + f"What to do: {'; '.join(steps)}. Then run this again.",
            "CHECK THE MARKS": wrong, "NOT OK": wrong}[c.verdict]
    unknown = [] if not crosses or crosses["on_the_marks"] else textwrap.wrap(
        f"NOT CHECKED: are the crosses of the calibration on the marks? {crosses['reason']}. If the webcam or its "
        "table was moved since the calibration, nothing here shows it, and positions can be wrong", 110)
    return out + ["", *textwrap.wrap(f"RESULT: {c.verdict}. {todo}", 110), *unknown, "", for_report(
        made, f"sheets: {len(sheets)}, corners +-{c.sd_px:.1f} px: "
        + "; ".join(f"{k} {percent(s)}" for k, s in c.scales.items()) + f"; {c.verdict}", crosses)
        + f"; {corners_again(sheets)}"]


def moved(made: str, crosses: dict) -> list[str]:
    """What the user reads if the crosses are not on the marks."""
    text = (f"RESULT: NOT OK. T{CROSSES_OFF[1:]}. Positions can be wrong by as much as the crosses are off, "
            "whatever the sheets say. What to do: calibrate again, then run this again.")
    return ["", *textwrap.wrap(text, 110), "", for_report(made, "NOT OK", crosses)]


def for_report(made: str, found: str, crosses: dict | None) -> str:
    said = {True: "yes", False: "no", None: "not asked"}[crosses["on_the_marks"] if crosses else None]
    return (f"For reports/HW_<date>.md: scale-check {time.strftime('%Y-%m-%d %H:%M')}, calibration made {made}, "
            f"{found}; crosses on the marks: {said}")


def as_data(sheets, c: Check) -> dict:
    """The same for a file."""
    return {"verdict": c.verdict, "limit": LIMIT, "corner_sd_px": c.sd_px, "uneven": c.uneven,
            "marks_without_a_sheet": c.empty, "worse_direction": c.worse,
            "scales": {k: {"mm_per_px": s.mm_px, "sheets_over_calibration": s.ratio, "ci95": s.ci, "verdict": s.verdict,
                           "reason": s.reason} for k, s in c.scales.items()},
            "sheets": [{"corners_px": s.px.tolist(), "at_m": s.at.tolist(), "size_m": s.size.tolist(),
                        "lying": bool(s.lying), "edges_found": bool(s.found)} for s in sheets]}


def corners_again(sheets) -> str:
    """The argument that gives the same corners without clicking."""
    return "--sheets-px " + ",".join(f"{v:.1f}" for s in sheets for v in s.px.ravel())


def ask_crosses(picture, marks_px, clicks: bool) -> dict:
    """The question about the crosses and its answer, for the file. on_the_marks: None if nobody was asked, and why."""
    why = ("The corners were given and not clicked, so nobody was asked" if not clicks else
           "The calibration does not say where the marks were clicked" if not len(marks_px) else None)
    return {"on_the_marks": None if why else crosses_fit(picture, marks_px), "reason": why, "px": marks_px.tolist()}


def crosses_fit(picture, marks_px) -> bool:
    """Are the crosses on the marks? y or n in the window, struck after the picture was there. Every other key does
    nothing, Enter too."""
    print(f"in the window \"{LAPTOP}\": is every yellow cross on its mark? y or n")
    (h, w), seen = picture.shape[:2], set()
    img, (x, y) = np.zeros((h + TEXT_PX, w, 3), np.uint8), (w // 2, h // 2)
    wide = 2 * math.ceil(1.5 * len(img) / hardware.WINDOW_PX[1]) - 1     # drawn 2 px wider: 3 px in the smaller window
    for i, (px, name) in enumerate(zip(marks_px, MARKS)):     # each from near, where it is on the wall
        near = cv2.getRectSubPix(picture, (x // CLOSE, y // CLOSE), tuple(float(v) for v in px))
        near = cv2.resize(near, (x, y), interpolation=cv2.INTER_CUBIC)
        for colour, width in ((0, 0, 0), wide + 4), ((0, 255, 255), wide):             # seen on every wall and tape
            cv2.drawMarker(near, (x // 2, y // 2), colour, cv2.MARKER_CROSS, y // 3, width)
        cv2.rectangle(near, (0, 0), (x - 1, y - 1), (0, 0, 0), 1)
        app.draw_hud(near, [f"mark {i + 1}, {name}"])
        img[y * ("bottom" in name):, x * ("right" in name):][:y, :x] = near
    app.draw_hud(img, [s for text in (
        f"These are the four marks, {CLOSE} times as large. Is the middle of every yellow cross on that of its mark?",
        "y yes   n no, or there is no mark: something has moved, calibrate again   q give up, to free a mark that a "
        "sheet covers")
        for s in textwrap.wrap(text, w // 9)])
    hardware.enlarge(w, h + TEXT_PX)
    cv2.imshow(LAPTOP, img)
    for key in hardware.answers():
        if hardware.closed(seen, (LAPTOP,)):
            raise Refused(f"the window \"{LAPTOP}\" was closed")
        if key in ("y", "n"):
            return key == "y"
        if key in ("q", "\x1b"):
            raise Refused("given up at the question about the crosses")


def click_sheets(picture, wall, marks_px, zoom: float = 1.0) -> list[Sheet]:
    """The sheets clicked in the laptop window. u takes the last click or sheet back, Enter ends, q gives up."""
    pts, sheets, seen, why = [], [], set(), None
    hardware.enlarge(picture.shape[1], picture.shape[0] + TEXT_PX)

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((float(x), float(y)))
    cv2.setMouseCallback(LAPTOP, on_mouse)
    while True:
        if len(pts) == 4 and why is None:
            try:
                sheets.append(read_sheet(picture, pts, wall, zoom, sheets))
                pts.clear()
            except Refused as e:
                why = str(e)
        img = cv2.copyMakeBorder(picture, 0, TEXT_PX, 0, 0, cv2.BORDER_CONSTANT)
        for p, colour in [(p, (0, 255, 255)) for p in marks_px] + [(p, (0, 0, 255)) for p in pts]:
            cv2.drawMarker(img, (round(p[0]), round(p[1])), colour, cv2.MARKER_CROSS, 20, 1)
        for i, s in enumerate(sheets):
            cv2.polylines(img, [np.round(s.px).astype(np.int32)], True, (0, 200, 0) if s.found else (0, 0, 255), 1)
            app.label(img, str(i + 1), tuple(int(v) for v in s.px.mean(0)))
        lines = [f"sheet {len(sheets) + 1}: " + (f"{why}. u take the last click back" if why else
                 f"click its 4 corners, in any order ({len(pts)} of 4)")]
        if sheets and not sheets[-1].found:
            lines.append(f"sheet {len(sheets)}: edges not found, the clicks count (less exact). u to click it again")
        lines[:1] = textwrap.wrap(lines[0], picture.shape[1] // 9)
        app.draw_hud(img, lines + ["yellow crosses not on the tape marks: the camera has moved, calibrate again",
                                   "u take back  q give up" + "  Enter: that was the last sheet" * bool(sheets)])
        cv2.imshow(LAPTOP, img)
        key = cv2.waitKey(20) & 0xFF
        if hardware.closed(seen, (LAPTOP,)):
            raise Refused(f"the window \"{LAPTOP}\" was closed")
        if key in (ord("u"), 8) and (pts or sheets):
            (pts or sheets).pop()
            why = None
        elif key in (10, 13) and sheets and not pts:
            return sheets
        elif key in (ord("q"), 27):
            raise Refused("given up at the corners" + (f": {why}" if why else ""))


def camera_picture(a, room: dict) -> np.ndarray:
    """One picture of the wall. If the projector is there it gives plain white light: a desktop has edges of its own."""
    a.webcam = room["webcam"] if a.webcam is None else a.webcam
    if not (a.width or a.height):
        a.width, a.height = room["image_size"]
    try:
        hardware.open_windows(a)
        cv2.imshow(PROJECTOR, np.full((PROJ_H, PROJ_W), 255, np.uint8))
        cv2.waitKey(50)
    except ValueError as e:
        if a.display is not None or a.display_pos is not None:
            raise
        print(f"without the projector's light: {e}")
        app.open_window(LAPTOP, instead="")
    print("taking the picture: stay out of it")
    cap, _, frames = hardware.open_source(a)
    try:
        last = deque((f for _, (_, f) in zip(range(SETTLE_FRAMES), frames)), maxlen=AVERAGE)
    finally:
        cap.release()
    if not last:
        raise Refused("no frame from the camera")
    return np.mean(last, 0).round().astype(np.uint8)


def marks_of(room: dict) -> np.ndarray:
    """Where the marks were clicked, camera px, for the crosses in the window; ValueError if that is damaged."""
    try:
        px = np.array(room.get("marks_px") or [], float).reshape(-1, 2)
    except (TypeError, ValueError, OverflowError):
        px = np.full((1, 2), np.nan)
    if len(px) not in (0, 4) or not np.isfinite(px).all():
        raise ValueError("\"marks_px\" in the calibration must be 4 points of the camera picture: calibrate again")
    return px


def measure(given, picture, wall, marks_px):
    """(the sheets, clicked or with the corners given; what they say)"""
    h, w = picture.shape[:2]
    zoom = max(1, w / hardware.WINDOW_PX[0], (h + TEXT_PX) / hardware.WINDOW_PX[1])          # shown smaller
    if given is None:
        print(f"click the 4 corners of every A4 sheet in the window \"{LAPTOP}\", then press Enter")
        sheets = click_sheets(picture, wall, marks_px, zoom)
    else:
        sheets = []
        for i, px in enumerate(np.reshape(given, (-1, 4, 2))):
            try:
                sheets.append(read_sheet(picture, px, wall, zoom, sheets))
            except Refused as e:
                raise Refused(f"sheet {i + 1}: {e}") from e
    try:
        return sheets, assess(sheets, wall)
    except Refused:
        print(f"the corners, to try again without clicking: {corners_again(sheets)}")
        raise


def main(a) -> int:
    def run():
        visit = hardware.Visit(a.run)
        calib = visit.room("--calib", a.calib)
        room, used, state = hardware.read_room(calib), evidence.describe(calib), hardware.origin(calib)[0]
        marks = marks_of(room)
        out = visit.name(a.out, "scale")
        if a.image is not None and (picture := cv2.imread(a.image)) is None:
            raise ValueError(f"cannot read the picture {a.image}")
        if a.sheets_px is None:
            print(f"Sheets: {a.sheets}")
        if a.image is None:
            picture = camera_picture(a, room)
        elif a.sheets_px is None:
            app.open_window(LAPTOP, instead="give the corners with --sheets-px")
        h, w = picture.shape[:2]
        wall = hardware.room_at(room, w, h)[1]                 # a picture of another shape begins no visit
        visit.begin()
        marks = marks * [w, h] / room["image_size"]
        crosses, made = ask_crosses(picture, marks, a.sheets_px is None), room.get("made", "?")
        if crosses["on_the_marks"] is False:                   # no sheet can make it right
            lines = moved(made, crosses)
            data = {"verdict": "NOT OK", "reason": CROSSES_OFF, "limit": LIMIT, "scales": None, "sheets": []}
        else:
            sheets, c = measure(a.sheets_px, picture, wall, marks)
            lines, data = report(sheets, c, wall, made, crosses), as_data(sheets, c)
        print("\n".join(lines))
        if out and (lost := hardware.save(out, evidence.tagged({**data, "crosses": crosses}))):
            raise Refused(lost)
        if out:
            visit.record(out, "scale_check", calibration=used, files={"still": a.image} if a.image else {},
                         verdict=data["verdict"], settings={
                             "webcam": None if a.image else a.webcam, "picture": [w, h],
                             "calibration_manifest": state, "corners": "clicked" if a.sheets_px is None else "given"})
    return hardware._exit("scale-check", run, projector=None if a.image else "scale-check", new=a.run == "new")
