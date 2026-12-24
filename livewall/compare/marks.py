"""Film pixels to wall metres, from the four tape marks clicked in the film. Pure functions.

The phone is another camera in another place than the webcam: the webcam's mapping in room.json never applies to its
pictures. All that is taken from room.json are the metres of the four marks ("marks_m"). So the marks must be the same
pieces of tape in both, clicked in the order hardware.MARKS.

Four points fix the mapping exactly and leave no residual to judge it by. What can be checked is checked: the order (not
crossed, mirrored or started at another corner), different points, and what a click that is off by one pixel does to the
metres (CLICK_CM): a small, far or very slanted rectangle, or three marks nearly on a line, makes that large. What cannot be
checked is one mark clicked beside its centre in the same way both times: 5 px are worth up to 1.4 cm in 1920x1080 and
2.1 cm in 1280x720 (at that mark, when the marks fill 60 % of the width). So: zoom in for the marks.
The phone must stand still. The marks are clicked at the beginning and at the end of the film, and the second clicks, put
through the mapping of the first ones, must come out where the marks are.
"""
from __future__ import annotations

import numpy as np

from livewall.geometry import apply_h, estimate_homography
from livewall.hardware import MARKS, Refused, marks_problem

CLICK_CM = 1.0               # a click is off by a pixel or two; one pixel may be worth half of the limit of AC-6.4 at most
MOVED_CM = 1.0               # half of that limit: clicks at the end this far from those at the beginning
MARKS_APART = 0.8            # share of the film between the two sets of clicks


def check_marks_m(marks_m) -> np.ndarray:
    """The metres of the four marks as in room.json; ValueError if they cannot be that."""
    try:
        m = np.array(marks_m, float)
    except (TypeError, ValueError):
        m = np.zeros(0)
    if m.shape != (4, 2) or not np.isfinite(m).all():
        raise ValueError("the calibration has no four marks in metres (\"marks_m\"): calibrate again")
    side, after = np.roll(m, -1, 0) - m, np.roll(m, -2, 0) - np.roll(m, -1, 0)
    if not (side[:, 0] * after[:, 1] - side[:, 1] * after[:, 0]).min() > 1e-3:
        raise ValueError("\"marks_m\" of the calibration are not four corners in the order " + ", ".join(MARKS))
    return m


def film_to_wall(px, marks_m) -> np.ndarray:
    """The homography wall (m) <- film (px); Refused with the reason."""
    px, marks_m = np.asarray(px, float), check_marks_m(marks_m)
    if px.shape == (4, 2) and np.isfinite(px).all():
        apart = np.linalg.norm(px[:, None] - px[None], axis=-1)[np.triu_indices(4, 1)].min()
        if apart < 3:
            raise Refused("two clicks on the same mark")
    if why := marks_problem(px):
        raise Refused(f"{why} (this is about the phone's picture)")
    if (cm := click_effect_cm(px, marks_m)) > CLICK_CM:
        raise Refused(f"a click on a mark that is off by one pixel moves the wall by {cm:.1f} cm: put the phone nearer, or "
                      "more in front of the wall, or film with more pixels")
    H = estimate_homography(px, marks_m)
    return H / (H[2] @ [*px.mean(0), 1])                     # so that to_wall can tell which side of the horizon is ours


def click_effect_cm(px, marks_m) -> float:
    """How far a place between the marks moves (cm, the worst place) when every click is off by 1 px in a random way."""
    a, b = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5))
    corner = np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], -1).reshape(-1, 4)
    places = apply_h(estimate_homography(marks_m, px), corner @ marks_m)
    off = np.zeros(len(places))
    for k in range(8):
        moved = px.copy()
        moved[k // 2, k % 2] += 1
        off += ((apply_h(estimate_homography(moved, marks_m), places) - corner @ marks_m) ** 2).sum(1)
    return float(100 * np.sqrt(off.max()))


def to_wall(H, px) -> np.ndarray:
    """Wall metres of film pixels; Refused for a pixel at or above the wall's horizon."""
    px = np.asarray(px, float).reshape(-1, 2)
    if not np.isfinite(px).all() or not (np.c_[px, np.ones(len(px))] @ H[2] > 0).all():
        raise Refused("a click lies outside of what the wall's plane can show in this picture")
    return apply_h(H, px)


def moved_cm(H, later_px, marks_m) -> float:
    """How far the marks have moved (cm, the worst one) by the clicks at the end of the film."""
    return float(100 * np.linalg.norm(to_wall(H, later_px) - marks_m, axis=1).max())
