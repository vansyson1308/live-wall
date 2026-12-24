"""`python -m livewall dot-check`: does light still land where the calibration says? Agent-owned (system side).

    python -m livewall dot-check --calib room.json --display 1 --out dots1.json
    python -m livewall dot-check --run last --display 1                        the files of the visit

The projector shows COLS x ROWS dots, one after the other, on black. The calibration did not use them. For each dot the
camera says where it is, room.json says where it should be, and the distance is the error of the calibration there: in
camera pixels, in projector pixels, and in cm on the wall. `calibrate` itself prints something else: how well the lines
that it was fitted to agree with the fit.

It is a DIAGNOSTIC, not the result of AC-6.1. That gate asks for a mean of 3 px and does not say which pixels, which
points, or what a point is worth that was not seen (docs/QUESTIONS.md, Q-26). The numbers here are those that an answer
would need. The 4 tape marks are never scored: they fix the metres exactly, so they cannot check them. Nor can the dots:
wrong marks give wrong metres and dots in place. For that there is the ball or a tape at other measured points.

A second use: the camera or the projector that was moved after the calibration moves all dots together.

One dot per picture, so that no dot is taken for another one, however far it is off. A dot counts as seen if one spot
of light is there that was not in the dark picture, neither much smaller nor much larger than the dot should be and not
cut off at the edge. Its place is the centre of its light, divided by that of an all white picture: a poster or a strip
of tape that reflects more or less does not pull it aside. A dot that was not seen has no distance, and a reason. With
fewer than MIN_SEEN dots, or fewer than MIN_PART in one of the 4 parts of the picture, there is no mean but the reason.

The centre of a round dot is not quite the centre of its image, because the camera looks at an angle. For a dot of
RADIUS px that is below 0.02 camera px.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from livewall import app, evidence, hardware
from livewall.geometry import apply_h
from livewall.hardware import Refused
from livewall.projector import MIN_RANGE, PROJ_H, PROJ_W

FORMAT, VERSION = "livewall.dots", 1
COLS, ROWS, EDGE, RADIUS = 6, 4, 60, 8         # projector px; 16 px are 5 cm in a picture of 4 m
MIN_SEEN, MIN_PART = 20, 4                     # of all 24 dots, and of the 6 in each quarter of the picture
SIZE_RANGE = 0.7, 4.0                          # area of the spot at half its brightness, in areas of the dot
SECOND = 0.5                                   # another spot with this share of the light: which one is the dot?
TARGET_PX = 3.0                                # AC-6.1, for the words only
TOGETHER = 0.8                                 # this share of the mean distance is one common shift: something moved


@dataclass(frozen=True)
class Dot:
    projector_px: tuple[float, float]
    expected_px: tuple[float, float]           # camera px, from the calibration
    seen_px: tuple[float, float] | None        # camera px, None: not seen
    reason: str | None
    camera_err_px: float | None = None
    projector_err_px: float | None = None
    wall_err_cm: float | None = None


def places() -> np.ndarray:
    """The dots, projector px, row by row."""
    u, v = np.meshgrid(np.linspace(EDGE, PROJ_W - EDGE, COLS), np.linspace(EDGE, PROJ_H - EDGE, ROWS))
    return np.c_[u.ravel(), v.ravel()]


def pattern(at=None) -> np.ndarray:
    """The projector picture with one dot, or without."""
    img = np.zeros((PROJ_H, PROJ_W), np.uint8)
    if at is not None:
        cv2.circle(img, [round(16 * v) for v in at], 16 * RADIUS, 255, -1, cv2.LINE_AA, 4)
    return img


def find_dot(frame, dark, area: float, white=None):
    """((x, y), None), camera px, or (None, why). dark, white: pictures without a dot and with all the projector's
    light. area: what the dot should cover, px."""
    grey = _grey(frame)
    new = grey - _same_exposure(dark, grey)
    if white is not None:                                          # a dot across the edge of a poster is still round
        light = white - dark
        new = np.where(light > MIN_RANGE, new * (float(light.max()) / np.maximum(light, MIN_RANGE)), 0)
    new = cv2.blur(np.maximum(new, 0).astype(np.float32), (3, 3))
    peak = float(new.max())
    if peak < MIN_RANGE:
        return None, "no new light: covered, outside the picture, or too dark"
    n, label, stats, _ = cv2.connectedComponentsWithStats((new >= peak / 2).astype(np.uint8), connectivity=8)
    light = np.bincount(label.ravel(), new.ravel(), n)
    light[0] = 0
    k, *others = np.argsort(light)[::-1][:2]
    if others and light[others[0]] > SECOND * light[k]:
        return None, "more than one spot of light: a reflection, or something moved"
    x, y, w, h, size = stats[k]
    if not SIZE_RANGE[0] * area <= size <= SIZE_RANGE[1] * area:
        return None, f"a spot of {size} px where {area:.0f} are expected: partly covered, or the room light changed"
    if x == 0 or y == 0 or x + w == new.shape[1] or y + h == new.shape[0]:
        return None, "cut off at the edge of the camera picture"
    yy, xx = np.nonzero(label == k)
    c = np.average(np.c_[xx, yy], axis=0, weights=new[yy, xx])
    return (float(c[0]), float(c[1])), None


def check(capture, room: dict) -> dict:
    """Show the dots with `capture` (hardware.pattern_capture) and compare. A dict for JSON."""
    H, wall = hardware.room_at(room, *room["image_size"])
    size, dots, plain = tuple(room["image_size"]), [], []
    white = np.full((PROJ_H, PROJ_W), 255, np.uint8)
    for at in [white, None, *places()]:
        frame = capture(white if at is white else pattern(at))
        if frame.shape[1::-1] != size:
            raise ValueError(f"the camera delivers {frame.shape[1]}x{frame.shape[0]}, the calibration was made at "
                             f"{size[0]}x{size[1]}, so its pixels are others: give --width and --height as there")
        if at is white or at is None:
            plain.append(_grey(frame))
        else:
            dots.append(_dot(at, frame, plain, H, wall))
    return summary(dots, size)


def _dot(at, frame, plain, H, wall) -> Dot:
    ring = np.array([[RADIUS * math.cos(a), RADIUS * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 24, False)])
    want = apply_h(H, at[None])[0]
    area = cv2.contourArea(apply_h(H, at + ring).astype(np.float32))
    seen, why = find_dot(frame, plain[1], area, white=plain[0])
    base = tuple(at.tolist()), tuple(want.tolist()), seen, why
    if seen is None:
        return Dot(*base)
    back = apply_h(np.linalg.inv(H), [seen])[0]
    on_wall = wall.to_world(np.array([seen, want]))
    return Dot(*base, float(np.linalg.norm(seen - want)), float(np.linalg.norm(back - at)),
               100 * float(np.linalg.norm(on_wall[0] - on_wall[1])))


def summary(dots, size) -> dict:
    """The numbers of the dots that were seen, and in `mean_*` those that count, or None and `reason`."""
    seen = [d for d in dots if d.seen_px]
    part = [sum((d.projector_px[0] > PROJ_W / 2, d.projector_px[1] > PROJ_H / 2) == q for d in seen)
            for q in ((False, False), (True, False), (False, True), (True, True))]
    reason = None
    if len(seen) < MIN_SEEN:
        reason = f"{len(seen)} of {len(dots)} dots were seen, {MIN_SEEN} are needed"
    elif min(part) < MIN_PART:
        where = ("top left", "top right", "bottom left", "bottom right")[part.index(min(part))]
        reason = f"only {min(part)} dots were seen {where}, {MIN_PART} are needed in every quarter of the picture"
    out = {"format": FORMAT, "version": VERSION,
           "status": "diagnostic, not the result of AC-6.1 (docs/QUESTIONS.md Q-26)",
           "image_size": list(size), "dots": len(dots), "seen": len(seen), "seen_in_quarters": part, "reason": reason}
    for key in ("camera_err_px", "projector_err_px", "wall_err_cm"):
        e = np.array([getattr(d, key) for d in seen])
        out[f"mean_{key}"] = None if reason else float(e.mean())
        out[f"of_seen_{key}"] = None if not len(e) else {
            "mean": float(e.mean()), "median": float(np.median(e)), "p95": float(np.percentile(e, 95)),
            "max": float(e.max())}
    off = np.array([np.subtract(d.seen_px, d.expected_px) for d in seen])
    out["common_shift_px"] = off.mean(0).tolist() if len(off) else None
    out["each"] = [vars(d) for d in dots]
    return out


def lines(res: dict) -> list[str]:
    """What to say about it."""
    w, h = res["image_size"]
    text = [f"{res['seen']} of {res['dots']} dots were seen. The calibration did not use them"]
    for d in res["each"]:
        if d["reason"]:
            text.append("- not seen, projector px {:.0f},{:.0f}: {}".format(*d["projector_px"], d["reason"]))
    if res["seen"]:
        text.append("distance between where a dot is and where the calibration expects it"
                    + (" (only the dots that were seen: NOT a result)" if res["reason"] else "") + ":")
        for key, unit in (("camera_err_px", f"camera px ({w}x{h})"), ("projector_err_px", "projector px"),
                          ("wall_err_cm", "cm on the wall")):
            text.append("  mean {mean:.2f}, median {median:.2f}, 95 % below {p95:.2f}, largest {max:.2f} ".format(
                **res[f"of_seen_{key}"]) + unit)
    if res["reason"]:
        return text + [f"NO RESULT: {res['reason']}"]
    text.append(f"DIAGNOSTIC: AC-6.1 asks for a mean of at most {TARGET_PX:g} px and does not say which pixels. The "
                "owner or QC decides that (docs/QUESTIONS.md, Q-26)")
    mean, shift = res["mean_camera_err_px"], math.hypot(*res["common_shift_px"])
    if mean > TARGET_PX:
        text.append(f"CALIBRATE AGAIN: the dots are {mean:.1f} camera px off" + (
            ", all in the same direction. Was the camera or the projector moved, or the projector's mode changed?"
            if shift > TOGETHER * mean else ". Was the camera or the projector moved, or does the lens bend lines?"))
    return text


def main(a) -> int:
    def run():
        visit = hardware.Visit(a.run)
        calib = a.calib or (visit.made("room") or [None])[-1] if visit.folder else a.calib
        if calib is None:
            raise ValueError("--calib needs the file that `calibrate` wrote, or --run a visit that has one")
        room, used = hardware.read_room(calib), evidence.describe(calib)
        hardware.origin(calib)
        out = visit.name(a.out, "dots")
        if out:
            hardware.check_new(out)
        a.webcam = room["webcam"] if a.webcam is None else a.webcam
        if a.width is None and a.height is None:                       # the pixels must be those of the calibration
            a.width, a.height = room["image_size"]
        hardware.open_windows(a)
        cap, _, frames = hardware.open_source(a)
        seen: dict = {}
        try:
            print(f"projecting {COLS * ROWS} dots: keep the camera still and stay out of the picture")
            res = check(hardware.pattern_capture(app.watched(frames, seen), a.settle_ms / 1000), room)
        except RuntimeError as e:
            raise Refused(f"no result: {e}") from e
        finally:
            cap.release()
        print("\n".join([app.camera_line(seen), *lines(res)]))
        lost = None
        if out and not (lost := hardware.save(out, res)):
            visit.record(out, "dots", res["reason"], calibration=used, settings={
                "webcam": a.webcam, "display": a.display, "display_pos": a.display_pos, "picture": res["image_size"],
                "settle_ms": a.settle_ms, "camera": app.camera_line(seen)})
        if res["reason"] or lost:
            raise Refused("; ".join(filter(None, (res["reason"], lost))))
    return hardware._exit("dot-check", run)


def _same_exposure(dark, grey) -> np.ndarray:
    """The dark picture as the camera would have taken it with the exposure of `grey`: gain and offset from the pixels
    that have nothing new in them."""
    a, b = dark[::4, ::4].ravel(), grey[::4, ::4].ravel()
    use = np.ones(a.shape, bool)
    for _ in range(3):
        gain, offset = np.polyfit(a[use], b[use], 1) if np.ptp(a[use]) > 1 else (1.0, float(np.median(b - a)))
        off = np.abs(b - gain * a - offset)
        use = off <= max(1.0, 3 * float(np.median(off)))
    return gain * dark + offset


def _grey(frame) -> np.ndarray:
    f = np.asarray(frame, np.float32)
    return f.mean(axis=2) if f.ndim == 3 else f
