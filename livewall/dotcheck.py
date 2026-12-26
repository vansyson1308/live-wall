"""`python -m livewall dot-check`: does light still land where the calibration says? Agent-owned (system side).

    python -m livewall dot-check --calib room.json --display 1 --out dots1.json
    python -m livewall dot-check --run last --display 1                        the files of the visit

The projector shows COLS x ROWS dots, one after the other, on black. The calibration did not use them. For each dot the
camera says where it is, room.json says where it should be, and the distance is the error of the calibration there: in
camera pixels, in projector pixels, and in cm on the wall. `calibrate` itself prints something else: how well the lines
that it was fitted to agree with the fit.

One of the numbers is the one for AC-6.1 as the owner decided it (docs/QUESTIONS.md, Q-26): the mean distance of these dots in
camera pixels of a picture GATE_WIDTH px wide, so that --width does not decide (for the same field of view: a mode that cuts
off the sides gives another number). It is for one calibration: another room, or a camera or projector that was moved, zoomed
or cropped, needs its own. The 4 tape marks are never scored: they fix the metres exactly, so they cannot check them. Nor
can the dots: wrong marks give wrong metres and dots in place. For that there is the ball or a tape at other measured
points.

A second use: the camera or the projector that was moved after the calibration moves all dots together.

One dot per picture, so that no dot is taken for another one. Each is shown far from the three before it: a picture that
came late still shows one of those, and that cannot pass for a dot that is a little off.

A dot counts as seen if one spot of light is there that was not in the dark picture, neither much smaller nor much
larger than the dot should be and not cut off at the edge. How large it is and whether there is another one is judged on
the light as it is: a lamp, or somebody in a light shirt, is large. Then the spot, and nothing else, is divided by the
all white picture, and its place is the centre of what is left: a poster or a strip of tape that reflects more or less
does not pull it aside. A dot that was not seen has no distance, and a reason. With fewer than MIN_SEEN dots, or fewer
than MIN_PART in one of the 4 parts of the picture, there is no mean but the reason.

What still gets a wrong place: a foreign light as small and as bright as a dot; a dot of which less than 30 % is covered
(up to 1.5 camera px off in simulated pictures); an overexposed dot across the edge of a poster or a sheet
of paper (up to 2.9). The text names the dots that are far off from what the others say.

The centre of a round dot is not quite the centre of its image, because the camera looks at an angle. For a dot of
RADIUS px that is up to 0.06 camera px at 45 degrees and 1280 px, 0.09 at 1920 px.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from livewall import app, evidence, hardware
from livewall.geometry import apply_h
from livewall.hardware import Refused
from livewall.projector import MIN_RANGE, PROJ_H, PROJ_W

FORMAT, VERSION = "livewall.dots", 1
COLS, ROWS, EDGE, RADIUS = 6, 4, 60, 8         # projector px; 16 px are 5 cm in a picture of 4 m
STEP, BEFORE = 11, 3                           # every 11th dot is next: 460 px or more from the BEFORE dots before it
MIN_SEEN, MIN_PART = 20, 4                     # of all 24 dots, and of the 6 in each quarter of the picture
SIZE_RANGE = 0.7, 4.0                          # area of the spot at half its brightness, in areas of the dot
SECOND = 0.5                                   # another spot with this share of the light: which one is the dot?
GATE_PX, GATE_WIDTH = 3.0, 1280                # AC-6.1: the mean, camera px of a picture this wide (Q-26)
OWN_PX = 0.5                                   # camera px. Less than this is not worth a word: about our own error
TOGETHER = 0.8                                 # share of the dots that are off by the same: something moved
UNITS = "camera_err_px", "projector_err_px", "wall_err_cm"
METRES = ("with a wrong tape mark, or a table with the camera and the projector on it that was pushed along the wall, the "
          "dots are in place all the same. For the lengths there is `scale-check`; for the place, hold the ball at a point "
          "that you measured, and read x and y in `app --projector`")


def places() -> np.ndarray:
    """The dots, projector px, in the order they are shown."""
    u, v = np.meshgrid(np.linspace(EDGE, PROJ_W - EDGE, COLS), np.linspace(EDGE, PROJ_H - EDGE, ROWS))
    return np.c_[u.ravel(), v.ravel()][np.arange(COLS * ROWS) * STEP % (COLS * ROWS)]


def pattern(at=None) -> np.ndarray:
    """The projector picture with one dot, or without."""
    img = np.zeros((PROJ_H, PROJ_W), np.uint8)
    if at is not None:
        cv2.circle(img, [round(16 * v) for v in at], 16 * RADIUS, 255, -1, cv2.LINE_AA, 4)
    return img


def find_dot(frame, dark, area: float, white):
    """((x, y), None), camera px, or (None, why). dark, white: grey pictures without a dot and with all the projector's
    light. area: what the dot should cover, px. Module docstring for the two steps."""
    grey = _grey(frame)
    new = cv2.blur(np.maximum(grey - _same_exposure(dark, grey), 0).astype(np.float32), (3, 3))
    peak = float(new.max())
    if peak < MIN_RANGE:
        return None, "no new light: covered, outside the picture, or too dark"
    n, label, stats, _ = cv2.connectedComponentsWithStats((new >= peak / 2).astype(np.uint8), connectivity=8)
    light = np.bincount(label.ravel(), new.ravel(), n)
    light[0] = 0
    k = int(light.argmax())
    x, y, w, h, size = stats[k]
    large = "a spot of {} px where {:.0f} are expected: the room light changed, or somebody is in the picture"
    if size > SIZE_RANGE[1] * area:
        return None, large.format(size, area)
    r = math.ceil(2 * math.sqrt(area / math.pi))                   # room for the part of the dot on darker paper
    x0, y0 = max(x - r, 0), max(y - r, 0)
    box = np.s_[y0:y + h + r, x0:x + w + r]
    mine = label[box] == k
    light[np.unique(label[box])] = 0                               # a strip of tape cuts a dot in two
    if light.max() > SECOND * new[label == k].sum():
        return None, "more than one spot of light: a reflection, something moved, or the picture came late"
    paper = cv2.blur(white - dark, (3, 3))[box]
    if paper.min() < MIN_RANGE:                                    # the border of the light, or another exposure ...
        paper = np.maximum(cv2.blur(white, (3, 3))[box], MIN_RANGE)          # ... but the room's light is there too
    part = new[box] / paper
    top = np.unravel_index(np.where(mine, part, 0).argmax(), part.shape)
    label = cv2.connectedComponents((part >= part[top] / 2).astype(np.uint8), connectivity=8)[1]
    yy, xx = np.nonzero(label == label[top])
    if len(xx) > SIZE_RANGE[1] * area:
        return None, large.format(len(xx), area)
    if len(xx) < SIZE_RANGE[0] * area:
        return None, f"a spot of {len(xx)} px where {area:.0f} are expected: partly covered"
    c = np.average(np.c_[xx, yy], axis=0, weights=part[yy, xx]) + (x0, y0)
    xx, yy = xx + x0, yy + y0
    if xx.min() == 0 or yy.min() == 0 or xx.max() == new.shape[1] - 1 or yy.max() == new.shape[0] - 1:
        return None, "cut off at the edge of the camera picture"
    return (float(c[0]), float(c[1])), None


def same_size(frame, size) -> np.ndarray:
    """The frame, if its pixels are those of the calibration: size is its (width, height)."""
    if frame.shape[1::-1] != tuple(size):
        raise ValueError(f"the camera delivers {frame.shape[1]}x{frame.shape[0]}, the calibration was made at "
                         f"{size[0]}x{size[1]}, so its pixels are others: give --width and --height as there")
    return frame


def check(capture, room: dict, slower: str = "a larger --settle-ms") -> dict:
    """Show the dots with `capture` (hardware.pattern_capture) and compare. A dict for JSON. slower: what helps against
    pictures that come late."""
    H, wall = hardware.room_at(room, *room["image_size"])
    size = tuple(room["image_size"])

    def picture(img) -> np.ndarray:
        return _grey(same_size(capture(img), size))
    white, dark = picture(np.full((PROJ_H, PROJ_W), 255, np.uint8)), picture(pattern())
    if cv2.blur(white - dark, (9, 9)).max() < MIN_RANGE:
        raise Refused("no result: the white picture is not brighter than the black one. Is the projector on, its lens "
                      f"free, and the wall in the camera picture? If so, the pictures came late: try {slower}")
    dots, at = [], places()
    for i in range(len(at)):
        dots.append(_dot(at[i], at[max(i - BEFORE, 0):i], picture(pattern(at[i])), dark, white, H, wall, slower))
    return summary(dots, size, slower)


def _dot(at, before, frame, dark, white, H, wall, slower: str) -> dict:
    """What there is to say about the dot `at`. before: the places of the dots that were shown last."""
    ring = np.array([[RADIUS * math.cos(a), RADIUS * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 24, False)])
    want = apply_h(H, at[None])[0]
    seen, why = find_dot(frame, dark, cv2.contourArea(apply_h(H, at + ring).astype(np.float32)), white)
    dot = {"projector_px": at.tolist(), "expected_px": want.tolist(), "seen_px": None, "reason": why,
           **dict.fromkeys(UNITS)}
    if seen is None:
        return dot
    back = apply_h(np.linalg.inv(H), [seen])[0]
    off = float(np.linalg.norm(back - at))
    if len(before) and np.linalg.norm(before - back, axis=1).min() < off:
        return dot | {"reason": "the light is nearer to a dot shown before it: perhaps the picture came late, "
                                f"try {slower}"}
    on_wall = wall.to_world(np.array([seen, want]))
    return dot | {"seen_px": list(seen), "camera_err_px": float(np.linalg.norm(seen - want)), "projector_err_px": off,
                  "wall_err_cm": 100 * float(np.linalg.norm(on_wall[0] - on_wall[1]))}


def summary(dots: list[dict], size, slower: str = "a larger --settle-ms") -> dict:
    """The numbers of the dots that were seen, and in `mean_*` those that count, or None and `reason`."""
    seen = [d for d in dots if d["seen_px"]]
    part = [sum((d["projector_px"][0] > PROJ_W / 2, d["projector_px"][1] > PROJ_H / 2) == q for d in seen)
            for q in ((False, False), (True, False), (False, True), (True, True))]
    reason = None
    if len(seen) < MIN_SEEN:
        reason = f"{len(seen)} of {len(dots)} dots were seen, {MIN_SEEN} are needed"
    elif min(part) < MIN_PART:
        where = ("top left", "top right", "bottom left", "bottom right")[part.index(min(part))]
        reason = f"only {min(part)} dots were seen {where}, {MIN_PART} are needed in every quarter of the picture"
    if reason and (not seen or any("came late" in (d["reason"] or "") for d in dots)):
        reason += f". Perhaps the pictures came late: try {slower}"
    out = {"format": FORMAT, "version": VERSION,
           "status": "one calibration; for ac_6_1 see docs/QUESTIONS.md, Q-26", "not_checked": METRES,
           "image_size": list(size), "dots": len(dots), "seen": len(seen), "seen_in_quarters": part, "reason": reason}
    for key in UNITS:
        e = np.array([d[key] for d in seen])
        out[f"mean_{key}"] = None if reason else float(e.mean())
        out[f"of_seen_{key}"] = None if not len(e) else {
            "mean": float(e.mean()), "median": float(np.median(e)), "p95": float(np.percentile(e, 95)),
            "max": float(e.max())}
    mean = None if reason else out["mean_camera_err_px"] * GATE_WIDTH / size[0]
    out["ac_6_1"] = {"mean_px": mean, "of_a_picture_px_wide": GATE_WIDTH, "limit_px": GATE_PX,
                     "within_limit": None if reason else mean <= GATE_PX}
    out |= {"common_shift_px": None, "with_this_shift": 0, "far_off": []}
    if seen:                                                       # dot by dot: one wrong dot says nothing about all
        off = np.array([np.subtract(d["seen_px"], d["expected_px"]) for d in seen])
        shift = np.median(off, axis=0)
        apart = np.linalg.norm(off - shift, axis=1)
        out["common_shift_px"] = shift.tolist()
        out["with_this_shift"] = int((apart < np.linalg.norm(shift) / 2).sum())
        out["far_off"] = [d["projector_px"] for d, a in zip(seen, apart) if a > 1 + 3 * np.median(apart)]
    out["each"] = dots
    return out


def lines(res: dict) -> list[str]:
    """What to say about it."""
    w, h = res["image_size"]
    of = f"{res['seen']} of {res['dots']} dots"
    text = [f"{of} were seen. The calibration did not use them"]
    for d in res["each"]:
        if d["reason"]:
            text.append("- not seen, projector px {:.0f},{:.0f}: {}".format(*d["projector_px"], d["reason"]))
    if res["seen"]:
        text.append("distance between where a dot is and where the calibration expects it"
                    + (" (only the dots that were seen: NOT a result)" if res["reason"] else "") + ":")
        for key, unit in zip(UNITS, (f"camera px ({w}x{h})", "projector px", "cm on the wall")):
            text.append("  mean of {} {mean:.2f}, median {median:.2f}, 95 % below {p95:.2f}, largest {max:.2f} ".format(
                of, **res[f"of_seen_{key}"]) + unit)
        text.append(f"THE METRES ARE NOT CHECKED: {METRES}")
        one = ("- far off, unlike the others: projector px {:.0f},{:.0f} by {:.1f} camera px. Another light, a "
               "reflection, somebody in the picture, the edge of a bright sheet under it?")
        if len(res["far_off"]) >= MIN_PART:                        # they can be the ones that are still in place
            one = "- unlike the others: projector px {:.0f},{:.0f}"
            text.append(f"{len(res['far_off'])} dots are unlike the others. Was the camera, the projector or the table "
                        "bumped during the check? Then run it again. Or was somebody in the picture?")
        text += [one.format(*d["projector_px"], d["camera_err_px"]) for d in res["each"]
                 if d["projector_px"] in res["far_off"]]
    if res["reason"]:
        return text + [f"NO RESULT: {res['reason']}"]
    mean = res["ac_6_1"]["mean_px"]
    text.append(f"FOR AC-6.1: mean of {of} {mean:.{4 if abs(mean - GATE_PX) < 0.01 else 2}f} camera px in a picture "
                f"{GATE_WIDTH} px wide, the limit is {GATE_PX:.0f}: "
                f"{'within the limit' if res['ac_6_1']['within_limit'] else 'OVER THE LIMIT'}. For this calibration only")
    half, (dx, dy) = res["of_seen_camera_err_px"]["median"], res["common_shift_px"]
    if math.hypot(dx, dy) > OWN_PX and res["with_this_shift"] >= TOGETHER * res["seen"]:
        text.append(f"MOVED: {res['with_this_shift']} of the {res['seen']} dots are off by about the same, "
                    f"{abs(dx):.1f} camera px to the {'right' if dx > 0 else 'left'} and {abs(dy):.1f} "
                    f"{'down' if dy > 0 else 'up'}. Was the camera or the projector moved, or the projector's mode "
                    "changed? Calibrating again takes it away")
    elif half > OWN_PX:
        text.append(f"NOT IN PLACE: half of the dots are more than {half:.1f} camera px off, and not all the same way. "
                    "Was the camera or the projector turned or zoomed? Calibrating again takes that away. A lens that "
                    "bends lines it does not")
    return text


def main(a) -> int:
    def run():
        visit = hardware.Visit(a.run)
        calib = visit.room("--calib", a.calib)
        room, used, state = hardware.read_room(calib), evidence.describe(calib), hardware.origin(calib)[0]
        out = visit.name(a.out, "dots")
        a.webcam = room["webcam"] if a.webcam is None else a.webcam
        if a.webcam != room["webcam"]:
            print(hardware.OTHER_WEBCAM.format(a.webcam))
        if a.width is None and a.height is None:                       # the pixels must be those of the calibration
            a.width, a.height = room["image_size"]
        hardware.open_windows(a)
        cap, _, frames = hardware.open_source(a)
        seen: dict = {}
        try:
            if (first := next(frames, None)) is None:
                raise hardware.CameraStopped("the camera stopped")
            same_size(first[1], room["image_size"])            # a mistake in the command begins no visit
            visit.begin()
            print(f"projecting {COLS * ROWS} dots: keep the camera still and stay out of the picture")
            res = check(hardware.pattern_capture(app.watched(frames, seen), a.settle_ms / 1000), room,
                        hardware.slower(a.settle_ms))
        except hardware.CameraStopped as e:
            raise Refused(f"no result: {e}") from e
        finally:
            cap.release()
        print("\n".join([app.camera_line(seen), *lines(res)]))
        lost = None
        if out and not (lost := hardware.save(out, res)):
            visit.record(out, "dots", res["reason"], calibration=used, settings={
                "webcam": a.webcam, "display": a.display, "display_pos": a.display_pos, "picture": res["image_size"],
                "settle_ms": a.settle_ms, "calibration_manifest": state, "camera": app.camera_line(seen)})
        if res["reason"] or lost:
            raise Refused("; ".join(filter(None, (res["reason"], lost))))
    return hardware._exit("dot-check", run, projector="dot-check", new=a.run == "new")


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
