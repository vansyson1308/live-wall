"""Glass-to-glass latency from a slow-motion phone video (M3 tool used in M6). Agent-owned.

analyze_video(path, led_roi, wall_roi) -> {"events": [{"t_event_s": float, "latency_ms": float}], ...}
led_roi / wall_roi = (x, y, w, h) in pixels of the video as displayed: the LED the system watches and the
wall patch the projector lights in response. Gates AC-3.10-3.12, procedure in docs/HARDWARE_RUNBOOK.md.

Method. One pass over the video, a few numbers per region and frame. Every dark -> bright edge is timed
at the START of its rise by glass2glass.analyse_rises: a frame integrates light over its exposure, so
the partly lit first frame says when inside that exposure the light came on. A press is an LED rise;
its response is the only wall rise before the next press, however long that takes.

Too good. The hardware gates are judged from `summary`: what makes a number too SHORT is refused or listed in
`summary["may_be_too_good"]`, except the limits below that are not marked "warned", above all the shape of the
patch's rise (a DLP's colour wheel: 2-3 ms). So a pass by less than 4 ms is no proof (240 fps; at 120 fps the wheel
made single presses up to 8.5 ms too short, p95 1.6-2.5). A gate counts as passed only if `reason` is None, every
entry has been checked and `n_presses` is the number really pressed (a press that the film does not show can go
unnoticed). Refused presses are not in the percentiles, even if only a lost frame is to blame (warned).

Clock. Slow-motion files often lie: 240 frames per second stored as a 30 fps file. A file that says
MIN_CAPTURE_FPS or more is in real time: its own times count. A slower one needs the rate it was filmed
at: Android's com.android.capture.fps tag or the `capture_fps` argument. No rate, or any contradiction
between these: refused. The projector's refresh is a second check: responses on a grid of twice
`display_hz` mean a clock at half speed (filmed at 120, given as 240): refused. That cannot prove a
rate typed in by hand: a 30 fps webcam, filmed at 120 and given as 240, shows a 60 Hz grid too. So only
a rate from the file can be `clock_confirmed`. `t_event_s` counts from the first frame, on that clock.

Light. The fit needs levels proportional to light. The file's colour tag (colr box) says how the phone
encoded them; without one they are taken as they are, which makes latencies too short (warned). HDR (HLG, PQ) is
refused: OpenCV 4.10 returns the levels of the file, 5.1 converts them first and clips the bright ones.

Known limits (240 fps test videos; what is not marked "warned" goes unnoticed):
- Short exposure (normal in good light): an edge that falls into the gap between two exposures is put in
  its middle. Shutter open a tenth of the frame: up to 2.6 ms off, the mean up to 1.2 ms, depending on how
  the refresh falls on the frames; 1.6 and 0.3 ms if `exposure_s` is given.
- Light of one region on the other (warned): from a tenth of the step on, the edge fit takes it for the
  foot of the rise. LED on the wall region, 12-20 %: 2-4 ms too SHORT.
- Step below 50 grey levels, small LED in a large region (warned): p95 error 2-10 ms when compressed, worst 19.
- Over-exposed (warned): up to a frame interval early; LED: latency too long, patch: too SHORT.
- Rise of the patch: within one frame at a fixed point of the frame (warned) up to 2.7 ms too short.
  Not warned: S-shaped 8 / 16 ms: 1 / 2 too long; exponential 3 / 6 ms: 1.7 / 2.1 too short, 6 ms with a short
  shutter up to 3.5; DLP colour wheel, 3 steps in 17 ms: 2.6 too short, worst 2.9.
- Late answers to two or more presses in a row, the last one merging with the next press's own (warned: no
  response): from the third press on, each gets the answer to the one before, far too SHORT.
- A last press without an answer in a film that stops within 1 s of it: only `video_ends_before_response`.
- Pictures stored twice or more (warned from 11 presses on): up to one real frame. Now and then repeated, blended,
  or lost without a gap in the file's times: p95 error 2-6 ms, worst 7.
- Strong compression (H.264 CRF 35, as after a messenger): 1-2 ms too long, p95 error 3-4.5, worst 7.
- Automatic exposure that reacts to the light: p95 error 2 ms, worst 4.6. Slow drift: presses go missing
  (warned). Lamps flickering with the mains, 7-15 % peak to peak: single presses off by 2-3 ms.
"""
from __future__ import annotations

import math
import os
import struct

import cv2
import numpy as np

from livewall.latency.glass2glass import analyse_rises, two_levels

MIN_CAPTURE_FPS = 100.0    # slower video cannot time an edge to a few ms, and 25-60 fps files are usually slowed down
RATE_TOL = 0.02            # capture rates closer than this are the same rate
MIN_NOISE = 0.01           # level error the fit allows for (share of the step): codecs quantise and repeat still regions
MIN_STEP_GREY = 5.0        # smallest dark -> bright step (grey levels of 255) that counts as a light going on ...
WEAK_STEP_GREY = 50.0      # ... and that a phone's codec keeps well enough to time: at 40 still errors over 2 ms
MAX_STRAY = 0.05           # the other light's share of a region's step; from 0.1 on the edge fit takes it for the rise
MAX_DRIFT = 1.25           # change of the lit patch (highest / lowest) above which the phone's exposure was not locked
MIN_PRESS_GAP_S = 0.2      # LED rises closer than this are one press: a bouncing contact or a double press
MIN_LATENCY_S = 0.005      # no camera + projector answers faster; the LED shining on the wall region does
MAX_SPREAD_MS = 100.0      # an answer this much over the median is suspect: a steady 15 fps webcam and the refresh explain 83
CLIP_GREY, CLIP_FRACTION = 250, 0.1   # over-exposed: more than this share of the LIT pixels at or above this level
MIN_LAG_PRESSES = 8        # presses needed to compare "answers its own press" with "answers an earlier one"
FALSE_ALARM = 1e-3         # chance of seeing a refresh grid, or repeated frames, where there are none


# ---------- what the file says about itself ----------
_TRANSFER_CODES = {1: "bt709", 6: "bt709", 14: "bt709", 15: "bt709", 13: "srgb", 8: "linear",
                   16: "hdr", 18: "hdr"}   # ITU-T H.273


def _boxes(buf: bytes, lo: int, hi: int):
    """(type, body start, body end) of the MP4 boxes in buf[lo:hi]; stops at the first malformed one."""
    while lo + 8 <= hi:
        size, kind = struct.unpack_from(">I4s", buf, lo)
        if size < 8 or lo + size > hi:
            return
        yield kind, lo + 8, lo + size
        lo += size


def _meta_capture_fps(buf: bytes, lo: int, hi: int) -> float | None:
    """com.android.capture.fps in a `meta` box (keys + ilst); the box may start with version/flags or not.
    Android writes a 32-bit float (type 23); any other type counts as no tag."""
    first = next(_boxes(buf, lo, hi), None)
    kids = {k: (a, b) for k, a, b in _boxes(buf, lo if first and first[0] == b"hdlr" else lo + 4, hi)}
    if b"keys" not in kids or b"ilst" not in kids:
        return None
    a, b = kids[b"keys"]
    a, index, want = a + 8, 1, None
    while a + 8 <= b:
        n = struct.unpack_from(">I", buf, a)[0]
        if n < 8:
            break
        if buf[a + 8:a + n] == b"com.android.capture.fps":
            want = index
        a, index = a + n, index + 1
    for kind, a, b in _boxes(buf, *kids[b"ilst"]):
        if want is not None and struct.unpack(">I", kind)[0] == want:
            for k, c, d in _boxes(buf, a, b):
                if k == b"data" and d - c == 12 and struct.unpack_from(">I", buf, c)[0] == 23:
                    return struct.unpack_from(">f", buf, c + 8)[0]
    return None


def _walk(buf: bytes, lo: int, hi: int, info: dict) -> None:
    for kind, a, b in _boxes(buf, lo, hi):
        if kind in (b"trak", b"mdia", b"minf", b"stbl", b"udta"):
            _walk(buf, a, b, info)
        elif kind == b"meta" and info["capture_fps"] is None:
            info["capture_fps"] = _meta_capture_fps(buf, a, b)
        elif kind == b"stsd":
            for _, c, d in _boxes(buf, a + 8, b):
                for k, e, f in _boxes(buf, c + 78, d):    # 78 bytes: header of a video sample entry
                    if k == b"colr" and f - e >= 10 and buf[e:e + 4] in (b"nclx", b"nclc") and info["transfer"] is None:
                        info["transfer"] = _TRANSFER_CODES.get(struct.unpack_from(">H", buf, e + 6)[0])


def container_info(path: str) -> dict:
    """{"capture_fps": Android's capture-rate tag or None, "transfer": colour curve name or None} of an
    MP4/MOV file; both None for other or damaged files (OpenCV does not expose these)."""
    info = {"capture_fps": None, "transfer": None}
    try:
        with open(path, "rb") as f:
            end, pos = f.seek(0, os.SEEK_END), 0
            while pos + 8 <= end:
                f.seek(pos)
                head = f.read(16)
                size, kind = struct.unpack_from(">I4s", head)
                if size == 1 and len(head) == 16:
                    size = struct.unpack_from(">Q", head, 8)[0]
                size = size or end - pos
                if kind == b"moov" and size <= 1 << 26:
                    f.seek(pos)
                    buf = f.read(size)
                    _, a, b = next(_boxes(buf, 0, len(buf)))
                    _walk(buf, a, b, info)
                if size < 8:
                    break
                pos += size
    except (OSError, struct.error, ValueError, StopIteration):
        pass
    return info


def light_table(transfer: str) -> np.ndarray:
    """Light (0..1) for each 8-bit level under a camera curve: linear, bt709, srgb."""
    v = np.arange(256) / 255.0
    if transfer == "linear":
        out = v
    elif transfer == "bt709":
        out = np.where(v < 0.081, v / 4.5, ((v + 0.099) / 1.099) ** (1 / 0.45))
    elif transfer == "srgb":
        out = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    else:
        raise ValueError(f"unknown transfer curve {transfer!r}")
    return out.astype(np.float32)


# ---------- signals and clock ----------
def _check_roi(roi, w: int, h: int) -> tuple[int, int, int, int] | None:
    """(x, y, w, h) as ints if the region is a non-empty rectangle inside a w x h picture, else None."""
    try:
        x, y, rw, rh = (int(round(float(v))) for v in roi)
    except (TypeError, ValueError, OverflowError):
        return None
    return (x, y, rw, rh) if rw > 0 and rh > 0 and x >= 0 and y >= 0 and x + rw <= w and y + rh <= h else None


def read_signals(path: str, rois: dict, table: np.ndarray) -> tuple[dict | None, str | None]:
    """Per-frame file times (s) and, per named region, mean light, mean grey level and share of clipped
    pixels among the lit ones (the brighter half of the region's range): ({"pts", "size", "expected_frames",
    name: {"light", "grey", "clip"}}, None) or (None, reason). One frame is in memory at a time."""
    if not os.path.isfile(path):
        return None, "file_not_found"
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None, "unreadable_file"
        out: dict = {"pts": [], "size": None, "expected_frames": int(max(cap.get(cv2.CAP_PROP_FRAME_COUNT), 0))}
        rows: dict = {k: [] for k in rois}
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if out["size"] is None:
                out["size"] = img.shape[1::-1]
                boxes = {k: _check_roi(roi, *out["size"]) for k, roi in rois.items()}
                for k in [k for k, b in boxes.items() if b is None]:
                    return None, f"{k}_roi_outside_picture"
            elif img.shape[1::-1] != out["size"]:
                return None, "picture_size_changes"
            out["pts"].append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
            for k, (x, y, rw, rh) in boxes.items():
                p = img[y:y + rh, x:x + rw]
                top = p.max(-1)
                lit = top[top >= (float(top.min()) + float(top.max())) / 2]
                rows[k].append((float(table[p].mean()), float(p.mean()), float((lit >= CLIP_GREY).mean())))
    finally:
        cap.release()
    if not out["pts"]:
        return None, "unreadable_file"
    out["pts"] = np.array(out["pts"])
    for k, r in rows.items():
        out[k] = dict(zip(("light", "grey", "clip"), np.array(r).T))
    return out, None


def frame_clock(pts, capture_fps: float | None = None, tag_fps: float | None = None) -> tuple[np.ndarray | None, dict]:
    """Start-of-exposure time (s, from the first frame) of every frame on the CAPTURE clock (None when refused),
    and {"capture_fps", "file_fps", "source": "argument" | "tag" | "file", "slowed_by", "dropped_frames", "reason"}.

    Times that only jitter round an even grid (file ticks of 1/600 s) are put back on it; gaps of whole
    frames are dropped frames. A slowed-down file with uneven times has mixed speeds and is refused. An export that
    plays its ends at normal speed but has even times is not noticed (p95 at most 0.9 ms too short in simulation)."""
    info = {"capture_fps": None, "file_fps": None, "source": None, "slowed_by": None, "dropped_frames": 0, "reason": None}

    def refuse(why):
        info["reason"] = why
        return None, info

    pts = np.asarray(pts, float)
    d = np.diff(pts)
    if len(pts) < 8 or not np.all(np.isfinite(pts)) or d.min() <= 0:
        return refuse("bad_frame_times")
    mid = d[(d >= np.percentile(d, 10)) & (d <= np.percentile(d, 90))]
    steps = np.maximum(np.round(d / mid.mean()), 1)
    n = np.r_[0.0, np.cumsum(steps)]
    period, start = np.polyfit(n, pts, 1)
    even = np.abs(pts - (start + period * n)).max() < 0.4 * period
    info["file_fps"] = float(1 / period if even else 1 / np.median(d))
    info["dropped_frames"] = int((steps - 1).sum())
    given = [v for v in (capture_fps, tag_fps) if v is not None]
    if not all(np.isfinite(v) and v > 0 for v in given):
        return refuse("bad_capture_fps")
    if len(given) == 2 and abs(capture_fps / tag_fps - 1) > RATE_TOL:
        return refuse("capture_fps_contradicts_tag")
    if info["file_fps"] >= MIN_CAPTURE_FPS:
        if given and abs(given[0] / info["file_fps"] - 1) > RATE_TOL:
            return refuse("capture_fps_contradicts_file")
        info.update(capture_fps=info["file_fps"], source="file", slowed_by=1.0)
        return ((n * period) if even else pts - pts[0]), info
    if not given:
        return refuse("capture_rate_unknown")
    rate = float(given[-1])
    if rate < MIN_CAPTURE_FPS:
        return refuse("capture_rate_too_low")
    if not even:
        return refuse("uneven_frame_times_in_slowed_file")
    info.update(capture_fps=rate, source="argument" if tag_fps is None else "tag", slowed_by=rate / info["file_fps"])
    return n / rate, info


def hidden_rise(rises: dict, period: float) -> bool:
    """True if the edges rise within about one frame and always at the same point of the frame. Each then shows
    the same single partly lit frame, which a later step and an earlier, slower rise explain equally well."""
    on = rises["onsets"][np.isfinite(rises["onsets"])]
    if len(on) < 2 or rises["rise_s"] is None or rises["rise_s"] > 1.3 * period:
        return False
    return bool(np.abs(np.exp(2j * np.pi * on / period).mean()) > 0.8)


def repeated_frames(led: dict, t, frame) -> int:
    """How often each picture is stored (up to 4; 1: no sign of it), from the LED rises and the time and number
    of each frame. Copies: nearly all presses first show a multiple of 2 (3, 4) frames after the one before."""
    c = led["crossings"][np.isfinite(led["crossings"])]
    step = np.diff(np.asarray(frame)[np.searchsorted(t, c)])
    for m in (4, 3, 2):
        hits = int((step % m == 0).sum())      # the 2nd condition bounds the probability of so many by chance
        if hits >= 0.8 * len(step) and math.comb(len(step), hits) * float(m) ** -hits < FALSE_ALARM:
            return m
    return 1


def refresh_grid(onsets, display_hz: float, capture_fps: float) -> float | None:
    """Slowest of display_hz / 2, x 1, x 2 (each +-1%) on whose period the onsets repeat with the same phase, or
    None. The phase agreement R of n onsets with no grid exceeds r with probability exp(-n r^2)
    per independent frequency tried."""
    r = np.asarray(onsets, float)
    r = r[np.isfinite(r)]
    if len(r) < MIN_LAG_PRESSES:
        return None
    span = max(float(np.ptp(r)), 1e-9)
    rates = [display_hz * k for k in (0.5, 1.0, 2.0) if display_hz * k <= 0.55 * capture_fps]   # finer: frame-locked errors
    trials = sum(1 + 0.02 * f * span for f in rates)
    for f in rates:
        grid = np.arange(0.99 * f, 1.01 * f, min(0.1 / span, 0.001 * f))
        agree = np.abs(np.exp(2j * np.pi * grid[:, None] * (r - r.min())).mean(1))
        k = int(agree.argmax())
        if trials * np.exp(-len(r) * agree[k] ** 2) < FALSE_ALARM:
            return float(grid[k])
    return None


# ---------- presses and responses ----------
def answered_press(press, wall) -> tuple[int, dict]:
    """Which press the wall answers: 0 = the last one before it, 1 = the one before that (the delay is longer than
    the time between presses), -1 = the next one (regions swapped). The right pairing gives similar delays, a
    wrong one adds the spread of the press intervals. Returns (lag, {lag: (median delay, spread)}); lag 0
    unless another one has less than half its spread."""
    e, r = np.asarray(press, float), np.asarray(wall, float)
    k = np.searchsorted(e - MIN_LATENCY_S, r, side="right") - 1     # as in pair_presses
    first = np.r_[True, np.diff(k) > 0] if len(k) else np.zeros(0, bool)
    k, r = k[first], r[first]
    out = {}
    for lag in (-1, 0, 1, 2, 3):
        i = k - lag
        ok = (i >= 0) & (i < len(e))
        if ok.sum() >= MIN_LAG_PRESSES:
            delay = r[ok] - e[i[ok]]
            med = float(np.median(delay))
            out[lag] = (med, float(1.4826 * np.median(np.abs(delay - med))))
    best = min(out, key=lambda m: out[m][1]) if out else 0
    return (best if 0 in out and out[best][1] < 0.5 * out[0][1] else 0), out


def _times(rises: dict) -> np.ndarray:
    """Time of each rise: its onset, or where it crosses half height if it could not be timed."""
    return np.where(np.isfinite(rises["onsets"]), rises["onsets"], rises["crossings"])


def pair_presses(t, led: dict, wall: dict, period: float) -> tuple[list, list, int]:
    """Match LED rises to wall rises (both from analyse_rises on frame times t). Returns events [{"t_event_s",
    "latency_ms"}], refused [{"t_event_s", "reason"}] and the number of wall rises that answer no press. Reasons:
    no_response, video_ends_before_response, led_* / wall_* (that edge could not be timed), led_double_rise,
    frames_dropped_at_led / _at_wall, response_too_early, two_responses, may_answer_an_earlier_press.

    The wall has fallen behind when a press gets no answer and a later one gets one too many: everything in
    between may be paired with the answer to the press before it. No surplus (it can merge with
    another flash): at least the next press."""
    t = np.asarray(t, float)
    gap = np.flatnonzero(np.diff(t) > 1.5 * period)

    def dropped(rises, k):
        a, b = _times(rises)[k] - period, rises["crossings"][k] + period
        return bool(np.any((t[gap] < b) & (t[gap + 1] > a)))

    pos, wpos = _times(led), _times(wall)
    new = np.flatnonzero(np.r_[True, np.diff(pos) >= MIN_PRESS_GAP_S]) if len(pos) else np.zeros(0, int)
    ends = np.r_[pos[new[1:]], np.inf] if len(new) else np.zeros(0)
    n_led = np.diff(np.r_[new, len(pos)])
    after = wpos + MIN_LATENCY_S
    answers = [np.flatnonzero((after >= pos[i]) & (after < end)) for i, end in zip(new, ends)]
    n_wall = np.array([len(w) for w in answers], int)
    behind = np.zeros(len(new) + 1, bool)
    for j in np.flatnonzero(n_wall == 0):
        surplus = np.flatnonzero(n_wall[j + 1:] > n_led[j + 1:])
        behind[j + 1:j + 2 + (surplus[0] if len(surplus) else 0)] = True

    events, refused = [], []
    for j, (i, w) in enumerate(zip(new, answers)):
        why = None
        if not len(w):        # first: whatever else is wrong with this press, it has no answer
            why = "video_ends_before_response" if j == len(new) - 1 and t[-1] - pos[i] < 1.0 else "no_response"
        elif led["reasons"][i]:
            why = "led_" + led["reasons"][i]
        elif n_led[j] > 1:
            why = "led_double_rise"
        elif dropped(led, i):
            why = "frames_dropped_at_led"
        elif wpos[w[0]] - pos[i] < MIN_LATENCY_S:
            why = "response_too_early"
        elif len(w) > 1:
            why = "two_responses"
        elif behind[j]:
            why = "may_answer_an_earlier_press"
        elif wall["reasons"][w[0]]:
            why = "wall_" + wall["reasons"][w[0]]
        elif dropped(wall, w[0]):
            why = "frames_dropped_at_wall"
        if why:
            refused.append({"t_event_s": float(pos[i]), "reason": why})
        else:
            events.append({"t_event_s": float(pos[i]), "latency_ms": float((wpos[w[0]] - pos[i]) * 1000)})
    return events, refused, len(wpos) - int((n_wall > 0).sum())


def summarise(events: list, refused: list) -> dict:
    """n, median, p95 and SD (ms) of the timed presses, and how many presses were refused and why.
    p95 is an observed latency, rounded up (with fewer than 20 presses: the maximum); SD needs 2."""
    lat = np.array([e["latency_ms"] for e in events], float)
    why: dict = {}
    for r in refused:
        why[r["reason"]] = why.get(r["reason"], 0) + 1
    return {"n_presses": len(events) + len(refused), "n": len(events),
            "median_ms": float(np.median(lat)) if len(lat) else None,
            "p95_ms": float(np.percentile(lat, 95, method="higher")) if len(lat) else None,
            "sd_ms": float(lat.std(ddof=1)) if len(lat) > 1 else None,
            "max_ms": float(lat.max()) if len(lat) else None,
            "n_refused": len(refused), "refused_reasons": why}


def stray_light(events: list, t, light: dict) -> dict:
    """How much of each region's step is the other's light (median over the presses): how far the wall moves when
    the LED lights up, before its own rise, and the LED when the wall does. t: middle of each frame."""
    moved: dict = {"led": [], "wall": []}
    for e in events:
        a, b = np.searchsorted(t, [e["t_event_s"], e["t_event_s"] + e["latency_ms"] / 1000])
        if b - a >= 5 and a >= 6:
            moved["wall"].append(np.median(light["wall"][a + 2:b - 2]) - np.median(light["wall"][a - 6:a - 2]))
            moved["led"].append(np.median(light["led"][b + 3:b + 7]) - np.median(light["led"][a + 2:b - 2]))
    return {k: float(np.median(m) / np.ptp(two_levels(light[k]))) if m else 0.0 for k, m in moved.items()}


def doubts(out: dict, sig: dict, rises: dict, t, delays: dict, display_hz: float, tagged: bool):
    """What can make the numbers of a video wrong that is not refused, one rule each: yields (a latency may
    come out too SHORT, what to tell the owner). `out` as analyze_video returns it, t: middle of each frame."""
    clock, hz, fps = out["clock"], out["clock"]["refresh_hz"], out["clock"]["capture_fps"]
    frame_ms, n = 1000 / fps, len(out["events"]) + len(out["refused"])
    if clock["source"] == "argument":
        yield True, (f"the capture rate of {fps:.0f} fps was typed in and the film cannot prove it: with a slow webcam (30 or 15 "
                     "fps), a film made at half that rate looks the same and has twice this latency. Check phone and webcam")
    elif hz is None:
        yield True, (f"nothing confirms the capture rate of {fps:.0f} fps (from the {clock['source']}): if the film was made at "
                     f"half of it, the true latency is twice as long. Does the projector run at {display_hz:g} Hz? If not, "
                     "give --display-hz")
    if hz is not None and hz < 0.75 * display_hz:
        yield False, (f"the wall lights up on a {hz:.1f} Hz grid, half of the {display_hz:g} Hz refresh: the system answers at "
                      f"that rate, or the film was made at twice {fps:.0f} fps and the true latency is half")
    if silent := sum(e["reason"] in ("no_response", "led_double_rise") for e in out["refused"]):
        yield True, (f"{silent} of {n} presses got no response or were double: the percentiles leave them out, and if the wall "
                     "fell behind, later answers may be paired with the wrong press")
    if other := sum(e["reason"] not in ("no_response", "led_double_rise", "video_ends_before_response") for e in out["refused"]):
        yield True, f"{other} of {n} presses could not be timed (each has its reason): the percentiles leave them out"
    lat = [e["latency_ms"] for e in out["events"]]
    if lat and max(lat) > np.median(lat) + MAX_SPREAD_MS:
        at = out["events"][int(np.argmax(lat))]["t_event_s"] * clock["slowed_by"]
        yield True, (f"the slowest answer took {max(lat):.0f} ms, the median is {np.median(lat):.0f} ms (press at {at:.1f} s of the "
                     "file): the wall may have fallen behind, and later answers may be paired with the wrong press; or the "
                     "webcam skipped or slowed down (low light)")
    if out["unmatched_wall_rises"]:
        yield True, f"{out['unmatched_wall_rises']} wall rises answer no press: a press was missed, or something else lit the patch"
    if 0 in delays and any(delays[m][1] < 2 * delays[0][1] for m in (-1, 1) if m in delays):
        yield True, ("presses too evenly spaced to prove that the wall answers the press before it: it could be one press late "
                     "or, with the regions swapped, early; press at uneven intervals")
    if hidden_rise(rises["wall"], 1 / fps):
        yield True, ("the wall lights up within one frame and always at the same point of it: latencies may be off by up to "
                     f"about {0.7 * frame_ms:.1f} ms, mostly too short")
    if (copies := repeated_frames(rises["led"], t, np.round((t - t[0]) * fps))) > 1:
        yield True, (f"the LED only ever lights up on every {copies}. picture: the film probably stores each one {copies} times "
                     f"(really {fps / copies:.0f} fps), and latencies are off by up to {copies * frame_ms:.0f} ms either way")
    stray = stray_light(out["events"], t, {k: sig[k]["light"] for k in ("led", "wall")})
    for k, other in (("led", "wall"), ("wall", "LED")):
        if stray[k] > MAX_STRAY:
            yield True, (f"{stray[k]:.0%} of the {k} region's step is light of the {other}: latencies may be off by a few ms, "
                         "mostly too short; shade one from the other")
        low, high = two_levels(sig[k]["grey"])
        if high - low < WEAK_STEP_GREY:
            yield True, (f"the {k} region changes by only {high - low:.0f} grey levels: latencies may be off by several ms; draw "
                         f"the region tightly {'round the LED' if k == 'led' else 'inside the patch'}")
        if np.median(sig[k]["clip"][sig[k]["grey"] > (low + high) / 2]) > CLIP_FRACTION:
            yield k == "wall", f"{k} region over-exposed: latencies up to {frame_ms:.1f} ms too {'long' if k == 'led' else 'short'}"
    if out["rolling_shutter_ms_max"] > 1.0:
        yield True, ("LED and patch sit at different heights: rolling shutter may shift every latency by up to "
                     f"{out['rolling_shutter_ms_max']:.1f} ms either way")
    if not tagged:
        yield True, ("no colour tag in the file: grey levels taken as proportional to light; if the video is gamma-encoded, "
                     "latencies come out up to about 2.5 ms short (if the film is not HDR, give --transfer bt709)")
    if out["exposure_drift"] > MAX_DRIFT:
        yield False, f"the lit patch changes by a factor {out['exposure_drift']:.2f} along the film: lock the phone's exposure"
    if len(t) < 0.98 * sig["expected_frames"]:
        yield False, f"{len(t)} of {sig['expected_frames']} frames were read: a trimmed film, or its end is missing"


def analyze_video(path: str, led_roi, wall_roi, capture_fps: float | None = None, exposure_s: float | None = None,
                  transfer: str | None = None, display_hz: float = 60.0) -> dict:
    """Latency of every LED press in the video (module docstring). capture_fps: rate the phone filmed at, needed when
    the file does not tell; exposure_s: shutter time if known (default: the whole frame interval); transfer: camera
    curve (light_table) if the file has no or a wrong colour tag; display_hz: refresh rate of the projector.

    Returns {"events", "refused", "summary", "unmatched_wall_rises", "clock" (frame_clock plus
    "refresh_hz", "confirmed"), "transfer", "exposure_drift", "rolling_shutter_ms_max", "warnings", "reason"}.
    `summary` = summarise + {"unmatched_wall_rises", "clock_confirmed", "n_warnings", "may_be_too_good" (list)};
    `reason`: None or why the whole video was refused (then there are no events)."""
    out: dict = {"events": [], "refused": [], "summary": None, "unmatched_wall_rises": 0, "clock": None, "transfer": None,
                 "exposure_drift": None, "rolling_shutter_ms_max": None, "warnings": [], "reason": None}
    too_good: list = []

    def finish(why=None, *explain):
        if why:               # no latency survives a refused video: its presses are listed as refused for that reason
            out["refused"] = sorted(out["refused"] + [{"t_event_s": e["t_event_s"], "reason": why} for e in out["events"]],
                                    key=lambda e: e["t_event_s"])
            out.update(events=[], reason=why)
        out["warnings"] += explain
        out["summary"] = summarise(out["events"], out["refused"]) | {
            "unmatched_wall_rises": out["unmatched_wall_rises"], "n_warnings": len(out["warnings"]),
            "clock_confirmed": bool(out["clock"] and out["clock"]["confirmed"]), "may_be_too_good": too_good}
        return out

    tags = container_info(path)
    if tags["transfer"] == "hdr":
        return finish("hdr_video", "the file is HDR (HLG or PQ), and what OpenCV makes of that depends on its version: switch HDR "
                      "off in the phone's camera settings and film again; converting the file does not help")
    out["transfer"] = transfer or tags["transfer"] or "linear"
    try:
        table = light_table(out["transfer"])
    except ValueError:
        return finish("unknown_transfer")
    sig, why = read_signals(path, {"led": led_roi, "wall": wall_roi}, table)
    if sig is None:
        return finish(why)
    t, clock = frame_clock(sig["pts"], capture_fps, tags["capture_fps"])
    out["clock"] = clock | {"refresh_hz": None, "confirmed": False}
    if t is None:
        return finish(clock["reason"])
    period = 1 / clock["capture_fps"]
    if not (np.isfinite(display_hz) and display_hz > 0):
        return finish("bad_display_hz")
    if exposure_s is not None and not 0 < exposure_s <= period * (1 + RATE_TOL):
        return finish("bad_exposure")
    expo = period if exposure_s is None else float(exposure_s)
    for k in ("led", "wall"):
        if not np.ptp(two_levels(sig[k]["grey"])) >= MIN_STEP_GREY:
            return finish(f"{k}_never_lights_up")
    centre = t + expo / 2                      # analyse_rises wants the middle of the exposure
    rises = {k: analyse_rises(centre, sig[k]["light"], expo, min_noise=MIN_NOISE) for k in ("led", "wall")}
    for k, r in rises.items():
        if r["reason"]:
            return finish(f"{k}_{r['reason']}")

    out["events"], out["refused"], out["unmatched_wall_rises"] = pair_presses(centre, rises["led"], rises["wall"], period)
    press = np.array(sorted(e["t_event_s"] for e in out["events"] + out["refused"]))
    if not len(press):
        return finish("no_led_press")

    # the clock against the projector's refresh; does the wall answer the press before it?
    hz = refresh_grid(rises["wall"]["onsets"], display_hz, clock["capture_fps"])
    right = hz is not None and 0.75 < hz / display_hz < 1.5
    out["clock"].update(refresh_hz=hz, confirmed=right and clock["source"] != "argument")
    if hz is not None and hz > 1.5 * display_hz:
        return finish("clock_contradicts_refresh", f"the wall lights up on a {hz:.1f} Hz grid, twice the {display_hz:g} Hz refresh: "
                      f"the film was probably made at half of {clock['capture_fps']:.0f} fps (if the projector really runs at "
                      f"{2 * display_hz:g} Hz, give --display-hz {2 * display_hz:g})")
    lag, delays = answered_press(press, _times(rises["wall"]))
    if lag > 0:
        return finish("response_slower_than_presses", f"the wall follows an earlier press by {delays[lag][0] * 1000:.0f} ms, longer "
                      "than the time between presses: press less often and film again")
    if lag < 0:
        return finish("wall_before_led", f"the wall region lights up {-delays[lag][0] * 1000:.0f} ms before the LED: are the regions "
                      "swapped, or does the LED light up the wall region?")
    w, h = sig["size"]
    dx, dy = (abs((led_roi[a] + led_roi[a + 2] / 2) - (wall_roi[a] + wall_roi[a + 2] / 2)) for a in (0, 1))
    out["rolling_shutter_ms_max"] = float((dy / h if w >= h else dx / w) * period * 1000)
    lit = sig["wall"]["light"][sig["wall"]["light"] > np.mean(two_levels(sig["wall"]["light"]))]
    level = [np.median(c) for c in np.array_split(lit, min(8, len(lit)))]     # of the lit patch, along the film
    out["exposure_drift"] = float(max(level) / min(level))
    for short, text in doubts(out, sig, rises, centre, delays, display_hz, bool(transfer or tags["transfer"])):
        out["warnings"].append(text)
        too_good += [text] if short else []
    return finish()
