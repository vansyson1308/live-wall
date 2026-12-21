"""Glass-to-glass latency from a slow-motion phone video (M3 tool used in M6). Agent-owned.

analyze_video(path, led_roi, wall_roi) -> {"events": [{"t_event_s": float, "latency_ms": float}], ...}
led_roi / wall_roi = (x, y, w, h) in video pixels (as the video is displayed): the LED the system
watches and the wall patch the projector lights in response. Gates AC-3.10-3.12
(docs/ACCEPTANCE.md section 3), procedure in docs/HARDWARE_RUNBOOK.md.

Method. The video is read once, one frame at a time; only the mean light of the two regions is kept
per frame. Every dark -> bright edge is timed at the START of its rise by glass2glass.analyse_rises:
a frame integrates light over its exposure, so the partly lit first frame says when inside that
exposure the light came on. A press is an LED rise; its response is the first wall rise before the
next press, however long that takes. Latency = start of wall rise - start of LED rise.

Clock. Latency is only as good as the video's clock, and slow-motion files often lie: 240 frames per
second stored as a 30 fps file. The capture rate comes from, in this order: the `capture_fps`
argument; the com.android.capture.fps tag that Android writes; the file's own frame times, if they
say MIN_CAPTURE_FPS or more (real time). Anything else is refused ("capture_rate_unknown"), and so
is a contradiction between these sources. As an independent check, the wall can only light up on
the projector's refresh: if its onsets fall on a grid of twice `display_hz`, the clock runs at half
speed (e.g. filmed at 120, given as 240) and the video is refused. `clock` in the result says which
source was used and whether the refresh confirmed it. A frame's time is the START of its exposure;
`t_event_s` counts from the start of the first frame, on the capture clock.

Light. The fit needs levels proportional to light; phones store gamma-encoded ones. The file's
colour tag (colr box) says which curve; without a tag the levels are taken as they are, with a
warning (latencies then came out 0.4 ms short on average, up to 0.9 ms, in test videos). Slow drift of
the phone's exposure is divided out with the picture around the two regions.

Refusals. Nothing is guessed: a press that cannot be timed goes to `refused` with its time and reason and
is counted in `summary`; a video that cannot be used gives no events and a `reason`. Limits that
the video cannot show are in `warnings`. Known limits (errors measured on 240 fps test videos):
- Exposure shorter than the frame interval (normal in good light): light that comes on while the
  shutter is closed is placed in the middle of the gap. Hardly any bias in the latency (< 0.6 ms), but each
  fast edge is off by up to +-(frame interval - exposure) / 2 = 2 ms. If `exposure_s` is not given, `t_event_s` is
  also late, on average by 1.6 ms (shutter open half the frame) to 2.6 ms (a tenth); LED and wall alike, so
  the latency is not affected.
- Rolling shutter: rows are read one after the other, so a height difference between LED and
  patch in the picture shifts every latency by up to `rolling_shutter_ms_max`. Film them level.
- Over-exposed region: its partly lit frame saturates and the edge is timed up to a frame interval
  early. An over-exposed LED makes latencies too long, an over-exposed patch too SHORT. Warned.
- A patch that lights up within one frame (DLP) at a fixed point of the phone's frame: the start
  inside that frame cannot be told from a slower rise; latencies up to 2.7 ms too short. Warned.
- A patch that lights up along a curve and not a straight line: S-shaped rises of 8 / 16 ms are timed
  1 / 2 ms late, an exponential one (time constant 1-3 ms) 0.2-1.7 ms early. Not detected.
- Strong compression (H.264 at CRF 35, as after a messenger): 1-2 ms too long on average, p95 error
  3-4.5 ms, single presses 7 ms. Not detected: use the phone's original file.
- Automatic exposure that reacts to the LED or the patch: p95 error 2 ms, single presses 4.6 ms. Only slow
  or large changes are warned about: lock the exposure.
- Lamps that flicker with the mains can make the video unusable (refused).
"""
from __future__ import annotations

import os
import struct

import cv2
import numpy as np

from livewall.latency.glass2glass import analyse_rises, two_levels

MIN_CAPTURE_FPS = 100.0    # slower video cannot time an edge to a few ms, and 25-60 fps files are usually slowed down
RATE_TOL = 0.02            # capture rates closer than this are the same rate
MIN_NOISE = 0.01           # level error the fit allows for (fraction of the step): ~1 grey level in 100; codecs
                           # quantise and repeat still regions, so frame differences do not show it
MIN_STEP_GREY = 5.0        # smallest dark -> bright step (grey levels of 255) that counts as a light going on
GAIN_WINDOW_S = 2.0        # exposure drift is followed over this long; shorter changes (the patch lighting the room) are not
MIN_BACKGROUND = 0.002     # mean light (0..1) of the rest of the picture below which it says nothing about the exposure
MAX_DRIFT = 1.25           # exposure drift (highest / lowest gain) above which the phone's exposure was not locked
MIN_PRESS_GAP_S = 0.2      # LED rises closer than this are one press: a bouncing contact or a double press
MIN_LATENCY_S = 0.005      # no camera + projector answers faster; the LED shining on the wall region does
CLIP_GREY, CLIP_FRACTION = 250, 0.1   # over-exposed: more than this share of the lit region at or above this level
MIN_LAG_PRESSES = 8        # presses needed to compare "answers its own press" with "answers an earlier one"
GRID_FALSE_ALARM = 1e-3    # chance of seeing a refresh grid in onsets that have none


# ---------- what the file says about itself ----------
_TRANSFER_CODES = {1: "bt709", 6: "bt709", 14: "bt709", 15: "bt709", 13: "srgb", 8: "linear", 4: "gamma22",
                   5: "gamma28", 18: "hlg"}   # ITU-T H.273 transfer characteristics


def _boxes(buf: bytes, lo: int, hi: int):
    """(type, body start, body end) of the MP4 boxes in buf[lo:hi]; stops at the first malformed one."""
    while lo + 8 <= hi:
        size, kind = struct.unpack_from(">I4s", buf, lo)
        head = 8
        if size == 1 and lo + 16 <= hi:
            size, head = struct.unpack_from(">Q", buf, lo + 8)[0], 16
        elif size == 0:
            size = hi - lo
        if size < head or lo + size > hi:
            return
        yield kind, lo + head, lo + size
        lo += size


def _tag_value(buf: bytes, lo: int, hi: int) -> float | None:
    """Number in a metadata `data` box body: type indicator (4 bytes), locale (4), value."""
    kind, raw = struct.unpack_from(">I", buf, lo)[0] & 0xFFFFFF, buf[lo + 8:hi]
    if kind == 23 and len(raw) == 4:
        return float(struct.unpack(">f", raw)[0])
    if kind == 24 and len(raw) == 8:
        return float(struct.unpack(">d", raw)[0])
    if kind in (21, 22) and raw:
        return float(int.from_bytes(raw, "big", signed=kind == 21))
    return float(raw.decode("utf-8")) if kind == 1 else None


def _meta_capture_fps(buf: bytes, lo: int, hi: int) -> float | None:
    """com.android.capture.fps in a `meta` box (keys + ilst); the box may start with version/flags or not."""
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
                if k == b"data" and d - c > 8:
                    return _tag_value(buf, c, d)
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
    fps = info["capture_fps"]
    if fps is not None and not (np.isfinite(fps) and fps > 0):
        info["capture_fps"] = None
    return info


def light_table(transfer: str) -> np.ndarray:
    """Light (0..1) for each 8-bit level under a camera curve: linear, bt709, srgb, gamma22, gamma28, hlg."""
    v = np.arange(256) / 255.0
    if transfer == "linear":
        out = v
    elif transfer == "bt709":
        out = np.where(v < 0.081, v / 4.5, ((v + 0.099) / 1.099) ** (1 / 0.45))
    elif transfer == "srgb":
        out = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    elif transfer in ("gamma22", "gamma28"):
        out = v ** (float(transfer[-2:]) / 10)
    elif transfer == "hlg":
        a, b, c = 0.17883277, 0.28466892, 0.55991073
        out = np.where(v <= 0.5, v * v / 3, (np.exp((v - c) / a) + b) / 12)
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
    """Per-frame file times (s), mean light of the rest of the picture and, per named region, mean light,
    mean grey level and share of clipped pixels: ({"pts", "size", "expected_frames", "background",
    name: {"light", "grey", "clip"}}, None) or (None, reason). One frame is in memory at a time."""
    if not os.path.isfile(path):
        return None, "file_not_found"
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None, "unreadable_file"
        out: dict = {"pts": [], "background": [], "size": None, "expected_frames": int(max(cap.get(cv2.CAP_PROP_FRAME_COUNT), 0))}
        rows: dict = {k: [] for k in rois}
        boxes: dict = {}
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if out["size"] is None:
                h, w = img.shape[:2]
                out["size"] = (w, h)
                for k, roi in rois.items():
                    boxes[k] = _check_roi(roi, w, h)
                    if boxes[k] is None:
                        return None, f"{k}_roi_outside_picture"
                step = max(min(w, h) // 60, 1)              # every step-th pixel, regions and a margin round them left out
                rest = np.ones((h, w), bool)
                for x, y, rw, rh in boxes.values():
                    rest[max(y - rh // 2, 0):y + rh + rh // 2, max(x - rw // 2, 0):x + rw + rw // 2] = False
                rest = rest[::step, ::step]
            elif img.shape[:2] != (out["size"][1], out["size"][0]):
                return None, "picture_size_changes"
            out["pts"].append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
            out["background"].append(float(table[img[::step, ::step][rest]].mean()) if rest.any() else 0.0)
            for k, (x, y, rw, rh) in boxes.items():
                p = img[y:y + rh, x:x + rw]
                rows[k].append((float(table[p].mean()), float(p.mean()), float((p.max(-1) >= CLIP_GREY).mean())))
    finally:
        cap.release()
    if not out["pts"]:
        return None, "unreadable_file"
    out["pts"], out["background"] = np.array(out["pts"]), np.array(out["background"])
    for k, r in rows.items():
        out[k] = dict(zip(("light", "grey", "clip"), np.array(r).T))
    return out, None


def frame_clock(pts, capture_fps: float | None = None, tag_fps: float | None = None) -> tuple[np.ndarray | None, dict]:
    """Start-of-exposure time (s, from the first frame) of every frame on the CAPTURE clock, and how
    it was obtained: {"capture_fps", "file_fps", "source": "argument" | "tag" | "file", "slowed_by",
    "dropped_frames", "reason"}; times None when refused (reason).

    File times are used as they are when the file is in real time. A camera's frames are evenly spaced, so
    times that only jitter round an even grid (file ticks of 1/600 s) are put back on it; gaps of
    whole frames are dropped frames. In a slowed-down file only an even grid can be scaled: uneven
    times there mean mixed speeds and are refused."""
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
    for v in (capture_fps, tag_fps):
        if v is not None and not (np.isfinite(v) and v > 0):
            return refuse("bad_capture_fps")
    if capture_fps is not None and tag_fps is not None and abs(capture_fps / tag_fps - 1) > RATE_TOL:
        return refuse("capture_fps_contradicts_tag")
    rate, info["source"] = ((capture_fps, "argument") if capture_fps is not None else (tag_fps, "tag")
                            if tag_fps is not None else (info["file_fps"], "file"))
    if rate < MIN_CAPTURE_FPS:
        return refuse("capture_rate_unknown" if info["source"] == "file" else "capture_rate_too_low")
    slowed = rate / info["file_fps"]
    if slowed < 1 - RATE_TOL:
        return refuse("file_faster_than_capture_fps")
    if slowed <= 1 + RATE_TOL:
        info["capture_fps"], info["slowed_by"] = info["file_fps"], 1.0       # the file's own rate is the finer number
        return ((n * period) if even else pts - pts[0]), info
    if not even:
        return refuse("uneven_frame_times_in_slowed_file")
    info["capture_fps"], info["slowed_by"] = float(rate), float(slowed)
    return n / rate, info


def hidden_rise(rises: dict, period: float) -> bool:
    """True if the edges rise within about one frame and always at the same point of the frame (a refresh
    rate that divides the frame rate). Every edge then shows the same single partly lit frame, which a
    later step and an earlier, slower rise explain equally well; the fit answers in between."""
    on = rises["onsets"][np.isfinite(rises["onsets"])]
    if len(on) < 2 or rises["rise_s"] is None or rises["rise_s"] > 1.3 * period:
        return False
    return bool(np.abs(np.exp(2j * np.pi * on / period).mean()) > 0.8)


def exposure_gain(background, period: float) -> np.ndarray:
    """Slow drift of the phone's exposure (1 = median) from the picture outside the two regions: a centred
    running median over GAIN_WINDOW_S (shorter towards the ends, so that it does not lag there). The
    patch lighting up the room for less than half of the time does not count. All ones if the rest of
    the picture is black."""
    b = np.asarray(background, float)
    if not len(b) or np.median(b) < MIN_BACKGROUND:
        return np.ones(len(b))
    half = max(int(round(GAIN_WINDOW_S / 2 / period)), 1)
    knots = np.unique(np.r_[np.arange(0, len(b), max(half // 8, 1)), len(b) - 1])
    level = []
    for k in knots:
        m = min(half, max(k, 2), max(len(b) - 1 - k, 2))
        level.append(np.median(b[max(k - m, 0):k + m + 1]))
    gain = np.interp(np.arange(len(b)), knots, level)
    return np.maximum(gain / np.median(gain), 1e-3)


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
        if trials * np.exp(-len(r) * agree[k] ** 2) < GRID_FALSE_ALARM:
            return float(grid[k])
    return None


# ---------- presses and responses ----------
def answered_press(press, wall) -> tuple[int, dict]:
    """Which press the wall answers: 0 = the last one before it, 1 = the one before that (the delay is
    longer than the time between presses), -1 = the next one (the wall comes first: regions
    swapped). The right pairing gives similar delays, a wrong one adds the spread of the press
    intervals. Returns (lag, {lag: (median delay, spread)}); lag 0 unless another one has less than
    half its spread."""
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


def pair_presses(t, led: dict, wall: dict, period: float) -> tuple[list, list, int]:
    """Match LED rises to wall rises (both from analyse_rises on frame times t). Returns events
    [{"t_event_s", "latency_ms"}], refused [{"t_event_s", "reason"}] and the number of wall rises that
    answer no press. Refused presses: led_* / wall_* (that edge could not be timed),
    led_double_rise, frames_dropped_at_led / _at_wall, no_response, video_ends_before_response,
    response_too_early, two_responses_after_unanswered_press."""
    def where(x):   # time of each rise: its onset, or where it crosses half height if it could not be timed
        return np.where(np.isfinite(x["onsets"]), x["onsets"], x["crossings"])

    t = np.asarray(t, float)
    gap = np.flatnonzero(np.diff(t) > 1.5 * period)

    def dropped(rises, k):
        a, b = where(rises)[k] - period, rises["crossings"][k] + period
        return bool(np.any((t[gap] < b) & (t[gap + 1] > a)))

    pos, wpos = where(led), where(wall)
    new = np.flatnonzero(np.r_[True, np.diff(pos) >= MIN_PRESS_GAP_S]) if len(pos) else np.zeros(0, int)
    ends = np.r_[pos[new[1:]], np.inf] if len(new) else np.zeros(0)
    events, refused, used, unanswered = [], [], 0, False
    for j, i in enumerate(new):
        rises = (new[j + 1] if j + 1 < len(new) else len(pos)) - i
        w = np.flatnonzero((wpos >= pos[i] - MIN_LATENCY_S) & (wpos < ends[j] - MIN_LATENCY_S))
        used += min(len(w), 1)
        why = None
        if led["reasons"][i]:
            why = "led_" + led["reasons"][i]
        elif rises > 1:
            why = "led_double_rise"
        elif dropped(led, i):
            why = "frames_dropped_at_led"
        elif not len(w):
            why = "video_ends_before_response" if j == len(new) - 1 and t[-1] - pos[i] < 1.0 else "no_response"
        elif unanswered and len(w) > 1:
            why = "two_responses_after_unanswered_press"      # the first may be the late answer to the previous press
        elif wall["reasons"][w[0]]:
            why = "wall_" + wall["reasons"][w[0]]
        elif dropped(wall, w[0]):
            why = "frames_dropped_at_wall"
        elif wpos[w[0]] - pos[i] < MIN_LATENCY_S:
            why = "response_too_early"
        unanswered = not len(w)
        if why:
            refused.append({"t_event_s": float(pos[i]), "reason": why})
        else:
            events.append({"t_event_s": float(pos[i]), "latency_ms": float((wpos[w[0]] - pos[i]) * 1000)})
    return events, refused, len(wpos) - used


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


def _step_grey(grey: np.ndarray) -> float:
    low, high = two_levels(grey)
    return high - low


def analyze_video(path: str, led_roi, wall_roi, capture_fps: float | None = None, exposure_s: float | None = None,
                  transfer: str | None = None, display_hz: float = 60.0) -> dict:
    """Latency of every LED press in the video (module docstring). capture_fps: rate the phone filmed at,
    needed when the file does not tell; exposure_s: shutter time if known (default: the whole frame
    interval); transfer: camera curve (see light_table) if the file has no or a wrong colour tag;
    display_hz: refresh rate of the projector.

    Returns {"events", "refused", "summary" (summarise), "unmatched_wall_rises", "clock" (frame_clock
    plus "refresh_hz", "confirmed"), "transfer", "exposure_drift", "rolling_shutter_ms_max", "warnings", "reason"}.
    `reason` is None or why the whole video was refused (then there are no events)."""
    out: dict = {"events": [], "refused": [], "summary": summarise([], []), "unmatched_wall_rises": 0, "clock": None,
                 "transfer": None, "exposure_drift": None, "rolling_shutter_ms_max": None, "warnings": [], "reason": None}
    warn = out["warnings"].append

    def refuse(why):      # no latency survives a refused video: its presses are listed as refused for that reason
        out["refused"] = sorted(out["refused"] + [{"t_event_s": e["t_event_s"], "reason": why} for e in out["events"]],
                                key=lambda e: e["t_event_s"])
        out.update(events=[], summary=summarise([], out["refused"]), reason=why)
        return out

    tags = container_info(path)
    out["transfer"] = transfer or tags["transfer"] or "linear"
    try:
        table = light_table(out["transfer"])
    except ValueError:
        return refuse("unknown_transfer")
    if not (transfer or tags["transfer"]):
        warn("no colour tag in the file: grey levels taken as proportional to light; if the video is gamma-encoded, "
             "latencies come out up to about 1 ms short (pass transfer='bt709')")
    sig, why = read_signals(path, {"led": led_roi, "wall": wall_roi}, table)
    if sig is None:
        return refuse(why)
    if len(sig["pts"]) < 0.98 * sig["expected_frames"]:
        warn(f"only {len(sig['pts'])} of {sig['expected_frames']} frames could be read: the end of the video is missing")
    t, clock = frame_clock(sig["pts"], capture_fps, tags["capture_fps"])
    out["clock"] = clock | {"refresh_hz": None, "confirmed": False}
    if t is None:
        return refuse(clock["reason"])
    period = 1 / clock["capture_fps"]
    if not (np.isfinite(display_hz) and display_hz > 0):
        return refuse("bad_display_hz")
    if exposure_s is not None and not 0 < exposure_s <= period * (1 + RATE_TOL):
        return refuse("bad_exposure")
    expo = period if exposure_s is None else float(exposure_s)
    for k in ("led", "wall"):
        if not _step_grey(sig[k]["grey"]) >= MIN_STEP_GREY:
            return refuse(f"{k}_never_lights_up")
    gain = exposure_gain(sig["background"], period)
    out["exposure_drift"] = float(gain.max() / gain.min())
    if out["exposure_drift"] > MAX_DRIFT:
        warn(f"the phone's exposure drifts by a factor {out['exposure_drift']:.2f} (corrected from the background): lock it")
    centre = t + expo / 2                      # analyse_rises wants the middle of the exposure
    rises = {k: analyse_rises(centre, sig[k]["light"] / gain, expo, min_noise=MIN_NOISE) for k in ("led", "wall")}
    for k, r in rises.items():
        if r["reason"]:
            return refuse(f"{k}_{r['reason']}")

    out["events"], out["refused"], out["unmatched_wall_rises"] = pair_presses(centre, rises["led"], rises["wall"], period)
    out["summary"] = summarise(out["events"], out["refused"])
    s = out["summary"]
    if not s["n_presses"]:
        return refuse("no_led_press")

    # the clock, checked against the projector's refresh
    hz = refresh_grid(rises["wall"]["onsets"], display_hz, clock["capture_fps"])
    out["clock"]["refresh_hz"] = hz
    if hz is not None and hz > 1.5 * display_hz:
        warn(f"the wall lights up on a {hz:.1f} Hz grid, twice the {display_hz:g} Hz refresh: the real capture rate is probably "
             f"half of {clock['capture_fps']:.0f} fps (for a {2 * display_hz:g} Hz projector pass display_hz={2 * display_hz:g})")
        return refuse("clock_contradicts_refresh")
    out["clock"]["confirmed"] = hz is not None and hz > 0.75 * display_hz
    if hz is not None and not out["clock"]["confirmed"]:
        warn(f"the wall lights up on a {hz:.1f} Hz grid, half of the {display_hz:g} Hz refresh: either the app draws every "
             "second refresh, or the real capture rate is twice the one used and the true latency half")
    elif hz is None:
        warn(f"capture rate {clock['capture_fps']:.1f} fps (from the {clock['source']}) not confirmed by the projector's refresh")

    # does the wall answer the press before it?
    press = np.array(sorted(e["t_event_s"] for e in out["events"] + out["refused"]))
    wall_t = np.where(np.isfinite(rises["wall"]["onsets"]), rises["wall"]["onsets"], rises["wall"]["crossings"])
    lag, delays = answered_press(press, wall_t)
    if lag:
        warn(f"the wall follows an earlier press by {delays[lag][0] * 1000:.0f} ms, longer than the time between presses: "
             "press less often and film again" if lag > 0 else
             f"the wall lights up {-delays[lag][0] * 1000:.0f} ms before the LED: are the two regions swapped?")
        return refuse("response_slower_than_presses" if lag > 0 else "wall_before_led")
    if any(delays[m][1] < 2 * delays[0][1] for m in (-1, 1) if m in delays):
        warn("presses too evenly spaced to prove that the wall answers the press before it: it could be one press late or, "
             "with the regions swapped, early; press at uneven intervals")

    # what the numbers do not cover
    if hidden_rise(rises["wall"], period):
        warn("the wall lights up within one frame and always at the same point of the frame: latencies may be up to about "
             f"{0.7 * period * 1000:.1f} ms too short")
    silent = s["refused_reasons"].get("no_response", 0)
    if silent:
        warn(f"{silent} of {s['n_presses']} presses got no response: the percentiles describe answered presses only")
    for k in ("led", "wall"):
        lit = sig[k]["grey"] > np.mean(two_levels(sig[k]["grey"]))
        if lit.any() and np.median(sig[k]["clip"][lit]) > CLIP_FRACTION:
            warn(f"{k} region over-exposed: its onsets are up to {period * 1000:.1f} ms early; lower the phone's exposure")
    w, h = sig["size"]
    dx, dy = (abs((led_roi[a] + led_roi[a + 2] / 2) - (wall_roi[a] + wall_roi[a + 2] / 2)) for a in (0, 1))
    out["rolling_shutter_ms_max"] = float((dy / h if w >= h else dx / w) * period * 1000)
    if out["rolling_shutter_ms_max"] > 1.0:
        warn(f"LED and patch sit at different heights in the picture: rolling shutter may shift every latency by up to "
             f"{out['rolling_shutter_ms_max']:.1f} ms")
    return out
