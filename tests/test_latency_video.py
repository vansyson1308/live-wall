"""Glass-to-glass latency from a phone video: clock, colour curve, pairing, refusals (livewall.latency.video).
Light curves and small videos are made here, not with the bench's generator."""
import re
import struct

import cv2
import numpy as np
import pytest

from livewall.latency import glass2glass as g2g
from livewall.latency import video as V

FPS = 240.0
LED, WALL = (10, 30, 16, 16), (70, 24, 40, 30)
_RNG = np.random.default_rng(42)
PRESS = 0.4 + np.cumsum(_RNG.uniform(0.38, 0.62, 18))      # unevenly pressed, by hand
LAT = _RNG.uniform(0.045, 0.075, 18)
N = len(PRESS)


def onsets_60hz(press=PRESS, lat=LAT, phase=0.0011):
    """Response onsets: the projector's next 60 Hz refresh after press + lat."""
    return np.ceil((np.asarray(press) + lat - phase) * 60) / 60 + phase


def light(on, rise, n, fps=FPS, expo=1.0, lit=0.15, amp=1.0):
    """Mean light per frame of pulses that start at `on` and rise linearly; exposure = expo frame intervals."""
    ts = (np.arange(n)[:, None] + expo * (np.arange(16) + 0.5) / 16) / fps
    s = np.zeros_like(ts)
    for a, b in zip(on, np.broadcast_to(lit, np.shape(on))):
        s = np.maximum(s, np.clip((ts - a) / max(rise, 1e-9), 0, 1) * (ts <= a + b))
    return amp * s.mean(1)


def frames(press=PRESS, wall=None, fps=FPS, extra=0.5, **kw):
    wall = onsets_60hz() if wall is None else wall
    n = int((max(np.max(press), np.max(wall)) + extra) * fps)
    return light(press, 0.0005, n, fps, **kw), light(wall, 0.008, n, fps, **kw)


def fake(monkeypatch, led, wall, pts=None, tags=(None, "bt709"), size=(160, 90), expected=None, background=0.05, clip=0.0):
    """analyze_video on given light curves instead of a file (grey level = 40 + 200 * light)."""
    n = len(led)
    sig = {"pts": np.arange(n) / FPS if pts is None else np.asarray(pts), "size": size, "expected_frames": expected or n,
           "background": np.broadcast_to(np.asarray(background, float), n).copy()}
    for k, s in (("led", led), ("wall", wall)):
        sig[k] = {"light": 0.05 + 0.6 * s, "grey": 40 + 200 * s, "clip": np.where(s > 0.5, clip, 0.0)}
    monkeypatch.setattr(V, "container_info", lambda path: {"capture_fps": tags[0], "transfer": tags[1]})
    monkeypatch.setattr(V, "read_signals", lambda path, rois, table: (sig, None))
    return lambda **kw: V.analyze_video("fake.mp4", LED, WALL, **kw)


def write_video(path, led, wall, fps=FPS, size=(160, 90), noise=2.0):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    rng = np.random.default_rng(0)
    for a, b in zip(led, wall):
        img = np.full((size[1], size[0], 3), 40, np.float32)
        for (x, y, w, h), v in ((LED, 40 + 200 * a), (WALL, 60 + 120 * b)):
            img[y:y + h, x:x + w] = v
        vw.write(np.clip(img + rng.normal(0, noise, img.shape) + 0.5, 0, 255).astype(np.uint8))
    vw.release()
    return str(path)


# ---------- from a file ----------
def test_latencies_from_a_video_file(tmp_path):
    path = write_video(tmp_path / "v.mp4", *frames())
    r = V.analyze_video(path, LED, WALL)
    true = (onsets_60hz() - PRESS) * 1000
    assert r["reason"] is None and r["refused"] == [] and r["unmatched_wall_rises"] == 0
    assert np.allclose([e["t_event_s"] for e in r["events"]], PRESS, atol=5e-4)
    assert np.allclose([e["latency_ms"] for e in r["events"]], true, atol=0.6)
    s = r["summary"]
    assert s["n_presses"] == s["n"] == N and s["n_refused"] == 0
    assert s["median_ms"] == pytest.approx(np.median(true), abs=0.5)
    assert s["p95_ms"] == s["max_ms"] == pytest.approx(true.max(), abs=0.6)      # < 20 presses: the maximum
    assert s["sd_ms"] == pytest.approx(true.std(ddof=1), abs=0.5)
    c = r["clock"]
    assert c["source"] == "file" and abs(c["capture_fps"] - 240) < 0.01 and c["confirmed"]
    assert c["refresh_hz"] == pytest.approx(60, rel=0.01)
    assert r["transfer"] == "linear" and any("no colour tag" in w for w in r["warnings"])


def test_slow_motion_file_needs_the_capture_rate(tmp_path):
    path = write_video(tmp_path / "slow.mp4", *frames(), fps=30.0)         # filmed at 240, stored as 30 fps
    r = V.analyze_video(path, LED, WALL)
    assert r["events"] == [] and r["reason"] == "capture_rate_unknown" and r["clock"]["file_fps"] == pytest.approx(30)
    r = V.analyze_video(path, LED, WALL, capture_fps=240)
    assert np.allclose([e["latency_ms"] for e in r["events"]], (onsets_60hz() - PRESS) * 1000, atol=0.6)
    assert r["clock"]["slowed_by"] == pytest.approx(8) and r["clock"]["source"] == "argument" and r["clock"]["confirmed"]
    # the same file with the tag Android writes
    data = open(path, "rb").read()
    at = data.rfind(b"moov") - 4
    size = struct.unpack_from(">I", data, at)[0]
    assert at + size == len(data)                                        # moov is last: appending moves no media data
    meta = android_meta(240.0)
    open(path, "wb").write(data[:at] + struct.pack(">I", size + len(meta)) + data[at + 4:] + meta)
    assert V.container_info(path)["capture_fps"] == 240.0
    tagged = V.analyze_video(path, LED, WALL)
    assert tagged["events"] == r["events"] and tagged["clock"]["source"] == "tag"
    assert V.analyze_video(path, LED, WALL, capture_fps=120)["reason"] == "capture_fps_contradicts_tag"


def test_unusable_files_and_regions(tmp_path):
    assert V.analyze_video(str(tmp_path / "none.mp4"), LED, WALL)["reason"] == "file_not_found"
    (tmp_path / "junk.mp4").write_bytes(b"not a video" * 50)
    assert V.analyze_video(str(tmp_path / "junk.mp4"), LED, WALL)["reason"] == "unreadable_file"
    still = np.zeros(60)
    path = write_video(tmp_path / "still.mp4", still, still)
    assert V.analyze_video(path, (150, 80, 20, 20), WALL)["reason"] == "led_roi_outside_picture"
    assert V.analyze_video(path, LED, (0, 0, 0, 10))["reason"] == "wall_roi_outside_picture"
    assert V.analyze_video(path, LED, WALL)["reason"] == "led_never_lights_up"
    assert V.analyze_video(path, LED, WALL, transfer="kodak")["reason"] == "unknown_transfer"


def test_only_scalars_per_frame_are_kept(tmp_path):
    led, wall = np.zeros(50), np.repeat([0.0, 1.0], 25)
    path = write_video(tmp_path / "v.mp4", led, wall)
    sig, why = V.read_signals(path, {"led": LED, "wall": WALL}, V.light_table("linear"))
    assert why is None and sig["size"] == (160, 90) and sig["expected_frames"] == 50
    for a in (sig["pts"], sig["background"], *sig["led"].values(), *sig["wall"].values()):
        assert a.shape == (50,)
    assert np.allclose(sig["pts"], np.arange(50) / FPS, atol=1e-4)            # a frame's time is its start
    assert np.allclose(sig["wall"]["grey"][[10, 40]], [60, 180], atol=4) and np.allclose(sig["background"] * 255, 40, atol=4)
    assert V.read_signals(path, {"led": (0, 0, 500, 5)}, V.light_table("linear")) == (None, "led_roi_outside_picture")


def test_check_roi():
    assert V._check_roi((1.2, 2, 3, 4), 10, 10) == (1, 2, 3, 4)
    for bad in ((-1, 0, 3, 3), (8, 0, 3, 3), (0, 0, 3, 0), (0, 0, 3), None, ("a", 0, 1, 1), (float("nan"), 0, 1, 1)):
        assert V._check_roi(bad, 10, 10) is None


# ---------- file tags and colour curve ----------
def box(kind, body):
    return struct.pack(">I4s", 8 + len(body), kind) + body


def android_meta(fps, kind=23, iso=False):
    raw = {23: struct.pack(">f", fps), 24: struct.pack(">d", fps), 1: str(fps).encode(), 21: struct.pack(">i", int(np.nan_to_num(fps)))}[kind]
    names = [b"com.android.version", b"com.android.capture.fps"]
    keys = struct.pack(">II", 0, 2) + b"".join(struct.pack(">I4s", 8 + len(k), b"mdta") + k for k in names)
    item = [box(struct.pack(">I", 1), box(b"data", struct.pack(">II", 1, 0) + b"14")),
            box(struct.pack(">I", 2), box(b"data", struct.pack(">II", kind, 0) + raw))]
    return box(b"meta", (b"\0" * 4 if iso else b"") + box(b"hdlr", b"\0" * 25) + box(b"keys", keys) + box(b"ilst", b"".join(item)))


def colour_track(code):
    entry = box(b"hvc1", b"\0" * 78 + box(b"colr", b"nclx" + struct.pack(">HHH", 1, code, 1) + b"\0"))
    return box(b"trak", box(b"mdia", box(b"minf", box(b"stbl", box(b"stsd", struct.pack(">II", 0, 1) + entry)))))


@pytest.mark.parametrize("kind", [23, 24, 1, 21])
@pytest.mark.parametrize("iso", [False, True])
def test_container_tags(tmp_path, kind, iso):
    f = tmp_path / "t.mp4"
    f.write_bytes(box(b"ftyp", b"isom") + box(b"mdat", b"x" * 100) + box(b"moov", colour_track(18) + android_meta(240.0, kind, iso)))
    assert V.container_info(str(f)) == {"capture_fps": 240.0, "transfer": "hlg"}


def test_container_tags_missing_or_damaged(tmp_path):
    none = {"capture_fps": None, "transfer": None}
    good = box(b"ftyp", b"isom") + box(b"moov", colour_track(1) + android_meta(240.0))
    f = tmp_path / "t.mp4"
    assert V.container_info(str(f)) == none
    f.write_bytes(good)
    assert V.container_info(str(f)) == {"capture_fps": 240.0, "transfer": "bt709"}
    f.write_bytes(box(b"ftyp", b"isom") + box(b"moov", colour_track(2) + android_meta(float("nan"))))
    assert V.container_info(str(f)) == none                               # curve "unspecified", tag not a number
    f.write_bytes(struct.pack(">I4sQ", 1, b"mdat", 20) + b"abcd" + good)     # 64-bit box size
    assert V.container_info(str(f))["capture_fps"] == 240.0
    for cut in range(0, len(good), 7):                                    # never raises on a truncated file
        f.write_bytes(good[:cut])
        assert set(V.container_info(str(f))) == set(none)
    assert list(V._boxes(b"\0\0\0\x04abcd", 0, 8)) == [] and [k for k, _, _ in V._boxes(b"\0\0\0\0abcdefgh", 0, 12)] == [b"abcd"]


def test_light_tables():
    for name in ("linear", "bt709", "srgb", "gamma22", "gamma28", "hlg"):
        t = V.light_table(name)
        assert t.shape == (256,) and t[0] == pytest.approx(0, abs=1e-6) and t[255] == pytest.approx(1, abs=2e-3)
        assert (np.diff(t) > 0).all()
    x = np.linspace(0.02, 1, 50)
    v = np.round(255 * (1.099 * x ** 0.45 - 0.099)).astype(int)              # BT.709 camera curve
    assert np.allclose(V.light_table("bt709")[v], x, atol=0.005)
    with pytest.raises(ValueError):
        V.light_table("kodak")


def test_colour_curve_is_undone_before_timing(monkeypatch):
    led, wall = frames()
    enc = lambda s, lo, hi: 1.099 * (lo + (hi - lo) * s) ** 0.45 - 0.099          # noqa: E731
    err = {}
    for name in ("bt709", "linear"):
        table = V.light_table(name)
        got = [np.interp(255 * enc(s, 0.03, hi), np.arange(256), table) for s, hi in ((led, 0.6), (wall, 0.3))]
        ev = [g2g.analyse_rises((np.arange(len(led)) + 0.5) / FPS, s, min_noise=V.MIN_NOISE)["onsets"] for s in got]
        err[name] = (ev[1] - onsets_60hz()) * 1000
    assert np.abs(err["bt709"]).max() < 0.1 and np.mean(err["linear"]) < -0.3      # untreated: slow rises start early


# ---------- clock ----------
def test_clock_sources_and_refusals():
    real, slow = np.arange(1000) / 240, np.arange(1000) / 30
    t, c = V.frame_clock(real + 5)
    assert np.allclose(t, real) and c["source"] == "file" and c["slowed_by"] == 1 and c["reason"] is None
    for kw, source in ((dict(capture_fps=240), "argument"), (dict(tag_fps=240.0), "tag")):
        t, c = V.frame_clock(slow, **kw)
        assert np.allclose(t, real) and c["source"] == source and c["slowed_by"] == pytest.approx(8)
    # a real-time file keeps its own, finer rate
    t, c = V.frame_clock(np.arange(1000) / 239.6, capture_fps=240)
    assert c["capture_fps"] == pytest.approx(239.6) and np.allclose(t, np.arange(1000) / 239.6)
    for pts, kw, why in ((slow, {}, "capture_rate_unknown"), (slow, dict(capture_fps=60), "capture_rate_too_low"),
                         (real, dict(capture_fps=120), "file_faster_than_capture_fps"),
                         (slow, dict(capture_fps=240, tag_fps=120.0), "capture_fps_contradicts_tag"),
                         (slow, dict(capture_fps=float("nan")), "bad_capture_fps"), (slow, dict(capture_fps=0), "bad_capture_fps"),
                         (np.zeros(100), {}, "bad_frame_times"), (real[:3], {}, "bad_frame_times"),
                         (np.r_[real[:50], np.nan, real[51:]], {}, "bad_frame_times")):
        t, c = V.frame_clock(pts, **kw)
        assert t is None and c["reason"] == why


def test_clock_file_ticks_gaps_and_mixed_speed():
    true = np.arange(2000) / 240
    ticks = np.round(true * 600) / 600                                   # frame times stored in 1/600 s
    t, c = V.frame_clock(ticks)
    assert np.abs(ticks - true).max() > 8e-4 and np.abs(t - true).max() < 1e-4 and c["dropped_frames"] == 0
    keep = np.ones(2000, bool)
    keep[[100, 101, 700]] = False
    for pts, kw in ((true[keep], {}), (true[keep] * 8, dict(capture_fps=240))):
        t, c = V.frame_clock(pts, **kw)
        assert np.allclose(t, true[keep], atol=1e-6) and c["dropped_frames"] == 3
    mixed = np.cumsum(np.where(np.arange(2000) < 1000, 1 / 240, 1 / 170))   # the phone slows down half-way
    t, c = V.frame_clock(mixed)
    assert np.allclose(t, mixed - mixed[0]) and c["reason"] is None         # real time: its own times are right
    assert V.frame_clock(mixed * 8, capture_fps=240)[1]["reason"] == "uneven_frame_times_in_slowed_file"


def test_refresh_grid():
    rng = np.random.default_rng(0)
    k = np.cumsum(rng.integers(25, 40, 40))
    for hz, display in ((60.0, 60.0), (59.94, 60.0), (120.0, 120.0)):
        assert V.refresh_grid(k / hz + rng.normal(0, 3e-4, 40), display, 240) == pytest.approx(hz, rel=2e-3)
    assert V.refresh_grid((2 * k + rng.integers(0, 2, 40)) / 120, 60.0, 240) == pytest.approx(120, rel=2e-3)
    assert V.refresh_grid(k / 30, 60.0, 240) == pytest.approx(30, rel=2e-3)
    assert V.refresh_grid(k[:5] / 60, 60.0, 240) is None                     # too few
    found = [V.refresh_grid(np.cumsum(np.random.default_rng(s).uniform(0.4, 0.6, 40)), 60.0, 240) for s in range(200)]
    assert sum(f is not None for f in found) <= 1                          # random onsets: no grid


def test_wrong_capture_rate_does_not_pass(monkeypatch):
    # filmed at 120 fps, stored as 30, given as 240: the clock runs at double speed and halves every latency
    n = int((PRESS[-1] + 0.6) * 120)
    led, wall = light(PRESS, 0.0005, n, 120), light(onsets_60hz(), 0.008, n, 120)
    r = fake(monkeypatch, led, wall, np.arange(n) / 30)(capture_fps=240)
    assert r["reason"] == "clock_contradicts_refresh" and r["events"] == [] and "120.0 Hz grid" in r["warnings"][-1]
    s = r["summary"]                                                     # no number from a wrong clock survives
    assert s["n"] == 0 and s["median_ms"] is s["p95_ms"] is None
    assert s["refused_reasons"]["clock_contradicts_refresh"] >= N - 2
    # a projector that really runs at 120 Hz is told so by the argument
    r = fake(monkeypatch, led, wall, np.arange(n) / 30)(capture_fps=120)
    assert r["clock"]["confirmed"] and np.allclose([e["latency_ms"] for e in r["events"]], (onsets_60hz() - PRESS) * 1000, atol=1.5)
    # the other way round the latency doubles; the app may also draw at 30 Hz: warned, not refused
    r = fake(monkeypatch, *frames(), np.arange(len(frames()[0])) / 30)(capture_fps=120)
    assert r["reason"] is None and not r["clock"]["confirmed"] and any("half of the 60 Hz refresh" in w for w in r["warnings"])
    # no grid at all: the numbers stand, with the warning
    r = fake(monkeypatch, *frames(wall=PRESS + 0.06 + np.random.default_rng(1).uniform(0, 0.02, N)))()
    assert len(r["events"]) == N and not r["clock"]["confirmed"] and any("not confirmed" in w for w in r["warnings"])


# ---------- presses and responses ----------
def rises(on, crossings=None, reasons=None):
    on = np.asarray(on, float)
    return {"onsets": on, "crossings": on + 0.002 if crossings is None else np.asarray(crossings, float),
            "reasons": reasons or [None] * len(on)}


def test_pairing_reasons():
    t = np.arange(2400) / FPS
    press = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    ev, no, extra = V.pair_presses(t, rises(press), rises(press + 0.07), 1 / FPS)
    assert [e["latency_ms"] for e in ev] == pytest.approx([70] * 6) and no == [] and extra == 0
    # a late response is reported as it is, not cut off by a window
    ev, no, _ = V.pair_presses(t, rises(press), rises(press + [0.07, 0.07, 0.9, 0.07, 0.07, 0.07]), 1 / FPS)
    assert ev[2]["latency_ms"] == pytest.approx(900) and no == []
    # one that comes after the next press leaves both presses open
    ev, no, extra = V.pair_presses(t, rises(press), rises(np.sort(press + [0.07, 0.07, 1.03, 0.07, 0.07, 0.07])), 1 / FPS)
    assert [(e["t_event_s"], e["reason"]) for e in no] == [(3.0, "no_response"), (4.0, "two_responses_after_unanswered_press")]
    assert len(ev) == 4 and extra == 1
    # wall rises that answer nothing: before the first press, a second one after a press
    ev, no, extra = V.pair_presses(t, rises(press), rises(np.sort(np.r_[0.2, press + 0.07, 2.5])), 1 / FPS)
    assert len(ev) == 6 and extra == 2
    # the LED itself lighting the wall region, just before or after the LED's own onset
    ev, no, _ = V.pair_presses(t, rises(press), rises(press + [0.07, 0.001, -0.001, 0.07, 0.07, 0.07]), 1 / FPS)
    assert [e["reason"] for e in no] == ["response_too_early"] * 2 and len(ev) == 4
    # bounce / double press: one refused press, its response not given to anybody else
    ev, no, extra = V.pair_presses(t, rises([1.0, 1.02, 2.0]), rises([1.07, 2.07]), 1 / FPS)
    assert [(e["t_event_s"], e["reason"]) for e in no] == [(1.0, "led_double_rise")] and len(ev) == 1 and extra == 0
    assert V.pair_presses(t, rises([]), rises([]), 1 / FPS) == ([], [], 0)


def test_pairing_untimed_edges_gaps_and_end_of_video():
    t = np.arange(1200) / FPS
    led = rises([1.0, np.nan, 3.0, 4.7], [1.002, 2.002, 3.002, 4.702], [None, "no_plateau", None, None])
    wall = rises([1.07, 2.07, np.nan], [1.074, 2.074, 3.074], [None, None, "low_snr"])
    ev, no, _ = V.pair_presses(t, led, wall, 1 / FPS)
    assert [e["t_event_s"] for e in ev] == [1.0]
    assert [e["reason"] for e in no] == ["led_no_plateau", "wall_low_snr", "video_ends_before_response"]
    assert no[0]["t_event_s"] == pytest.approx(2.002)
    keep = np.ones(1200, bool)
    keep[[int(1.0 * FPS), int(2.073 * FPS)]] = False                       # frames missing in an LED and in a wall rise
    ev, no, _ = V.pair_presses(t[keep], rises([1.0, 2.0, 3.0]), rises([1.07, 2.07, 3.07]), 1 / FPS)
    assert [e["reason"] for e in no] == ["frames_dropped_at_led", "frames_dropped_at_wall"] and len(ev) == 1


def test_answered_press():
    lat = np.random.default_rng(0).normal(0.07, 0.008, N)
    lag, d = V.answered_press(PRESS, PRESS + lat)
    assert lag == 0 and d[0][0] == pytest.approx(0.07, abs=0.01) and d[0][1] < 0.02 < d[1][1]
    lag, d = V.answered_press(PRESS, PRESS + 0.6)
    assert lag == 1 and d[1][0] == pytest.approx(0.6)
    lag, d = V.answered_press(PRESS, PRESS - 0.07)
    assert lag == -1 and d[-1][0] == pytest.approx(-0.07)
    assert V.answered_press(PRESS[:4], PRESS[:4] + 0.6) == (0, {}) and V.answered_press([], []) == (0, {})
    wrong = 0
    for s in range(300):                                                  # 10 % uneven presses, noisy latency: lag 0 stands
        rng = np.random.default_rng(s)
        e = np.cumsum(rng.normal(0.5, 0.05, 40))
        wrong += V.answered_press(e, e + rng.normal(0.07, 0.015, 40))[0] != 0
    assert wrong == 0


def test_response_slower_than_the_presses_is_said_not_hidden(monkeypatch):
    r = fake(monkeypatch, *frames(wall=onsets_60hz(lat=0.65)))()
    assert r["events"] == [] and r["reason"] == "response_slower_than_presses"
    assert len(r["refused"]) == N and r["summary"]["refused_reasons"]["response_slower_than_presses"] == N - 1    # first: no_response
    assert 645 < float(re.search(r"by (\d+) ms", r["warnings"][-1]).group(1)) < 670
    r = fake(monkeypatch, *frames(press=onsets_60hz(), wall=PRESS))()         # regions swapped
    assert r["events"] == [] and r["reason"] == "wall_before_led"
    even = 0.4 + np.arange(12) * 0.5                                       # a metronome: cannot tell one press from the next
    r = fake(monkeypatch, *frames(press=even, wall=onsets_60hz(even, 0.07)))()
    assert len(r["events"]) == 12 and any("too evenly spaced" in w for w in r["warnings"])


# ---------- signals ----------
def test_missing_and_late_responses_are_counted(monkeypatch):
    lat = LAT.copy()
    lat[7] = 0.3
    r = fake(monkeypatch, *frames(wall=np.delete(onsets_60hz(lat=lat), 3)))()
    assert r["refused"] == [{"t_event_s": pytest.approx(PRESS[3], abs=1e-3), "reason": "no_response"}]
    assert r["summary"]["n_presses"] == N and r["summary"]["n"] == N - 1
    assert r["summary"]["refused_reasons"] == {"no_response": 1} and any("got no response" in w for w in r["warnings"])
    assert r["summary"]["max_ms"] == pytest.approx((onsets_60hz(lat=lat) - PRESS)[7] * 1000, abs=0.6)    # 0.3 s, not dropped


def test_led_on_at_the_start_is_not_a_press(monkeypatch):
    r = fake(monkeypatch, *(np.maximum(s, np.arange(len(s)) < 40) for s in frames()))()
    assert r["summary"]["n"] == N and r["refused"] == []


@pytest.mark.parametrize("expo", [0.5, 0.1])
def test_short_exposure_is_unbiased_and_bounded(monkeypatch, expo):
    # shutter open for a part of the frame only: an LED that lights up in between is put in the middle of the gap
    rng = np.random.default_rng(3)
    press = 0.4 + np.cumsum(rng.uniform(0.4, 0.6, 60))
    wall = np.ceil((press + 0.06) * 60) / 60 + 0.0011
    led, w = frames(press, wall, expo=expo)
    true = (wall - press) * 1000
    for known in (None, expo / FPS):
        r = fake(monkeypatch, led, w)(exposure_s=known)
        err = np.array([e["latency_ms"] for e in r["events"]]) - true
        assert len(err) == 60 and abs(err.mean()) < 0.5
        assert np.abs(err).max() < (1 - expo) / FPS / 2 * 1000 + 0.6
    assert fake(monkeypatch, led, w)(exposure_s=0.1)["reason"] == "bad_exposure"


def test_slow_exposure_drift_is_followed(monkeypatch):
    led, wall = frames()
    n = len(led)
    drift = 1 + 0.3 * np.sin(2 * np.pi * np.arange(n) / n)
    gain = V.exposure_gain(0.05 * drift, 1 / FPS)
    assert np.abs(gain / np.median(gain) / (drift / np.median(drift)) - 1).max() < 0.12
    room = 0.05 * (1 + 0.5 * wall)                                          # the patch lights the room: not a drift
    assert np.ptp(V.exposure_gain(room, 1 / FPS)) < 0.02
    assert (V.exposure_gain(np.zeros(50), 1 / FPS) == 1).all() and len(V.exposure_gain([], 1 / FPS)) == 0
    run = fake(monkeypatch, led, wall, background=0.05 * drift)
    sig = V.read_signals("", {}, None)[0]
    for k in ("led", "wall"):
        sig[k]["light"] = (0.25 + 0.3 * (led if k == "led" else wall)) * drift    # bright room: the drift is as large as the step
    r = run()
    assert r["summary"]["n"] == N and r["exposure_drift"] > 1.4 and any("lock it" in w for w in r["warnings"])
    sig["background"][:] = 0.05                                             # without the correction responses go missing
    assert run()["summary"]["n"] < N


def test_warnings_about_what_the_video_cannot_show(monkeypatch):
    led, wall = frames()
    assert fake(monkeypatch, led, wall)()["warnings"] == []
    r = fake(monkeypatch, led, wall, clip=0.5)()
    assert sum("over-exposed" in w for w in r["warnings"]) == 2
    r = fake(monkeypatch, led, wall, expected=2 * len(led))()
    assert any("frames could be read" in w for w in r["warnings"])
    # LED at the top, patch at the bottom of the picture: rolling shutter
    fake(monkeypatch, led, wall)
    r = V.analyze_video("fake.mp4", (10, 0, 16, 10), (70, 70, 40, 20))
    assert r["rolling_shutter_ms_max"] == pytest.approx(75 / 90 / FPS * 1000) and any("rolling shutter" in w for w in r["warnings"])
    # a wall that steps within one frame at a fixed point of the frame
    step = light(onsets_60hz(phase=0.0021), 1e-9, len(led))
    r = fake(monkeypatch, led, step)()
    assert any("within one frame" in w for w in r["warnings"])
    err = np.array([e["latency_ms"] for e in r["events"]]) - (onsets_60hz(phase=0.0021) - PRESS) * 1000
    assert err.min() > -0.7 / FPS * 1000 and err.max() < 0.3           # the bound the warning states


def test_hidden_rise():
    on = np.arange(10) * 0.5 + 0.001
    assert V.hidden_rise({"onsets": on, "rise_s": 0.002}, 1 / FPS)
    assert not V.hidden_rise({"onsets": on, "rise_s": 0.008}, 1 / FPS)          # several frames show the rise
    assert not V.hidden_rise({"onsets": on + np.arange(10) * 4e-4, "rise_s": 0.002}, 1 / FPS)   # phases differ
    assert not V.hidden_rise({"onsets": on[:1], "rise_s": 0.002}, 1 / FPS) and not V.hidden_rise({"onsets": on, "rise_s": None}, 1 / FPS)


def test_bad_arguments(monkeypatch):
    run = fake(monkeypatch, *frames())
    assert run(display_hz=0)["reason"] == "bad_display_hz" and run(exposure_s=-1)["reason"] == "bad_exposure"
    flat = np.zeros(1500)
    assert fake(monkeypatch, frames()[0][:1500], flat)()["reason"] == "wall_never_lights_up"


def test_summary():
    s = V.summarise([{"latency_ms": float(v)} for v in range(1, 41)], [{"reason": "no_response"}] * 2 + [{"reason": "led_double_rise"}])
    assert (s["n_presses"], s["n"], s["n_refused"]) == (43, 40, 3) and s["median_ms"] == 20.5 and s["p95_ms"] == 39.0
    assert s["refused_reasons"] == {"no_response": 2, "led_double_rise": 1}
    assert V.summarise([{"latency_ms": 5.0}], [])["sd_ms"] is None and V.summarise([], [])["p95_ms"] is None


def test_noise_floor_of_the_fit():
    # a compressed video repeats still frames, so its measured noise is 0 while its levels are 0.3 % off
    led = frames()[0]
    t = (np.arange(len(led)) + 0.5) / FPS
    coarse = np.round(led * 150) / 150
    err = {f: np.abs(g2g.analyse_rises(t, coarse, min_noise=f)["onsets"] - PRESS).max() * 1000 for f in (1e-3, V.MIN_NOISE)}
    assert err[V.MIN_NOISE] < 0.3 and err[V.MIN_NOISE] <= err[1e-3]
