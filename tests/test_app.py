"""Unit tests for the screen demo app (livewall/app.py), its CLI and Overlay's gap handling.
Tests may use the synthetic renderer; the app itself may not (boundary test in test_harness.py)."""
import json

import cv2
import numpy as np
import pytest

from livewall import app
from livewall.__main__ import APP_MODES, build_parser, main
from livewall.geometry import make_wall_camera
from livewall.overlay import VEL, Overlay
from livewall.synth.render import render_clip
from livewall.synth.scenes import default_scenes
from livewall.synth.suites import CLEAN, iter_suite


@pytest.fixture(scope="module")
def clip():
    cam = make_wall_camera()
    fr = list(render_clip(default_scenes(0)["projectile"], cam, 60.0, CLEAN, 0))[:40]
    return cam, fr


def _src(fr):
    return [(f.t, f.image.copy()) for f in fr]


def _drawn(i, o):  # the bench's criterion (bench_app)
    return o is not None and o.shape == i.shape and np.mean(np.any(o != i, axis=2)) > 0.002


# ---------------------------------------------------------------- run()
def test_run_one_output_per_input_draws_and_times(clip):
    _, fr = clip
    src = _src(fr)
    before = [im.copy() for _, im in src]
    st = app.run(iter(src), headless=True, max_frames=len(src))
    assert st["frames"] == len(src) == len(st["out_frames"]) == len(st["frame_ms"])
    assert np.mean([_drawn(i, o) for (_, i), o in zip(src, st["out_frames"])]) >= 0.9
    assert all(np.isfinite(m) and m > 0 for m in st["frame_ms"])
    assert all(np.array_equal(a, b) for a, b in zip(before, (im for _, im in src)))  # drew on copies
    assert st["n_shown"] > 0.8 * len(src)


def test_run_shows_wall_metres_with_a_calibrated_wall(clip):
    cam, fr = clip
    st = app.run(iter(_src(fr)), headless=True, max_frames=len(fr), wall=cam)
    err = [np.linalg.norm(np.subtract(s, f.gt_m)) for s, f in zip(st["shown"], fr)
           if s is not None and f.visible]
    assert len(err) > 0.8 * len(fr)
    assert np.median(err) < 0.02          # metres, clean clip


def test_only_a_real_calibration_tells_the_tracker_how_large_the_ball_is(clip, monkeypatch):
    """The uncalibrated view assumes a wall width: a radius from it could be wrong by any factor."""
    cam, fr = clip
    asked, make = [], app.make_tracker
    monkeypatch.setattr(app, "make_tracker", lambda *a: asked.append(make(*a)) or asked[-1])
    app.run(iter(_src(fr[:1])), headless=True, max_frames=1)
    app.run(iter(_src(fr[:1])), headless=True, max_frames=1, wall=cam)
    app.run(iter(_src(fr[:1])), headless=True, max_frames=1, wall=lambda w, h: cam)
    corners = np.float32([[0, 0], [app.PROJ_W, 0], [app.PROJ_W, app.PROJ_H], [0, app.PROJ_H]])
    wall = np.float32(cam.to_img([[0.5, 2.0], [3.5, 2.0], [3.5, 0.3], [0.5, 0.3]]))
    app.ProjectorRenderer(cv2.getPerspectiveTransform(corners, wall), cam, ball_radius_m=0.05)    # always calibrated
    mid = cam.to_img([[cam.width_m / 2, cam.height_m / 2]])[0]
    assert not hasattr(asked[0], "wall_r")
    r = [None] + [t.wall_r(mid) for t in asked[1:]]
    assert r[1] == r[2] == pytest.approx(0.033 * cam.px_per_m(), rel=0.03)
    assert r[3] == pytest.approx(r[1] * 0.05 / 0.033)


def test_run_stops_at_max_frames_without_overconsuming(clip):
    _, fr = clip
    pulled = []

    def gen():
        for t, im in _src(fr):
            pulled.append(t)
            yield t, im
    st = app.run(gen(), headless=True, max_frames=5)
    assert st["frames"] == 5 and len(pulled) == 5 and len(st["out_frames"]) == 5


def test_run_keeps_no_frames_unless_bounded(clip):
    _, fr = clip
    assert app.run(iter(_src(fr[:3])), headless=True)["out_frames"] == []           # unbounded: none kept
    assert app.run(iter(_src(fr[:3])), headless=True, max_frames=3, keep_frames=False)["out_frames"] == []
    assert len(app.run(iter(_src(fr[:3])), headless=True, keep_frames=True)["out_frames"]) == 3


def test_run_when_the_camera_changes_its_picture_size(clip):
    """Metres of the first size would be wrong for the second: a new wall mapping, or a refusal if it was given."""
    cam, fr = clip
    small = [(t, cv2.resize(im, (640, 360)) if t > fr[19].t else im) for t, im in _src(fr)]
    asked = []

    def wall(w, h):
        asked.append((w, h))
        return app.default_wall(w, h)
    st = app.run(iter(small), headless=True, max_frames=len(small), wall=wall)
    assert asked == [(960, 540), (640, 360)] and st["frames"] == len(small)
    assert [o.shape[:2] for o in st["out_frames"][18:22]] == [(540, 960)] * 2 + [(360, 640)] * 2
    with pytest.raises(ValueError, match="changed size from 960x540 to 640x360"):
        app.run(iter(small), headless=True, max_frames=len(small), wall=cam)


def test_modes_off_and_walk(clip):
    _, fr = clip
    src = _src(fr[:5])
    off = app.run(iter(src), headless=True, max_frames=5, mode="off", hud=False)
    assert all(np.array_equal(i, o) for (_, i), o in zip(src, off["out_frames"])) and off["n_shown"] == 0
    walk = app.run(iter(src), headless=True, max_frames=5, mode="walk", hud=False)
    assert walk["n_shown"] == 0 and all(_drawn(i, o) for (_, i), o in zip(src, walk["out_frames"]))


def test_bad_mode_and_unknown_tracker(clip):
    _, fr = clip
    with pytest.raises(ValueError):
        app.run(iter(_src(fr[:2])), mode="dance")
    with pytest.raises(ValueError, match="unknown tracker"):
        app.run(iter(_src(fr[:2])), headless=True, max_frames=2, tracker="nope")


def test_gray_frames_are_accepted():
    g = np.zeros((60, 80), np.uint8)
    st = app.run(iter([(0.0, g), (1 / 60, g)]), headless=True, max_frames=2)
    assert st["frames"] == 2 and st["out_frames"][0].shape == (60, 80, 3)


def test_hud_lines_report_timing_scale_and_keys():
    st = app.AppState()
    lines = app.hud_lines(st, [1.0, 2.0, 3.0], "ball", "scale assumed: view 4 m wide (uncalibrated)", keys=True)
    assert "p50 2.0 ms" in lines[0] and "last 3 frames" in lines[0]
    assert "uncalibrated" in lines[1] and "q/Esc" in lines[2]
    assert len(app.hud_lines(st, [], "", "x", keys=False)) == 2
    live = app.hud_lines(st, [1.0], "ball", "x", keys=True, recent_submit_ms=[10.0, 20.0, 30.0], fps=29.97)
    assert "capture->screen p50 20.0 ms" in live[1] and "display 30.0 fps" in live[1] and len(live) == 4


def test_display_fps():
    assert app.display_fps([0.0, 1 / 30, 2 / 30, 3 / 30]) == pytest.approx(30.0)
    assert app.display_fps([1.0]) is None and app.display_fps([2.0, 2.0]) is None


# ---------------------------------------------------------------- what is shown on a miss
def _vel_pixels_outside_panel(inp, out, panel=(20, 20, 300, 140)):
    changed = np.any(out != inp, axis=2)
    vel = changed & np.all(np.abs(out.astype(int) - np.array(VEL)) <= 30, axis=2)
    x0, y0, w, h = panel
    vel[y0:y0 + h + 1, x0:x0 + w + 1] = False
    return int(vel.sum())


def test_no_velocity_arrow_on_frames_without_a_ball():
    cam = make_wall_camera()
    checked = 0
    for k, (name, sc, nuis, seed) in enumerate(iter_suite("S3_occlusion", (0,))):
        if k >= 2:
            break
        src = [(f.t, f.image.copy()) for f in render_clip(sc, cam, 60.0, nuis, seed)]
        st = app.run(iter(src), headless=True, max_frames=len(src), wall=cam, hud=False)
        tracked = False
        for s, (_, im), o in zip(st["shown"], src, st["out_frames"]):
            tracked |= s is not None
            if tracked and s is None:
                checked += 1
                assert _vel_pixels_outside_panel(im, o) == 0, name
    assert checked > 5        # the occlusion clips do have misses after the track started


def test_overlay_end_run_drops_arrow_breaks_lines_and_scrolls_graph():
    to_px = lambda xy: np.asarray(xy, float) * 100.0          # noqa: E731
    panel = (0, 300, 90, 90)
    ov = Overlay(to_px, panel=panel)                           # no gap_s: end_run alone must break
    for i in range(10):
        ov.push(i / 60, (1.0 + 0.02 * i, 1.0), (1.2, 0.0))
    blank = np.zeros((400, 400, 3), np.uint8)
    assert _vel_pixels_outside_panel(blank, ov.draw(blank.copy()), panel) > 0   # arrow while tracked
    ov.end_run(1.0)
    img = ov.draw(blank.copy())
    assert _vel_pixels_outside_panel(blank, img, panel) == 0                    # no stale arrow
    graph = img[panel[1]:panel[1] + panel[3] + 1, panel[0]:panel[0] + panel[2] + 1]
    newest_x = int((9 / 60 - 1.0 + ov.graph_seconds) / ov.graph_seconds * panel[2])
    assert graph[:, :newest_x + 1].any(axis=2).any()
    assert not np.any(graph[:, newest_x + 3:panel[2] - 1] != 40)               # right edge = now: empty
    ov.push(1.02, (3.0, 1.0), None)
    ov.push(1.04, (3.02, 1.0), (1.0, 0.0))
    img = ov.draw(blank.copy())
    assert not img[100, 200].any() and img[100, 110].any()    # no trail line across the miss
    # speed samples around the miss: first sample after it has no velocity, the line still breaks
    assert ov._runs([8 / 60, 9 / 60, 1.04]) == [slice(0, 2)]


def test_overlay_end_run_forgets_old_samples():
    ov = Overlay(lambda xy: np.asarray(xy, float) * 100.0)
    for i in range(5):
        ov.push(i / 60, (1.0, 1.0), None)
    ov.end_run(10.0)
    assert len(ov.trail) == len(ov.trail_t) == len(ov.series) == 0


def test_uncalibrated_frames_carry_a_permanent_tag():
    blank = [(i / 60, np.full((360, 640, 3), 90, np.uint8)) for i in range(3)]
    top_right = (slice(0, 30), slice(330, 640))               # right of the graph panel
    tagged = app.run(iter(blank), headless=True, max_frames=3, hud=False)["out_frames"]
    assert all(np.any(o[top_right] != 90) for o in tagged)
    calibrated = app.run(iter(blank), headless=True, max_frames=3, hud=False,
                         wall=app.default_wall(640, 360))["out_frames"]
    assert all(not np.any(o[top_right] != 90) for o in calibrated)


# ---------------------------------------------------------------- keyboard and window loop
def test_handle_key():
    st = app.AppState()
    assert app.handle_key(-1, st).mode == "throw" and not st.quit
    assert [app.handle_key(ord("m"), st).mode for _ in range(3)] == ["walk", "off", "throw"]
    assert app.handle_key(ord("h"), st).hud is False and app.handle_key(ord("H"), st).hud is True
    assert app.handle_key(ord("f"), st).fullscreen is True
    assert app.handle_key(ord("x"), st).quit is False
    assert app.handle_key(ord("q"), app.AppState()).quit
    assert app.handle_key(27, app.AppState()).quit


class _FakeGui:
    def __init__(self, monkeypatch, keys, visible=None):
        self.keys, self.visible = list(keys), list(visible or [])
        self.shown, self.props, self.destroyed, self.waits = [], [], 0, []
        monkeypatch.setattr(app, "gui_problem", lambda *a, **k: None)
        monkeypatch.setattr(app.cv2, "namedWindow", lambda *a, **k: None)
        monkeypatch.setattr(app.cv2, "setWindowProperty", lambda *a: self.props.append(a))
        monkeypatch.setattr(app.cv2, "imshow", lambda name, img: self.shown.append(img))
        monkeypatch.setattr(app.cv2, "waitKey", self._wait)
        monkeypatch.setattr(app.cv2, "getWindowProperty",
                            lambda *a: self.visible.pop(0) if self.visible else 1.0)
        monkeypatch.setattr(app.cv2, "destroyWindow", lambda *a: setattr(self, "destroyed", self.destroyed + 1))

    def _wait(self, ms):
        self.waits.append(ms)
        return self.keys.pop(0) if self.keys else -1


def test_live_source_is_never_paced(clip, monkeypatch):
    """A live camera stamped on arrival must not wait for the first frame's extra latency."""
    _, fr = clip
    gui = _FakeGui(monkeypatch, [])
    ticks = {"now": 100.0}

    def clock():                       # every call: +5 ms; the first frames are much later than t
        ticks["now"] += 0.005
        return ticks["now"]
    src = [(100.0 + 0.150 * (i == 0) + i / 30, im) for i, (_, im) in enumerate(_src(fr[:8]))]
    src[0] = (100.0, src[0][1])        # first frame shown 150+ ms after it arrived
    st = app.run(iter(src), headless=False, live=True, clock=clock)
    assert gui.waits == [1] * 8
    assert len(st["submit_ms"]) == 8 and all(np.isfinite(st["submit_ms"]))


def test_recorded_source_is_paced_to_its_timestamps(clip, monkeypatch):
    _, fr = clip
    gui = _FakeGui(monkeypatch, [])
    st = app.run(iter(_src(fr[:4])), headless=False, pace=True, clock=lambda: 5.0)
    assert gui.waits == [1, 16, 33, 50] and st["submit_ms"] == []


def test_window_loop_reads_keys(clip, monkeypatch):
    _, fr = clip
    gui = _FakeGui(monkeypatch, [ord("m"), -1, ord("f"), ord("q"), -1])
    st = app.run(iter(_src(fr)), headless=False)
    assert st["frames"] == 4 and len(gui.shown) == 4 and st["out_frames"] == []
    assert st["mode"] == "walk" and gui.destroyed == 1
    assert (app.WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN) in gui.props


def test_window_closed_with_the_mouse_stops(clip, monkeypatch):
    _, fr = clip
    _FakeGui(monkeypatch, [], visible=[1.0, 1.0, 0.0])
    assert app.run(iter(_src(fr)), headless=False)["frames"] == 3


def test_window_property_unsupported_does_not_quit(clip, monkeypatch):
    _, fr = clip
    _FakeGui(monkeypatch, [], visible=[-1.0] * 10)
    assert app.run(iter(_src(fr[:6])), headless=False)["frames"] == 6


# ---------------------------------------------------------------- no GUI
def test_gui_problem_detection():
    none = "  Video I/O:\n  GUI:                           NONE\n    VTK support: NO\n"
    qt = "  GUI:                           QT5\n"
    assert "no GUI" in app.gui_problem(none, "win32", {})
    assert app.gui_problem(qt, "linux", {}).startswith("no display")
    assert app.gui_problem(qt, "linux", {"DISPLAY": ":0"}) is None
    assert app.gui_problem(qt, "win32", {}) is None
    assert app.gui_problem("no gui line here", "darwin", {}) is None


def test_open_window_failure_tells_how_to_fix(monkeypatch):
    monkeypatch.setattr(app, "gui_problem", lambda *a, **k: "this OpenCV build has no GUI support")
    with pytest.raises(app.GuiUnavailable, match="pip install opencv-python") as e:
        app.open_window()
    msg = str(e.value)
    assert msg.index("pip uninstall -y opencv-python-headless") < msg.index("pip install opencv-python")
    assert "pip uninstall -y opencv-python-headless opencv-python\n" in msg      # one alone leaves cv2 broken
    monkeypatch.setattr(app, "gui_problem", lambda *a, **k: None)

    def boom(*a, **k):
        raise cv2.error("The function is not implemented")
    monkeypatch.setattr(app.cv2, "namedWindow", boom)
    with pytest.raises(app.GuiUnavailable, match="pip install opencv-python"):
        app.open_window()


@pytest.mark.parametrize("platform, there", [("linux", True), ("linux", False), ("win32", True)])
def test_on_linux_the_systems_library_is_loaded_once_before_the_first_window(platform, there, monkeypatch):
    """Else pip's OpenCV loses events, and a window can stay black. Without the library all goes on as before."""
    did = []

    def load(name, mode):
        did.append((name, mode))
        if not there:
            raise OSError(f"{name}: cannot open shared object file")
    monkeypatch.setattr(app, "gui_problem", lambda *a, **k: None)
    monkeypatch.setattr(app.sys, "platform", platform)
    monkeypatch.setattr(app.ctypes, "CDLL", load)
    monkeypatch.setattr(app.cv2, "namedWindow", lambda name, *a: did.append(name))
    monkeypatch.setattr(app.cv2, "setWindowProperty", lambda *a: None)
    app._qt_gets_all_events.cache_clear()
    app.open_window("one")
    app.open_window("two")
    app._qt_gets_all_events.cache_clear()
    assert did == [("libX11-xcb.so.1", app.ctypes.RTLD_GLOBAL)] * (platform == "linux") + ["one", "two"]


def test_cli_without_gui_fails_clearly_before_opening_the_camera(monkeypatch, capsys):
    monkeypatch.setattr(app, "gui_problem", lambda *a, **k: "this OpenCV build has no GUI support")

    def no_camera(*a, **k):
        raise AssertionError("camera opened although no window can be shown")
    monkeypatch.setattr(app.cv2, "VideoCapture", no_camera)
    with pytest.raises(SystemExit) as e:
        main(["app", "--webcam", "0"])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "pip install opencv-python" in err and "--headless" in err


# ---------------------------------------------------------------- CLI
def test_cli_parsing():
    p = build_parser()
    a = p.parse_args(["app"])
    assert (a.webcam, a.video, a.headless, a.mode, a.calib, a.wall_width_m, a.tracker) == \
        (None, None, False, "throw", None, 4.0, "baseline")
    a = p.parse_args(["app", "--webcam", "1", "--headless", "--max-frames", "20", "--mode", "off",
                      "--no-hud", "--wall-width-m", "3.5", "--width", "1280", "--height", "720"])
    assert (a.webcam, a.headless, a.max_frames, a.mode, a.no_hud, a.wall_width_m, a.width, a.height) == \
        (1, True, 20, "off", True, 3.5, 1280, 720)
    assert p.parse_args(["app", "--video", "x.mp4", "--calib", "c.json"]).video == "x.mp4"
    with pytest.raises(SystemExit):
        p.parse_args(["app", "--webcam", "0", "--video", "x.mp4"])
    with pytest.raises(SystemExit):
        p.parse_args(["app", "--mode", "dance"])
    assert APP_MODES == app.MODES
    b = p.parse_args(["bench", "--seeds", "2", "--seed-start", "2000"])   # other commands unchanged
    assert (b.cmd, b.seeds, b.seed_start, b.tracker, b.quiet) == ("bench", 2, 2000, "baseline", False)
    assert p.parse_args(["demo"]).out == "reports/demo.mp4"


def _write_clip(path, n=12, size=(320, 240)):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, size)
    assert vw.isOpened()
    for i in range(n):
        im = np.full((size[1], size[0], 3), 90, np.uint8)
        cv2.circle(im, (40 + 15 * i, 120), 9, (0, 128, 255), -1)
        vw.write(im)
    vw.release()


def test_cli_headless_video_smoke_writes_nothing(tmp_path, monkeypatch, capsys):
    clip_path = tmp_path / "clip.avi"
    _write_clip(clip_path)
    monkeypatch.chdir(tmp_path)

    def no_write(*a, **k):
        raise AssertionError("the app must keep no video (SPEC §8)")
    monkeypatch.setattr(app.cv2, "VideoWriter", no_write)
    monkeypatch.setattr(app.cv2, "imwrite", no_write)
    with pytest.raises(SystemExit) as e:
        main(["app", "--video", str(clip_path), "--headless", "--max-frames", "10"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "10 frames" in out and "no video kept" in out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["clip.avi"]


def test_cli_reports_a_camera_that_does_not_open(monkeypatch, capsys):
    class Closed:
        def isOpened(self):
            return False

        def release(self):
            pass
    monkeypatch.setattr(app.cv2, "VideoCapture", lambda *a, **k: Closed())
    with pytest.raises(SystemExit) as e:
        main(["app", "--webcam", "7", "--headless"])
    assert e.value.code == 2 and "cannot open webcam 7" in capsys.readouterr().err


class _Webcam:
    """Says 60 fps and refuses every wish: works as it is."""
    def __init__(self, fr):
        self.frames, self.asked = [f.image for f in fr], []

    def isOpened(self):
        return True

    def set(self, prop, v):
        self.asked.append((prop, v))
        return False

    def get(self, prop):
        return 60.0

    def grab(self):
        return bool(self.frames)

    def retrieve(self):
        return True, self.frames.pop(0)

    def release(self):
        pass


@pytest.mark.parametrize("size, want", [([], (1280, 720)), (["--width", "640", "--height", "480"], (640, 480))])
def test_cli_asks_the_webcam_and_says_what_it_delivers(clip, monkeypatch, capsys, size, want):
    cap = _Webcam(clip[1][:20])
    monkeypatch.setattr(app.cv2, "VideoCapture", lambda *a, **k: cap)
    run, gaps = app.run, []
    monkeypatch.setattr(app, "run", lambda *a, **k: gaps.append(k["max_gap_s"]) or run(*a, **k))
    with pytest.raises(SystemExit) as e:
        main(["app", "--webcam", "0", "--headless", "--max-frames", "20", *size])
    assert e.value.code == 0 and gaps == [0.05]                        # what a camera of 60 fps gets
    assert cap.asked[0] == (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))       # first: it limits the sizes
    assert cap.asked[1:] == [(cv2.CAP_PROP_FRAME_WIDTH, want[0]), (cv2.CAP_PROP_FRAME_HEIGHT, want[1]),
                             (cv2.CAP_PROP_FPS, 60)]
    out = capsys.readouterr().out
    assert "camera 960x540 at " in out and "20 frames" in out


def test_camera_line():
    seen = {}
    frames = [(t, np.zeros((72, 128, 3), np.uint8)) for t in (0.0, 0.02, 0.04, 0.10)]
    assert app.camera_line(seen) == "camera rate unknown" and len(list(app.watched(frames, seen))) == 4
    assert app.camera_line(seen) == "camera 128x72 at 30.0 fps, longest gap 60 ms"


def test_cli_unknown_tracker_is_reported_before_the_camera(monkeypatch, capsys):
    monkeypatch.setattr(app.cv2, "VideoCapture", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    with pytest.raises(SystemExit) as e:
        main(["app", "--tracker", "nope", "--headless"])
    assert e.value.code == 2 and "unknown tracker 'nope'" in capsys.readouterr().err


def test_cli_bad_calibration_is_reported_before_window_and_camera(tmp_path, monkeypatch, capsys):
    bad = tmp_path / "calib.json"
    bad.write_text(json.dumps({"wall_points": [[0, 0], [1, 0]], "image_points": [[0, 0], [9, 0]]}))

    def never(*a, **k):
        raise AssertionError("opened before the calibration was checked")
    monkeypatch.setattr(app, "open_window", never)
    monkeypatch.setattr(app.cv2, "VideoCapture", never)
    with pytest.raises(SystemExit) as e:
        main(["app", "--webcam", "0", "--calib", str(bad)])
    assert e.value.code == 2 and ">= 4 points" in capsys.readouterr().err


def test_cli_calibration_of_another_aspect_ratio_is_refused(tmp_path, capsys):
    clip_path = tmp_path / "clip.avi"
    _write_clip(clip_path, n=3, size=(320, 240))                # 4:3 frames
    cam = make_wall_camera()
    world = np.array([[0, 0], [4, 0], [4, 2.25], [0, 2.25]], float)
    f = tmp_path / "calib.json"                                 # made on 16:9 frames
    f.write_text(json.dumps({"wall_points": world.tolist(), "image_points": cam.to_img(world).tolist(),
                             "image_size": [960, 540]}))
    with pytest.raises(SystemExit) as e:
        main(["app", "--video", str(clip_path), "--headless", "--calib", str(f)])
    assert e.value.code == 2 and "aspect ratio" in capsys.readouterr().err


def test_capture_frames_timestamps():
    class Cap:
        def __init__(self, n):
            self.n = n

        def grab(self):
            self.n -= 1
            return self.n >= 0

        def retrieve(self):
            return True, np.zeros((4, 4, 3), np.uint8)
    ticks = iter([10.0, 10.04, 10.07])
    assert [t for t, _ in app.capture_frames(Cap(3), live=True, clock=lambda: next(ticks))] == [10.0, 10.04, 10.07]
    assert [t for t, _ in app.capture_frames(Cap(3), live=False, fps=25.0)] == [0.0, 0.04, 0.08]


# ---------------------------------------------------------------- wall mapping
def test_default_wall_is_bottom_left_origin_y_up():
    w = app.default_wall(640, 480, 4.0)
    assert np.allclose(w.to_img(np.array([[0.0, 0.0]])), [[0, 480]])
    assert np.allclose(w.to_img(np.array([[4.0, 3.0]])), [[640, 0]])
    assert w.height_m == pytest.approx(3.0)
    assert np.allclose(w.to_world(w.to_img(np.array([[1.3, 0.7]]))), [[1.3, 0.7]])
    with pytest.raises(ValueError):
        app.default_wall(640, 480, 0.0)


def test_load_wall_points_matrix_and_resize(tmp_path):
    cam = make_wall_camera()
    world = np.array([[0, 0], [4, 0], [4, 2.25], [0, 2.25], [2, 1]], float)
    f = tmp_path / "pts.json"
    f.write_text(json.dumps({"wall_points": world.tolist(), "image_points": cam.to_img(world).tolist(),
                             "image_size": [960, 540]}))
    w = app.load_wall(f, 960, 540)
    assert np.allclose(w.to_img(world), cam.to_img(world), atol=1e-6)
    half = app.load_wall(f, 480, 270)                       # webcam at half resolution
    assert np.allclose(half.to_img(world), cam.to_img(world) / 2, atol=1e-6)
    g = tmp_path / "h.json"
    g.write_text(json.dumps({"H_img_from_world": cam.H_img_from_world.tolist(), "width_m": 4.0, "height_m": 2.25}))
    assert np.allclose(app.load_wall(g, 960, 540).H_img_from_world, cam.H_img_from_world)
    g.write_text(json.dumps({"H_img_from_world": cam.H_img_from_world.tolist(), "width_m": None}))
    w = app.load_wall(g, 960, 540)                             # null = not given: derived from the frame
    assert 3.5 < w.width_m < 5.0 and 2.0 < w.height_m < 2.6
    with pytest.raises(ValueError, match="aspect ratio"):
        app.load_wall(f, 640, 480)


def test_load_wall_refuses_a_horizon_inside_the_frame(tmp_path):
    Hinv = np.array([[0.01, 0, 0], [0, -0.01, 5.4], [0.001, 0, -0.5]])   # w = 0 at u = 500 px
    f = tmp_path / "h.json"
    f.write_text(json.dumps({"H_img_from_world": np.linalg.inv(Hinv).tolist()}))
    with pytest.raises(ValueError, match="horizon"):
        app.load_wall(f, 960, 540)
    assert app.load_wall(f, 400, 300).width_px == 400          # horizon right of a smaller frame


@pytest.mark.parametrize("payload", [
    {"wall_points": [[0, 0], [1, 0], [1, 1]], "image_points": [[0, 0], [9, 0], [9, 9]]},
    {"wall_points": [[0, 0], [1, 0], [2, 0], [3, 0]], "image_points": [[0, 0], [1, 0], [2, 0], [3, 0]]},
    {"H_img_from_world": [[1, 0], [0, 1]]},
    {"H_img_from_world": np.zeros((3, 3)).tolist()},
    {"H_img_from_world": None},
    {"wall_points": [[0, 0], [1, 0], [1, 1], [0, "x"]], "image_points": [[0, 0], [9, 0], [9, 9], [0, 9]]},
    {"H_img_from_world": np.eye(3).tolist(), "width_m": "wide"},
    {"H_img_from_world": np.eye(3).tolist(), "height_m": -1},
    {"H_img_from_world": np.eye(3).tolist(), "image_size": [640]},
    {"H_img_from_world": np.eye(3).tolist(), "image_size": 640},
    {"H_img_from_world": np.eye(3).tolist(), "image_size": [0.4, 0.4]},
    {"H_img_from_world": np.eye(3).tolist(), "image_size": [1280, 0.3]},
    {"something": 1},
    [1, 2, 3],
])
def test_load_wall_rejects_bad_calibrations(tmp_path, payload):
    f = tmp_path / "c.json"
    f.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        app.load_wall(f, 640, 480)


def test_load_wall_unreadable_file(tmp_path):
    with pytest.raises(ValueError):
        app.load_wall(tmp_path / "missing.json", 640, 480)
    (tmp_path / "x.json").write_text("{not json")
    with pytest.raises(ValueError):
        app.load_wall(tmp_path / "x.json", 640, 480)


# ---------------------------------------------------------------- Overlay gaps
def test_overlay_breaks_lines_across_gaps_only_when_asked():
    to_px = lambda xy: np.asarray(xy, float) * 100.0          # noqa: E731
    pts = [(0.00, (1.0, 1.0)), (0.02, (1.2, 1.0)), (1.00, (3.0, 1.0)), (1.02, (3.2, 1.0))]
    imgs = {}
    for gap in (None, 0.25):
        ov = Overlay(to_px, panel=(0, 300, 10, 10), gap_s=gap)
        for t, p in pts:
            ov.push(t, p)
        imgs[gap] = ov.draw(np.zeros((400, 400, 3), np.uint8))
    assert imgs[None][100, 200].any()                   # joined across the 1 s gap (bench behaviour)
    assert not imgs[0.25][100, 200].any()               # broken at the gap
    assert imgs[0.25][100, 110].any() and imgs[0.25][100, 310].any()   # both runs drawn
    assert Overlay(to_px)._runs([0.0, 5.0]) == [slice(0, 2)]
    assert Overlay(to_px, gap_s=1.0)._runs([0.0, 5.0, 5.1, 9.0, 9.1, 9.2]) == [slice(1, 3), slice(3, 6)]
