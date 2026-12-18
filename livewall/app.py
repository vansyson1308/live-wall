"""Screen demo app (M5, docs/SPEC.md §3, §4.1, §5, §7, §8). Agent-owned (system side). Gates AC-5.6, AC-5.7.

One frame, the same pipeline as the bench (SPEC §3):

    source -> (t_capture_s, bgr)
      -> tracker.update(image, t, None)      livewall.track.REGISTRY[name] (looked up by key only)
      -> wall mapping (image px -> metres)   a homography (WallCamera)
      -> LiveKinematics                      causal velocity; resets after a gap
      -> Overlay drawn on a COPY of the frame (trail, velocity arrow, live graph) + optional HUD

`run(source, headless=True, max_frames=None, ...) -> {"frames", "out_frames", "frame_ms", ...}`
- `source` is any iterable of `(t_capture_s, bgr_image)`; t is monotonic seconds.
- One output frame per input frame. `frame_ms` = software time of each frame, from the frame leaving
  the source to its output image being complete (tracker + mapping + kinematics + overlay + HUD).
  With a live source in window mode the app also records `submit_ms` = capture arrival (the source's
  timestamp, same clock) to render submit (imshow returned), which adds decode/retrieve and imshow
  (SPEC §3). Camera exposure/USB and display scan-out are invisible to software: they are measured
  glass-to-glass (SPEC §7), not here.
- Frames with no position show none of the motion overlay: no velocity arrow, no line across the
  miss, and the graph keeps scrolling with the current time (Overlay.end_run; AGENTS.md rule 7).
- `proj_mask` is None: in screen mode the camera never sees what we draw (SPEC §4.1). Projector mode
  (overlay in projector pixels through livewall.projector) is M6 work and not wired in here.

Command line (`python -m livewall app ...`):
    python -m livewall app --webcam 0                  # laptop webcam, window with camera + overlay
    python -m livewall app --video clip.mp4            # a recorded clip (read only), paced to its fps
    python -m livewall app --video clip.mp4 --headless --max-frames 300   # smoke run, prints timing
Keys: q / Esc quit, m cycles the mode (throw -> walk -> off), h toggles the latency HUD (software ms
and, for a webcam, capture-to-screen ms, p50/p95 over the last 120 frames, and the display rate),
f toggles full screen (drag the window onto a projector's display first to show it there).
A live camera is never paced (waitKey(1)); only a recorded clip is paced to its own timestamps.
- throw: tracks the kit ball (the baseline tracker looks for an orange ball), draws trail, velocity
  arrow and the live height/speed graph.
- walk: placeholder. Walk-the-graph needs the pose model (rtmlib, `pip install -e ".[pose]"`) and is
  not wired into the app yet; the frame says so instead of showing anything made up.
- off: camera image only.

Wall mapping: `--calib FILE.json` holds four or more wall points in metres and their pixels
(`{"wall_points": [[x, y], ...], "image_points": [[u, v], ...], "image_size": [w, h]}`) or a 3x3
`"H_img_from_world"`; optional "width_m"/"height_m". The file is checked before the window and the
camera open; frames of another size are accepted only with the same aspect ratio (pixels rescaled).
Without it the app is UNCALIBRATED: the frame is taken as a fronto-parallel wall `--wall-width-m` wide
(default 4.0 m), origin bottom-left, Y up, and a permanent tag on the frame says the scale is assumed.

Privacy (SPEC §8): the app keeps no video. It never writes frames or clips to disk; output frames are
kept in memory only for short headless runs with `max_frames` set (the bench checks them); a live
session keeps none.

No GUI: the package depends on opencv-python-headless, which cannot open windows. The window mode
then stops with how to switch to the GUI build (see NO_GUI_HELP); `--headless` still works.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from livewall.geometry import WallCamera, apply_h, estimate_homography
from livewall.kinematics import LiveKinematics
from livewall.latency.timing import now_ns
from livewall.overlay import Overlay
from livewall.track import REGISTRY

MODES = ("throw", "walk", "off")
WINDOW = "LiveWall"
HUD_FRAMES = 120            # HUD statistics over the last N frames
DEFAULT_WALL_WIDTH_M = 4.0
TRAIL_GAP_S = 0.25          # break trail/graph lines across longer gaps in the track
ASPECT_TOL = 0.01           # calibration image_size vs frame size: same aspect ratio within 1%
WALK_PLACEHOLDER = ('walk the graph: not in the app yet - needs the pose model '
                    '(pip install -e ".[pose]")')
NO_GUI_HELP = ("The window needs the GUI build of OpenCV instead of opencv-python-headless:\n"
               "    pip uninstall -y opencv-python-headless\n"
               "    pip install opencv-python\n"
               "(both provide the same cv2 module; pip may warn that livewall lists the headless build). "
               "Or run with --headless.")
NO_DISPLAY_HELP = "Run it from a desktop session with a display, or use --headless."


class GuiUnavailable(RuntimeError):
    """cv2 cannot open a window here (headless OpenCV build, or no display)."""


# ---------------------------------------------------------------- window / keyboard
def gui_problem(build_info: str | None = None, platform: str | None = None, env=None) -> str | None:
    """Why no window can be opened here, or None if it should work. Checked without opening one
    (a Qt build without a display aborts the process instead of raising)."""
    bi = cv2.getBuildInformation() if build_info is None else build_info
    for line in bi.splitlines():
        key, _, val = line.strip().partition(":")
        if key.strip() == "GUI":
            if val.strip().upper() == "NONE":
                return "this OpenCV build has no GUI support (opencv-python-headless)"
            break
    plat = sys.platform if platform is None else platform
    env = os.environ if env is None else env
    if plat.startswith("linux") and not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        return "no display (DISPLAY / WAYLAND_DISPLAY not set)"
    return None


def open_window(name: str = WINDOW, fullscreen: bool = False) -> None:
    """Create the output window or raise GuiUnavailable with what to do about it."""
    why = gui_problem()
    if why is not None:
        raise GuiUnavailable(f"cannot open a window: {why}.\n"
                             + (NO_DISPLAY_HELP if why.startswith("no display") else NO_GUI_HELP))
    try:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    except cv2.error as e:
        msg = (str(e).strip().splitlines() or ["cv2 error"])[-1][:200]
        raise GuiUnavailable(f"cannot open a window: cv2.namedWindow failed ({msg}).\n{NO_GUI_HELP}") from e
    set_fullscreen(name, fullscreen)


def set_fullscreen(name: str, on: bool) -> None:
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)


def _close_window(name: str) -> None:
    try:
        cv2.destroyWindow(name)
    except cv2.error:
        pass


@dataclass
class AppState:
    mode: str = "throw"
    hud: bool = True
    fullscreen: bool = False
    quit: bool = False


def handle_key(key: int | None, st: AppState) -> AppState:
    """Apply one key code from cv2.waitKey (-1 = no key): q/Esc quit, m next mode, h HUD, f full screen."""
    if key is None or key < 0:
        return st
    k = chr(key & 0xFF).lower() if (key & 0xFF) != 27 else "esc"
    if k in ("q", "esc"):
        st.quit = True
    elif k == "m":
        st.mode = MODES[(MODES.index(st.mode) + 1) % len(MODES)]
    elif k == "h":
        st.hud = not st.hud
    elif k == "f":
        st.fullscreen = not st.fullscreen
    return st


# ---------------------------------------------------------------- wall mapping
def default_wall(width_px: int, height_px: int, width_m: float = DEFAULT_WALL_WIDTH_M) -> WallCamera:
    """Uncalibrated mapping: the frame shows a fronto-parallel wall `width_m` wide, square pixels,
    origin at the bottom-left corner of the frame, X right, Y up (SPEC §2)."""
    if not (np.isfinite(width_m) and width_m > 0) or width_px <= 0 or height_px <= 0:
        raise ValueError(f"bad default wall: {width_px}x{height_px} px, {width_m} m wide")
    s = width_px / width_m
    H = np.array([[s, 0.0, 0.0], [0.0, -s, float(height_px)], [0.0, 0.0, 1.0]])
    return WallCamera(int(width_px), int(height_px), float(width_m), height_px / s, H)


def _opt_positive(d: dict, key: str) -> float | None:
    v = d.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0:
        raise ValueError(f"{key} must be a positive number")
    return float(v)


def read_calibration(path) -> dict:
    """Read and check a calibration JSON (module docstring) without knowing the frame size.
    Returns {"H": image<-wall 3x3, "image_size": (w, h) or None, "width_m", "height_m"}."""
    try:
        d = json.loads(Path(path).read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"cannot read calibration {path}: {e}") from e
    if not isinstance(d, dict):
        raise ValueError("calibration JSON must be an object")
    try:
        if "H_img_from_world" in d:
            H = np.asarray(d["H_img_from_world"], float)
            if H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-12:
                raise ValueError("H_img_from_world must be a finite, invertible 3x3 matrix")
        elif "wall_points" in d and "image_points" in d:
            w_pts = np.asarray(d["wall_points"], float)
            i_pts = np.asarray(d["image_points"], float)
            if w_pts.ndim != 2 or w_pts.shape[1:] != (2,) or w_pts.shape != i_pts.shape or len(w_pts) < 4:
                raise ValueError("wall_points and image_points must be the same length, >= 4 points of (x, y)")
            if not (np.all(np.isfinite(w_pts)) and np.all(np.isfinite(i_pts))):
                raise ValueError("calibration points must be finite numbers")
            H = estimate_homography(w_pts, i_pts)
        else:
            raise ValueError("calibration JSON needs 'wall_points' + 'image_points' (metres, pixels) "
                             "or 'H_img_from_world'")
        size = d.get("image_size")
        if size is not None:
            size = tuple(float(v) for v in size)
            if len(size) != 2 or not all(np.isfinite(v) and v > 0 for v in size):
                raise ValueError("image_size must be [width, height] in pixels")
        width_m, height_m = _opt_positive(d, "width_m"), _opt_positive(d, "height_m")
    except (TypeError, KeyError) as e:
        raise ValueError(f"malformed calibration {path}: {e}") from e
    return {"H": H, "image_size": size, "width_m": width_m, "height_m": height_m}


def wall_from_calibration(cal: dict, width_px: int, height_px: int) -> WallCamera:
    """WallCamera for frames of width_px x height_px. A calibration made at another size is rescaled
    only if the aspect ratio is the same (otherwise the camera mode crops or stretches: refuse). The
    wall plane's horizon must lie outside the frame."""
    H = np.asarray(cal["H"], float)
    if cal.get("image_size") is not None:
        cw, ch = cal["image_size"]
        sx, sy = width_px / cw, height_px / ch
        if abs(sx / sy - 1.0) > ASPECT_TOL:
            raise ValueError(f"calibration was made at {cw:g}x{ch:g} px but frames are {width_px}x{height_px} "
                             f"(another aspect ratio): recalibrate at this size or request the calibration "
                             f"size with --width/--height")
        H = np.diag([sx, sy, 1.0]) @ H
    Hinv = np.linalg.inv(H)
    corners = np.array([[0, 0], [width_px, 0], [width_px, height_px], [0, height_px]], float)
    w = np.hstack([corners, np.ones((4, 1))]) @ Hinv[2]
    scale = np.abs(Hinv[2, :2]).sum() * max(width_px, height_px) + abs(Hinv[2, 2])
    if not (np.all(w > 0) or np.all(w < 0)) or np.min(np.abs(w)) <= 1e-9 * scale:
        raise ValueError("calibration puts the wall's horizon inside the frame: check the point order "
                         "(wall_points must match image_points)")
    world = apply_h(Hinv, corners)
    width_m = cal.get("width_m") or max(float(world[:, 0].max()), 1e-6)
    height_m = cal.get("height_m") or max(float(world[:, 1].max()), 1e-6)
    return WallCamera(int(width_px), int(height_px), float(width_m), float(height_m), H)


def load_wall(path, width_px: int, height_px: int) -> WallCamera:
    """read_calibration + wall_from_calibration."""
    return wall_from_calibration(read_calibration(path), width_px, height_px)


# ---------------------------------------------------------------- pipeline
class Pipeline:
    """One frame through the system, as in the bench's run_clip (SPEC §3), drawn on a copy."""

    def __init__(self, wall: WallCamera, tracker: str = "baseline", max_gap_s: float = 0.05,
                 trail_gap_s: float = TRAIL_GAP_S, scale_tag: str | None = None):
        if tracker not in REGISTRY:
            raise ValueError(f"unknown tracker {tracker!r}; known: {', '.join(sorted(REGISTRY))}")
        self.wall = wall
        self.tracker = REGISTRY[tracker]()
        self.max_gap_s, self.trail_gap_s = max_gap_s, trail_gap_s
        self.scale_tag = scale_tag
        self.reset()

    def reset(self) -> None:
        if hasattr(self.tracker, "reset"):
            self.tracker.reset()
        self.live = LiveKinematics(max_gap_s=self.max_gap_s)
        self.overlay = Overlay(self.wall.to_img, gap_s=self.trail_gap_s)
        self.shown_m = None
        self.status = ""

    def step(self, t: float, frame: np.ndarray, mode: str = "throw") -> np.ndarray:
        out = frame.copy()
        self.shown_m = None
        if mode == "throw":
            det = self.tracker.update(frame, t, None)
            shown_v = None
            if det is not None:
                self.shown_m = self.wall.to_world(np.asarray(det.px, float)[None])[0]
                if not getattr(det, "predicted", False):
                    shown_v = self.live.push(t, self.shown_m)
                self.overlay.push(t, self.shown_m, shown_v)
            else:
                self.overlay.end_run(t)       # nothing shown: no arrow, no line across the miss
            self.status = ("no ball" if det is None else
                           "ball (coasting)" if getattr(det, "predicted", False) else "ball")
            self.overlay.draw(out)
            if self.scale_tag:
                _tag(out, self.scale_tag)
        elif mode == "walk":
            self.status = "walk placeholder"
            _banner(out, WALK_PLACEHOLDER)
        else:
            self.status = "overlay off"
        return out


def _banner(img: np.ndarray, text: str) -> None:
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    x, y = 20, 40 + h
    cv2.rectangle(img, (x - 8, y - h - 10), (x + w + 8, y + base + 8), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA)


def _tag(img: np.ndarray, text: str) -> None:
    """Small permanent label, top-right (e.g. that the scale is assumed)."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    x = max(4, img.shape[1] - w - 12)
    cv2.rectangle(img, (x - 4, 6), (x + w + 4, 12 + h + base), (0, 0, 0), -1)
    cv2.putText(img, text, (x, 9 + h), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)


def _p50_p95(a) -> str:
    a = np.asarray(a, float)
    return f"p50 {np.percentile(a, 50):.1f} ms  p95 {np.percentile(a, 95):.1f} ms" if a.size else "-"


def display_fps(times) -> float | None:
    """Rate at which frames reached the screen, from the times imshow returned."""
    t = np.asarray(times, float)
    if t.size < 2 or not t[-1] > t[0]:
        return None
    return float((t.size - 1) / (t[-1] - t[0]))


def hud_lines(st: AppState, recent_ms, status: str, scale_note: str, keys: bool,
              recent_submit_ms=None, fps: float | None = None) -> list[str]:
    n = len(recent_ms)
    lines = [f"mode {st.mode} | software {_p50_p95(recent_ms)} (last {n} frames)"]
    shown = []
    if recent_submit_ms is not None and len(recent_submit_ms):
        shown.append(f"capture->screen {_p50_p95(recent_submit_ms)}")
    if fps is not None:
        shown.append(f"display {fps:.1f} fps")
    if shown:
        lines.append(" | ".join(shown))
    lines.append(f"{status or '-'} | {scale_note}")
    if keys:
        lines.append("q/Esc quit  m mode  h HUD  f full screen")
    return lines


def draw_hud(img: np.ndarray, lines: list[str]) -> None:
    h = img.shape[0]
    y = h - 12 - 22 * (len(lines) - 1)
    width = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for s in lines)
    cv2.rectangle(img, (8, y - 18), (24 + width, h - 4), (0, 0, 0), -1)
    for s in lines:
        cv2.putText(img, s, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        y += 22


def _resolve_wall(wall, frame: np.ndarray, wall_width_m: float) -> WallCamera:
    h, w = frame.shape[:2]
    if wall is None:
        return default_wall(w, h, wall_width_m)
    return wall(w, h) if callable(wall) else wall


def run(source, headless: bool = True, max_frames: int | None = None, *, tracker: str = "baseline",
        wall=None, wall_width_m: float = DEFAULT_WALL_WIDTH_M, mode: str = "throw", hud: bool = True,
        keep_frames: bool | None = None, max_gap_s: float = 0.05, trail_gap_s: float = TRAIL_GAP_S,
        fullscreen: bool = False, window: str = WINDOW, scale_note: str | None = None,
        live: bool = False, pace: bool = False, clock=time.perf_counter) -> dict:
    """Run the screen demo on `source` (iterable of (t_capture_s, bgr)). See the module docstring.

    wall: a WallCamera, a callable (width_px, height_px) -> WallCamera, or None (uncalibrated
    default, `wall_width_m` wide, tagged on the frame). keep_frames: keep output frames in memory
    (default: only for headless runs with max_frames set). Window mode (headless=False) shows each
    output frame and reads the keyboard (handle_key). live: the source's timestamps come from `clock`
    (a camera stamped on arrival); in window mode capture->screen latency is then recorded. pace: wait
    until each frame's own timestamp (recorded clips only; never for a live camera, which waits 1 ms).

    Returns {"frames": n, "out_frames": [...], "frame_ms": [...], "submit_ms": [...] (live window
    mode), "display_fps", "n_shown": frames with a shown ball position, "shown": per-frame (x, y)
    metres or None (only when frames are kept), "mode"}.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    keep = (headless and max_frames is not None) if keep_frames is None else bool(keep_frames)
    scale_tag = None
    if wall is None:
        scale_tag = f"UNCALIBRATED: scale assumed ({wall_width_m:g} m view)"
    if scale_note is None:
        scale_note = ("scale from calibration" if wall is not None
                      else f"scale assumed: view {wall_width_m:g} m wide (uncalibrated)")
    st = AppState(mode=mode, hud=hud, fullscreen=fullscreen)
    out_frames, frame_ms, submit_ms, shown = [], [], [], []
    recent = deque(maxlen=HUD_FRAMES)
    recent_submit = deque(maxlen=HUD_FRAMES)
    shown_at = deque(maxlen=HUD_FRAMES)
    n = n_shown = 0
    pipe = None
    t_src0 = t_wall0 = None
    seen_visible = False
    if not headless:
        open_window(window, fullscreen)
    it = iter(source)
    try:
        while max_frames is None or n < max_frames:
            try:
                t, frame = next(it)
            except StopIteration:
                break
            t = float(t)
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            if pipe is None:
                pipe = Pipeline(_resolve_wall(wall, frame, wall_width_m), tracker, max_gap_s, trail_gap_s,
                                scale_tag)
            t0 = now_ns()
            out = pipe.step(t, frame, st.mode)
            if st.hud:
                draw_hud(out, hud_lines(st, recent, pipe.status, scale_note, keys=not headless,
                                        recent_submit_ms=recent_submit if live and not headless else None,
                                        fps=None if headless else display_fps(shown_at)))
            ms = (now_ns() - t0) / 1e6
            frame_ms.append(ms)
            recent.append(ms)
            n += 1
            n_shown += pipe.shown_m is not None
            if keep:
                out_frames.append(out)
                shown.append(None if pipe.shown_m is None else (float(pipe.shown_m[0]), float(pipe.shown_m[1])))
            if headless:
                continue
            cv2.imshow(window, out)
            now = clock()
            shown_at.append(now)
            if live:
                submit_ms.append((now - t) * 1000.0)
                recent_submit.append(submit_ms[-1])
            wait = 1
            if pace:          # recorded clip: show each frame at its own time (never for a live camera)
                if t_src0 is None:
                    t_src0, t_wall0 = t, now
                wait = min(max(1, int(((t - t_src0) - (clock() - t_wall0)) * 1000)), 1000)
            prev_mode, prev_fs = st.mode, st.fullscreen
            handle_key(cv2.waitKey(wait), st)
            if st.mode != prev_mode:
                pipe.reset()
            if st.fullscreen != prev_fs:
                set_fullscreen(window, st.fullscreen)
            if st.quit:
                break
            try:   # closed with the mouse; only trusted once the backend has reported "visible"
                vis = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                vis = -1
            if vis >= 1:
                seen_visible = True
            elif seen_visible:
                break
    except KeyboardInterrupt:   # Ctrl-C ends a live session like q; headless callers get it raised
        if headless:
            raise
    finally:
        if not headless:
            _close_window(window)
    return {"frames": n, "out_frames": out_frames, "frame_ms": frame_ms, "submit_ms": submit_ms,
            "display_fps": None if headless else display_fps(shown_at), "n_shown": n_shown,
            "shown": shown, "mode": st.mode}


# ---------------------------------------------------------------- sources and CLI
def capture_frames(cap, live: bool = True, fps: float = 30.0, clock=time.perf_counter):
    """Yield (t_s, bgr) from an opened cv2.VideoCapture. Live camera: t = monotonic clock when the
    frame arrives (grab returns), the closest software-visible stamp to capture. Recorded file:
    t = index / fps of the file, so its own timing is kept."""
    i = 0
    while True:
        if not cap.grab():
            return
        t = clock() if live else i / fps
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            return
        yield t, frame
        i += 1


def cli_main(a) -> int:
    """`python -m livewall app` (arguments parsed in livewall/__main__.py). Returns the exit code.
    Everything that can be checked (tracker key, calibration file, window) is checked before the
    camera opens."""
    if a.tracker not in REGISTRY:
        print(f"livewall app: unknown tracker {a.tracker!r}; known: {', '.join(sorted(REGISTRY))}",
              file=sys.stderr)
        return 2
    cal = None
    if a.calib:
        try:
            cal = read_calibration(a.calib)
            if cal["image_size"] is not None:        # full check at the size it was made for
                wall_from_calibration(cal, *(int(round(v)) for v in cal["image_size"]))
        except ValueError as e:
            print(f"livewall app: {e}", file=sys.stderr)
            return 2
    if not a.headless:
        try:
            open_window(WINDOW, a.fullscreen)       # fail before touching the camera
        except GuiUnavailable as e:
            print(f"livewall app: {e}", file=sys.stderr)
            return 2
    try:
        return _cli_run(a, cal)
    finally:
        if not a.headless:
            _close_window(WINDOW)


def _cli_run(a, cal) -> int:
    live = a.video is None
    cap = cv2.VideoCapture(0 if a.webcam is None else a.webcam) if live else cv2.VideoCapture(str(a.video))
    try:
        if not cap.isOpened():
            what = f"webcam {0 if a.webcam is None else a.webcam}" if live else f"video {a.video}"
            print(f"livewall app: cannot open {what}", file=sys.stderr)
            return 2
        if live and a.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        if live and a.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = float(fps) if np.isfinite(fps) and fps > 1 else 30.0
        wall = None if cal is None else (lambda w, h: wall_from_calibration(cal, w, h))
        max_frames = a.max_frames
        if a.headless and max_frames is None:
            max_frames = 300
        res = run(capture_frames(cap, live=live, fps=fps), headless=a.headless, max_frames=max_frames,
                  tracker=a.tracker, wall=wall, wall_width_m=a.wall_width_m, mode=a.mode,
                  hud=not a.no_hud, keep_frames=False, max_gap_s=max(0.05, 2.5 / fps),
                  fullscreen=a.fullscreen, live=live, pace=not live)
    except (ValueError, GuiUnavailable) as e:
        print(f"livewall app: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("livewall app: interrupted", file=sys.stderr)
        return 130
    finally:
        cap.release()
    ms = np.asarray(res["frame_ms"], float)
    timing = (f"software ms p50 {np.percentile(ms, 50):.2f} p95 {np.percentile(ms, 95):.2f}"
              if ms.size else "no frames")
    if res["submit_ms"]:
        sm = np.asarray(res["submit_ms"], float)
        timing += f" | capture->screen ms p50 {np.percentile(sm, 50):.2f} p95 {np.percentile(sm, 95):.2f}"
    if res["display_fps"]:
        timing += f" | display {res['display_fps']:.1f} fps"
    print(f"livewall app: {res['frames']} frames | {timing} | ball shown on {res['n_shown']} frames "
          f"| no video kept")
    return 0
