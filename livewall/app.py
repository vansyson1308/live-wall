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
- `proj_mask` is None: in screen mode the camera never sees what we draw (SPEC §4.1). In projector mode
  it does: `ProjectorRenderer` below.

Command line (`python -m livewall app ...`):
    python -m livewall app --webcam 0                  # laptop webcam, window with camera + overlay
    python -m livewall app --video clip.mp4            # a recorded clip (read only), paced to its fps
    python -m livewall app --video clip.mp4 --headless --max-frames 300   # smoke run, prints timing
A webcam is asked for 1280x720 at 60 fps (--width/--height: another size); the last line says what it delivered.
The projector commands (calibrate, app --projector, app --g2g, g2g --video) are in livewall/hardware.py.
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

Projector mode (SPEC §4.2, §4.3): `ProjectorRenderer`, one projector frame per camera frame, a green disc
where the ball will be when the light lands. See its section below for the timing and the feedback path.

Latency-test mode (docs/HARDWARE_RUNBOOK.md §3): `G2GResponder`, one projector frame per camera frame,
white patch while the LED in the camera's LED ROI is on. See its section below for how it decides.

Privacy (SPEC §8): the app keeps no video. It never writes frames or clips to disk; output frames are
kept in memory only for short headless runs with `max_frames` set (the bench checks them); a live
session keeps none.

No GUI: the package depends on opencv-python-headless, which cannot open windows. The window mode
then stops with how to switch to the GUI build (see NO_GUI_HELP); `--headless` still works.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from livewall.depth import BALL_RADIUS_M
from livewall.geometry import WallCamera, apply_h, estimate_homography
from livewall.kinematics import LiveKinematics
from livewall.latency.glass2glass import render_barcode
from livewall.latency.timing import now_ns
from livewall.overlay import Overlay
from livewall.projector import MOTION_TO_PHOTON_S, PROJ_H, PROJ_W, Predictor, proj_from_world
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
               "(both provide the same cv2 module; pip may warn that livewall lists the headless build).")
NO_DISPLAY_HELP = "Run it from a desktop session with a display."
NO_WINDOW = "run with --headless"     # what to do instead of opening a window; other commands have other ways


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


def require_gui(instead: str = NO_WINDOW, why: str | None = None) -> None:
    """Raise GuiUnavailable, with what to do about it, if no window can be opened here (or for the reason `why`).
    `instead`: how to do without a window, "" if there is no way."""
    why = why or gui_problem()
    if why is not None:
        raise GuiUnavailable(f"cannot open a window: {why}.\n"
                             + (NO_DISPLAY_HELP if why.startswith("no display") else NO_GUI_HELP)
                             + (f" Or {instead}." if instead else ""))


def open_window(name: str = WINDOW, fullscreen: bool = False, instead: str = NO_WINDOW) -> None:
    """Create the output window or raise GuiUnavailable with what to do about it."""
    require_gui(instead)
    try:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    except cv2.error as e:
        msg = (str(e).strip().splitlines() or ["cv2 error"])[-1][:200]
        require_gui(instead, f"cv2.namedWindow failed ({msg})")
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


def label(img: np.ndarray, text: str, at: tuple[int, int]) -> None:
    cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)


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
    pipe = size = None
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
            if frame.shape[:2] != size:              # also when the camera changes its picture size: other metres
                if size is not None and isinstance(wall, WallCamera):
                    raise ValueError(f"the picture changed size from {size[1]}x{size[0]} to {frame.shape[1]}x"
                                     f"{frame.shape[0]}: the wall mapping was made for the first one")
                size = frame.shape[:2]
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


# ---------------------------------------------------------------- projector mode
# ProjectorRenderer closes the loop: camera frame -> tracker (camera px) -> wall metres (WallCamera) ->
# Predictor at t + motion-to-photon -> projector px (proj_from_world) -> green disc.
#
# Marker. The disc is the ball's own outline on the wall (BALL_RADIUS_M, mapped point by point, so it is
# round on the wall whatever the keystone). When the prediction is right the light falls on the ball and
# nowhere else; what shows beside the ball is the error, at true scale. A larger disc would hide it.
#
# Feedback (SPEC 4.3). The camera sees our light. What it sees in the frame taken at t is not the frame we
# are drawing now but the one that was on the wall at t: a frame drawn from the camera frame of time t0
# lands at t0 + motion-to-photon and stays until the next one lands. The delay jitters, so everything that may
# have been on within LIGHT_SLACK_S of t counts. Not more: a marker in the mask that is not on the wall spoils
# the shape of our light for the tracker's model of it (10 ms, three discs at 60 fps, lost the ball most often
# when the marker was right).
#
# A right marker always covers the ball, so the tracker must see the ball THROUGH our light. Its projection
# model (track/unproject.py) can, once it has seen our light on the wall without the ball. A right marker never
# gives it that. Hence learn_light() before the session: marker-sized spots on the empty wall. Only a model made
# there counts: one that comes up by itself has mostly seen a ball that was lost under its marker.
# Without such a model, or while the ball's colour is not known (a ball that has only been in front of things of
# its own colour), the mask would only blank out the ball that is followed: shown, lost, gone, found, shown ...
# The tracker then gets the image as it is while it follows a ball, and the mask when it does not.
#
# Under our light the tracker can be wrong, and then the marker keeps itself alive on an empty wall: the ball has
# gone and our light is taken for it. Seen when the room got darker after learn_light() (the surplus of our light
# on a red or dark wall looks like the ball), in front of an orange poster, and with a wrong model. Hence one
# rule that does not ask for the cause: a ball counts only if its centre was outside our light within the last
# OPEN_S. A ball under a right marker needs a look for that: the wall goes dark for two frames (three at 120 fps),
# long enough for one camera picture without our light. Not there: no marker until it is seen in the open.
# This costs a ball at rest 3 % of its markers at 60 fps, 6 % at 30.
#
# A marker beside the ball's centre pulls the measured centre towards it, by about half of its offset and up to 7 mm
# (simulated rooms). The predictor took that for a new motion, the wrong marker pulled the next position elsewhere,
# and so on: jumps of 2-12 cm on a slow roll or swing. So a position measured with our light within OWN_LIGHT_REACH
# radii of the ball's centre is pushed with OWN_LIGHT_SD_M of doubt. The price: a ball released from rest is followed
# one frame later. No help where the tracker is off by centimetres (a projector 3 times as bright as the room).
#
# Time. Positions are only worth something with the time they were taken. After a stall a camera hands over
# its buffered frames at once: frames that follow the last one faster than MIN_FRAME_SHARE of the usual
# interval, or carry the same time, are not used.
MARKER_BGR = (0, 255, 0)     # pure green; nothing else render() draws may be (SPEC 4.2)
MARKER_POINTS = 48           # polygon of the disc's outline
PICTURE = np.float32([[0, 0], [PROJ_W - 1, 0], [PROJ_W - 1, PROJ_H - 1], [0, PROJ_H - 1]])
LIGHT_SLACK_S = 0.004        # jitter of the delay
MASK_MARGIN_PX = 1           # camera px, for blur. More rim without light costs the tracker the ball (2: 4-10 %)
LEARN_DARK_S = 0.20          # learn_light: clean wall seen for this long, then the spots
LEARN_LIT_S = 0.25
LEARN_GRID = (6, 4)          # spots across and down: many wall colours, a few percent of the wall
LEARN_SLACK_S = 0.020        # motion_to_photon_s may be wrong by this while the light is learnt
OPEN_S = 1.0                 # a ball seen only under our own light for this long must show itself in the dark
LOOK_SLACK_S = 0.008         # motion_to_photon_s may be wrong by this then
OWN_LIGHT_SD_M = 0.0015      # chosen between 0 and 3 mm on simulated rooms, not derived (more: later on a release)
OWN_LIGHT_REACH = 1.2
MIN_FRAME_SHARE = 0.25
KEEP_LIGHT_S = 1.5           # history of our own light; motion_to_photon_s is below 1 s
FPS_FRAMES = 15              # the frame rate is the median interval of this many frames


class ProjectorRenderer:
    """Projector mode (contract: SPEC 4.2, gates AC-5.8/5.9; reasons: comment above).

    render(t, camera_frame) -> new 720x1280x3 uint8 projector frame, black except a filled pure-green disc of
    the ball's size where the ball is predicted to be at t + `motion_to_photon_s`. t: capture time (s,
    monotonic). A camera_frame of None is a dropped frame. After each call:
      reason     why there is no marker (None when there is one)
      status     "ball", "ball (coasting)", "no ball" or "no frame"
      ball_m     measured wall position in this frame (m) or None; marker_m where the marker is, or None
      stage_ms   software time of this call: mask (our light in this frame), track, predict, draw
    learn_light(t, camera_frame) -> projector frame: call it instead of render() until `learning` is False
    (about 0.8 s), with nobody in front of the wall. `light` says what came of it, and later whether our light was
    taken for the ball. About once a second the marker of a slow ball is off for two frames (a look, see above).
    reset() forgets the ball and the light: learn again (the room light changed, somebody stood in the way).

    H_cam_from_proj: from projector.calibrate; cam: the wall camera it was made with. Unusable ones raise
    ValueError here. A camera frame of another size than `cam` is refused (reason, no marker).
    motion_to_photon_s: the measured glass-to-glass delay (HARDWARE_RUNBOOK 3), 60 ms until then."""

    def __init__(self, H_cam_from_proj, cam: WallCamera, motion_to_photon_s: float = MOTION_TO_PHOTON_S,
                 ball_radius_m: float = BALL_RADIUS_M, tracker: str = "baseline"):
        for name, v, hi in (("motion_to_photon_s", motion_to_photon_s, 1.0), ("ball_radius_m", ball_radius_m, 0.5)):
            if not 0 < _seconds(v) < hi:
                raise ValueError(f"{name} must be between 0 and {hi:g}, got {v!r}")
        if tracker not in REGISTRY:
            raise ValueError(f"unknown tracker {tracker!r}; known: {', '.join(sorted(REGISTRY))}")
        self.H = _check_projector(H_cam_from_proj, cam)
        self.cam, self.motion_to_photon_s, self.ball_radius_m = cam, float(motion_to_photon_s), float(ball_radius_m)
        # third row of projector <- wall: 1 at the middle of the picture, 0 at the horizon of the projector's plane
        w = (np.linalg.inv(self.H) @ cam.H_img_from_world)[2]
        mid = cam.to_world(apply_h(self.H, [[PROJ_W / 2, PROJ_H / 2]]))[0]
        self._horizon = w / (w @ [*mid, 1.0])
        self.tracker = REGISTRY[tracker]()
        self.reset()

    def reset(self) -> None:
        if hasattr(self.tracker, "reset"):
            self.tracker.reset()
        self.predictor = Predictor()
        self._light = _OwnLight(self.cam.width_px, self.cam.height_px)
        self._t = None
        self._dt: deque = deque(maxlen=FPS_FRAMES)
        self.ball_m = self.marker_m = None
        self.status, self.reason = "no frame", "no camera frame yet"
        self.stage_ms = dict.fromkeys(("mask", "track", "predict", "draw"), 0.0)
        self.learning = True
        self.light = "not learnt: call learn_light() before the session"
        self._learnt = False                                  # learn_light() ended with a model of our light
        self._follows = False                                 # did the tracker report a ball in the last frame?
        self._open_t = None                                   # last time the ball was seen outside our light
        self._look_t = None                                   # start of the look in the dark
        self._long_look = False                               # one more dark frame: motion_to_photon_s is not exact
        self._learn_t = None                                  # start of the learning phase

    # -- one frame
    def render(self, t: float, camera_frame) -> np.ndarray:
        out = np.zeros((PROJ_H, PROJ_W, 3), np.uint8)
        self.ball_m = self.marker_m = None
        t = _seconds(t)
        if math.isnan(t):
            self.status, self.reason = "no frame", "camera frame without a valid time"
            return out
        c0 = time.perf_counter()
        early = self._tick(t)
        problem = self._frame_problem(camera_frame) or early
        if problem is None:
            mask = light = self._light.seen_at(t)
            if self._follows and not self._sees_through_light():
                mask = np.zeros_like(light)                   # it would only hide the ball (comment above)
            c1 = time.perf_counter()
            det = self.tracker.update(camera_frame, t, mask)
            c2 = time.perf_counter()
            self._follows = det is not None
            if det is not None and not self._note_and_judge(t, det):
                det, problem = None, "what looked like the ball was not there in the dark: it was our own light"
            if det is None:
                self.status = "no ball"
            elif getattr(det, "predicted", False):
                self.status = "ball (coasting)"               # made up by the tracker: not evidence
            else:
                self.status = "ball"
                self.ball_m = self.cam.to_world(np.asarray(det.px, float)[None])[0]
                self.predictor.push(t, self.ball_m, OWN_LIGHT_SD_M if self._near_ball(light) else 0.0)
        else:
            c1 = c2 = time.perf_counter()
            self.status = "no frame"
        p = self.predictor.predict(t + self.motion_to_photon_s)
        c3 = time.perf_counter()
        look = p is not None and self._look(t)
        lit = None if p is None or look else self._draw_disc(out, p)
        if lit is not None:
            self.marker_m, self.reason = p, None
        elif look:
            self.reason = "dark for a moment, to see whether the ball is really there"
        elif p is not None:
            self.reason = "the ball will be outside the projector picture"
        else:
            self.reason = problem or ("no ball in the camera image" if self.status == "no ball"
                                      else self.predictor.reason)
        self._light.drawn(t + self.motion_to_photon_s, [] if lit is None else [lit])
        c4 = time.perf_counter()
        self.stage_ms = {"mask": (c1 - c0) * 1e3, "track": (c2 - c1) * 1e3, "predict": (c3 - c2) * 1e3,
                         "draw": (c4 - c3) * 1e3}
        return out

    def _tick(self, t: float) -> str | None:
        """Clock of the camera: frame rate, and what a jump of it means. Why this frame's time is no
        capture time, None when it can be one."""
        if self._t is not None and t >= self._t:              # else a new clock: starts here
            if t - self._t <= MIN_FRAME_SHARE * (float(np.median(self._dt)) if self._dt else 0.0):
                return "camera frames came in a burst or with the same time: not used"
            self._dt.append(t - self._t)
        self._t = t
        gap = max(0.05, 2.5 * self._interval())               # as `run` for screen mode
        self.predictor.max_gap_s = gap
        self.predictor.max_horizon_s = self.motion_to_photon_s + gap
        return None

    def _frame_problem(self, f) -> str | None:
        if f is None:
            return "no camera frame"
        if not isinstance(f, np.ndarray) or f.dtype != np.uint8 or f.ndim != 3 or f.shape[2] != 3:
            return "unusable camera frame (need uint8 height x width x 3)"
        if f.shape[:2] != (self.cam.height_px, self.cam.width_px):
            return (f"camera frame is {f.shape[1]}x{f.shape[0]}, the calibration is for "
                    f"{self.cam.width_px}x{self.cam.height_px}: calibrate at this size")
        return None

    def _draw_disc(self, out, xy_m) -> np.ndarray | None:
        """Draw the marker centred on the wall position. The outline of what is lit in camera px, None if
        nothing of the disc is inside the projector picture."""
        a = np.arange(MARKER_POINTS) * (2 * math.pi / MARKER_POINTS)
        ring = np.asarray(xy_m, float) + self.ball_radius_m * np.c_[np.cos(a), np.sin(a)]
        if not (np.c_[ring, np.ones(len(ring))] @ self._horizon > 0.01).all():
            return None                                       # at or beyond the horizon
        uv = np.float32(proj_from_world(self.H, self.cam, ring))
        if not ((uv >= 0) & (uv <= (PROJ_W - 1, PROJ_H - 1))).all():
            uv = cv2.intersectConvexConvex(uv, PICTURE)[1]
            if uv is None:
                return None
            uv = uv[:, 0]
        cv2.fillPoly(out, [np.round(uv * 16).astype(np.int32)], MARKER_BGR, cv2.LINE_8, 4)
        return apply_h(self.H, uv)

    # -- our own light
    def _note_and_judge(self, t: float, det) -> bool:
        """Note what this measurement says about the look (period, length, `light`; a refusal also resets the
        predictor). Does the ball count? Not when it did not show itself in the dark (comment above)."""
        if getattr(det, "predicted", False):
            return True                                       # no measurement: nothing to doubt
        late = -math.inf if self._look_t is None else \
            t - self._look_t - self.motion_to_photon_s - (self._look_frames() + 0.5) * self._interval()
        if self._open_t is None or t < self._open_t or not self._light.covers(det.px, t):     # (<: a new clock)
            if 0 < late < self.motion_to_photon_s + 4 * self._interval():
                self._long_look = True                        # it was there: our light came at another time than set
                self.light = "learnt" if self._learnt else self.light
            self._open_t, self._look_t = t, None
        elif late > 0:                                        # all pictures of the look are in
            self.predictor = Predictor()                      # what it made of our light is no motion
            if self._learnt:
                self.light = ("was taken for the ball. Has the room light changed? Then learn it again. It also "
                              "happens in front of things of the ball's colour")
            return False
        return True

    def _near_ball(self, light) -> bool:
        """Is any of this camera mask on the ball just measured, or next to it?"""
        square = OWN_LIGHT_REACH * self.ball_radius_m * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        x, y, w, h = cv2.boundingRect(np.float32(self.cam.to_img(self.ball_m + square)))
        return bool(light[max(y, 0):max(y + h, 0), max(x, 0):max(x + w, 0)].any())

    def _look(self, t: float) -> bool:
        """Is this one of the dark frames of a look?"""
        if self._open_t is None or t - self._open_t < OPEN_S:
            return False
        if self._look_t is None:
            self._look_t = t
        return t - self._look_t < (self._look_frames() - 0.5) * self._interval()

    def _look_frames(self) -> int:
        """Dark frames in a row: enough for one camera picture without any of our light in it."""
        return 1 + math.ceil(2 * LOOK_SLACK_S / self._interval()) + self._long_look

    def _interval(self) -> float:
        """Usual time between two camera frames."""
        return float(np.median(self._dt)) if self._dt else 1 / 60

    def _sees_through_light(self) -> bool:
        """Can the tracker find the ball under our light? (BallTracker: model learnt, ball's colour known.)"""
        return self._learnt and self.tracker.pm.ready and getattr(self.tracker, "ball_bgr", None) is not None

    def learn_light(self, t: float, camera_frame) -> np.ndarray:
        """One frame of the learning phase: dark, green spots, dark. The tracker sees every frame of which it
        is certain what was on the wall."""
        out = np.zeros((PROJ_H, PROJ_W, 3), np.uint8)
        t = _seconds(t)
        if math.isnan(t):
            return out
        early = self._tick(t)
        problem = self._frame_problem(camera_frame) or early
        lag = self.motion_to_photon_s + 2 * LEARN_SLACK_S
        if self._learn_t is None or t < self._learn_t:
            self._learn_t = t
        u = t - self._learn_t
        if u >= lag and problem is None and self._light.steady_at(t, LEARN_SLACK_S):
            self._follows = self.tracker.update(camera_frame, t, self._light.seen_at(t)) is not None
        lit = []
        if lag + LEARN_DARK_S <= u < 2 * lag + LEARN_DARK_S + LEARN_LIT_S:
            nx, ny = LEARN_GRID
            for v in (np.arange(ny) + 0.5) * PROJ_H / ny:
                for x in (np.arange(nx) + 0.5) * PROJ_W / nx:
                    centre = self.cam.to_world(apply_h(self.H, [[x, v]]))[0]
                    lit.append(self._draw_disc(out, centre))
        elif u >= 3 * lag + LEARN_DARK_S + LEARN_LIT_S:
            self.learning = False
            pm = getattr(self.tracker, "pm", None)
            self._learnt = getattr(pm, "ready", False) and _is_light(pm.fit)
            self.light = ("learnt" if self._learnt else
                          "this tracker cannot learn it" if pm is None else
                          "not seen by the camera: is the projector on, and the room dim enough?" if not pm.ready else
                          "not learnt: the camera did not see it when it should have. Is motion_to_photon_s right?")
        self._light.drawn(t + self.motion_to_photon_s, [q for q in lit if q is not None])
        return out


class _OwnLight:
    """Where in the camera image our own light is, at a given time: what was drawn, when it landed."""

    def __init__(self, width_px: int, height_px: int):
        self.shape = height_px, width_px
        self._on: deque = deque()                             # (time it landed, outlines in camera px), oldest first

    def drawn(self, t_on: float, outlines) -> None:
        """Remember a projector frame by the outlines of what is lit on it."""
        while self._on and self._on[-1][0] >= t_on:           # drawn again for the same camera frame
            self._on.pop()
        self._on.append((t_on, [np.round(q * 16).astype(np.int32) for q in outlines]))
        while len(self._on) > 1 and self._on[1][0] < t_on - KEEP_LIGHT_S:
            self._on.popleft()

    def _around(self, t: float, slack: float = LIGHT_SLACK_S) -> list:
        """The projector frames that may have been on the wall within `slack` of t."""
        out = []
        for i, (on, outlines) in enumerate(self._on):
            off = self._on[i + 1][0] if i + 1 < len(self._on) else math.inf      # stays until the next
            if on <= t + slack and off > t - slack:
                out.append(outlines)
        return out

    def seen_at(self, t: float) -> np.ndarray:
        """uint8 camera-size mask, 255 where our light may be in a camera frame taken at t."""
        m = np.zeros(self.shape, np.uint8)
        for q in sum(self._around(t), []):
            cv2.fillPoly(m, [q], 255, cv2.LINE_8, 4)
        return cv2.dilate(m, np.ones((2 * MASK_MARGIN_PX + 1,) * 2, np.uint8))

    def covers(self, px, t: float) -> bool:
        """May our light have been on this camera pixel at t? Here for a delay that is wrong by LOOK_SLACK_S."""
        px = [16.0 * float(v) for v in px]
        return any(cv2.pointPolygonTest(q, px, True) >= -16 * MASK_MARGIN_PX
                   for outlines in self._around(t, LOOK_SLACK_S) for q in outlines)

    def steady_at(self, t: float, slack: float) -> bool:
        """Was the picture on the wall the same all through t +- slack (all dark, or all lit)?"""
        return len({bool(p) for p in self._around(t, slack)}) <= 1


def _is_light(fit) -> bool:
    """Does the tracker's model (per channel q, p, SD, mean wall, ...: with our light a wall x looks q x + p) say
    that our light makes the wall clearly brighter? A model of pictures taken at other times than believed does not."""
    q, p, sd, wall = np.array([f[:4] for f in fit]).T
    return bool((q * wall + p - wall).max() > 2 * sd.max())


def _seconds(t) -> float:
    """t as a finite float, NaN when it is not a time."""
    try:
        t = float(t)
    except (TypeError, ValueError, OverflowError):
        return math.nan
    return t if math.isfinite(t) else math.nan


def _check_projector(H, cam) -> np.ndarray:
    """H_cam_from_proj as a usable 3x3 float array, or ValueError with the reason."""
    if H is None:
        raise ValueError("no projector calibration (H_cam_from_proj is None): calibration was refused or not made")
    try:
        H = np.array(H, float)
    except (TypeError, ValueError):
        H = np.zeros(0)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        raise ValueError("H_cam_from_proj must be a 3x3 matrix of finite numbers")
    H = H / max(np.abs(H).max(), 1e-300)
    corners = np.array([[0, 0], [PROJ_W, 0], [PROJ_W, PROJ_H], [0, PROJ_H]], float)
    w = np.c_[corners, np.ones(4)] @ H[2]
    if np.linalg.cond(H @ np.diag([PROJ_W, PROJ_H, 1.0])) > 1e8 or not (np.all(w > 0) or np.all(w < 0)):
        raise ValueError("H_cam_from_proj is not a projector on a wall (degenerate, or its horizon is in the picture)")
    if not isinstance(cam, WallCamera) or not np.isfinite(cam.H_img_from_world).all() \
            or np.linalg.cond(cam.H_img_from_world) > 1e12:
        raise ValueError("cam must be the calibrated WallCamera that H_cam_from_proj was made with")
    q = np.float32(apply_h(H, corners))
    view = np.float32([[0, 0], [cam.width_px, 0], [cam.width_px, cam.height_px], [0, cam.height_px]])
    seen = cv2.intersectConvexConvex(cv2.convexHull(q), view)[0] if np.abs(q).max() < 1e6 else 0.0
    if seen < 0.05 * cam.width_px * cam.height_px:
        raise ValueError(f"H_cam_from_proj puts the projector picture (nearly) outside the {cam.width_px}x"
                         f"{cam.height_px} camera image: it belongs to another camera, size or position")
    return H


# ---------------------------------------------------------------- latency-test mode
# G2GResponder answers "is the LED on in THIS camera frame?" without waiting for another frame, so the
# latency filmed by the phone is the system's, not the detector's. It is an instrument: the wall lights only
# when the ROI was dark just before, so every lighting is an onset. When that is not certain the wall stays
# dark, and when an onset may be wrong `reason` says so and what to do. Grey levels are 0-255.
#
# States
#   learn  the dark level of the ROI and its surroundings: the mean of LEARN_S of steady picture. A frame that
#          does not fit starts it again, so a black first frame or a hand moving away is not learnt.
#   ready  the ROI looks dark. The LED turns on: lit, in the same frame.
#   lit    until the LED goes off.
#   wait   until the ROI is dark again and our own light is gone from the camera (OWN_LIGHT_S). A ROI that
#          stays bright (something new in it, the camera was bumped) keeps the wall dark until relearn().
#   stale  the ROI was darker than its dark level for STALE_S before any complete press: the LED was on, or something
#          stood in front, while it was learnt. Nothing can be told from that level: relearn().
# Signal. How far the LED_PX-th brightest pixel of the ROI (3x3 smoothed, largest channel, so coloured LEDs
# count) is above its dark level, less what noise alone gives. A number of pixels, not a share of the ROI:
# an LED image of 2 x 2 px counts the same however large the ROI was drawn. On above MIN_CONTRAST.
# Late answers. The LED may turn on near the end of a frame's exposure. If the frame shows less than MIN_CONTRAST
# of it, the answer comes with the next one. That is seen afterwards: the frame before was not quite dark.
# Early answers. A finger that comes into the ROI with the press lights the wall, and the LED's own onset gets
# no lighting. That is seen when the LED adds more than MIN_CONTRAST to it later than the second frame, or after
# a lost one. So does our own light when the LED mirrors it: the note names both. An LED caught at the end of an
# exposure, with the next frame lost, looks the same and is called doubtful too.
# Light changes. The surround ring (the ROI grown by RING_FRAC, minus the ROI) says how much the light on
# the wall changed per colour channel: lamps, mains flicker, auto-exposure, white balance, and our own
# patch. All of them scale the light a surface reflects (a scaling stays one after gamma), so the dark
# level of this frame is the one of the frame before x ring gain. When the ROI agrees, that is the new
# dark level. When it does not, only light beyond the old level counts too: a hand that darkens the
# surroundings must not make the ROI look like an LED.
# Own light. While our patch is on, the camera sees it. What the ring does not explain of it (glare on
# the LED or its holder) must not hold the answer on after the LED goes off. The LED's own contrast is
# measured on the first two frames of a press, before any light of ours can be back in the camera; a drop
# of half of it below the brightest frame of the press means "off". That works for any glare as long as
# the LED does not saturate the image, and up to half the LED's contrast if it does.
G2G_PROJ_W, G2G_PROJ_H = 1280, 720
G2G_PATCH_PX = 400           # side of the square response patch: 17% of the frame, mean level 44
G2G_PATCH_EDGE = 60          # its distance from the left or right edge
G2G_STRIP_SCALE = 2          # barcode magnification: 24 px per cell, mean level of the frame <= 9
G2G_STRIP_BOTTOM = 20        # dark rows below the barcode
LED_PX = 4                   # the smallest LED image that has its full contrast: 2 x 2 px
MIN_CONTRAST = 30.0          # grey levels of excess light that make an LED "on"
DARK_MAX = MIN_CONTRAST / 2      # less than this is "dark"
FAINT_MIN = MIN_CONTRAST / 4     # more than this in the frame before a press: the LED was already on in it
SAFE_CONTRAST = 2 * MIN_CONTRAST     # a press with less is reported: the next may be missed
MIN_ROI_SIDE = 6             # px; a smaller ROI is a slip of the hand, not an LED
RING_FRAC = 0.5              # ring width / ROI side (at least 8 px)
MIN_RING_PX = 40             # surroundings needed to tell a light change from the LED
RING_SAMPLES = 600           # ring pixels used (cost)
DARK_OFFSET = 8.0            # grey levels added before taking ratios: noise in near-black pixels
LEARN_S, LEARN_FRAMES = 0.25, 5      # the dark level is the mean of at least this
REF_TAU_S = 2.0              # while ready, it follows slow changes this fast
OWN_LIGHT_S = 0.25           # longest time our light takes to disappear from the camera image
STALE_S = 0.1                # the ROI must stay darker this long (2 frames at least) to refute its dark level
LONG_ON_S = 1.0              # a press this long is reported: a changed scene looks the same
BRIGHTER = "Use a brighter LED or a closer camera, and no lamp shining on the LED"
DO_NOT_COUNT = "do not count this press"      # in `reason` of a press that must be left out (and of no other)
COVERED = "the ROI or its surroundings got darker than learnt: something in front of the LED? If not, relearn()"


class _Look(NamedTuple):
    """One camera frame against the dark level expected in it (grey levels; what noise adds is still in it)."""
    roi: np.ndarray          # h x w x 3
    ring: np.ndarray         # n x 1 x 3
    roi_dark: np.ndarray     # expected: dark level x light change
    ring_dark: np.ndarray
    calm: bool               # the surroundings agree on one light change
    above: float             # the ROI's excess over the expected dark level
    signal: float            # the same over the old dark level too
    below: float             # how much darker than expected the ROI is


class G2GResponder:
    """Latency-test mode (contract: SPEC §4.2, gates AC-5.10/5.11; how it decides: comment above).

    render(t, camera_frame) -> new 720x1280x3 uint8 projector frame: black, plus a white patch when the
    LED inside `led_roi` = (x, y, w, h) camera px is on in this very frame. The caller owns the array.
    A frame that cannot be judged is answered dark. After each call:
      led_on   True / False, None when the frame could not be judged or a press would not be answered
      reason   why not, or what may be wrong with the answer to the last press; None when all is well
      signal   grey levels above the dark level (None without a usable frame or dark level)
      state    "learn", "ready", "lit", "wait" or "stale" (comment above)
      counter  index of the camera frame answered; with barcode=True it is on the frame as a
               render_barcode strip, bottom centre, so a video shows which frame each response came from
    Start with the LED off and no hand near it: LEARN_S of steady picture is the dark level. relearn() learns
    it again: after moving the camera, the LED or a lamp near it, after a change of the camera's frame
    size, and whenever `reason` asks for it. Leave 0.3 s between presses, and keep fingers out of the ROI:
    one that arrives a single frame before the LED makes that latency one frame too SHORT, without a reason.
    The LED's image must be at least 4 px wide: at 3 px or less a late or missed press may go without a reason.
    Nearly dark surroundings teach a wrong level: a wall dimmed from grey level 60 to 10 for 5 s with something
    bright near the LED, then lit again, lights our patch with no LED until relearn().

    `patch` = (x, y, w, h) projector px. By default a square on the side of the wall away from the LED
    (camera and projector both upright and facing the wall). Assumed: the LED is outside the projected
    patch and strip, so only scattered light of ours reaches it.
    A malformed ROI or patch raises ValueError at construction, an ROI that does not fit the camera frame
    at the first frame (or the first one after relearn())."""

    def __init__(self, led_roi, patch=None, barcode: bool = False):
        self.led_roi = _int_rect(led_roi, "led_roi")
        if min(self.led_roi[2:]) < MIN_ROI_SIDE:
            raise ValueError(f"led_roi {self.led_roi} is too small: at least {MIN_ROI_SIDE} x {MIN_ROI_SIDE} px")
        self.patch = None if patch is None else _int_rect(patch, "patch")
        self.barcode = bool(barcode)
        if self.patch is not None:
            _check_patch(self.patch, self.barcode)
        self.counter = -1
        self.relearn()

    def relearn(self) -> None:
        """Forget the dark level and learn it again from the next frames. Keep the LED off."""
        self._shape = None                                    # camera frame size the ROI was checked for
        self._t = None
        self._ref = None                                      # dark level: (ROI, ring samples)
        self._noise, self._n = 0.0, 0                         # excess that noise alone gives; frames learnt
        self._before = math.inf                               # signal of the frame before; inf: it was lost
        self._dts: deque = deque(maxlen=9)                    # the last frame intervals (s)
        self._dark_s = 0.0                                    # how long the ROI has been darker than its dark level
        self._complete = False                                # a whole press was seen: the dark level is right
        self._note: str | None = None                         # what may be wrong with the last press
        self._enter("learn")
        self.led_on, self.signal = None, None
        self.reason: str | None = "no camera frame yet"

    def _enter(self, state: str) -> None:
        self.state, self._state_s = state, 0.0

    def render(self, t: float, camera_frame) -> np.ndarray:
        self.counter += 1
        self.led_on = self._judge(self._elapsed(t), camera_frame)
        out = np.zeros((G2G_PROJ_H, G2G_PROJ_W, 3), np.uint8)
        if self.led_on:
            x, y, w, h = self.patch
            out[y:y + h, x:x + w] = 255
        if self.barcode:
            strip = _strip(self.counter)
            y, x = _strip_origin(strip)
            out[y:y + strip.shape[0], x:x + strip.shape[1]] = strip[:, :, None]
        return out

    def _elapsed(self, t) -> float:
        """Seconds since the last frame. The frames decide, not the clock: one that stands still, jumps back
        or is no number counts as 1/60 s per frame."""
        try:
            t = float(t)
        except (TypeError, ValueError, OverflowError):
            t = math.nan
        dt = math.nan if self._t is None else t - self._t
        self._t = t if math.isfinite(t) else self._t
        return dt if dt > 0 else 1 / 60

    # -- decision
    def _judge(self, dt: float, frame) -> bool | None:
        self._state_s += dt
        lost = len(self._dts) > 2 and dt > 1.5 * float(np.median(self._dts))     # by the camera: only t tells
        self._dts.append(dt)
        self.signal = None
        self.reason = self._unusable(frame)
        if self.reason:
            if self.state == "lit":                           # the rest of this press is no onset
                self._enter("wait")
            self._before = math.inf
            return None
        look = self._look(frame)
        if self.state == "learn":
            self._learn(look)
            return None
        s, before = look.signal - self._noise, self._before
        self.signal = self._before = s
        self.reason = self._note
        if self.state == "lit":
            self._n_on += 1
            if (self._n_on > 2 or lost) and s - before > MIN_CONTRAST:
                self._note = ("the ROI got much brighter again during the last press. A finger in it? Then the wall "
                              f"lit before the LED: {DO_NOT_COUNT}. Our own light on the LED? Move the patch "
                              "away. If the wall stays lit without the LED, relearn()")
            self._peak = max(self._peak, s)
            if self._n_on <= 2:                               # our own light is not back yet
                self._contrast = self._peak
            if s > self._off_level():
                return self._still_lit()
            self._enter("wait")
        if self.state == "wait":
            if self._state_s <= OWN_LIGHT_S:
                if before <= self._off_level() < s and s > MIN_CONTRAST:
                    return self._light(s, "the LED came on again less than 0.3 s after it went off. A new press may be "
                                          "answered late: leave more time. The same press? Our own light spoils the "
                                          "picture: move the patch away, or lower the exposure")
            elif before < DARK_MAX:
                self._complete = True
                self._enter("ready")
        if self.state == "ready":
            return self._ready(look, s, math.inf if lost else before, dt)
        if self.state == "stale":
            self.reason = "the ROI is darker now than when its dark level was learnt (LED on, or a hand?): relearn()"
        elif s < DARK_MAX and (not look.calm or look.below - self._noise > MIN_CONTRAST):
            self.reason = COVERED                             # so soon after a press an LED would not be answered
        elif s < DARK_MAX:
            return False
        elif self._state_s <= OWN_LIGHT_S:
            self.reason = "the ROI is still bright: our own light, or a press too soon after the last (leave 0.3 s)"
        else:
            self.reason = (f"the ROI stays {s:.0f} levels brighter than its dark level, presses are not answered: "
                           "something new in it, or the camera moved? With the LED off, relearn()")
        return None

    def _ready(self, look: _Look, s: float, before: float, dt: float) -> bool | None:
        if s > MIN_CONTRAST:
            note = None
            if before == math.inf:
                note = ("the camera frame before the last press was lost: the LED may have been on in it already, "
                        "and the answer late")
            elif before > FAINT_MIN:
                note = (f"the last press was answered one frame late: the frame before already showed the LED, only "
                        f"{before:.0f} levels above dark ({MIN_CONTRAST:.0f} needed). {BRIGHTER}")
            elif not look.calm:
                note = ("the surroundings changed together with the ROI: if that was no LED (camera moved, a hand), "
                        "relearn()")
            return self._light(s, note)
        above, below = look.above - self._noise, look.below - self._noise
        self._dark_s = self._dark_s + min(dt, STALE_S / 2) if below > MIN_CONTRAST else 0.0
        if below > MIN_CONTRAST:
            if look.calm and not self._complete and self._dark_s >= STALE_S:
                self._enter("stale")
            self.reason = COVERED
        elif np.median(look.roi_dark[::3, ::3].min(2)) > 255.0 - MIN_CONTRAST:
            self.reason = "the ROI is nearly white already: an LED cannot be told there, lower the exposure"
        elif max(s, above) >= DARK_MAX:
            self.reason = (f"the ROI is {max(s, above):.0f} levels brighter than its surroundings explain, not enough "
                           f"to call the LED on. {BRIGHTER}. If the LED is off, relearn()")
        else:
            if np.median(look.ring) > DARK_OFFSET:            # a black picture (lights off) teaches nothing
                self._follow(look, 1.0 - math.exp(-dt / REF_TAU_S))
            return False
        return None

    def _off_level(self) -> float:
        """The LED of this press (or the last) is off below this signal (comment above: own light)."""
        return self._peak - 0.5 * self._contrast              # never below MIN_CONTRAST / 2

    def _light(self, s: float, note: str | None) -> bool:
        self._enter("lit")
        self._n_on, self._peak, self._contrast = 1, s, s
        self.reason = self._note = note
        return True

    def _still_lit(self) -> bool:
        if self._n_on == 2 and self._note is None and self._contrast < SAFE_CONTRAST:
            self._note = (f"the LED is only {self._contrast:.0f} levels above dark ({MIN_CONTRAST:.0f} needed): the "
                          f"next press may be missed. {BRIGHTER}")
        self.reason = self._note if self._state_s <= LONG_ON_S else (
            f"lit for more than {LONG_ON_S:.0f} s: if the LED is off, something else is bright in the ROI (the patch "
            "itself? move it away), then relearn()")
        return True

    # -- dark level
    def _learn(self, look: _Look) -> None:
        self.reason = (f"learning the dark level: keep the LED off and the picture still for {LEARN_S:g} s. If nothing "
                       "moves and this stays, the picture is too noisy: more light")
        if self._n == 0 or max(look.above, look.below) > MIN_CONTRAST:
            self._ref, self._noise, self._n = (look.roi, look.ring), 0.0, 1      # does not fit: start from this frame
            self._enter("learn")
            return
        self._n += 1
        self._before = look.signal - self._noise
        self._follow(look, 1.0 / self._n)
        if self._n >= LEARN_FRAMES and self._state_s >= LEARN_S:
            self._enter("ready")

    def _follow(self, look: _Look, share: float) -> None:
        """This frame's light is the light now; `share`: its weight in the mean."""
        self._ref = tuple(dark + share * (now - dark) for dark, now in ((look.roi_dark, look.roi),
                                                                        (look.ring_dark, look.ring)))
        self._noise += share * (look.above - self._noise)

    def _look(self, frame) -> _Look:
        (x0, y0, x1, y1), (x, y, w, h) = self._crop, self.led_roi
        img = cv2.GaussianBlur(frame[y0:y1, x0:x1], (3, 3), 0)
        roi = img[y - y0:y - y0 + h, x - x0:x - x0 + w].astype(np.float32)
        ring = img.reshape(-1, 1, 3)[self._ring].astype(np.float32)
        old, ring_old = self._ref or (roi, ring)
        gain = np.median((ring + DARK_OFFSET) / (ring_old + DARK_OFFSET), axis=0)[0]
        affine = np.c_[np.diag(gain), DARK_OFFSET * (gain - 1.0)]       # (level + offset) x gain - offset
        dark, ring_dark = (np.minimum(cv2.transform(a, affine), 255.0) for a in (old, ring_old))
        calm = np.mean(np.abs(ring - ring_dark).max(2) > DARK_MAX) < 0.25
        above = _brightest(roi - dark)
        signal = above if gain.min() >= 1.0 else _brightest(roi - np.maximum(dark, old))
        return _Look(roi, ring, dark, ring_dark, bool(calm), above, signal, _brightest(dark - roi))

    # -- the camera frame
    def _unusable(self, f) -> str | None:
        if not isinstance(f, np.ndarray) or f.dtype != np.uint8 or f.ndim != 3 or f.shape[2] != 3 or f.size == 0:
            return "no usable camera frame (need uint8 height x width x 3)"
        if self._shape is None:
            self._place(f.shape[0], f.shape[1])               # raises ValueError: the ROI does not fit
        elif f.shape[:2] != self._shape:
            return (f"camera frame changed size from {self._shape[1]}x{self._shape[0]} to {f.shape[1]}x{f.shape[0]}: "
                    "led_roi may be wrong now. Draw it again, or relearn() if it still fits")
        return None

    def _place(self, h: int, w: int) -> None:
        """Check the ROI against the camera frame; choose the ring samples and the patch."""
        x, y, rw, rh = self.led_roi
        if x < 0 or y < 0 or x + rw > w or y + rh > h:
            raise ValueError(f"led_roi {self.led_roi} is not inside the {w}x{h} camera frame")
        mx, my = max(8, round(RING_FRAC * rw)), max(8, round(RING_FRAC * rh))
        x0, y0, x1, y1 = max(0, x - mx), max(0, y - my), min(w, x + rw + mx), min(h, y + rh + my)
        around = np.ones((y1 - y0, x1 - x0), bool)
        around[max(y - y0 - 2, 0):y - y0 + rh + 2, max(x - x0 - 2, 0):x - x0 + rw + 2] = False   # 2 px: LED blur
        ring = np.flatnonzero(around)
        if len(ring) < MIN_RING_PX:
            raise ValueError(f"led_roi {self.led_roi} fills the {w}x{h} camera frame: leave surroundings "
                             "around it (they tell a light change from the LED)")
        self._crop = x0, y0, x1, y1
        self._ring = ring[np.linspace(0, len(ring) - 1, min(len(ring), RING_SAMPLES)).round().astype(int)]
        if self.patch is None:
            left = x + rw / 2 < w / 2                          # LED on the left: patch on the right
            px = G2G_PROJ_W - G2G_PATCH_EDGE - G2G_PATCH_PX if left else G2G_PATCH_EDGE
            self.patch = (px, (_strip_origin(_strip(0))[0] - G2G_PATCH_PX) // 2, G2G_PATCH_PX, G2G_PATCH_PX)
            _check_patch(self.patch, self.barcode)
        self._shape = (h, w)


def _int_rect(r, name: str) -> tuple[int, int, int, int]:
    try:
        v = [float(a) for a in r]
    except (TypeError, ValueError, OverflowError):
        v = []
    if len(v) != 4 or not all(math.isfinite(a) and a == int(a) for a in v) or min(v[2:]) <= 0:
        raise ValueError(f"{name} must be four whole numbers x, y, width, height with a positive size, got {r!r}")
    return tuple(int(a) for a in v)


def _check_patch(patch, barcode: bool) -> None:
    x, y, w, h = patch
    if x < 0 or y < 0 or x + w > G2G_PROJ_W or y + h > G2G_PROJ_H:
        raise ValueError(f"patch {patch} is not inside the {G2G_PROJ_W}x{G2G_PROJ_H} projector frame")
    if barcode:
        s = _strip(0)
        sy, sx = _strip_origin(s)
        if x < sx + s.shape[1] and sx < x + w and y < sy + s.shape[0] and sy < y + h:
            raise ValueError(f"patch {patch} covers the barcode strip at x {sx}, y {sy}")


def _strip(counter: int) -> np.ndarray:
    s = render_barcode(counter)
    return cv2.resize(s, None, fx=G2G_STRIP_SCALE, fy=G2G_STRIP_SCALE, interpolation=cv2.INTER_NEAREST)


def _strip_origin(strip: np.ndarray) -> tuple[int, int]:
    """(row, column) of the strip's top-left corner: bottom centre, whatever its size."""
    return G2G_PROJ_H - G2G_STRIP_BOTTOM - strip.shape[0], (G2G_PROJ_W - strip.shape[1]) // 2


def _brightest(diff: np.ndarray) -> float:
    """The LED_PX-th largest pixel of an h x w x 3 difference image, each pixel by its largest channel."""
    a = cv2.max(cv2.max(diff[..., 0], diff[..., 1]), diff[..., 2]).ravel()
    return float(np.partition(a, len(a) - LED_PX)[len(a) - LED_PX])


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


def request_camera(cap, width: int | None = None, height: int | None = None) -> None:
    """Ask a webcam for `width` x `height`, by default 1280x720, at 60 fps. MJPG first: most USB webcams reach
    that only compressed. The camera decides, and one that refuses works as it is: see camera_line."""
    if not (width or height):
        width, height = 1280, 720
    for prop, v in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")), (cv2.CAP_PROP_FRAME_WIDTH, width),
                    (cv2.CAP_PROP_FRAME_HEIGHT, height), (cv2.CAP_PROP_FPS, 60)):
        if v:
            cap.set(prop, v)


def watched(frames, seen: dict):
    """Pass the frames on; `seen` gets their arrival times ("t", the last 600) and picture size ("size")."""
    seen.setdefault("t", deque(maxlen=600))
    for t, frame in frames:
        seen["t"].append(t)
        seen["size"] = frame.shape[1], frame.shape[0]
        yield t, frame


def camera_line(seen: dict) -> str:
    """What the camera really delivered, e.g. "camera 1280x720 at 59.9 fps, longest gap 34 ms"."""
    dt = np.diff(seen.get("t", ()))
    dt = dt[dt > 0]
    if not len(dt):
        return "camera rate unknown"
    w, h = seen["size"]
    return f"camera {w}x{h} at {1 / np.mean(dt):.1f} fps, longest gap {1000 * dt.max():.0f} ms"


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
        if live:
            request_camera(cap, a.width, a.height)
        seen: dict = {}
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = float(fps) if np.isfinite(fps) and fps > 1 else 30.0
        wall = None if cal is None else (lambda w, h: wall_from_calibration(cal, w, h))
        max_frames = a.max_frames
        if a.headless and max_frames is None:
            max_frames = 300
        res = run(watched(capture_frames(cap, live=live, fps=fps), seen), headless=a.headless, max_frames=max_frames,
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
    if live:
        timing += f" | {camera_line(seen)}"
    print(f"livewall app: {res['frames']} frames | {timing} | ball shown on {res['n_shown']} frames "
          f"| no video kept")
    return 0
