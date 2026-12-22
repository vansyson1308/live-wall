"""Closed projector loop: the camera sees the light the system projects (Q-17, D-022). PROTECTED.

A surface reflects its colour times the light on it, so the projector adds k x (projected colour) x
(what the camera saw under room light): k = 1 is a projector as bright as the room. The light reaches
the camera MOTION_TO_PHOTON_S after the camera frame it was computed from. Scenes last 3 s because the
failure builds up: light on part of the ball pulls the measured centre, the next marker follows it.

Scenes: `rest` (ball held on the wall), `roll` (0.25 m/s), `swing` (pendulum), `taken` (a hand covers
the resting ball at 1.5 s and carries it off; from then on nothing may be marked).
"""
from __future__ import annotations

import zlib

import cv2
import numpy as np

from livewall.synth.projcam import MOTION_TO_PHOTON_S, ProjectorCameraSim
from livewall.synth.render import SKIN_BGR, render_clip
from livewall.synth.scenes import Pendulum, Scene
from livewall.synth.suites import CLEAN

FPS = 60.0
DURATION_S = 3.0
TAKEN_AT_S = 1.5
LIGHTS = (0.5, 1.0, 1.5)
SCENES = ("rest", "roll", "swing", "taken")
CROSS = np.array([[1.0, 0.1, 0.0], [0.1, 1.0, 0.1], [0.0, 0.1, 1.0]], np.float32)   # colour cross-talk


class _Line(Scene):
    def __init__(self, name, p0, v):
        super().__init__(name, duration=DURATION_S)
        self.p0, self.v = np.asarray(p0, float), np.asarray(v, float)

    def pos(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        return self.p0 + self.v * t[:, None]


def make_scene(name: str, seed: int) -> Scene:
    r = np.random.default_rng([zlib.crc32(name.encode()), int(seed)])
    if name in ("rest", "taken"):
        return _Line(name, (r.uniform(1.0, 3.0), r.uniform(0.7, 1.6)), (0, 0))
    if name == "roll":
        s = r.choice([-1, 1])
        return _Line(name, (2.0 - s * r.uniform(0.3, 0.6), r.uniform(0.7, 1.6)), (s * r.uniform(0.15, 0.35), 0))
    return Pendulum(name, duration=DURATION_S, px=r.uniform(1.6, 2.4), py=2.0, length=r.uniform(0.9, 1.2),
                    theta0_deg=r.uniform(18, 30))


def camera_picture(sim: ProjectorCameraSim, img: np.ndarray, out, k: float) -> np.ndarray:
    """The room-light picture `img` with projector frame `out` on the wall and on the ball."""
    if out is None or not out.any():
        return img
    lit = cv2.warpPerspective(out, sim.H_cam_from_proj, img.shape[1::-1])
    if not lit.any():
        return img
    x, y, w, h = cv2.boundingRect(lit.max(2))
    img = img.copy()
    at = np.s_[y:y + h, x:x + w]
    img[at] = np.clip(img[at] * (1 + k * (lit[at] / 255.0 @ CROSS.T)), 0, 255)
    return img


def _hand(sim, img, p_m, t):
    """A hand that covers the ball at TAKEN_AT_S and leaves with it at 0.8 m/s."""
    if t < TAKEN_AT_S - 0.4:
        return img
    dt = t - TAKEN_AT_S
    c = np.asarray(p_m, float) + (np.array([0.8 * dt, -0.3 * dt]) if dt > 0 else np.array([dt * 0.9, dt * 0.9]))
    u, v = sim.cam.to_img(c[None])[0]
    if -80 < u < 1040 and -80 < v < 620:
        cv2.ellipse(img, (int(u), int(v)), (17, 24), 20, 0, 360, tuple(float(x) for x in SKIN_BGR), -1, cv2.LINE_AA)
    return img


def run_loop(renderer, sim, name: str, seed: int, k: float):
    """Yields (t, ball position when this frame's light lands or None when there is no ball, projector
    frame). `renderer` may have `learning` / `learn_light(t, frame)`: it is then shown the empty wall
    first (at most 3 s), as in the runbook."""
    log, t0 = [(-9.0, None)], 0.0
    on_wall = lambda t: [o for a, o in log if a <= t + 1e-9][-1]
    if hasattr(renderer, "learn_light"):
        empty = _Line("empty", (-6, -6), (0, 0))
        for f in render_clip(empty, sim.cam, FPS, CLEAN, seed + 1):
            if not renderer.learning:
                break
            out = renderer.learn_light(f.t, camera_picture(sim, f.image, on_wall(f.t), k))
            log = log[-20:] + [(f.t + MOTION_TO_PHOTON_S, out)]
            t0 = f.t + 1 / FPS
    sc = make_scene(name, seed)
    gone = _Line("empty", (-6, -6), (0, 0))
    clips = render_clip(sc, sim.cam, FPS, CLEAN, seed)
    clips = zip(clips, render_clip(gone, sim.cam, FPS, CLEAN, seed)) if name == "taken" else ((f, None) for f in clips)
    for f, e in clips:
        t = t0 + f.t
        img = f.image
        if name == "taken":
            img = _hand(sim, (e if f.t >= TAKEN_AT_S else f).image.copy(), sc.p0, f.t)
        out = renderer.render(t, camera_picture(sim, img, on_wall(t), k))
        log = log[-20:] + [(t + MOTION_TO_PHOTON_S, out)]
        ta = f.t + MOTION_TO_PHOTON_S
        ball = None if name == "taken" and f.t >= TAKEN_AT_S else sc.pos(np.array([ta]))[0]
        yield f.t, ball, out
