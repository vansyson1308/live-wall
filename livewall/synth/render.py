"""Deterministic camera-frame renderer with exact ground truth.

A frame is what the classroom camera would see: a textured, unevenly lit wall; a real ball
(shaded, colour-varying, motion-blurred over the exposure); and the nuisances that break
trackers in a projector classroom: sensor noise, lighting flicker, white-balance casts,
skin-coloured hands moving near the ball, ball-coloured posters, an arm occluding the path,
and *projected content of the same colour as the ball* (the system's own overlay seen by its
own camera — the projector feedback problem, docs/SPEC.md §4.3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import cv2
import numpy as np

from livewall.geometry import WallCamera
from livewall.synth.scenes import Scene

BALL_BGR = np.array([30, 110, 245], np.float32)     # orange tennis-ball-ish
SKIN_BGR = np.array([120, 150, 205], np.float32)
BALL_RADIUS_M = 0.033


@dataclass(frozen=True)
class Nuisance:
    noise_sigma: float = 2.0          # grey levels, additive Gaussian
    gain_jitter: float = 0.0          # per-frame multiplicative flicker amplitude
    exposure_s: float = 1 / 240       # shutter; blur length = speed * exposure
    subframes: int = 6
    vignette: float = 0.0             # 0.3 = corners 30% darker
    colour_cast: float = 0.0          # per-clip white-balance error amplitude (fraction)
    ball_desat: float = 0.0           # per-clip saturation loss of the ball, up to this fraction
    hands: int = 0                    # skin-coloured moving blobs (students' hands/faces)
    hands_over: bool = False          # hands pass in front of the ball (drawn over it)
    shake_px: float = 0.25            # per-frame camera shake SD (pixels)
    exposure_drift: float = 0.03      # slow auto-exposure wander amplitude (fraction)
    orange_posters: int = 0           # static ball-hued rectangles
    occluder_x_m: tuple | None = None  # (x_left, x_right) vertical arm band, world metres
    projection: bool = False          # closed-loop projected overlay (built by the bench from the
                                      # tracker's own past outputs, synth/projector.py)
    jpeg_quality: int | None = None
    clutter: int = 12


@dataclass
class Frame:
    index: int
    t: float                    # capture timestamp (mid-exposure), seconds
    image: np.ndarray           # HxWx3 uint8 BGR
    gt_px: np.ndarray           # (2,) ball centre in pixels (blur centroid)
    gt_m: np.ndarray            # (2,) ball centre on the wall at t, metres
    visible: bool               # >= 40% of the ball's disc area is unoccluded and inside the frame
    proj_mask: np.ndarray | None = field(default=None, repr=False)  # where *we* projected


def _background(cam: WallCamera, rng, n: Nuisance) -> np.ndarray:
    h, w = cam.height_px, cam.width_px
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 175 + 25 * np.sin(xx / 97.0) * np.cos(yy / 71.0)
    img = np.repeat(base[..., None], 3, 2)
    img[..., 0] += 8
    for _ in range(n.clutter):
        x0, y0 = int(rng.integers(0, w - 60)), int(rng.integers(0, h - 60))
        x1, y1 = x0 + int(rng.integers(30, 120)), y0 + int(rng.integers(30, 90))
        colour = (float(rng.integers(90, 230)), float(rng.integers(90, 200)), float(rng.integers(40, 120)))
        cv2.rectangle(img, (x0, y0), (x1, y1), colour, -1)
    for _ in range(n.orange_posters):
        x0, y0 = int(rng.integers(0, w - 120)), int(rng.integers(0, h - 80))
        col = BALL_BGR * rng.uniform(0.8, 1.05) + rng.normal(0, 8, 3)
        cv2.rectangle(img, (x0, y0), (x0 + int(rng.integers(50, 110)), y0 + int(rng.integers(20, 60))),
                      tuple(float(c) for c in col), -1)
    if n.vignette:
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / np.sqrt(2)
        img *= (1 - n.vignette * r ** 2)[..., None]
    return np.clip(img, 0, 255).astype(np.float32)


def _alpha_roi(centres_px: np.ndarray, radius_px: float, shape):
    """Motion-blurred disc coverage, computed only in the bounding box. Returns (alpha, y0, x0)."""
    pad = radius_px + 3
    x0 = int(max(0, np.floor(centres_px[:, 0].min() - pad)))
    y0 = int(max(0, np.floor(centres_px[:, 1].min() - pad)))
    x1 = int(min(shape[1], np.ceil(centres_px[:, 0].max() + pad)))
    y1 = int(min(shape[0], np.ceil(centres_px[:, 1].max() + pad)))
    if x1 <= x0 or y1 <= y0:
        return None, 0, 0
    acc = np.zeros((y1 - y0, x1 - x0), np.float32)
    for c in centres_px:
        layer = np.zeros_like(acc, np.uint8)
        cv2.circle(layer, (int(round((c[0] - x0) * 16)), int(round((c[1] - y0) * 16))),
                   int(round(radius_px * 16)), 255, -1, cv2.LINE_AA, 4)
        acc += layer
    return acc / (255.0 * len(centres_px)), y0, x0


def _ball_shade(alpha_shape, centre_rel, radius_px, colour):
    """Lit sphere look: brighter upper-left, darker rim."""
    h, w = alpha_shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - centre_rel[0] + 0.3 * radius_px) ** 2 + (yy - centre_rel[1] + 0.3 * radius_px) ** 2)
    k = np.clip(1.15 - 0.45 * d / max(radius_px, 1), 0.6, 1.15)
    return np.clip(colour[None, None, :] * k[..., None], 0, 255)


def render_clip(scene: Scene, cam: WallCamera, fps: float = 60.0,
                nuisance: Nuisance = Nuisance(), seed: int = 0, projector=None) -> Iterator[Frame]:
    """`projector(i, t) -> (alpha HxW float32 in [0,1], bgr colour) | None` is called lazily for
    frame i, so it can be built from the tracker's outputs up to frame i-1 (closed loop). Its light
    is composited OVER the scene, ball included, before sensor effects."""
    rng = np.random.default_rng(seed)
    n = nuisance
    bg = _background(cam, rng, n)
    shape = (cam.height_px, cam.width_px)
    nf = int(round(scene.duration * fps))
    r_px = BALL_RADIUS_M * cam.px_per_m()

    # per-clip appearance draws
    ball = BALL_BGR.copy()
    if n.ball_desat:
        grey = ball.mean()
        ball = ball + (grey - ball) * rng.uniform(0, n.ball_desat)
    cast = 1 + rng.uniform(-n.colour_cast, n.colour_cast, 3) if n.colour_cast else np.ones(3)
    drift_phase = rng.uniform(0, 2 * np.pi)
    noise = np.empty((*shape, 3), np.float32)
    hand_paths = [(rng.uniform(0.3, cam.width_m - 0.3, 2), rng.uniform(0.3, 1.8, 2), rng.uniform(0.3, 1.2))
                  for _ in range(n.hands)]

    occ_poly = None
    if n.occluder_x_m is not None:
        xl, xr = n.occluder_x_m
        occ_poly = cam.to_img(np.array([[xl, -1], [xr, -1], [xr, 9], [xl, 9]])).astype(np.int32)

    for i in range(nf):
        t = i / fps
        ts = t + (np.arange(n.subframes) + 0.5) / n.subframes * n.exposure_s - n.exposure_s / 2
        sub_px = cam.to_img(scene.pos(ts))
        gt_m = scene.pos(np.array([t]))[0]
        gt_px = sub_px.mean(0)

        img = bg.copy()

        hand_mask = np.zeros(shape, np.uint8) if n.hands else None
        for (xa, ya, f) in hand_paths:  # hands drift around the wall
            hx = xa[0] + (xa[1] - xa[0]) * (0.5 + 0.5 * np.sin(2 * np.pi * f * t))
            hy = ya[0] + (ya[1] - ya[0]) * (0.5 + 0.5 * np.cos(2 * np.pi * f * t))
            hp = cam.to_img(np.array([[hx, hy]]))[0]
            cv2.ellipse(hand_mask, (int(hp[0]), int(hp[1])), (int(r_px * 1.6), int(r_px * 2.2)), 20, 0, 360,
                        1, -1, cv2.LINE_AA)
        if hand_mask is not None and not n.hands_over:
            img[hand_mask > 0] = SKIN_BGR

        alpha, ay, ax = _alpha_roi(sub_px, r_px, shape)
        if alpha is not None:
            h_, w_ = alpha.shape
            shade = _ball_shade(alpha.shape, gt_px - (ax, ay), r_px, ball)
            roi = img[ay:ay + h_, ax:ax + w_]
            img[ay:ay + h_, ax:ax + w_] = roi * (1 - alpha[..., None]) + shade * alpha[..., None]

        occl = np.zeros(shape, np.uint8)
        if occ_poly is not None:
            cv2.fillConvexPoly(occl, occ_poly, 1)
            img[occl > 0] = SKIN_BGR * 0.85
        if hand_mask is not None and n.hands_over:
            img[hand_mask > 0] = SKIN_BGR
            occl |= hand_mask
        visible = False
        if alpha is not None:
            unocc = float((alpha * (1 - occl[ay:ay + alpha.shape[0], ax:ax + alpha.shape[1]])).sum())
            visible = unocc >= 0.4 * np.pi * r_px ** 2   # in-frame and unoccluded share of the disc

        proj_mask = None
        if projector is not None:
            pr = projector(i, t)
            if pr is not None:
                pa, pcol = pr
                img = img * (1 - pa[..., None]) + np.asarray(pcol, np.float32) * pa[..., None]
                proj_mask = cv2.dilate((pa > 0.02).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))

        # camera: sub-pixel shake, auto-exposure drift
        if n.shake_px:
            dx, dy = rng.normal(0, n.shake_px, 2)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            img = cv2.warpAffine(img, M, (shape[1], shape[0]), borderMode=cv2.BORDER_REFLECT)
            # proj_mask is NOT shaken: the system knows what it drew in calibrated coordinates,
            # the camera sees it shifted -> realistic small mask misalignment
            gt_px = gt_px + (dx, dy)
        gain = 1 + n.exposure_drift * np.sin(2 * np.pi * 0.4 * t + drift_phase)
        if n.gain_jitter:
            gain *= 1 + rng.uniform(-n.gain_jitter, n.gain_jitter)
        img = img * (cast * gain)
        if n.noise_sigma:
            # fresh sensor noise every frame; cv2.randn uses OpenCV's global RNG, so seed it per frame
            # (keeps clips deterministic even when several generators are interleaved)
            cv2.setRNGSeed((int(seed) * 1_000_003 + i * 7919 + 1) & 0x7FFFFFFF)
            cv2.randn(noise, (0, 0, 0), (n.noise_sigma,) * 3)
            img = img + noise
        img = np.clip(img, 0, 255).astype(np.uint8)
        if n.jpeg_quality:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, n.jpeg_quality])
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)

        yield Frame(i, t, img, gt_px, gt_m, bool(visible), proj_mask)
