"""Synthetic slow-motion phone video for the glass-to-glass tool (M3/M6). PROTECTED.

What the owner will film with a phone at 240 fps: an LED the system watches (the event) and the patch of
wall the projector lights in response. Each video frame integrates the light over its exposure (one
frame period), so the first lit frame is partly bright: that is what makes sub-frame timing possible.
The response starts on the projector's next 60 Hz refresh after the system's latency and rises in 8 ms
to 60 % brightness. Mild sensor noise, a slow exposure drift, H.264-like compression by the writer.
"""
from __future__ import annotations

import zlib

import cv2
import numpy as np

FPS = 240.0
W, H = 320, 240
LED_ROI = (30, 100, 24, 24)      # x, y, w, h
WALL_ROI = (200, 80, 80, 60)


def _signal(t, onsets, rise, amp, on_s):
    s = np.zeros_like(t)
    for o in onsets:
        a = np.clip((t - o) / rise, 0, 1) * amp
        a[t > o + on_s] = 0
        s = np.maximum(s, a)
    return s


def make_video(path: str, seed: int = 0, n_events: int = 40):
    """Write the video; return true (led_onset_s, latency_ms) per event."""
    rng = np.random.default_rng([zlib.crc32(b"g2gvideo"), int(seed)])
    led_on = np.cumsum(rng.uniform(0.35, 0.6, n_events)) + 0.3
    lat = rng.uniform(0.035, 0.095, n_events)                      # processing until the frame is ready
    refresh = 1 / 60.0
    phase = rng.uniform(0, refresh)
    resp_on = np.ceil((led_on + lat - phase) / refresh) * refresh + phase   # next projector refresh
    dur = led_on[-1] + 0.5
    nf = int(dur * FPS)
    sub = 16
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    base = np.full((H, W, 3), 40, np.uint8)
    cv2.rectangle(base, (WALL_ROI[0] - 20, WALL_ROI[1] - 20), (WALL_ROI[0] + WALL_ROI[2] + 20, WALL_ROI[1] + WALL_ROI[3] + 20), (70, 70, 70), -1)
    for i in range(nf):
        ts = (i + (np.arange(sub) + 0.5) / sub) / FPS               # exposure = one frame period
        led = _signal(ts, led_on, 0.001, 1.0, 0.15).mean()
        wall = _signal(ts, resp_on, 0.008, 0.6, 0.15).mean()
        drift = 1 + 0.03 * np.sin(2 * np.pi * i / nf)
        img = base.astype(np.float32)
        x, y, w, h = LED_ROI
        img[y:y + h, x:x + w] = 40 + 200 * led * drift
        x, y, w, h = WALL_ROI
        img[y:y + h, x:x + w] = 70 + 160 * wall * drift
        img += rng.normal(0, 2.0, img.shape)
        vw.write(np.clip(img, 0, 255).astype(np.uint8))
    vw.release()
    return [(float(o), float((r - o) * 1000)) for o, r in zip(led_on, resp_on)]
