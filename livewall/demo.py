"""Screen demo without any hardware: a synthetic clip -> tracker -> live overlay -> MP4.

Shows exactly what the class would see on the wall, including the student's predicted path
(purple), the measured trail (cyan), the velocity arrow (green), the live graph panel, and an
on-screen HUD with the measured software latency and the injected display delay. Run with
--delay-ms 0 and --delay-ms 300 side by side to *see* the study's independent variable.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from livewall import kinematics
from livewall.geometry import make_wall_camera
from livewall.inject import DelayLine
from livewall.latency.timing import now_ns
from livewall.overlay import Overlay
from livewall.synth import suites
from livewall.synth.render import render_clip
from livewall.synth.scenes import default_scenes
from livewall.track.base import BaselineColorTracker


def render_demo(scene_name="projectile", nuisance="CLEAN", delay_ms=0.0, out="reports/demo.mp4", seed=0):
    cam = make_wall_camera()
    scene = default_scenes()[scene_name]
    nuis = getattr(suites, nuisance)
    tracker = BaselineColorTracker()
    ov = Overlay(cam.to_img)
    # a student's (slightly wrong) prediction: same throw, 15% less launch speed
    if hasattr(scene, "vx"):
        tt = np.linspace(0, 1.2, 60)
        g = scene.g
        px = scene.x0 + 0.85 * scene.vx * tt
        py = scene.y0 + 0.85 * scene.vy * tt - 0.5 * g * tt ** 2
        keep = py > 0.1
        ov.prediction = np.stack([px[keep], py[keep]], 1)
    delay = DelayLine(delay_ms / 1000.0)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (cam.width_px, cam.height_px))
    ts, xys = [], []
    refused = False
    for fr in render_clip(scene, cam, 60.0, nuis, seed):
        t0 = now_ns()
        det = tracker.update(fr.image, fr.t, fr.proj_mask)
        if det is not None and not det.predicted:
            xy = cam.to_world(det.px[None])[0]
            ts.append(fr.t)
            xys.append(xy)
            v = kinematics.velocity(np.array(ts[-9:]), np.array(xys[-9:]))[-1] if len(ts) >= 9 else None
            delay.push(fr.t, (xy, v))
        shown = delay.read_with_t(fr.t)
        if shown is None:
            # refused (startup, capture gap, stall): draw nothing from the delayed stream and say
            # why, instead of a stale or undelayed frame under a HUD claiming the requested delay
            img = fr.image.copy()
            refused = True
            hud2 = f"nothing shown: {delay.reason}"
        else:
            if refused:   # start a fresh trail/graph: no line drawn across the refused stretch
                ov.trail.clear()
                ov.series.clear()
                refused = False
            if not ov.trail or shown[0] != getattr(ov, "_last_t", None):
                ov._last_t = shown[0]
                ov.push(shown[0], *shown[1])
            img = ov.draw(fr.image.copy())
            hud2 = f"actual delay of this frame {delay.actual_delay_s * 1000:.0f} ms"
        sw_ms = (now_ns() - t0) / 1e6
        cv2.putText(img, f"software {sw_ms:5.1f} ms | requested delay {delay_ms:.0f} ms | t={fr.t:4.2f}s",
                    (20, cam.height_px - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, hud2[:110], (20, cam.height_px - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        if fr.index % 2 == 0:  # 60 fps capture -> 30 fps video
            vw.write(img)
    vw.release()
    print(f"wrote {out}")
    return out
