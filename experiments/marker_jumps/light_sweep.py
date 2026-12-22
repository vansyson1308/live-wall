"""main's code: markers over 1.5 cm for a resting / slowly rolling ball, by strength of our light relative to the room."""
import sys, numpy as np, cv2; sys.path.insert(0, "tests"); cv2.setNumThreads(1)
from types import SimpleNamespace
import test_projector_renderer as T
from livewall.projector import calibrate
from livewall.synth.projcam import ProjectorCameraSim; from livewall.synth.render import render_clip; from livewall.synth.suites import CLEAN
class Roll:
    duration = 5.0
    def __init__(s, x0, y, v): s.x0, s.y, s.v = x0, y, v
    def pos(s, t): t = np.atleast_1d(np.asarray(t, float)); return np.c_[s.x0 + s.v * t, np.full_like(t, s.y)]
s = int(sys.argv[1])
sim = ProjectorCameraSim(s); H = calibrate(sim.capture); r = np.random.default_rng(s)
empty = [f.image for f in render_clip(T._Still((-6, -6)), sim.cam, 60.0, CLEAN, s)]
room = SimpleNamespace(sim=sim, H=H, empty=empty, ball=None)
x, y, v = r.uniform(.5, .9), r.uniform(.5, 1.2), r.uniform(.3, .6)
for k in (0.25, 0.5, 1.0, 1.5):
    for name, scene, sec in (("rest", Roll(x + 1, y, 0), 2.5), ("roll", Roll(x, y, v), 4.)):
        err, ball, _ = T._loop(room, scene, sec, k=k)
        e = np.array([np.nan if q is None else q for q in err], float); ok = np.isfinite(e)
        print(s, k, name, "frames", len(e), "shown", int(ok.sum()), "over", int((e[ok] > 1.5).sum()), "worst_cm", round(float(e[ok].max()) if ok.any() else -1, 1), flush=True)
