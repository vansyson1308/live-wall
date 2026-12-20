"""demo.py with an injected delay: a refused DelayLine read draws nothing from the delayed stream
(rule 7), and every frame it does draw is within one frame of the requested delay."""
import numpy as np

import livewall.demo as demo
from livewall.inject import DelayLine


def test_demo_shows_nothing_on_refused_reads(monkeypatch, tmp_path):
    reads = []

    class Recording(DelayLine):
        def read_with_t(self, t):
            r = super().read_with_t(t)
            reads.append((t, None if r is None else self.actual_delay_s, self.reason))
            return r

    drawn = []
    real_draw = demo.Overlay.draw

    def spy_draw(self, img):
        drawn.append(reads[-1][1] is not None)
        return real_draw(self, img)

    monkeypatch.setattr(demo, "DelayLine", Recording)
    monkeypatch.setattr(demo.Overlay, "draw", spy_draw)
    out = demo.render_demo(scene_name="projectile", nuisance="OCCLUDED", delay_ms=300.0,
                           out=str(tmp_path / "d.mp4"))
    assert (tmp_path / "d.mp4").exists() and out.endswith("d.mp4")
    shown = [a for _, a, _ in reads if a is not None]
    refused = [why for _, a, why in reads if a is None]
    assert shown and refused and all(why for why in refused)
    assert max(abs(a - 0.3) for a in shown) <= 1 / 60 + 1e-9       # never a stale/undelayed frame
    assert all(drawn)                                               # overlay drawn only when shown
    assert len(drawn) == len(shown) and np.isfinite(shown).all()
