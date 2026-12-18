"""Named benchmark suites. A suite = list of (clip_id, scene, nuisance, seed).

IDs are stable: acceptance.yaml refers to suites by name, and reports are compared run to run.
Changing a suite's content requires a DECISIONS.md entry (it moves every number).
"""
from __future__ import annotations

from livewall.synth.render import Nuisance
from livewall.synth.scenes import default_scenes  # noqa: F401  (seeded parameters)

CLEAN = Nuisance(noise_sigma=2.0)
HARD = Nuisance(noise_sigma=6.0, gain_jitter=0.12, exposure_s=1 / 120, jpeg_quality=80,
               vignette=0.3, colour_cast=0.08, ball_desat=0.35, hands=3, orange_posters=1)
OCCLUDED = Nuisance(noise_sigma=3.0, occluder_x_m=(1.3, 2.1), hands=2, hands_over=True)
PROJECTOR = Nuisance(noise_sigma=3.0, projection=True, hands=1)
FAST = Nuisance(noise_sigma=3.0, exposure_s=1 / 60, subframes=10)

SUITES = {
    # S1: the instrument check. Everything should pass with margin here.
    "S1_clean": [("free_fall", CLEAN), ("projectile", CLEAN), ("pendulum", CLEAN), ("incline", CLEAN)],
    # S2: real-classroom nuisances: noise, flicker, longer shutter, compression.
    "S2_hard": [("free_fall", HARD), ("projectile", HARD), ("pendulum", HARD), ("incline", HARD)],
    # S3: a student's arm crosses the ball path.
    "S3_occlusion": [("projectile", OCCLUDED), ("pendulum", OCCLUDED)],
    # S4: the projector draws ball-coloured graphics the camera can see.
    "S4_projector_feedback": [("projectile", PROJECTOR), ("pendulum", PROJECTOR), ("free_fall", PROJECTOR)],
    # S5: fast throw with long blur streaks.
    "S5_fast": [("fast_throw", FAST), ("projectile", FAST)],
}


def iter_suite(name: str, seeds=(0, 1)):
    """Each seed draws new scene parameters AND new nuisances. Public seeds: 0, 1.
    QC also runs hidden seeds (AGENTS.md), so tuning to the public clips does not pay."""
    for scene_name, nuis in SUITES[name]:
        for s in seeds:
            yield f"{name}/{scene_name}/seed{s}", default_scenes(s)[scene_name], nuis, s
