"""The scenes that are there, in the order of the keys 1 to 7. Agent-owned (system side)."""
from __future__ import annotations

from importlib import import_module

ORDER = ("field", "waves", "light", "orbits", "shoal", "symmetry", "garden")


def warm(seed: int = 1) -> None:
    """Draw and compute once what a scene would else need at the moment at which its key is pressed: half a second here, most
    of it for the forest of `garden`, the school of `shoal` and the plaster of `light`."""
    for key in ORDER:
        if first := getattr(import_module(f"livewall.studio.scenes.{key}"), "warm", None):
            first(seed)


def make(key: str, **how):
    """A new scene. how: seed, amount (1.0: all particles), calm."""
    if key not in ORDER:
        raise ValueError(f"no scene {key!r}: {', '.join(ORDER)}")
    return import_module(f"livewall.studio.scenes.{key}").SCENE(**how)
