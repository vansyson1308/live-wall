"""The scenes that are there, in the order of the keys 1 to 7. Agent-owned (system side)."""
from __future__ import annotations

from importlib import import_module

ORDER = ("field", "waves", "light", "orbits", "shoal", "symmetry", "garden")


def make(key: str, **how):
    """A new scene. how: seed, amount (1.0: all particles), calm."""
    if key not in ORDER:
        raise ValueError(f"no scene {key!r}: {', '.join(ORDER)}")
    return import_module(f"livewall.studio.scenes.{key}").SCENE(**how)
