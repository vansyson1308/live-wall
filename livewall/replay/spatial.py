"""Where a wall point is in the projector's picture, and back. Agent-owned (system side).

For drawing on the wall itself, 1:1. No command does that yet: it also needs the same projector mode and an unmoved
projector, and a check at two measured points after the calibration. The diagram (draw.py) does not use this.

Projector pixels are those of the calibration, a picture of 1280 x 720 whose pixel centres are whole numbers, so it
reaches from -0.5 to 1279.5. As a share of the picture that is (u + 0.5) / 1280, (v + 0.5) / 720.
"""
from __future__ import annotations

import numpy as np

from livewall.geometry import apply_h
from livewall.hardware import room_at
from livewall.projector import PROJ_H, PROJ_W, proj_from_world


class WallMap:
    def __init__(self, room: dict):
        """room: as hardware.read_room gives it."""
        self.H, self.wall = room_at(room, *room["image_size"])

    def projector_px(self, xy_m) -> tuple[tuple[float, float] | None, str | None]:
        """((u, v), None), or (None, why) for a point that the projector cannot light. It is never moved to the edge."""
        xy = np.asarray(xy_m, float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            return None, "not a wall position"
        # Beyond the camera's horizon the formula gives a pixel too: the one of a point behind the camera.
        w = self.wall.H_img_from_world[2]
        middle = self.wall.to_world([[self.wall.width_px / 2, self.wall.height_px / 2]])[0]
        px = proj_from_world(self.H, self.wall, xy)
        if px is None or not np.isfinite(px).all() or (w @ [*xy, 1]) * (w @ [*middle, 1]) <= 0:
            return None, "the calibration cannot place this position"
        u, v = px[0].tolist()
        if not (-0.5 <= u <= PROJ_W - 0.5 and -0.5 <= v <= PROJ_H - 0.5):
            return None, "outside the projected picture"
        return (u, v), None

    def wall_m(self, uv) -> tuple[float, float]:
        """The wall point that this projector pixel lights."""
        return tuple(self.wall.to_world(apply_h(self.H, [uv]))[0].tolist())
