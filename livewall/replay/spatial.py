"""Where a wall point is in the projector's picture, and back. Agent-owned (system side).

    at = on_wall(trial, room, picture_size(screen))       a layout for draw.diagram: the path at its real place

For drawing on the wall itself, 1:1. That is right only if the projector stands as it did at the calibration and gets
the same kind of picture: check.py asks the operator at two measured points before it is used. The diagram (draw.py)
does not need this.

Projector pixels are those of the calibration, a picture of 1280 x 720 whose pixel centres are whole numbers, so it
reaches from -0.5 to 1279.5. As a share of the picture that is (u + 0.5) / 1280, (v + 0.5) / 720.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from livewall.geometry import apply_h
from livewall.hardware import room_at
from livewall.projector import PROJ_H, PROJ_W, proj_from_world
from livewall.replay.draw import SIZE, letters_room
from livewall.replay.timeline import Trial

# px at 1280 x 720, from the letters to the edge, and to the path: at least (the ring is 27 px), and as far as is enough
EDGE, CLEAR, ENOUGH = 24, 40, 60


class WallMap:
    def __init__(self, room: dict):
        """room: as hardware.read_room gives it."""
        self.H, self.wall = room_at(room, *room["image_size"])
        middle = self.wall.to_world([[self.wall.width_px / 2, self.wall.height_px / 2]])[0]
        self._seen = np.sign(self.wall.H_img_from_world[2] @ [*middle, 1])

    def place(self, xy_m) -> np.ndarray:
        """n x 2 wall metres -> n x 2 projector pixels, also outside the picture; NaN if there is none."""
        xy = np.reshape(np.asarray(xy_m, float), (-1, 2))
        with np.errstate(all="ignore"):
            px = proj_from_world(self.H, self.wall, xy)
            if px is None:
                return np.full(xy.shape, np.nan)
            # Beyond the camera's horizon the formula gives a pixel too: the one of a point behind the camera.
            behind = self._seen * (np.c_[xy, np.ones(len(xy))] @ self.wall.H_img_from_world[2]) <= 0
        px[behind | ~np.isfinite(px).all(1)] = np.nan
        return px

    def projector_px(self, xy_m) -> tuple[tuple[float, float] | None, str | None]:
        """((u, v), None), or (None, why) for a point that the projector cannot light. It is never moved to the edge."""
        xy = np.asarray(xy_m, float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            return None, "not a wall position"
        u, v = self.place(xy)[0].tolist()
        if not math.isfinite(u):
            return None, "the calibration cannot place this position"
        if not lit([[u, v]])[0]:
            return None, "outside the projected picture"
        return (u, v), None

    def wall_m(self, uv) -> tuple[float, float]:
        """The wall point that this projector pixel lights."""
        return tuple(self.wall.to_world(apply_h(self.H, [uv]))[0].tolist())


def lit(px) -> np.ndarray:
    """Which of these projector pixels are in the picture. NaN is not."""
    u, v = np.reshape(px, (-1, 2)).T
    return (-0.5 <= u) & (u <= PROJ_W - 0.5) & (-0.5 <= v) & (v <= PROJ_H - 0.5)


@dataclass(frozen=True)
class OnWall:
    """A layout for draw.diagram: every wall point where the projector lights it. A straight line on the wall is one in
    the picture, but no single scale holds, so there are no pixels per metre."""
    map: WallMap
    size: tuple[int, int]                         # of the picture for the projector
    letters: tuple[float, float] | None           # top left corner of the room for the letters, px. None: no room
    frame = None                                  # nothing round it: this is not the diagram

    def px(self, xy) -> np.ndarray:
        """n x 2 wall metres -> n x 2 pixels; NaN for what the projector cannot light."""
        px = self.map.place(xy)
        px[~lit(px)] = np.nan
        return (px + 0.5) * (self.size[0] / PROJ_W, self.size[1] / PROJ_H) - 0.5


def picture_size(screen) -> tuple[int, int]:
    """The largest picture for this screen that has the shape of the calibration's patterns. OpenCV puts a picture of
    another shape on a full screen in its own way, stretched or with black edges: so this one lands where they did. On a
    16:9 screen it has the screen's own pixels."""
    k = min(screen[0] / PROJ_W, screen[1] / PROJ_H)
    return round(PROJ_W * k), round(PROJ_H * k)


def on_wall(trial: Trial, room: dict, size, marker=False) -> OnWall:
    """marker: as draw.Options, for one more line of letters."""
    at = OnWall(WallMap(room), tuple(size), None)
    between = [np.linspace(trial.xy[a:b - 1], trial.xy[a + 1:b], 9).reshape(-1, 2) for a, b in trial.runs]
    line = at.px(np.concatenate([trial.xy, *between]))
    return OnWall(at.map, at.size, _free_corner(line[np.isfinite(line).all(1)], at.size, letters_room(trial, marker)))


def _free_corner(line: np.ndarray, size, letters) -> tuple[float, float] | None:
    """Where the letters go: the corner furthest from the whole path, so that they stay where they are during the
    replay. If two are far enough, an upper one, and the left one. None if the path is too near to all four."""
    s = min(size[0] / SIZE[0], size[1] / SIZE[1])
    (w, h), edge = np.multiply(letters, s), EDGE * s

    def free(corner):
        beside = np.maximum(np.maximum(np.subtract(corner, line), line - np.add(corner, (w, h))), 0)
        return min(np.hypot(*beside.T).min(initial=np.inf), ENOUGH * s)
    best = max(((x, y) for y in (edge, size[1] - edge - h) for x in (edge, size[0] - edge - w)), key=free)
    return best if free(best) >= CLEAR * s else None
