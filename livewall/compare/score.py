"""The distance between what was clicked and what the log says at the same moment: AC-6.4. Pure functions, metres.

`errors` looks every click up in the log at one time offset (rows.look_up). A click beside a late row is not used: nobody
knows what the log says there. Every other click counts. If the log has no measured position for it, for whatever reason,
its distance is infinite: a ball that was lost can make the median worse and never better. That also holds for a
click before the first or after the last row, so the app must run longer than the film.

`median` is the median of all distances that count, infinite ones among them. With an even number, and one of the two
in the middle infinite, it is infinite. Nothing is taken off: the constant part of the difference, which is
free when the time offset is looked for, is an error of the system and stays in.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from livewall.compare.rows import LATE, MEASURED, Path, look_up


@dataclass(frozen=True, eq=False)
class Errors:
    t: np.ndarray             # time of each click on the log's clock, s
    state: np.ndarray         # rows.MEASURED, LATE, OUTSIDE, LOST or GAP
    xy: np.ndarray            # the log's position, NaN if there is none
    rows: np.ndarray          # the two rows round it
    distance: np.ndarray      # m; infinite without a measured position, NaN if the click is not used

    @property
    def used(self) -> np.ndarray:
        return self.state != LATE


def errors(path: Path, t, xy, offset: float) -> Errors:
    """t, xy: time (film clock) and place (m) of every click. offset: time of the log = time of the film + offset."""
    at = np.asarray(t, float) + offset
    state, found, rows = look_up(path, at)
    d = np.linalg.norm(found - xy, axis=1)
    return Errors(at, state, found, rows, np.select([state == LATE, state != MEASURED], [np.nan, np.inf], d))


def median(distance) -> float:
    """Of the distances that count (NaN: does not); NaN if there is none."""
    d = np.sort(np.asarray(distance)[~np.isnan(distance)])
    return float((d[(len(d) - 1) // 2] + d[len(d) // 2]) / 2) if len(d) else float("nan")
