"""Which film frames are clicked. Fixed before the first click, from the visible frames alone. Pure functions.

The rule (RULE goes into the sealed file word for word). The visible frames are numbered through, cut into N_FRAMES equal
parts, and the middle frame of every part is asked for. A frame in which the ball's centre cannot be clicked is reported
with a reason, and the next frame of the reserve list takes its place. The reserve is spread over all visible frames by
halves, quarters, eighths and so on, and it is fixed at the same time as the list. So the operator decides THAT a frame
cannot be used, never which one comes instead, and the set of frames does not depend on the order of the work.

Nothing is made up for frames that are missing: with fewer than N_FRAMES visible frames, or more than MAX_REPLACED that
cannot be used, there is no result ("insufficient coverage"). Then the marked parts of the film were not the visible ones.
"""
from __future__ import annotations

import numpy as np

from livewall.hardware import Refused

N_FRAMES = 200
MAX_REPLACED = 50            # a quarter: with more, the frames that are easy to click would decide the median
RULE = (f"visible frames numbered through; the middle one of each of {N_FRAMES} equal parts; a frame that cannot be used is "
        f"replaced by the next of a reserve list of at most {MAX_REPLACED}, which is spread over the visible frames by halves, "
        "quarters, eighths ...; both lists were fixed before the first click")
WHY = ("the ball is hidden in part", "the ball is not in the picture", "the ball is too blurred",
       "the ball cannot be told from what is behind it")


def visible_frames(parts) -> np.ndarray:
    """The frames of the parts [[first, last], ...], each once, in order."""
    return np.unique(np.concatenate([np.arange(a, b + 1) for a, b in parts])) if len(parts) else np.zeros(0, int)


def choose(parts) -> tuple[list[int], list[int]]:
    """(the frames to click, the reserve in its order). Refused with too few visible frames."""
    v = visible_frames(parts)
    n = len(v)
    if n < N_FRAMES:
        raise Refused(f"insufficient coverage: the ball is visible in {n} frames, {N_FRAMES} different ones are needed")
    first = v[((np.arange(N_FRAMES) + 0.5) * n / N_FRAMES).astype(int)].tolist()
    reserve, used, j = [], set(first), 0
    while len(reserve) < min(MAX_REPLACED, n - N_FRAMES):
        j += 1
        part = int(f"{j:b}"[::-1], 2) / 2 ** j.bit_length()   # 1/2, 1/4, 3/4, 1/8, 5/8, 3/8, 7/8 ...
        frame = int(v[int(part * n)])
        if frame not in used:
            used.add(frame)
            reserve.append(frame)
    return first, reserve


def asked(first, reserve, unusable) -> list[int]:
    """The N_FRAMES frames to click when those in `unusable` are out: the list, then the reserve, without them. Refused if
    that is not enough."""
    out = [f for f in (*first, *reserve) if f not in unusable][:N_FRAMES]
    if len(out) < N_FRAMES:
        raise Refused(f"insufficient coverage: {len(unusable)} of the chosen frames cannot be used and the reserve is used up. "
                      "Mark the parts in which the ball can be seen more exactly, or film again")
    return out
