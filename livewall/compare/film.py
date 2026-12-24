"""The phone's film: when each picture was taken, and any picture again by its number.

scan(path, capture_fps) reads the film once, without converting or keeping a picture, and returns the Film: the time of
every frame in the file (its presentation time, never number / rate) and on the clock of the phone. How that clock was
established is latency.video.frame_clock's business and is kept in `clock`:

    "file"      the file says 100 frames per second or more: it is in real time, its own times count
    "tag"       a slowed-down file, the phone wrote the capture rate into it (Android)
    "argument"  a slowed-down file, the rate was typed in: nothing in the film proves it

Unlike the LED film of `g2g` this one has no projector refresh in it that could check the rate. So everything that does
not fit together is refused: no rate, two that differ, a film that changes its speed or its rate on the way (a
slow-motion export plays its ends at normal speed). A rate that is wrong all the same shows when film and log are
compared: align.py refuses a film whose clock runs faster or slower than the log's.

Known hole: a film with parts in slow motion and parts not, exported again with an even 30 frames per second, has even
times and passes every check in here once --capture-fps is given. Only align.py can catch it, by paths that do not fit. So: the
phone's original file.

Reader(film) finds a picture by its time. The seek of OpenCV is up to some frames off in a film with uneven times, but the
time it gives for the picture that it then reads is right; so that time decides, and never the number of a seek.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from livewall.hardware import Refused
from livewall.latency.video import container_info, frame_clock

READABLE = 0.98              # share of the frames that the file promises
STRETCH = 24                 # frames: 0.1 s at 240 fps ...
STRETCH_TOL = 1.5            # ... in which the usual time between frames may differ from the film's by this factor
CACHE = 12                   # pictures kept by a Reader: 75 MB at 1920x1080
WHY = {"bad_frame_times": "the times of its frames are missing or do not go up",
       "capture_rate_unknown": "it is a slow-motion file that does not say how fast it was filmed. Look up the rate in the "
                               "phone's camera settings and give it, for example --capture-fps 240",
       "capture_rate_too_low": "it was filmed at less than 100 pictures per second: film in slow motion, 240 fps",
       "capture_fps_contradicts_file": "the file is in real time at another rate than the one given or written in it",
       "capture_fps_contradicts_tag": "the rate given is not the one that the phone wrote into the file",
       "bad_capture_fps": "the capture rate is not a positive number",
       "uneven_frame_times_in_slowed_file": "its speed changes on the way (parts in slow motion, parts not): take the phone's "
                                            "original file, not an export or an edited copy"}


@dataclass(frozen=True, eq=False)
class Film:
    path: Path
    size: tuple[int, int]
    file_s: np.ndarray        # time of each frame in the file, s
    t: np.ndarray             # when it was taken, s from the first frame, on the phone's clock
    clock: dict               # frame_clock's: source, capture_fps, file_fps, slowed_by, dropped_frames


def scan(path, capture_fps: float | None = None) -> Film:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"there is no file {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        ok, first = cap.read() if cap.isOpened() else (False, None)
        if not ok:
            raise ValueError(f"cannot read {path.name}: it is damaged, not copied completely, or in a format that OpenCV does "
                             "not know")
        promised = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        file_s = [cap.get(cv2.CAP_PROP_POS_MSEC) / 1000]
        while cap.grab():
            file_s.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
    finally:
        cap.release()
    if len(file_s) < READABLE * promised:
        raise Refused(f"{path.name} promises {promised:.0f} frames and only {len(file_s)} can be read: copy the original file "
                      "from the phone again, untrimmed")
    file_s = np.array(file_s)
    t, clock = frame_clock(file_s, capture_fps, container_info(str(path))["capture_fps"])
    if t is None:
        raise Refused(f"{path.name} has no usable clock: {WHY.get(clock['reason'], clock['reason'])}")
    if (at := change_of_speed(file_s)) is not None:
        raise Refused(f"{path.name} has no usable clock: at {at:.1f} s (time in the file) the time between its frames changes "
                      f"for longer than single lost frames explain. {WHY['uneven_frame_times_in_slowed_file']}, and give the "
                      "phone enough light: some film with fewer pictures in the dark")
    return Film(path, first.shape[1::-1], file_s, t, {k: v for k, v in clock.items() if k != "reason"})


def change_of_speed(file_s) -> float | None:
    """Where (s in the file) STRETCH frames in a row have another usual distance than the frames of the film have, or None.
    frame_clock takes a slow part of a film in real time for lost frames: seven of eight, one after the other."""
    d = np.diff(file_s)
    if len(d) < STRETCH:
        return None
    usual = np.median(np.lib.stride_tricks.sliding_window_view(d, STRETCH), axis=1) / np.median(d)
    odd = np.flatnonzero((usual > STRETCH_TOL) | (usual < 1 / STRETCH_TOL))
    return float(file_s[odd[0]]) if len(odd) else None


class Reader:
    """picture(i) of a Film, forward or back, with CACHE pictures in memory. ValueError if the file gives other frames
    than when it was scanned."""

    def __init__(self, film: Film):
        self.film, self._next, self._kept = film, 0, OrderedDict()
        self._tick = float(np.diff(film.file_s).min()) / 2
        self._cap = cv2.VideoCapture(str(film.path))

    def picture(self, i: int) -> np.ndarray:
        if i not in self._kept:
            if not self._next <= i <= self._next + 2 * CACHE:
                self._seek(i)
            while self._next <= i:
                keep = self._next > i - CACHE                 # the ones before it too: the next step is often back
                if not self._cap.grab() or self._number() != self._next:
                    raise ValueError(f"cannot read frame {i} of {self.film.path.name}: has the file changed?")
                if keep:
                    ok, picture = self._cap.retrieve()
                    if not ok or picture.shape[1::-1] != self.film.size:
                        raise ValueError(f"cannot read frame {self._next} of {self.film.path.name}, or its size is another one")
                    self._kept[self._next] = picture
                self._next += 1
            while len(self._kept) > CACHE:
                self._kept.popitem(last=False)
        return self._kept[i]

    def _number(self) -> int:
        """Which frame has just been read, by its time; -1 if none has this time."""
        at = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        k = int(np.argmin(np.abs(self.film.file_s - at)))
        return k if abs(self.film.file_s[k] - at) < self._tick else -1

    def _seek(self, i: int) -> None:
        """Make the next frame one at or before i - CACHE, or the first one."""
        for back in (CACHE + 8, 8 * CACHE, 40 * CACHE):
            if i - back <= 0:
                break
            self._cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * self.film.file_s[i - back])
            if self._cap.grab() and 0 <= (k := self._number()) <= i - CACHE:
                self._next = k + 1
                return
        self._cap.release()                                   # from the start: slow, and always right
        self._cap, self._next = cv2.VideoCapture(str(self.film.path)), 0

    def close(self) -> None:
        self._cap.release()
