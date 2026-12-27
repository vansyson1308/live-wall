"""A webcam that sees the person: hands, or the joints of the body. Agent-owned (system side).

Two threads. One reads the camera and keeps only the newest picture, with the time at which it arrived. The other takes that
picture, asks the detector, follows the hands (tracking.py) and puts one Observation where poll() finds it. Each place holds
one thing: what is not taken in time is overwritten and counted, nothing waits in a line. The window thread never waits for
either. While two hands are known, the detector looks for the second one in a short thread of its own (closer.py).

No picture is kept, written or sent. The laptop may ask for the newest one, small, so that a person can stand in the right
place; it is never drawn on the wall.

Google's MediaPipe runs here, on the processor, in this program. It is imported when the camera is started and not before.
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import replace

import numpy as np

from livewall.studio.contract import ASPECT, CAMERA, JOINTS, Body, Hand, Observation
from livewall.studio.hub import AGE
from livewall.studio.reach import Reach
from livewall.studio.inputs.closer import HANDS, Closer
from livewall.studio.tracking import Raw, Tracker

# numbers of MediaPipe's landmarks
WRIST, THUMB, KNUCKLE, INDEX, MIDDLE, RING, LITTLE = 0, 4, 5, 8, 9, 13, 17
POSE = dict(zip(JOINTS, (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)))
COME, STAY = 0.65, 0.5                                        # how visible a joint has to be: one that was missing, one that was not
SILENT = 15                                                   # reads without a picture until the camera counts as gone
ASK = "Đóng chương trình khác dùng camera, xem quyền Camera của Windows, hoặc chọn số khác"         # one line of the panel
DARK = 140                                                    # almost all of a picture is below this (of 255): it is made lighter


class Unavailable(RuntimeError):
    """Why there is no camera input, in Vietnamese, with what to do."""


class Camera:
    kind = CAMERA

    def __init__(self, index: int = 0, what: str = "hands", mirror: bool = True, clock=time.perf_counter, capture=None,
                 detector=None, size=(1280, 720)):
        self.index, self.what, self.mirror, self.clock = index, what, mirror, clock
        self.reach = Reach()
        self.name = f"Camera {index}: {'bàn tay' if what == 'hands' else 'dáng người'}"
        self.reason = "Đang mở camera…"                       # None: running
        self.lost = False                                     # it stopped, or never began
        self.asked, self.mode = "{}x{}".format(*size), None   # for a report: what was wanted, what the driver says that it delivers
        self.count = {"pictures": 0, "answers": 0, "dropped": 0}
        self.answered = deque(maxlen=120)                     # times of the last answers
        self.took = deque(maxlen=240)                         # seconds from a picture's arrival to its answer
        self.shape = size[0] / size[1]
        self.watch = None                                     # setup: called with every raw place of a hand
        self._size, self._capture, self._detector = size, capture, detector
        self._newest = self._out = self._small = None
        self._stop = threading.Event()
        self._have = threading.Condition()
        self._seq = 0
        self._threads = []
        self._begun = clock()

    # ------------------------------------------------ window thread
    def start(self, later: bool = False) -> "Camera":
        """later: the model is loaded behind the window, which goes on meanwhile. What is missing is then told by `reason`; without
        it, at once by Unavailable. The camera is opened when the model is there, not before."""
        if self._detector is None and not later:
            self._detector = _detector(self.what)
        self._threads = [threading.Thread(target=self._guard, args=(f,), name=f"studio{f.__name__}", daemon=True)
                         for f in (self._read, self._think)]
        for t in self._threads:
            t.start()
        self._begun = self.clock()
        return self

    def poll(self, now: float) -> Observation | None:
        return self._out

    def picture(self):
        """The newest picture, small and mirrored like the hands, for the framing guide on the laptop. Not kept."""
        return self._small

    def silent(self, now: float) -> float:
        """Seconds without an answer: a camera that hangs says nothing by itself."""
        return now - (self.answered[-1] if self.answered else self._begun)

    def slow(self) -> float | None:
        """Answers a second, if a hand that is held up gets too old (hub.AGE) before the next answer comes, more than once in a
        while: 3 times in the last 30 answers. It comes and goes then. Else None."""
        came, took = list(self.answered)[-31:], list(self.took)[-31:]
        if len(took) < 10:
            return None
        gone = sum(b - a + t > AGE for a, b, t in zip(came, came[1:], took))
        return (len(came) - 1) / (came[-1] - came[0]) if gone >= 3 else None

    def stop(self) -> None:
        """Ask it to end, without waiting for it: `alive` says when the camera is free again."""
        with self._have:
            self._stop.set()
            self._newest = self._small = self._out = None
            self._have.notify_all()

    def close(self) -> None:
        self.stop()
        for t in self._threads:
            t.join(timeout=3)

    @property
    def alive(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    # ------------------------------------------------ the two threads
    def _guard(self, work) -> None:
        try:
            work()
        except Exception as e:                                # noqa: BLE001  a thread that dies must be seen
            self._fail(f"Phần nhận dạng dừng vì lỗi {type(e).__name__}: {e}"[:160])

    def _fail(self, why: str) -> None:
        with self._have:                                      # what the other thread has just found does not come after it
            if self._stop.is_set():
                return
            self._stop.set()
            self.reason, self.lost, self._newest, self._small = why, True, None, None
            now = self.clock()
            self._seq += 1
            self._out = Observation(self._seq, now, now, CAMERA, valid=False, reason=why)
            self._have.notify_all()

    def _read(self) -> None:
        while self._detector is None:                         # until the other thread has it, or has said why not
            if self._stop.wait(0.02):
                return
        cap = (self._capture or _open)(self.index, self._size)
        if cap is None:
            self._fail(f"Không mở được camera {self.index}. {ASK}")
            return
        self.mode = _mode(cap)
        try:
            missed = 0
            while not self._stop.is_set():
                ok, picture = cap.read()
                if not ok or picture is None:
                    missed += 1
                    if missed >= SILENT:
                        self._fail("Mất camera. Cắm lại dây rồi bấm Thử lại, hoặc chuyển sang chuột" if self.count["pictures"] else
                                   f"Camera {self.index} không cho hình nào. {ASK}")     # so it looks if Windows forbids it
                        return
                    time.sleep(0.01)
                    continue
                missed = 0
                self.count["pictures"] += 1
                with self._have:
                    if self._stop.is_set():
                        return
                    if self._newest is not None:
                        self.count["dropped"] += 1
                    self._newest = self.clock(), picture
                    self._have.notify()
        finally:
            cap.release()

    def _think(self) -> None:
        if self._detector is None:
            try:
                self._detector = _detector(self.what)
            except Unavailable as e:
                self._fail(str(e))
                return
        detect, tracker, last = self._detector, Tracker(), float("-inf")
        try:
            while not self._stop.is_set():
                with self._have:
                    if self._newest is None:
                        self._have.wait(0.2)
                    item, self._newest = self._newest, None
                if item is None or item[0] <= last:
                    continue
                last, picture = item
                self.shape = picture.shape[1] / picture.shape[0]
                if self.reach.shape != self.shape:
                    self.reach = replace(self.reach, shape=self.shape)
                small = _thumbnail(picture, self.mirror)
                with self._have:
                    if self._stop.is_set():                   # no picture is left behind in a camera that is off
                        return
                    self._small = small
                hands, body = self._places(detect(picture, last), tracker, last)
                with self._have:
                    now = self.clock()
                    if self._stop.is_set():
                        return                                # closed meanwhile: this answer belongs to nobody
                    self._seq += 1
                    self._out = Observation(self._seq, last, now, CAMERA, hands, body)
                    self.reason = None
                self.count["answers"] += 1
                self.answered.append(now)
                self.took.append(now - last)
        finally:
            close = getattr(detect, "close", None)
            if close:
                close()

    # ------------------------------------------------ picture -> canvas
    def _u(self, u: float) -> float:
        """The only place where left and right are exchanged."""
        return 1 - u if self.mirror else u

    def _places(self, found, tracker: Tracker, now: float) -> tuple[tuple[Hand, ...], Body | None]:
        raw = []
        if self.what == "hands":
            for h in found:
                u, v = self._u(h["palm"][0]), h["palm"][1]
                if self.watch:
                    self.watch(u, v)
                raw.append(Raw(self.reach(u, v), self.reach(self._u(h["tip"][0]), h["tip"][1]), h["gap"], h["size"],
                               h["side"], h["score"]))
            return tracker.update(raw, now), None
        out = self._out                                       # the window's thread may take it away
        joints, before = {}, out.body.joints if out and out.body else {}
        for name, (u, v, seen) in found.items():
            if seen >= (STAY if name in before else COME) and 0 <= u <= 1 and 0 <= v <= 1:             # the height of the picture is that of the wall
                joints[name] = ASPECT / 2 + (self._u(u) - 0.5) * self.shape, v
        raw = [Raw(joints[f"{side}_wrist"], side=side) for side in ("left", "right") if f"{side}_wrist" in joints]
        hands = tracker.update(raw, now)
        return hands, Body(joints, tuple(n for n in JOINTS if n not in joints)) if joints else None


# ------------------------------------------------ the real devices
def _open(index: int, size):
    import cv2

    from livewall.app import request_camera
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return None
    request_camera(cap, *size)
    return cap


def _mode(cap) -> dict | None:
    """Often not what it was asked for."""
    import cv2
    try:
        four = int(cap.get(cv2.CAP_PROP_FOURCC)) & 0xFFFFFFFF
        return {"size": f"{cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}",
                "pictures a second, says the driver": cap.get(cv2.CAP_PROP_FPS), "through": cap.getBackendName(),
                "format": "".join(c for c in four.to_bytes(4, "little").decode("latin-1") if c.isalnum()) or None}
    except (AttributeError, ValueError, cv2.error):           # no camera of OpenCV, or a driver that says nothing
        return None


def _thumbnail(picture, mirror: bool):
    import cv2
    small = cv2.resize(picture, (240, max(round(240 * picture.shape[0] / picture.shape[1]), 1)), interpolation=cv2.INTER_AREA)
    return small[:, ::-1].copy() if mirror else small


def _brighter(bgr):
    """A dark picture is made softer and lighter: as it is, the models miss most hands in it (docs/studio/REPORT.md, "In a dim
    room?"). A light one is left alone."""
    import cv2
    b, g, r = cv2.split(bgr[::4, ::4].copy())
    light = float(np.percentile(cv2.max(cv2.max(b, g), r), 99.5))                             # a small hand is not to be burnt white
    if light >= DARK:
        return bgr
    return cv2.convertScaleAbs(cv2.GaussianBlur(bgr, (0, 0), 1.2), alpha=min(200 / max(light, 1), 8))


def _detector(what: str):
    """detect(bgr, seconds) -> plain numbers. Unavailable if something is missing."""
    from livewall.studio import models
    model = models.ALL[what]
    try:
        os.environ.setdefault("GLOG_minloglevel", "2")
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
    except ImportError as e:
        raise Unavailable(f"Chưa có MediaPipe ({e}). Chạy py -3.11 scripts\\setup_studio.py, hoặc chơi bằng chuột") from e
    why = models.problem(model)
    if why:
        raise Unavailable(f"Model {model.what}: {why}. Chạy một lần khi có mạng: {models.command()}")
    base = BaseOptions(model_asset_buffer=model.file.read_bytes(), delegate=BaseOptions.Delegate.CPU)   # not by its path:
    if what == "hands":                                                                                # it may have accents
        return Closer([_Hands(mp, vision, base, vision.RunningMode.VIDEO, 1) for _ in range(HANDS)],
                      _Hands(mp, vision, base, vision.RunningMode.IMAGE, HANDS))
    return _Pose(mp, vision, base, vision.RunningMode.VIDEO)


class _Model:
    def __init__(self, mp, vision, base, mode, hands: int = 0):
        self.hands = hands
        self.mp, self.begin, self.last, self.still = mp, None, -1, mode == vision.RunningMode.IMAGE
        self.model = self.make(vision, base, mode)

    def ask(self, bgr, seconds: float):
        import cv2
        picture = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(_brighter(bgr), cv2.COLOR_BGR2RGB))
        if self.still:
            return self.model.detect(picture)
        self.begin = seconds if self.begin is None else self.begin
        self.last = max(self.last + 1, round((seconds - self.begin) * 1000))                  # it wants them to grow
        return self.model.detect_for_video(picture, self.last)

    def close(self) -> None:
        self.model.close()


class _Hands(_Model):
    def make(self, vision, base, mode):
        return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=base, running_mode=mode, num_hands=self.hands, min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.55, min_tracking_confidence=0.55))

    def __call__(self, bgr, seconds: float) -> list[dict]:
        r, shape = self.ask(bgr, seconds), bgr.shape[1] / bgr.shape[0]
        return [hand_numbers([(p.x, p.y) for p in points], shape,
                             side[0].category_name.lower(), side[0].score)
                for points, side in zip(r.hand_landmarks, r.handedness)]


class _Pose(_Model):
    def make(self, vision, base, mode):
        return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=base, running_mode=mode, num_poses=1, min_pose_detection_confidence=0.55,
            min_pose_presence_confidence=0.55, min_tracking_confidence=0.55))

    def __call__(self, bgr, seconds: float) -> dict[str, tuple[float, float, float]]:
        r = self.ask(bgr, seconds)
        if not r.pose_landmarks:
            return {}
        p = r.pose_landmarks[0]
        return {name: (p[i].x, p[i].y, min(p[i].visibility, p[i].presence)) for name, i in POSE.items()}


def hand_numbers(points, shape: float, side: str | None, score: float) -> dict:
    """What the studio needs of 21 landmarks. points: shares of the picture. The gap between thumb and index finger is taken
    in the picture, not from the model's own metres: those said "open" for more than half of 111 photographed pinches,
    because the depth of a finger tip is a guess (docs/studio/REPORT.md, "Does it see a pinch?")."""
    palm = [points[i] for i in (WRIST, KNUCKLE, MIDDLE, RING, LITTLE)]
    size = max(_far(points[WRIST], points[MIDDLE], shape), _far(points[KNUCKLE], points[LITTLE], shape) * 1.3)
    gap = _far(points[THUMB], points[INDEX], shape) / max(size, 1e-6)
    return {"palm": (sum(p[0] for p in palm) / 5, sum(p[1] for p in palm) / 5), "tip": points[INDEX], "gap": gap, "size": size,
            "side": side, "score": float(score)}


def _far(a, b, shape: float) -> float:
    return (((a[0] - b[0]) * shape) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
