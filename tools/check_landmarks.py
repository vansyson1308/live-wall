"""Does the real detector find a hand or a body in a picture of yours? Development only.

    .venv-studio/bin/python tools/check_landmarks.py hands picture.jpg
    .venv-studio/bin/python tools/check_landmarks.py pose picture.jpg

It goes through livewall/studio/inputs/camera.py, as a webcam does, and prints what the studio gets. Nothing is written or
sent. What was seen in which pictures is in docs/studio/REPORT.md.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livewall.studio.inputs import camera  # noqa: E402
from livewall.studio.tracking import PINCH_OFF, PINCH_ON  # noqa: E402


def main(what: str, file: str) -> int:
    picture = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_COLOR)
    if picture is None:
        sys.exit(f"{file}: not a picture")
    detect, took = camera._detector(what), []
    source = camera.Camera(0, what, mirror=False)
    tracker = camera.Tracker()
    for i in range(20):                                       # as 20 pictures of a camera
        begin = time.perf_counter()
        found = detect(picture, i / 30)
        took.append(time.perf_counter() - begin)
        hands, body = source._places(found, tracker, i / 30)
        if what == "hands":
            gaps = [round(h["gap"], 2) for h in found]
    detect.close()
    print(f"{picture.shape[1]}x{picture.shape[0]}, median {1000 * np.median(took):.0f} ms for one picture")
    for h in hands:
        print(f"hand {h.id}: palm {h.xy[0]:.2f}, {h.xy[1]:.2f}  pinch {h.pinch}  score {h.score:.2f}")
    if what == "hands" and hands:
        print(f"thumb to index finger, in palms: {gaps}; a pinch begins below {PINCH_ON} and ends above {PINCH_OFF}")
    if body:
        print("joints:", ", ".join(f"{n} {x:.2f}, {y:.2f}" for n, (x, y) in body.joints.items()))
        print("missing:", ", ".join(body.missing) or "none")
    return 0 if hands or body else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]) if len(sys.argv) == 3 else __doc__)
