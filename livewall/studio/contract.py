"""What passes between the parts of the studio. Agent-owned (system side).

Places are canvas units everywhere: x 0..ASPECT from the left, y 0..1 from the top, one unit is the height of the picture.
So a distance is the same number in every direction, and no force is stretched by a wide screen.

An Observation is one answer of one source. `hands` is what was really seen in it: () with valid=True means "looked, and
there is no hand"; valid=False means "could not look", with a reason. A joint that was not seen is not in `body.joints` and
is named in `body.missing`. Nothing is ever put at (0, 0) because it is not known.

Controls is what a scene gets for one step: the hands that count now, and what just happened to them. A hand that is lost
is in `lost`, not in `released`: letting go is a decision of the person, losing sight is not. `began` means: start anew with
this hand, also if its id is known (after a pause, and after a question). A line is never drawn over such a break.
"""
from __future__ import annotations

from dataclasses import dataclass, field

ASPECT = 16 / 9

MOUSE, SCRIPT, CAMERA = "mouse", "script", "camera"
SOURCES = MOUSE, SCRIPT, CAMERA

JOINTS = ("nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip",
          "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")


@dataclass(frozen=True)
class Hand:
    """One hand. id: the same as long as it is followed, never used again in a session."""
    id: int                                       # what a source calls it; a scene gets a new one after every loss
    xy: tuple[float, float]                       # middle of the palm
    v: tuple[float, float] = (0.0, 0.0)           # canvas units per second
    tip: tuple[float, float] | None = None        # tip of the index finger
    pinch: bool = False
    side: str | None = None                       # "left", "right": a hint of the detector, nothing is decided by it
    pinned: bool = False                          # put down by the operator: it stays without a hand
    score: float = 1.0                            # how sure the detector is, 0..1
    seen: bool = True                             # False: not in this picture, still held at its last place (0.12 s)
    sure: bool = True                             # False: it may be another hand (tracking.py). Its pinch and its ink end there
    breaks: int = 0                               # how often it went out of sight or was not sure since it is followed
    at: float | None = None                       # arrival of the picture in which it was really seen; None: that of its answer

    @property
    def point(self) -> tuple[float, float]:
        """For precise work: the finger tip if it is known."""
        return self.tip or self.xy


@dataclass(frozen=True)
class Body:
    """Joints of one person that were really seen, by the names of JOINTS. left: of the person, not of the picture."""
    joints: dict[str, tuple[float, float]]
    missing: tuple[str, ...] = ()


@dataclass(frozen=True)
class Observation:
    seq: int                                      # grows by one with every answer of a source
    captured: float                               # time.perf_counter when the picture arrived (mouse: when it was asked)
    result: float                                 # ... when the answer was there
    source: str                                   # MOUSE, SCRIPT or CAMERA
    hands: tuple[Hand, ...] = ()
    body: Body | None = None
    valid: bool = True
    reason: str | None = None                     # why not valid, in Vietnamese: the operator reads it


@dataclass(frozen=True)
class Controls:
    """For one step of a scene."""
    hands: tuple[Hand, ...] = ()
    body: Body | None = None
    began: frozenset = frozenset()                # ids that start anew in this step
    lost: frozenset = frozenset()                 # ids that are gone, for whatever reason
    pressed: frozenset = frozenset()              # ids whose pinch began
    released: frozenset = frozenset()             # ids that let go, seen in every picture from the pinch to the open hand
    broken: frozenset = frozenset()               # ids that were out of sight or in doubt since the last step, if only for one
                                                  # picture: what they had begun is given up. They have let go of nothing

    def hand(self, id: int) -> Hand | None:
        return next((h for h in self.hands if h.id == id), None)

    def still(self) -> "Controls":
        """The same hands without the events: for the second and later steps of one picture."""
        return Controls(self.hands, self.body)


NOTHING = Controls()


@dataclass(frozen=True)
class Option:
    """One answer the class can choose. at: where its mark is on the wall. shape: so that colour alone never tells."""
    text: str
    at: tuple[float, float]
    shape: str = "circle"                         # circle, square, triangle, diamond


@dataclass(frozen=True)
class Question:
    """Asked about the frozen scene. Either options with the index of the right one, or a place on the canvas."""
    text: str
    options: tuple[Option, ...] = ()
    right: int | None = None
    place: tuple[float, float] | None = None      # the right place, if the class has to point at one
    because: str = ""                             # one short sentence for the wall, computed from the same snapshot
    snapshot: dict = field(default_factory=dict)  # the numbers behind question, answer, arrows and variation
    note: str = ""                                # for the operator: what the scene put in because the hands did not
    staged: str = ""                              # for the wall, in a few words: what is not as the class left it. Empty: all is


@dataclass(frozen=True)
class Answer:
    choice: int | None = None
    place: tuple[float, float] | None = None
    skipped: bool = False                         # the teacher went on without one
