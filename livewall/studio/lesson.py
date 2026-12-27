"""The words of a lesson on the wall: question, choices, one sentence. The same in all scenes. Agent-owned (system side).

Words are at least CAP high, 3.4 % of the picture: on a picture of 1.5 m height a capital letter has 5 cm.
"""
from __future__ import annotations

import math
import re

from livewall.studio import text
from livewall.studio.contract import ASPECT, Answer, Hand, Question
from livewall.studio.paint import IVORY, MIST, TURQUOISE, Frame

CAP = 0.034
SAFE = 0.055                                                  # nothing is written closer to an edge
DARK = (0.012, 0.018, 0.045)
DWELL = 0.9                                                   # seconds a hand rests on a choice
PLATE_H, PLATE_Y = 0.090, 0.820
GUESS_CAP, GUESS_Y = 0.028, 0.845
STAGED_CAP, STAGED_Y = 0.026, 0.955                       # the marks over its letters stay clear of the plates
REASON = "Vì sao? Nói với bạn bên cạnh."                      # between the choice and the explanation, after the question
EXAMPLE = "Ví dụ dựng lại"
FADE = 12                                                     # steps of the dark band's soft edge: the processor draws them flat


def lines(words: str) -> list[str]:
    """A sentence as `sentence` writes it."""
    return wrap(words, CAP, ASPECT - 2 * SAFE - 0.10)


def wrap(words: str, cap: float, room: float) -> list[str]:
    """Lines not wider than room: a sentence on each of two if that goes, else as even as possible. A number stays with the
    words around it, a bracket with the one before, and two words that are one thing stay together."""
    def fits(line):
        return text.width(line, 1.0) * cap <= room

    if fits(words):
        return [words]
    ends = [m.end() for m in re.finditer(r"[.?] ", words)]
    if two := [(words[:n - 1], words[n:]) for n in ends if fits(words[:n - 1]) and fits(words[n:])]:
        return list(min(two, key=lambda x: max(text.width(line, 1.0) for line in x)))
    split = re.split(r"(?<!\d) (?![\d(]|(?<=vòng )tròn|(?<=mặt )nước)", words)
    for lines in range(2, 5):
        aim = text.width(words, 1.0) * cap / lines * 1.03
        out, line = [], ""
        for w in split:
            longer = f"{line} {w}".strip()
            size = text.width(longer, 1.0) * cap
            if line and (size > room or (size - aim > aim - text.width(line, 1.0) * cap and len(out) < lines - 1)):
                out.append(line)
                line = w
            else:
                line = longer
        out.append(line)
        if len(out) <= lines and all(map(fits, out)):
            return out
    return out


def sentence(f: Frame, words: str, alpha: float = 1.0, cap: float = CAP) -> None:
    """At the top, on a soft dark band, so that it can be read over any scene."""
    rows = wrap(words, cap, ASPECT - 2 * SAFE - 0.10)
    foot = SAFE + cap + (len(rows) - 1) * cap * 1.9
    dark = [(0.0, 0.80)] + [(foot + 0.02 + 0.10 * k / FADE, 0.80 * (0.5 + 0.5 * math.cos(math.pi * k / FADE)))
                            for k in range(FADE + 1)]
    f.mesh([(x, y) for y, _ in dark for x in (0, ASPECT)], [(*DARK, a * alpha) for _, a in dark for _ in (0, 1)],
           [t for i in range(0, 2 * FADE + 1, 2) for t in ((i, i + 1, i + 2), (i + 1, i + 3, i + 2))], over=True)
    for i, line in enumerate(rows):
        f.text(line, (ASPECT / 2, SAFE + cap + i * cap * 1.9), cap, IVORY, alpha)


def invitation(f: Frame, words: str, alpha: float) -> None:
    f.text(words, (ASPECT / 2, 0.905), 0.040, IVORY, alpha)


def plates(q: Question) -> list[tuple[float, float, float, float]]:
    """Where the choices are: x, y, width, height."""
    if not q.options:
        return []
    wide = [text.width(o.text, 1.0) * CAP + 0.135 for o in q.options]
    gap = min(0.05, (ASPECT - 2 * SAFE - sum(wide)) / max(len(wide) - 1, 1))
    x = (ASPECT - sum(wide) - gap * (len(wide) - 1)) / 2
    out = []
    for w in wide:
        out.append((x, PLATE_Y, w, PLATE_H))
        x += w + gap
    return out


def pointed(q: Question, hand: Hand) -> int | None:
    """The choice under a hand. The plates reach a little further than they look: a hand is not a mouse."""
    x, y = hand.point
    for i, (px, py, w, h) in enumerate(plates(q)):
        if px - 0.02 <= x <= px + w + 0.02 and py - 0.05 <= y <= py + h + 0.07:
            return i
    return None


def choices(f: Frame, q: Question, answer: Answer | None, over: int | None, part: float) -> None:
    """part: how much of the resting time on `over` has passed."""
    for i, (o, (x, y, w, h)) in enumerate(zip(q.options, plates(q))):
        mine = answer is not None and answer.choice == i
        f.plate((x, y, w, h), DARK, 0.84, edge=TURQUOISE if mine else IVORY if i == over else MIST,
                r=0.0036 if mine else 0.0026 if i == over else 0.0014, corner=0.03)
        at = x + 0.052, y + h / 2
        f.shape(o.shape, at, 0.0165, TURQUOISE if mine else IVORY, r=None if mine else 0.0028)
        if i == over and not mine and part > 0:
            f.ring(at, 0.031, 0.0030, TURQUOISE, part=max(part, 0.02), over=True)
        f.text(o.text, (x + 0.094, y + h / 2 + CAP / 2), CAP, IVORY, align="start")


def place(f: Frame, at, part: float, chosen: bool) -> None:
    """The mark of a class that points at a place."""
    f.ring(at, 0.024, 0.0030, TURQUOISE if chosen else IVORY, over=True)
    if chosen:
        f.disc(at, 0.007, TURQUOISE, over=True)
    elif part > 0:
        f.ring(at, 0.033, 0.0030, TURQUOISE, part=part, over=True)


def cursor(f: Frame, hand: Hand) -> None:
    f.ring(hand.point, 0.020, 0.0022, IVORY, 0.9, over=True)      # around the number of a source it lies on


def guess(option: str) -> str:
    return f"Lớp đoán: {option}"


def guess_width(option: str) -> float:
    return text.width(guess(option), 1.0) * GUESS_CAP + 0.11


def guessed(f: Frame, q: Question, answer: Answer | None, alpha: float) -> None:
    """Under the explanation: what the class chose, next to what came out. No points, no colours for right and wrong."""
    if answer is None or answer.skipped or answer.choice is None or alpha <= 0:
        return
    o = q.options[answer.choice]
    words, cap, w = guess(o.text), GUESS_CAP, guess_width(o.text)
    x, y = (ASPECT - w) / 2, GUESS_Y
    f.plate((x, y, w, 0.068), DARK, 0.75 * alpha, corner=0.02)
    f.shape(o.shape, (x + 0.036, y + 0.034), 0.0125, TURQUOISE, alpha)
    f.text(words, (x + 0.070, y + 0.034 + cap / 2), cap, IVORY, alpha, "start")


def why(question: str) -> str:
    """What was asked stays there while the class says why: its last sentence is the question."""
    return f"{question.split('. ')[-1]} {REASON}"


def rebuilt(what: str, page: bool = False) -> str:
    """page: of the explanation. It changes something itself, so there the list of what was changed before would be wrong."""
    return "" if not what else EXAMPLE if page else f"{EXAMPLE}: {what}"


def staged(f: Frame, what: str, alpha: float = 1.0, page: bool = False) -> None:
    """Under the choices: what the class sees is an example that the program has built, or changed so that it can be asked about."""
    if words := rebuilt(what, page):
        wide = text.width(words, 1.0) * STAGED_CAP + 0.05
        f.plate(((ASPECT - wide) / 2, STAGED_Y - 0.036, wide, 0.047), DARK, 0.70 * alpha, corner=0.012)
        f.text(words, (ASPECT / 2, STAGED_Y), STAGED_CAP, MIST, alpha)


def pulse(seconds: float) -> float:
    return 0.72 + 0.20 * math.sin(seconds * 1.7)


def sample(f: Frame) -> None:
    """On the wall too, as long as a trace moves the scene and no hand does."""
    f.text("Chuyển động mẫu", (ASPECT - 0.04, 0.968), 0.020, MIST, 0.75, "end")


def reaching(f: Frame, setup, camera, seconds: float) -> None:
    """The reach setup: where the hand is in the camera picture, and what is still missing. Instead of the words of the
    scene or of a lesson, which waits meanwhile."""
    f.over.clear()
    f.plate((0, 0, ASPECT, 1), DARK, 0.45, corner=0.0)
    sentence(f, "Vươn tay thoải mái: sang trái, sang phải, lên cao, xuống thấp")
    x, y, half = ASPECT / 2, 0.55, 0.30
    f.plate((x - half * ASPECT, y - half, 2 * half * ASPECT, 2 * half), DARK, 0.45, edge=MIST, corner=0.02)
    lack = setup.missing()
    for name, (dx, dy) in {"trái": (-1, 0), "phải": (1, 0), "cao": (0, -1), "thấp": (0, 1)}.items():
        far = (half * ASPECT if dx else half) - 0.075 + (0.012 * math.sin(4 * seconds) if name in lack else 0)
        a = x + dx * far, y + dy * far
        f.arrow(a, (a[0] + dx * 0.055, a[1] + dy * 0.055), 0.006, IVORY if name in lack else TURQUOISE,
                0.9 if name in lack else 0.6)
    way = [(x + (a - 0.5) * 2 * half * ASPECT, y + (b - 0.5) * 2 * half) for a, b in setup.places[-60:]]
    if len(way) > 1:
        f.line(way, 0.0020, TURQUOISE, 0.5, over=True)
        f.ring(way[-1], 0.020, 0.0040, IVORY, over=True)
    left = max(setup.LONG - setup.seconds, 0) / setup.LONG
    f.plate((x - 0.25, 0.915, 0.5, 0.012), MIST, 0.25, corner=0.006)
    if left > 0.02:
        f.plate((x - 0.25, 0.915, 0.5 * left, 0.012), TURQUOISE, 0.8, corner=0.006)
