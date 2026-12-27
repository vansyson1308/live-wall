"""Letters, colours and shapes of the studio with the renderer that needs no graphics card."""
import re
from pathlib import Path

import numpy as np
import pytest

from livewall.studio import lesson, paint, panel, text
from livewall.studio.contract import ASPECT
from livewall.studio.engine import Look, Session
from livewall.studio.paint import IVORY, Frame, linear, srgb
from livewall.studio.render_cpu import CPU
from livewall.studio.scenes import ORDER

ROOT = Path(__file__).resolve().parents[1]
SIZE = 640, 360


def draw(fill, size=SIZE, times=1):
    r = CPU(size)
    for _ in range(times):
        f = Frame()
        fill(f)
        r.draw(f)
    return r.read().astype(int)


# ------------------------------------------------ words
def test_every_word_in_the_studio_has_its_letters():
    """Every string with a Vietnamese letter in the program, and every text that a scene can show."""
    said = set()
    for p in (ROOT / "livewall" / "studio").rglob("*.py"):
        if p.name in ("cli.py", "doctor.py", "models.py", "menu.py", "selftest.py", "wall.py"):
            continue                                          # these speak in the console
        code = re.sub(r'"""(?:.|\n)*?"""', "", p.read_text(encoding="utf-8"))
        for s in re.findall(r'f?"((?:[^"\\\n]|\\.)*)"', code):
            s = re.sub(r"\{[^{}]*\}", "0", s.replace('\\"', '"'))
            if re.search("[À-ỹ]", s):
                said.add(s)
    assert len(said) > 60
    assert {s: text.missing(s) for s in said if text.missing(s)} == {}


def test_a_letter_that_is_not_there_is_told():
    assert text.missing("a→b") == "→" and text.missing("Đoán xem: ấ ộ ữ ỷ ẵ?") == ""


def test_a_long_sentence_is_broken_between_words_and_stays_inside():
    words = "Hai nguồn mạnh bằng nhau. Ở giữa, một hạt đang đứng yên sẽ bắt đầu đi về đâu?"
    lines = lesson.wrap(words, lesson.CAP, ASPECT - 2 * lesson.SAFE)
    assert " ".join(lines) == words and len(lines) <= 3
    img = draw(lambda f: lesson.sentence(f, words))
    seen = np.argwhere(img.max(2) > 60)
    y, x = seen.min(0), seen.max(0)
    assert y[1] > 0.04 * 360 and x[1] < 640 - 0.04 * 360 and y[0] > 5


def test_words_are_as_tall_as_they_are_asked_to_be():
    img = draw(lambda f: f.text("HHH", (ASPECT / 2, 0.5), 0.1))
    rows = np.flatnonzero(img.max(2).max(1) > 60)
    assert len(rows) == pytest.approx(36, abs=2)


# ------------------------------------------------ light
def test_display_values_and_light_are_each_other_s_inverse():
    x = np.linspace(0, 1, 50)
    assert np.allclose(srgb(linear(x)), x, atol=1e-6)
    assert srgb(0.5) == pytest.approx(0.735, abs=0.002)        # IEC 61966-2-1


def test_a_plain_colour_comes_out_as_it_is_written():
    img = draw(lambda f: f.disc((ASPECT / 2, 0.5), 0.3, (0.5, 0.2, 0.05), over=True))
    want = [round(255 * c) for c in (0.05, 0.2, 0.5)]          # what is read is laid over the finished picture, as it is
    assert np.abs(img[180, 320] - want).max() <= 2


def test_light_that_is_added_never_gets_darker_than_its_parts():
    a = draw(lambda f: f.glow((0.8, 0.5), 0.1, (0.3, 0, 0)))
    b = draw(lambda f: f.glow((0.9, 0.5), 0.1, (0, 0.3, 0)))
    both = draw(lambda f: (f.glow((0.8, 0.5), 0.1, (0.3, 0, 0)), f.glow((0.9, 0.5), 0.1, (0, 0.3, 0))))
    assert (both - np.maximum(a, b)).min() >= -2


def test_black_is_black():
    r = CPU(SIZE)
    r.draw(Frame(dark=True))
    assert r.read().max() == 0
    s = Session("field", 1, Look(0.17))
    s.do("black")
    r.draw(s.frame())
    assert r.read().max() == 0


def test_a_shape_is_where_it_is_said_to_be_and_not_stretched():
    img = draw(lambda f: f.disc((0.4, 0.3), 0.1, IVORY, over=True)).max(2)
    y, x = np.nonzero(img > 128)
    assert (x.mean() + 0.5) / 360 == pytest.approx(0.4, abs=0.005) and (y.mean() + 0.5) / 360 == pytest.approx(0.3, abs=0.005)
    assert np.ptp(x) == pytest.approx(np.ptp(y), abs=1) and len(x) == pytest.approx(np.pi * 36 ** 2, rel=0.05)


def test_things_outside_the_wall_and_nothing_at_all_are_no_error():
    def odd(f):
        f.dots(np.zeros((0, 2)), 0.002, IVORY)
        f.dots(np.array([[-5.0, -5.0], [9.0, 9.0], [0.0, 0.0]]), 0.002, IVORY)
        f.line([(0.5, 0.5), (0.5, 0.5)], 0.003, IVORY)
        f.line([(-3, 0.5), (5, 0.5)], 0.003, IVORY)
        f.arrow((0.5, 0.5), (0.5, 0.5), 0.004, IVORY)
        f.ring((0.0, 0.0), 0.2, 0.01, IVORY)
        f.text("", (0.5, 0.5), 0.03)
    assert np.isfinite(draw(odd)).all()


def over(f: Frame, x: float = 0.0) -> None:
    """Every kind of thing that lies over a picture: a plate, a fading band, thin and thick lines, half and quite transparent ones,
    beyond the edges, one twice, and one that is brighter than white."""
    f.plate((0.2, 0.2, 0.5, 0.3), (0.02, 0.03, 0.08), 0.8, edge=IVORY)
    f.mesh([(0, 0), (ASPECT, 0), (ASPECT, 0.25), (0, 0.25)], [(0, 0, 0, 0.9), (0, 0, 0, 0.9), (0, 0, 0.1, 0), (0, 0, 0.1, 0)],
           [(0, 1, 2), (0, 2, 3)], over=True)
    f.mesh([(1.0, 0.6), (1.3, 0.6), (1.3, 0.8), (1.0, 0.8)], [(1.4, 0.8, 0.3, 1.0)] * 3 + [(1.2, 0.7, 0.2, 1.0)],
           [(0, 1, 2), (0, 2, 3), (0, 1, 3)], over=True)
    for r, alpha in ((0.001, 1.0), (0.004, 0.5), (0.012, 1.0), (0.004, 0.0)):
        f.line([(0.3 + x, 0.4), (0.9 + x, 0.7), (1.1 + x, 0.35)], r, (0.3, 0.9, 0.8), alpha, over=True)
    f.ring((0.0, 1.0), 0.3, 0.01, (1.0, 0.5, 0.4), 0.7, over=True)
    f.disc((3.0, 3.0), 0.1, IVORY, over=True)
    f.line([(3.0, 3.0), (4.0, 3.0)], 0.004, IVORY, over=True)
    f.disc((1.5, 0.5), 0.05, IVORY, 0.6, over=True)
    f.disc((1.5, 0.5), 0.05, IVORY, 0.6, over=True)


def test_what_stands_still_is_kept_and_looks_as_if_it_were_drawn_anew(monkeypatch):
    """The light behind it moves. After four pictures the lines start to move, too. An edge may be off by a few of 255."""
    kept, made = CPU(SIZE), []
    monkeypatch.setattr(kept, "_stamp", lambda op, make=kept._stamp: made.append(op) or make(op))
    for i in range(8):
        f = Frame()
        f.glow((0.3 + 0.15 * i, 0.4), 0.3, (0.5, 0.3, 0.9))
        over(f, 0.05 * max(i - 3, 0))
        anew = CPU(SIZE)
        anew.draw(f)
        kept.draw(f)
        off = np.abs(kept.read().astype(int) - anew.read())
        assert off.max() <= 12 and (off > 2).mean() < 0.002, i
        assert kept.read()[int(0.7 * 360), int(1.15 * 360)].tolist()[2] == 255                 # never round again to black
        if i == 1:
            assert len(made) == len(kept._stamps) == len(f.over) - 1                           # one of them was there twice
        assert len(made) == (0 if i == 0 else 12)             # each once, and never one that moves
    assert len(kept._stamps) == 12
    kept.draw(Frame())
    assert kept._stamps == {} and kept.read().max() == 0      # gone from the picture, gone from the memory


def test_what_is_kept_is_shown_only_for_the_very_same_shape_at_the_same_size():
    """The same corners with other faces, a line cut elsewhere or with another end, another colour, another size of the picture: nothing old
    comes back. Each comes right after the one that is most like it, and the last one before a change of size is the first after it."""
    corners, line = [(0.3, 0.3), (0.9, 0.3), (0.9, 0.8), (0.3, 0.8)], np.float32([[0.2, 0.2], [0.5, 0.7], [0.8, 0.2], [1.2, 0.7]])
    one, thin, half = np.ones((4, 4), np.float32), np.full(4, 0.004, np.float32), np.float32([[1, 1, 1, 0.5]] * 4)
    shapes = [lambda f, t=t, c=c: f.mesh(corners, c, [t], over=True) for c in (one, half) for t in ((0, 1, 2), (0, 2, 3))]
    shapes += [lambda f, n=n, r=r: f.over.append(paint.Strokes(line, r, one, np.array(n))) for r in (thin, 3 * thin) for n in ([0], [0, 2])]
    shapes += [lambda f, p=p: f.over.append(paint.Strokes(np.float32([*line[:3], p]), thin, one, np.array([0]))) for p in ((1.2, 0.7), (1.2, 0.5))]
    kept = CPU(SIZE)
    for size in (SIZE, (960, 540)):
        kept.resize(size, 0.5)
        for draw in (*shapes, shapes[0]):
            for _ in range(3):
                f = Frame()
                draw(f)
                kept.draw(f)
            anew = CPU(size)
            anew.draw(f)
            assert anew.read().max() > 100 and np.abs(kept.read().astype(int) - anew.read()).max() <= 12, size


def test_a_dark_shape_in_the_light_covers_what_is_behind_it():
    f = Frame()
    f.glow((0.9, 0.5), 0.4, (0.9, 0.9, 0.9))
    f.mesh([(0.8, 0.4), (1.0, 0.4), (1.0, 0.6), (0.8, 0.6)], (0, 0, 0, 1), [(0, 1, 2), (0, 2, 3)])
    r = CPU(SIZE, bloom=False)
    r.draw(f)
    assert r.read()[180, 324].max() == 0 and r.read()[180, 250].max() > 40


def test_trails_fade_and_stay_the_same_length_at_every_frame_rate():
    left = {}
    for fps in (30, 60):
        r = CPU(SIZE)
        for i in range(fps):
            f, x = Frame(), 0.3 + 1.0 * i / fps
            f.art.append(paint.Trails("t", np.float32([[x, 0.5]]), np.float32([[x + 1.0 / fps, 0.5]]),
                                      np.float32([[1, 1, 1]]), 0.004, 0.3, 1 / fps, i == 0, 1.0))
            r.draw(f)
        row = r.read()[175:186].max(2).max(0).astype(int)
        left[fps] = row
        assert row[int(1.25 * 360)] > row[int(0.8 * 360)] > row[int(0.4 * 360)]
    assert np.abs(left[30] - left[60])[150:440].max() < 25


# ------------------------------------------------ the scenes, really drawn
@pytest.mark.parametrize("key", ORDER)
def test_a_scene_at_rest_is_dark_with_something_to_see_and_no_words_of_the_laptop(key):
    s, r = Session(key, 1, Look(0.17)), CPU(SIZE)
    for _ in range(45):
        s.advance(None, 1 / 30, 0.0)
        r.draw(s.frame())
    img = r.read().astype(float)
    level = img.mean()
    assert 1 < level < 90 and np.percentile(img, 99.5) > 60, level


def test_the_panel_is_never_in_the_picture_of_the_wall():
    """The wall gets the Frame, the panel is an image of its own: nothing in frame() knows about it."""
    code = (ROOT / "livewall/studio/engine.py").read_text(encoding="utf-8")
    assert "panel" not in code and set(ORDER) <= panel.TITLES.keys()
