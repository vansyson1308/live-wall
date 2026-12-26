"""Pictures of the Studio for people who look at them: real pictures of its renderers, from written traces.

    python tools/studio_pictures.py [--renderer cpu|gl] [--scene all] [--seed 1] [--out studio-pictures]

seven.jpg         the seven scenes, a row each: nobody there, a hand (or a body), the question, the answer, one thing changed
gap-<scene>.jpg   the same seed twice, a picture every 0.6 s: above nobody comes, below a hand comes, goes and comes back
                  somewhere else. What stays the same in both rows is not an answer to the hand.
lesson-<scene>.jpg  the whole lesson of the scene's own trace, a picture for every step of it. The trace leaves the explanation after
                  its second page; the pages after that are turned by the key E, as a teacher does

No window, no camera, no network. The names of the steps are written under the pictures, not into them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livewall.studio import text  # noqa: E402
from livewall.studio.engine import EXPLAIN, EXPLORE, PREDICT, Look, Session  # noqa: E402
from livewall.studio.inputs.script import Move, Script  # noqa: E402
from livewall.studio.scenes import ORDER  # noqa: E402

FPS = 30
SMALL = (480, 270)
STEPS = {"idle": "chưa có ai", "hand": "có tay", "question": "câu hỏi", "answer": "trả lời", "change": "chỉ đổi một điều"}


def renderer(kind: str, size=(960, 540)):
    if kind == "cpu":
        from livewall.studio.render_cpu import CPU
        return CPU(size)
    import glfw
    import moderngl

    from livewall.studio.render_gl import GL
    if not glfw.init():
        raise SystemExit("no OpenGL here: --renderer cpu")
    for what, value in ((glfw.VISIBLE, False), (glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3),
                        (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)):
        glfw.window_hint(what, value)
    window = glfw.create_window(64, 64, "studio pictures", None, None)
    if not window:
        raise SystemExit("no OpenGL here: --renderer cpu")
    glfw.make_context_current(window)
    r = GL(moderngl.create_context(), size)
    r.window = window                                         # as long as the renderer lives
    return r


class Play:
    """A session that draws every picture (the renderer keeps trails) and can say what it shows now."""

    def __init__(self, key: str, seed: int, draw, source):
        self.s, self.draw, self.source = Session(key, seed, Look()), draw, source

    def picture(self) -> np.ndarray:
        self.s.advance(self.source, 1 / FPS, 0.0)
        self.draw.draw(self.s.frame())
        return self.draw.read()

    def until(self, t: float) -> np.ndarray:
        while True:
            picture = self.picture()
            if self.s.time >= t - 1e-6:
                return cv2.resize(picture, SMALL, interpolation=cv2.INTER_AREA)


def sheet(rows: list[list[tuple[str, np.ndarray]]], title: str) -> np.ndarray:
    """The pictures with a line of words under each, and a title that says what they are."""
    h, w = rows[0][0][1].shape[:2]
    line, columns = 26, max(map(len, rows))
    out = np.full((44 + len(rows) * (h + line), columns * w, 3), 18, np.uint8)
    text.put(out, title, (12, 29), 12, (235, 235, 235))
    for j, row in enumerate(rows):
        for i, (words, picture) in enumerate(row):
            y = 44 + j * (h + line)
            out[y:y + h, i * w + 1:(i + 1) * w - 1] = picture[:, 1:-1]
            text.put(out, words, (i * w + 10, y + h + 18), 9, (200, 200, 200))
    return out


def lesson(key: str, seed: int, draw) -> list[tuple[str, np.ndarray]]:
    """The scene's own trace: (step, picture) shortly before the lesson goes on, when everything has come in, and shortly before
    the hand goes."""
    p = Play(key, seed, draw, None)
    p.source = p.s.scene.rehearsal()
    steps, was, last = [], None, None
    begin = min((m.start for m in p.source.moves), default=p.source.enter)
    while not p.source.over(p.s.time):
        picture = p.picture()
        now = (p.s.state, p.s.page) if p.s.state != EXPLORE else (EXPLORE, 0 if p.s.time <= begin else 1)
        if was is not None and now != was:
            steps.append((was, last))
        c = p.s.last_controls
        if now != was or now != (EXPLORE, 1) or c.hands or c.body:
            last = cv2.resize(picture, SMALL, interpolation=cv2.INTER_AREA)
        was = now
    steps.append((was, last))
    names, seen = [], 0
    for (state, page), picture in steps:
        if state == EXPLORE:
            name = STEPS["idle"] if page == 0 else STEPS["hand"] if seen == 0 else "thử lại"
            seen += page
        else:
            name = STEPS["question"] if state == PREDICT else f"giải thích, trang {page + 1}"
        names.append((name, picture))
    last = max(i for i, (state, _) in enumerate(s for s, _ in steps) if state == EXPLAIN)
    return names[:last + 1] + further(key, seed, draw, steps[last][0][1]) + names[last + 1:]


def further(key: str, seed: int, draw, page: int) -> list[tuple[str, np.ndarray]]:
    """The pages after `page`: the same trace up to there, then nobody, and the key that turns the page every 6 seconds."""
    p = Play(key, seed, draw, None)
    p.source = p.s.scene.rehearsal()
    while (p.s.state, p.s.page) != (EXPLAIN, page):
        p.picture()
    p.source, out = Script(()), []
    p.until(p.s.time + 2)
    while page + 1 < p.s.scene.pages:
        page += 1
        p.s.do("next")
        out.append((f"giải thích, trang {page + 1}", p.until(p.s.time + 6)))
        assert (p.s.state, p.s.page) == (EXPLAIN, page), (key, p.s.state, p.s.page)
    return out


def visitor(key: str, session: Session):
    """A hand (or a body) from 1.0 to 2.6 s, nobody, and again from 3.8 s at another place."""
    moves = [Move(1.0, 2.6, [(0.45, 0.55), (0.7, 0.4), (0.95, 0.5)], ((0.9, 2.7),) if key in ("orbits", "garden") else ()),
             Move(3.8, 6.0, [(1.35, 0.35), (1.45, 0.55)])]
    if session.scene.needs != "pose":
        return Script(moves, length=6.2)
    whole = session.scene.rehearsal()
    return Script((), length=6.2, enter=1.0, body=lambda t: whole.body(whole.enter + 2 + t) if 1.0 <= t < 2.6 or 3.8 <= t < 6.0 else None)


def gap(key: str, seed: int, draw) -> list[list[tuple[str, np.ndarray]]]:
    rows = []
    for who in ("nobody", "visitor"):
        p = Play(key, seed, draw, Script((), length=6.2, enter=9.0))
        if who == "visitor":
            p.source = visitor(key, p.s)
        row = []
        for t in np.arange(0.9, 6.0, 0.6):
            picture = cv2.resize(p.until(t), (320, 180), interpolation=cv2.INTER_AREA)
            c = p.s.last_controls
            row.append((f"{t:.1f} s   " + ("có tay" if c.hands else "có người" if c.body else "không có ai"), picture))
        rows.append(row)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--renderer", choices=("cpu", "gl"), default="cpu")
    p.add_argument("--scene", choices=("all", *ORDER), default="all")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("studio-pictures"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    draw, seven = renderer(a.renderer), []
    what = f"Hình thật từ bộ vẽ ({a.renderer}), chuyển động mẫu, hạt giống {a.seed}"

    def keep(name, picture):
        path = a.out / f"{name}.jpg"
        path.write_bytes(cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
        print(path, flush=True)
    for key in ORDER if a.scene == "all" else (a.scene,):
        steps = lesson(key, a.seed, draw)
        title = Session(key, a.seed).scene.title
        rows = [steps[i:i + 5] for i in range(0, len(steps), 5)]
        keep(f"lesson-{key}", sheet(rows, f"{title}. {what}"))
        keep(f"gap-{key}", sheet(gap(key, a.seed, draw), f"{title}: trên không có ai, dưới có tay đến, đi, rồi đến lại. {what}"))
        by = {}
        for name, picture in steps:
            by.setdefault(name, picture)
        first = [by.get(STEPS["idle"], steps[0][1]), by[STEPS["hand"]], by[STEPS["question"]], by["giải thích, trang 1"],
                 by["giải thích, trang 2"]]
        seven.append([(f"{title}: {n}" if i == 0 else n, x) for i, (n, x) in enumerate(zip(STEPS.values(), first))])
    if len(seven) > 1:
        keep("seven", sheet(seven, f"LiveWall Studio, bảy cảnh. {what}"))


if __name__ == "__main__":
    main()
