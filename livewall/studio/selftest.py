"""Plays every scene's trace through the real input, simulation, lesson and renderer, and looks at what came out.
Agent-owned (system side).

    python -m livewall studio --self-test --headless [--scene field] [--out FOLDER]

For each scene it compares two runs from the same seed, one with the trace and one without a hand, up to the picture after
the hand came in: something must have changed, near the hand, within two pictures. Then it goes through the whole trace:
question, answer, explanation, one thing changed. No camera, no network, no projector. This is evidence about the software
with a written input, nothing about a camera, a person or a room.
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

from livewall.studio.engine import EXPLAIN, EXPLORE, PREDICT, Look, Session
from livewall.studio.scenes import ORDER

FPS = 60
LOW = Look(amount=0.17)                                       # the lowest tier: what works there works everywhere
CHANGED = 6                                                   # grey levels: more than noise, less than anything to see
NEAR = 0.35                                                   # heights of the picture
NAMES = {"idle": "nghỉ", "response": "phản ứng", "question": "câu hỏi", "explain": "giải thích", "vary": "đổi một điều"}


def _run(session: Session, script, until: float) -> None:
    while session.time < until - 1e-9:
        session.advance(script, 1 / FPS, 0.0)


def response(key: str, renderer, seed: int = 1) -> dict:
    """What the first pictures after the hand came in show that they do not show without it."""
    pictures = {}
    for who in ("hand", "nobody"):
        s = Session(key, seed, LOW)
        script = s.scene.rehearsal()
        begin = script.enter
        if who == "nobody":
            script.moves, script.body = (), None
        script.waiting = []
        renderer.resize(renderer.size, renderer.scale)        # no trail of the other run
        shots = []
        while len(shots) < 3:
            s.advance(script, 1 / FPS, 0.0)
            if s.time > begin - 0.25:
                renderer.draw(s.frame())
            if s.time > begin + 1e-6:
                shots.append(renderer.read().astype(np.int16))
        pictures[who] = shots
    at = script_place(key, seed)
    for n, (a, b) in enumerate(zip(pictures["hand"], pictures["nobody"]), 1):
        much = np.abs(a - b).max(2)
        there = much > CHANGED
        if there.sum() >= 40:
            y, x = np.nonzero(there)
            h = much.shape[0]
            weight = much[there].astype(float)
            middle = np.average((x + 0.5) / h, weights=weight), np.average((y + 0.5) / h, weights=weight)
            return {"picture": n, "pixels": int(there.sum()), "distance": round(math.dist(middle, at), 3) if at else None}
    return {"picture": None, "pixels": int(there.sum()), "distance": None}


def script_place(key: str, seed: int):
    """Where the first hand comes in; None if the trace moves a whole body: it is answered along
    all of it, and in `symmetry` on the other side of the axis too."""
    s = Session(key, seed)
    script = s.scene.rehearsal()
    first = min(script.moves, key=lambda m: m.start, default=None)
    return first.at(first.start) if first and not script.body else None


def lesson(key: str, renderer, out: Path | None, seed: int = 1) -> dict:
    """The whole trace. Pictures at the moments that matter."""
    s = Session(key, seed, LOW)
    script = s.scene.rehearsal()
    states, took, shots, pages = [EXPLORE], [], {}, 0
    renderer.resize(renderer.size, renderer.scale)
    script.begin = s.time
    wanted = {"idle": script.enter - 0.05}
    asked = answer = None
    begin = time.perf_counter()
    while not script.over(s.time):
        a = time.perf_counter()
        s.advance(script, 1 / FPS, 0.0)
        took.append(time.perf_counter() - a)
        if s.state != states[-1]:
            states.append(s.state)
        if s.state == PREDICT:
            asked, answer = s.question, s.answer or answer
        pages = max(pages, s.page + 1 if s.state == EXPLAIN else 0)
        next_cue = script.waiting[0][0] + script.begin if script.waiting else script.begin + script.length
        name = {EXPLORE: "response" if EXPLAIN not in states else None, PREDICT: "question",
                EXPLAIN: "explain" if s.page == 0 else "vary" if s.page == 1 else None}[s.state]
        if name and s.time > next_cue - 1.5 / FPS and name not in shots:
            wanted[name] = s.time
        soon = any(0 <= t - s.time < 0.6 for t in (wanted["idle"], next_cue))
        due = [k for k, t in wanted.items() if k not in shots and s.time >= t]
        if soon or due:                                       # trails need the pictures before the one that is kept
            renderer.draw(s.frame())
        for k in due:
            shots[k] = renderer.read()
    while s.state == EXPLAIN:                                 # the pages that the trace leaves out
        pages = max(pages, s.page + 1)
        _run(s, script, s.time + 0.5)
        renderer.draw(s.frame())
        s.do("next")
    states += [s.state] if s.state != states[-1] else []
    facts = s.scene.facts()
    if out is not None:
        import cv2
        for k, img in shots.items():
            ok, png = cv2.imencode(".png", img)
            (out / f"{key}-{list(NAMES).index(k) + 1}-{k}.png").write_bytes(png.tobytes())
    return {"states": states, "pages": pages, "of": s.scene.pages, "answered": answer is not None, "right": asked.right if asked else None,
            "snapshot": sorted(asked.snapshot) if asked else [], "finite": _finite(facts), "shots": sorted(shots),
            "seconds": round(time.perf_counter() - begin, 1), "step ms p95": round(1000 * float(np.percentile(took, 95)), 2)}


def _finite(value) -> bool:
    if isinstance(value, dict):
        return all(map(_finite, value.values()))
    if isinstance(value, (list, tuple)):
        return all(map(_finite, value))
    return not isinstance(value, float) or math.isfinite(value)


def judge(seen: dict, done: dict) -> list[str]:
    """What is wrong, in Vietnamese; nothing: []."""
    out = []
    if seen["picture"] is None or seen["picture"] > 2:
        out.append("tay vào mà hai hình đầu không đổi")
    elif seen["distance"] is not None and seen["distance"] > NEAR:
        out.append(f"hình đổi ở chỗ cách tay {seen['distance']:.2f} chiều cao hình")
    if done["states"][:4] != [EXPLORE, PREDICT, EXPLAIN, EXPLORE]:
        out.append("không đi hết Khám phá, Dự đoán, Giải thích rồi về Khám phá")
    if done["pages"] < max(done["of"], 2):                    # the second one changes one thing
        out.append(f"mới mở {done['pages']}/{done['of']} trang giải thích")
    if not done["answered"]:
        out.append("câu trả lời không được ghi nhận")
    if not done["snapshot"]:
        out.append("câu hỏi không có trạng thái đóng băng")
    if not done["finite"]:
        out.append("mô phỏng có số vô hạn")
    return out


def main(a) -> int:
    if not a.headless:
        print("tự kiểm tra không cần cửa sổ: chạy như --headless")
    from livewall.studio.render_cpu import CPU
    out = None
    if a.out:
        out = Path(a.out)
        if out.exists():
            raise ValueError(f"{out} đã có. Chọn một tên thư mục mới: không ghi đè gì")
        out.mkdir(parents=True)
    renderer, report, bad = CPU((960, 540)), {}, 0
    order = ORDER if a.scene == "all" else (a.scene,)
    print("LiveWall Studio, tự kiểm tra bằng chuyển động mẫu: không camera, không máy chiếu, vẽ bằng CPU")
    for key in order:
        seen, done = response(key, renderer, a.seed), lesson(key, renderer, out, a.seed)
        wrong = judge(seen, done)
        bad += bool(wrong)
        report[key] = {"response": seen, "lesson": done, "problems": wrong}
        near = "" if seen["distance"] is None else f", cách tay {seen['distance']:.2f} chiều cao hình"
        print(f"  {'FAIL' if wrong else 'PASS'}  {key:9} phản ứng ở hình thứ {seen['picture']}{near}; "
              f"{done['pages']}/{done['of']} trang giải thích; bước p95 {done['step ms p95']} ms"
              + "".join(f"\n        {w}" for w in wrong))
    if out is not None:
        about = {"command": "studio --self-test --headless", "machine": f"{platform.system()} {platform.machine()}",
                 "python": platform.python_version(), "picture": "960x540", "renderer": "cpu", "clock": "scene time, 60 fps",
                 "seed": a.seed, "input": "written trace, no camera", "scenes": report}
        (out / "report.json").write_text(json.dumps(about, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"hình và số liệu: {out}")
    print(f"KẾT LUẬN: {len(report) - bad}/{len(report)} cảnh PASS. Chưa nói gì về camera, người thật hay phòng học")
    return int(bad > 0)
