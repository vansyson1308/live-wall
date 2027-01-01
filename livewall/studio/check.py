"""Leads somebody who has never seen the program through the first evening with a projector, and writes down what came out.
Agent-owned (system side).

    check = Check(studio)        the steps, one after the other, in the strip below the preview
    speed(box, trials, seconds)  three lessons by their traces, measured and judged by tools/studio_report.py
    save(check, numbers)         one HTML file for a person, with the same numbers as JSON in it for a program

What the program can see by itself (the wall is dark, its screen is gone, it is back, a lesson was gone through) is never
asked. What only eyes can see is asked, one thing at a time. A step that was left out is not a pass. Nothing is sent: the
person gets a file and decides. The sheet docs/studio/PHIEU_THU_MAY_CHIEU.md asks for more than this; a good result here
does not replace it, and the file says so.
"""
from __future__ import annotations

import html
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from livewall.studio import product
from livewall.studio.engine import EXPLAIN, EXPLORE

GOOD, BAD, SKIPPED, OPEN = "ĐẠT", "HỎNG", "BỎ QUA", "CHƯA LÀM"
CALM = 0.7                                                    # seconds after a new step in which no click counts: the second one of a double click
WITH = {"dark": ("black", "light"), "lost": ("stays", "back")}                                # cannot be judged when the first was not done
JUDGE = (("Đạt", "task:good"), ("Không đạt", "task:bad"), ("Bỏ qua", "task:skip"))
WAIT = (("Không được", "task:bad"), ("Bỏ qua", "task:skip"))


@dataclass
class Step:
    key: str
    title: str                                                # in the result
    words: str                                                # what to do
    chart: bool = False                                       # the wall shows the test picture
    seen: str = ""                                            # the program waits for this by itself: dark, light, lesson, lost, back
    result: str = OPEN
    took: float | None = None
    why: str = ""                                             # of a fault that the program saw


def steps() -> list[Step]:
    return [
        Step("corners", "Đủ bốn góc, không lệch, vòng tròn tròn đều",
             "Nhìn lên tường. Có thấy đủ bốn góc 1, 2, 3, 4 và vòng tròn ở giữa có tròn đều không? (Máy chiếu không phải 16:9 thì có viền đen: vẫn đạt.)", chart=True),
        Step("colours", "Màu và chữ nhỏ đọc được từ cuối phòng",
             "Ra chỗ xa nhất của phòng. Ba màu đỏ, xanh lá, xanh dương có khác nhau rõ, và đọc được dòng \"Chữ nhỏ nhất của bài học\" không?", chart=True),
        Step("follow", "Ánh sáng trên tường đi theo chuột, không giật",
             "Di chuột chậm rồi nhanh trên hình ở laptop, khoảng 20 giây. Ánh sáng trên tường có theo đúng chiều và không giật không?"),
        Step("dark", "Phím B làm tường tối", "Bấm phím B trên bàn phím để tắt sáng tường.", seen="dark"),
        Step("black", "Tường đen ngay và vẫn đen", "Nhìn tường và đếm tới mười. Tường có đen ngay và vẫn đen không? (Máy chiếu có thể còn hắt sáng mờ: vẫn đạt.)"),
        Step("light", "Phím B mở lại tường", "Bấm B lần nữa để mở lại tường.", seen="light"),
        Step("lesson", "Đi hết một bài", "Bấm E để đặt câu hỏi, chọn một đáp án, rồi bấm E từng trang cho tới khi trở về Khám phá.", seen="lesson"),
        Step("lost", "Rút dây thì chương trình nhận ra", "Rút dây máy chiếu khỏi laptop. Chiếu không dây thì bấm Bỏ qua.", seen="lost"),
        Step("stays", "Hình không nhảy sang laptop", "Đã thấy mất màn hình tường. Laptop vẫn chỉ có cửa sổ này, không bị hình phủ kín, đúng không?"),
        Step("back", "Cắm lại dây rồi mở lại tường", "Cắm lại dây, đợi vài giây, rồi bấm phím W. Chưa được thì đợi thêm và bấm lại.", seen="back"),
    ]


class Check:
    """Studio.check. It looks after every picture, and draws nothing itself."""

    def __init__(self, clock=time.perf_counter):
        self.steps, self.at, self.clock = steps(), 0, clock
        self.begun = clock()
        self._explained = self._other = False                 # _other: the opposite of what is waited for was seen in this step
        self.away = ""                                        # why nothing is on the wall

    @property
    def now(self) -> Step | None:
        return self.steps[self.at] if self.at < len(self.steps) else None

    @property
    def over(self) -> bool:
        return self.now is None

    def task(self) -> tuple | None:
        s = self.now
        return s and (f"Kiểm tra với máy chiếu, bước {self.at + 1} trên {len(self.steps)}", self.away or s.words, WAIT if s.seen or self.away else JUDGE)

    def look(self, studio) -> None:
        """What the program sees by itself."""
        s, step, w = studio.session, self.now, studio.windows
        if step is None:
            return
        there, why = bool(w.wall) and not w.lost_wall, getattr(w, "why", "")
        self.away = ""
        if not there and (step.key not in ("lost", "stays", "back") or step.key == "lost" and not self._other or step.key == "back" and why):
            self.away = f"{why or 'Chưa có hình trên tường'}. Xem lại dây, đợi vài giây, rồi bấm phím W."
        if not step.seen or self.away:                        # without a wall a key shows nothing of it
            return
        if step.seen == "lesson":
            self._explained |= s.state == EXPLAIN and s.page + 1 == s.scene.pages
            done = self._explained and s.state == EXPLORE
        else:
            done = {"dark": s.black, "light": not s.black, "lost": not there, "back": there}[step.seen]
            self._other |= not done
            done = done and (self._other or step.seen == "back")                       # it was dark already, or there was no wall to lose: nobody tried it
        if done:
            self.answer(GOOD)

    def press(self, result: str) -> None:
        """A click of a person."""
        if self.clock() - self.begun >= CALM:
            self.answer(result)

    def stopped(self, why: str) -> None:
        """A fault of the program ends the check. What was done before stays."""
        from livewall.studio import record
        if self.now:
            self.now.result, self.now.why = BAD, record.nowhere(why)                                   # a folder has the name of a person in it

    def answer(self, result: str) -> None:
        step = self.now
        if step is None:
            return
        step.result, step.took = result, round(self.clock() - self.begun, 1)
        self.at += 1
        if step.key in WITH and result != GOOD:               # the wall was never dark, or no cable was pulled: nothing to look at, nothing to put back
            for _ in WITH[step.key]:
                self.now.result, self.at = SKIPPED, self.at + 1
        self.begun, self._explained, self._other, self.away = self.clock(), False, False, ""


# ------------------------------------------------ speed
def speed(box, trials: int, seconds: float, renderer: str = "gl") -> dict:
    """The three first lessons, one after the other, with the wall, by their written traces. Whatever goes wrong here must not
    cost the steps that somebody has just done: then there is a reason instead of numbers."""
    try:
        return _tool().found(["pilot", "--trials", str(trials), "--seconds", str(seconds), "--renderer", renderer,
                              "--out", str(product.results() / "số đo")], box) or {"not measured": "no file"}
    except (Exception, SystemExit) as e:                      # noqa: BLE001
        print(f"no speed: {type(e).__name__}: {e}")
        return {"not measured": f"{type(e).__name__}: {e}"}


def _tool():
    """tools/studio_report.py: it is no module of the package."""
    import importlib.util
    import sys
    if "studio_report" in sys.modules:
        return sys.modules["studio_report"]
    spec = importlib.util.spec_from_file_location("studio_report", product.ROOT / "tools" / "studio_report.py")
    module = sys.modules["studio_report"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(numbers: dict) -> list[tuple[str, str, str]]:
    """(result, lesson and trial, pictures a second and the gap) of every trial."""
    from livewall.studio.panel import TITLES
    out = []
    trials = numbers.get("result", {}).get("trials") or numbers.get("trials") or numbers.get("until then") or {}
    planned = numbers.get("planned") or []
    for name, n in trials.items():
        key, _, which = name.partition(" ")
        judged = [v.split(":")[0] for k, v in n.get("judged", {}).items()]
        exact = n.get("exact", {})
        fps, gap = exact.get("fps"), exact.get("p95 ms")
        told = f"{fps:.0f} hình/giây, 95 % khoảng cách {gap:.0f} ms" if fps and gap else "không đủ số"
        cut = n.get("stopped by hand")
        out.append(("CHƯA RÕ" if cut else BAD if "FAIL" in judged else GOOD if set(judged) == {"PASS"} else "CHƯA RÕ", f"{TITLES.get(key, key)}, lượt {which}",
                    "dừng giữa chừng" if cut else told))
    for name in planned:
        if name not in trials:
            key, _, which = name.partition(" ")
            out.append((OPEN, f"{TITLES.get(key, key)}, lượt {which}", "chưa đo"))
    return out


# ------------------------------------------------ the file
@dataclass
class Saved:
    file: Path
    title: str
    lines: list = field(default_factory=list)


def save(check: Check | None, numbers: dict | None, about: dict, folder: Path | None = None) -> Saved:
    """about: record.about(...) of the window that the steps were done in. A disk that is full costs the file, not the page that
    says what came out."""
    from livewall.studio import record
    done = check.steps if check else []
    measured = rows(numbers) if numbers else []
    bad = [s.title for s in done if s.result == BAD] + [f"Tốc độ, {n}" for r, n, _ in measured if r == BAD]
    left = [s.title for s in done if s.result in (SKIPPED, OPEN)] + [f"Tốc độ, {n}" for r, n, _ in measured if r in ("CHƯA RÕ", OPEN)] + ([] if measured else ["Đo tốc độ"])
    title = (f"Có {len(bad)} mục hỏng" if bad else f"Không mục nào hỏng, {len(left)} mục chưa kiểm" if left else "Mọi mục đều đạt")
    data = record.nowhere({"program": f"{product.NAME} {product.VERSION}", "about": about, "steps": [
        {"key": s.key, "title": s.title, "result": s.result, "seconds": s.took} | ({"why": s.why} if s.why else {}) for s in done], "speed": numbers or None})
    page, stem = _page(title, done, measured, about, data), f"Ket-qua-{time.strftime('%Y%m%d-%H%M%S')}"
    for place in (folder or product.results(), product.spare()):
        file = place / f"{stem}.html"
        try:
            place.mkdir(parents=True, exist_ok=True)
            while file.exists():
                file = file.with_name(f"{file.stem}-2.html")
            file.write_text(page, encoding="utf-8")
            break
        except OSError as e:
            print(f"no result in {place.name}: {e.strerror or e}")
    else:
        title += ". Không ghi được tệp kết quả: ổ đĩa đầy?"
    lines = [(s.result, s.title) for s in done if s.result != GOOD][:4]
    lines = lines or ([(GOOD, f"{len(done)} bước với tường")] if done else [])
    return Saved(file, title, lines + [(r, f"{n}: {told}") for r, n, told in measured][:4])


def _page(title, done, measured, about, data) -> str:
    def e(x):
        return html.escape(str(x))
    m, w = about.get("machine", {}), about.get("windows", {})
    screen = w.get("wall's screen")
    screen = f"{screen.get('pixels')}, {screen.get('hertz')} Hz" if isinstance(screen, dict) else screen or "không rõ"
    facts = [("Bản", f"{product.NAME} {product.VERSION}, mã {about.get('revision', {}).get('code', '')[:12]}"), ("Lúc", about.get("when")),
             ("Máy", f"{m.get('processor')}, {m.get('memory GB')} GB, {m.get('system')} ({m.get('build')}), {'cắm sạc' if m.get('power') == 'plugged in' else 'dùng pin' if m.get('power') else 'không rõ nguồn điện'}"),
             ("Vẽ bằng", w.get("card") or "CPU"), ("Máy chiếu", screen)]
    colour = {GOOD: "#1a7f4b", BAD: "#b3261e"}
    table = "".join(f'<tr><td style="color:{colour.get(r, "#7a5b00")};font-weight:600;white-space:nowrap">{e(r)}</td><td>{e(t)}</td><td>{e(x)}</td></tr>'
                    for r, t, x in [(s.result, s.title, s.why or ("" if s.took is None else f"{s.took:.0f} giây")) for s in done] + [(r, f"Tốc độ: {n}", x) for r, n, x in measured])
    return f"""<!doctype html><html lang="vi"><meta charset="utf-8"><title>{e(product.NAME)}: kết quả kiểm tra</title>
<style>body{{font:16px/1.5 system-ui,Segoe UI,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#1c2430}}td{{padding:.35rem .8rem .35rem 0;vertical-align:top;border-bottom:1px solid #e3e6ea}}table{{border-collapse:collapse;width:100%}}pre{{white-space:pre-wrap;font-size:12px;background:#f4f5f7;padding:1rem}}</style>
<h1>{e(title)}</h1>
<p>Gửi lại tệp này cho người đã đưa chương trình cho bạn. Trong tệp không có hình, tên, hay tệp nào của bạn. Thấy gì lạ thì viết thêm vào tin nhắn.</p>
<table>{table}</table><h2>Máy này</h2><table>{"".join(f"<tr><td>{e(a)}</td><td>{e(b)}</td></tr>" for a, b in facts)}</table>
<p>Kiểm tra này nói về chuột, màn hình và tốc độ của đúng máy này. Nó không nói gì về webcam, bàn tay hay lớp học.</p>
<details><summary>Số liệu đầy đủ, cho người sửa chương trình</summary><pre id="data">{e(json.dumps(data, ensure_ascii=False, indent=1))}</pre></details></html>
"""
