"""The first window of the program: which lesson, with whose hand, on which screen. Agent-owned (system side).

    plan = Start(windows, saved).run()        a Plan, or None: closed

A person who got the program from somebody else sees this and no console. The preview plays the lesson that is chosen, by its
written trace. Nothing is ever shown on another screen from here: the projector is covered only after the page that asks
whether that screen is the projector was answered with a click. A camera is opened only for a person who chose it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from livewall.studio import keys, panel, product, text, wall
from livewall.studio.engine import Look, Session
from livewall.studio.pace import TIERS, Governor
from livewall.studio.scenes import ORDER, warm
from livewall.studio.tours import Loop

FIRST = "light"                                               # the first lesson of the profile (docs/STUDIO.md, section 4)
ORDERED = ("light", "field", "waves", *(k for k in ORDER if k not in panel.STAGE))
INPUTS = (("mouse", "Chuột", "Di chuột là đưa tay, giữ nút trái là chụm tay. Không dùng camera"),
          ("script", "Xem mẫu", "Máy tự chơi mẫu, không cần ai"),
          ("hands", "Bàn tay, qua webcam", "Chỉ người lớn đã đồng ý đứng trước webcam. Webcam nhìn người chơi, không nhìn vào tường. Không hình nào được lưu"))
ALONE = "Chưa thấy máy chiếu. Cắm dây, bật máy chiếu, rồi bấm Mở rộng màn hình"
CALM = 0.7                                                    # seconds after a new page in which no click counts: the second one of a double click
LOOK = 1.0                                                    # seconds between two looks at the screens
QUICK, WHOLE = (1, 30.0), (3, 120.0)                          # trials and seconds of each of the three lessons


@dataclass
class Plan:
    what: str                                                 # "play" or "check"
    scene: str = FIRST
    input: str = "mouse"
    webcam: int = 0
    box: tuple | None = None                                  # the screen of the wall
    speed: tuple | None = None                                # "check": trials, seconds; None: no measurement


class Start:
    def __init__(self, windows, last: Plan | None = None, saved=None, screens=None, clock=time.perf_counter):
        """last: what was chosen before. saved: a check.Saved, whose page is shown first."""
        self.windows, self.clock = windows, clock
        self.plan = last or Plan("play")
        self.plan.what = "play"
        self.saved = saved
        self.ask = screens or self._ask
        self.found, self._looked = [], float("-inf")
        self.page = "saved" if saved else "home"              # home, wall, check, models
        self.wanted = "play"                                  # what the page "wall" leads to
        self.buttons, self.over, self.done, self.answer = panel.Buttons(), None, False, None
        self.said = ""
        self._turned = float("-inf")                          # when the page became another one
        self.session = None
        self._preview()

    @staticmethod
    def _ask() -> list:
        try:
            return wall.screens()
        except ValueError:
            return []

    # ------------------------------------------------ the loop
    def run(self, seconds: float | None = None) -> Plan | None:
        fast = self.windows.name == "gl"
        governor = Governor(1 if fast else 3)
        self.windows.set_tier(TIERS[governor.tier])
        begin = last = self.clock()
        warmed = False
        while not self.done and (seconds is None or last - begin < seconds):
            now = self.clock()
            self.turn(now, now - last)
            if governor.picture(now - last):
                self.windows.set_tier(TIERS[governor.tier])
            last = now
            if not warmed:                                    # what every scene needs, behind a window that is there already
                warm(1)
                warmed, last = True, self.clock()
        return self.answer

    def turn(self, now: float, elapsed: float) -> None:
        struck, pointer, buttons = self.windows.poll()
        if now - self._looked >= LOOK:
            self._looked, self.found = now, self.ask()
            if self.plan.box and self.plan.box not in self.found[1:]:
                self.plan.box = None
                if self.page in ("wall", "check"):
                    self.page, self.said = "home", "Mất màn hình của máy chiếu. Cắm lại dây rồi chọn lại"
        self.over = self.buttons.at(*pointer) if pointer else None
        for name, down in buttons:
            if name == "left" and down and self.over and now - self._turned >= CALM:
                page = self.page
                self.do(self.over)
                if self.page != page:
                    self._turned = now
        for key in struck:
            if key in ("q", keys.ESC):
                self.do("back" if self.page != "home" else "quit")
        if self.windows.gone:
            self.done, self.answer = True, None
        if self.done:
            return
        s = self.session
        self.trace = self.tour.source(None)
        s.advance(self.trace, min(elapsed, 0.1), now)
        boxes = panel.layout(*self.windows.size)
        image = self._draw(boxes)
        self.windows.present(s.frame(), image, boxes.art, self._sheet(boxes) if self.page != "home" else None)

    def _preview(self) -> None:
        self.session = Session(self.plan.scene, 1, Look(0.34))
        self.tour = Loop(self.session)

    # ------------------------------------------------ what a click does
    def do(self, what: str) -> None:
        name, _, arg = what.partition(":")
        p, self.said = self.plan, ""
        if name == "quit":
            self.done, self.answer = True, None
        elif name == "back":
            self.page = "home"
        elif name == "scene":
            if arg != p.scene:
                p.scene = arg
                self._preview()
        elif name == "input":
            p.input = arg
        elif name == "webcam":
            p.webcam = (p.webcam + 1) % 4
        elif name == "screen":
            p.box = self.found[int(arg)] if 0 < int(arg) < len(self.found) else None
        elif name == "extend":
            self.said = _extend()
            self._looked = float("-inf")
        elif name == "begin":
            if p.input == "hands" and _lack():
                self.page = "models"
            elif p.box:
                self.wanted, self.page = "play", "wall"
            else:
                self._go("play")
        elif name == "check":
            if p.box is None and len(self.found) > 1:
                p.box = self.found[1]
            if p.box is None:
                self.said = ALONE
            else:
                self.page = "check"
        elif name in ("speed", "yes") and p.box is None and (name == "speed" or self.page == "wall"):
            self.page, self.said = "home", ALONE              # the screen went away under the page
        elif name == "speed":
            p.speed = {"quick": QUICK, "whole": WHOLE, "none": None}[arg]
            self.wanted, self.page = "check", "wall"
        elif name == "yes":
            self._go(self.wanted)
        elif name == "fetch":
            from livewall.studio import models
            self.page, self.said = "home", ("Đã có model. Bấm Bắt đầu" if models.prepare() else
                                            "Chưa tải được model. Kiểm tra mạng, hoặc chơi bằng chuột")
        elif name == "open" and self.saved:
            self.said = "" if product.show(self.saved.file if arg == "file" else self.saved.file.parent) else f"Tệp nằm ở {self.saved.file.parent}"
        elif name == "guide":
            self.said = "" if product.show(product.ROOT / "HUONG_DAN.html") else "Hướng dẫn: docs/STUDIO.md trong thư mục của chương trình"

    def _go(self, what: str) -> None:
        self.plan.what = what
        self.done, self.answer = True, self.plan

    # ------------------------------------------------ what is seen
    def _draw(self, b: panel.Boxes) -> np.ndarray:
        img = np.zeros((b.height, b.width, 3), np.uint8)
        self.buttons, p = panel.Buttons(), self.plan
        v = panel.View(p.scene, over=self.over)
        for x, y, w, h in (b.strip, b.column):
            img[y:y + h, x:x + w] = panel.GROUND
        home = self.page == "home"
        put = self.buttons if home else panel.Buttons()       # behind a page that asks something nothing can be pressed
        x0, _, width, height = b.column
        x, w, y = x0 + 12, width - 24, 14
        tall = 25 if height >= 660 else 22

        def title(words):
            nonlocal y
            text.put(img, words, (x, y + 9), 9.0, panel.MAIN)
            y += 17

        def row(words, command, on, tag=""):
            nonlocal y
            panel._button(img, put, (x, y, w, tall), words, command, v, "", on, tag=tag)
            y += tall + 3
        title("Chọn bài")
        for key in ORDERED:
            row(panel.TITLES[key], f"scene:{key}", key == p.scene, panel.STAGE.get(key, panel.TRIAL))
        y += 7
        title("Chơi bằng")
        for key, words, _ in INPUTS:
            row(words, f"input:{key}", key == p.input)
        y += 7
        title("Chiếu ở đâu")
        row("Chỉ trên laptop", "screen:0", p.box is None)
        for i, (_, _, sw, sh) in list(enumerate(self.found))[1:3]:
            row(f"Màn hình {i + 1}", f"screen:{i}", p.box == self.found[i], f"{sw}×{sh}")
        y = max(y + 6, height - 124)
        panel._button(img, put, (x, y, w, 44), "Bắt đầu", "begin", v, strong=True)
        panel._button(img, put, (x, y + 50, w, 30), "Kiểm tra với máy chiếu", "check", v)
        panel._button(img, put, (x, y + 86, w // 2 - 2, 26), "Hướng dẫn", "guide", v)
        panel._button(img, put, (x + w // 2 + 2, y + 86, w // 2 - 2, 26), "Thoát", "quit", v)
        self._below(img, b, v, put)
        if not home:
            for x, y, w, h in (b.strip, b.column):
                img[y:y + h, x:x + w] = (img[y:y + h, x:x + w] * 0.45).astype(np.uint8)
        return img

    def _below(self, img, b, v, put) -> None:
        x0, y0, width, height = b.strip
        x, room = x0 + 14, width - 28
        text.put(img, product.NAME, (x, y0 + 26), 13.0, panel.INK)
        text.put(img, f"bản {product.VERSION}, bản thử", (x + text.width(product.NAME, 13.0) + 12, y0 + 26), 8.5, panel.SOFT)
        alone = len(self.found) < 2
        said = [(self.said or ALONE, panel.WARN)] if self.said or alone else []
        said.append((next(t for k, _, t in INPUTS if k == self.plan.input), panel.INK))                # who may stand there is never left out
        lines = [(line, colour) for words, colour in said for line in panel.fold(words, 9.5, room)]
        for i, (line, colour) in enumerate(lines[:3]):
            panel._line(img, line, (x, y0 + 46 + 16 * i), 9.5, colour, room)
        at = x
        row = [("Mở rộng màn hình", "extend")] if len(self.found) < 2 else []
        row += [(f"Webcam số {self.plan.webcam}, bấm để đổi", "webcam")] if self.plan.input == "hands" else []
        for said, command in row:
            wide = round(text.width(said, 9.0)) + 28
            panel._button(img, put, (at, y0 + 88, wide, 28), said, command, v)
            at += wide + 8

    def _sheet(self, b: panel.Boxes) -> np.ndarray:
        """A page over the preview. Its buttons are in the window's units like all others."""
        ax, ay, w, h = b.art
        img = np.full((h, w, 3), 20, np.uint8)
        title, lines, choices = getattr(self, f"_{self.page}")()
        x, y, room = round(w * 0.07), round(h * 0.13), round(w * 0.86)
        cap = min(max(h / 50, 8.0), 12.0)
        for line in panel.fold(title, cap * 1.5, room):
            text.put(img, line, (x, y), cap * 1.5, panel.MAIN)
            y += round(cap * 3)
        y += round(cap * 0.6)
        last = h - 46
        for words, colour in lines:
            for line in panel.fold(words, cap, room):
                if y < last - cap * 2.2:
                    text.put(img, line, (x, y), cap, colour)
                y += round(cap * 2.1)
            y += round(cap * 0.5)
        v, at, inside = panel.View(self.plan.scene, over=self.over), x, panel.Buttons()
        for i, (said, command) in enumerate(choices):
            wide = round(text.width(said, 9.0)) + 28
            at = w - x - wide if command == "yes" else at     # at the other end: no button of the page before was there
            panel._button(img, inside, (at, last, wide, 32), said, command, v, strong=command == "yes" or i == 0 and choices[-1][1] != "yes")
            at += wide + 8
        self.buttons.rects += [(ax + bx, ay + by, bw, bh, c) for bx, by, bw, bh, c in inside.rects]
        return img

    def _wall(self):
        x, y, w, h = self.plan.box
        main = self.found[0] if self.found else (0, 0, 0, 0)
        side = ("bên phải" if x >= main[0] + main[2] else "bên trái" if x + w <= main[0] else "phía trên" if y < main[1] else "phía dưới") + " laptop"
        return (f"Phủ kín màn hình {w}×{h}, {side}?",
                [("Đó đúng là máy chiếu, không phải màn hình ai đang làm việc.", panel.INK), ("Không ai đứng trong luồng sáng hay nhìn vào ống kính.", panel.INK),
                 ("Trong lúc chiếu: phím B tắt sáng tường ngay, phím Q thoát. Chương trình treo thì bấm nút Blank hoặc AV mute của máy chiếu: tìm nút đó trước.", panel.INK)],
                [("Quay lại", "back"), ("Đúng, chiếu đi", "yes")])

    def _check(self):
        def minutes(trials, seconds):
            return round(3 * trials * (seconds + 10) / 60)
        return ("Kiểm tra với máy chiếu",
                [("Chương trình dẫn từng bước: nhìn hình trên tường, tắt sáng, chơi một bài, rút rồi cắm lại dây. Mỗi bước bấm Đạt hoặc Không đạt.", panel.INK),
                 (f"Sau đó máy tự đo tốc độ, khi đó đừng chạm vào máy. Đo nhanh mất khoảng {minutes(*QUICK)} phút, đo đầy đủ khoảng {minutes(*WHOLE)} phút.", panel.INK),
                 ("Cuối cùng có một tệp kết quả trong thư mục Documents để gửi lại. Trong đó không có hình, tên hay tệp nào của bạn.", panel.SOFT)],
                [("Kiểm tra, đo nhanh", "speed:quick"), ("Kiểm tra, đo đầy đủ", "speed:whole"), ("Không đo", "speed:none"), ("Quay lại", "back")])

    def _models(self):
        return ("Chưa có model nhìn bàn tay",
                [("Cần tải một lần từ Google, khoảng 14 MB. Sau đó không cần mạng. Cửa sổ đứng yên trong lúc tải.", panel.INK),
                 ("Chơi bằng chuột thì không cần model này.", panel.SOFT)],
                [("Tải bây giờ", "fetch"), ("Quay lại", "back")])

    def _saved(self):
        colours = {"ĐẠT": panel.GOOD, "HỎNG": panel.STOP}
        return (self.saved.title, [(f"{r}: {t}", colours.get(r, panel.WARN)) for r, t in self.saved.lines]
                + [(f"Tệp kết quả: {'' if self.saved.file.parent.name != product.NAME else 'Documents, '}thư mục {self.saved.file.parent.name}, {self.saved.file.name}", panel.INK)],
                [("Mở tệp kết quả", "open:file"), ("Mở thư mục", "open:folder"), ("Xong", "back")])


def _lack() -> bool:
    from livewall.studio import models
    return any(models.problem(m) for m in models.ALL.values())


def _extend() -> str:
    """What Windows + P, Extend does. Only after a click."""
    import subprocess
    import sys
    if sys.platform != "win32":
        return "Đặt hai màn hình ở chế độ mở rộng trong cài đặt của hệ thống"
    try:
        subprocess.Popen(["DisplaySwitch.exe", "/extend"])
    except OSError:
        return "Bấm phím Windows + P rồi chọn Mở rộng (Extend)"
    return "Đã yêu cầu Windows mở rộng màn hình. Đợi vài giây"
