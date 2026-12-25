"""The studio on a screen: windows, input, the lesson, the teacher's panel. Agent-owned (system side).

    Studio(session, source, windows).run()

One thread draws and decides. The camera has its own two (inputs/camera.py) and is only looked at from here, so the keys, the
black wall and the way out work whatever a camera or a detector does.
"""
from __future__ import annotations

import time

from livewall.studio import keys, lesson, panel, tours
from livewall.studio.contract import CAMERA, MOUSE, SCRIPT
from livewall.studio.engine import Session
from livewall.studio.inputs.mouse import Mouse
from livewall.studio.pace import TIERS, Governor, Pace
from livewall.studio.reach import Reach, Setup

SETUP = "Vươn tay thoải mái ra bốn phía. Đưa tay sang phải mà vòng tròn đi sang trái thì bấm M"
PANEL_S = 0.20                                                # how often the panel is drawn anew without a reason


class Studio:
    def __init__(self, session: Session, source, windows, *, tour: bool = False, setup: bool = True, reopen=None,
                 governor: Governor | None = None, sender=None, clock=time.monotonic):
        self.session, self.source, self.windows, self.clock = session, source, windows, clock
        self.reopen, self.sender = reopen, sender             # reopen(): a new camera source of the same kind
        self.pace, self.governor = Pace(), governor or Governor()
        self.done, self.hidden, self.help, self.trouble = False, False, False, ""
        self.tour = tours.Tour(session) if tour else None
        self.setup = Setup() if setup and source.kind == CAMERA and source.what == "hands" else None
        self._watch()
        self.buttons, self.boxes = panel.Buttons(), None
        self._view = self._drawn = None
        self._over = None                                     # the button under the pointer

    def _watch(self) -> None:
        if self.source.kind == CAMERA:
            self.source.watch = self._reached

    def _reached(self, u: float, v: float) -> None:           # called by the camera's thread; appending is all it does
        if self.setup:
            self.setup.take(u, v)

    # ------------------------------------------------ the loop
    def run(self, seconds: float | None = None) -> None:
        last = begin = self.clock()
        while not self.done and (seconds is None or last - begin < seconds):
            now = self.clock()
            self.turn(now, now - last)
            last = now

    def turn(self, now: float, elapsed: float) -> None:
        """One picture."""
        self._events(*self.windows.poll())
        if self.done:
            return
        if self.tour:
            self.source = self.tour.source(self.source)
        if self.setup and not self.session.paused:
            self.setup.step(elapsed)
            if self.setup.done():
                self._finish_setup(True)
        s = self.session
        s.advance(None if self.setup else self.source, elapsed, now)
        frame = s.frame()
        if self.setup and not s.black:
            lesson.reaching(frame, self.setup, self.source, s.time)
        elif self.source.kind == SCRIPT and not s.black:
            lesson.sample(frame)
        if self.sender:
            self.sender.picture(s, now)
        boxes = panel.layout(*self.windows.size, self.hidden)
        view = self._look(now)
        fresh = view != self._view or boxes != self.boxes or self._drawn is None or now - self._drawn >= PANEL_S
        image = None
        if fresh:
            image, self.buttons = panel.draw(boxes, view)
            self._view, self.boxes, self._drawn = view, boxes, now
        x, y, w, h = boxes.art
        self.windows.present(frame, image, boxes.art, panel.help_sheet(w, h) if self.help else None)
        end = self.clock()
        self.pace.picture(end, end - now, s.hub.seen if self.source.kind == CAMERA else None)
        if self.governor.picture(elapsed, end - now):
            self._tier()
        if self.windows.gone:
            self.done = True

    def _tier(self) -> None:
        tier = TIERS[self.governor.tier]
        self.windows.set_tier(tier)
        self.session.set_look(amount=tier.amount)
        self.session.said = f"Máy chậm lại nên hình đơn giản hơn (mức {tier.name}). Bài học không đổi"

    # ------------------------------------------------ keys, buttons, pointer
    def _events(self, struck, pointer, buttons) -> None:
        for key in struck:
            if what := keys.command(key, self.session.scene):
                self.do(what)
        on = self.buttons.at(*pointer) if pointer else None
        self._over = on
        mouse = self.source if self.source.kind == MOUSE else None
        if mouse:
            mouse.move(self._canvas(pointer)) if pointer and self.boxes else mouse.leave()
        for name, down in buttons:
            if name == "left" and down and on:
                self.do(on)
            elif name == "right" and down and mouse:
                self.do("pin")
            elif name == "left" and mouse:
                mouse.button(down and self._inside(pointer))
        if mouse:
            mouse.held = self.session.pinch

    def _canvas(self, p) -> tuple[float, float]:
        x, y, _, h = self.boxes.art
        return (p[0] - x) / h, (p[1] - y) / h

    def _inside(self, p) -> bool:
        if not p or not self.boxes:
            return False
        x, y, w, h = self.boxes.art
        return x <= p[0] < x + w and y <= p[1] < y + h

    def do(self, what: str) -> None:
        s = self.session
        self._drawn = None
        if what == "quit":
            self.done = True
        elif what == "help":
            self.help = not self.help
        elif what == "mouse" or (what == "play" and self.source.kind == SCRIPT):
            self._use(Mouse(), "Bây giờ chuột đóng vai bàn tay")
        elif what == "retry":
            self._retry()
        elif what == "mirror":
            self._mirror()
        elif what in ("darker", "brighter"):
            bright = min(max(s.look.bright * (0.8 if what == "darker" else 1.25), 0.15), 1.6)
            s.set_look(bright=bright)
            s.said = f"Độ sáng {round(100 * bright)} %"
        elif what == "calm":
            s.set_look(calm=not s.look.calm)
        elif what == "wall":
            if self.windows.wall_box:
                s.said = "Tường đã mở lại" if self.windows.open_wall() else "Chưa thấy màn hình tường. Cắm lại dây, đợi vài giây"
        elif self.setup and what in ("next", "skip"):
            self._finish_setup(what == "next")
        elif self.setup and what == "reset":
            self.setup.redo()
        elif what == "play":
            pass
        else:
            if what.startswith("scene:") and self.sender:
                s.said = "Đang vẽ qua Penumbra: chỉ có cảnh Vũ điệu lực hút. Muốn cảnh khác thì thoát và chạy lại không có Penumbra"
                return
            if what.startswith("scene:") and self.tour:
                self.tour.stop()
                self.tour = None
                self._use(Mouse(), "Chuyển động mẫu đã dừng. Bây giờ chuột đóng vai bàn tay")
            s.do(what)
            if what.startswith("scene:"):
                self._provider()

    def _use(self, source, said: str) -> None:
        old, self.source, self.tour, self.setup = self.source, source, None, None
        if old is not source:
            old.close()
        self.session.hub.new_source()
        self.session.said, self.trouble = said, ""
        self.pace.rest()

    def _retry(self) -> None:
        """The camera again: the old one is closed first, so it is never opened twice."""
        if self.source.kind != CAMERA or not self.reopen:
            return
        reach = self.source.reach
        mirror, what = self.source.mirror, self.source.what
        self.source.close()
        try:
            new = self.reopen(what)
        except RuntimeError as e:
            self.session.said = str(e)
            return
        new.reach, new.mirror = reach, mirror
        setup = self.setup
        self._use(new, "Đang mở lại camera…")
        self.setup = setup
        self._watch()

    def _provider(self) -> None:
        """A scene that needs the body, or no longer: the same camera with another detector. One of them runs, never two."""
        if self.source.kind != CAMERA or not self.reopen or self.session.scene.needs == self.source.what:
            return
        self.source.close()
        try:
            self._use(self.reopen(self.session.scene.needs), "Đổi phần nhận dạng, đợi vài giây")
            self._watch()
        except RuntimeError as e:
            self._use(Mouse(), f"{e}. Tạm dùng chuột")

    def _mirror(self) -> None:
        if self.source.kind == CAMERA:
            self.source.mirror = not self.source.mirror
            self.source.reach = Reach(1 - self.source.reach.x, self.source.reach.y, self.source.reach.half, self.source.reach.shape)
            self.session.hub.forget(pins=False)
            self.session.said = "Đã đổi gương: đưa tay sang phải, ánh sáng phải đi sang phải"
        else:
            self.session.said = "Đổi gương chỉ có khi dùng camera"

    def _finish_setup(self, use: bool) -> None:
        if use:
            self.source.reach = self.setup.result()
            lack = self.setup.missing()
            self.session.said = ("Với tới cả bức tường" if not lack else
                                 f"Tay chưa đưa đủ về phía: {', '.join(lack)}. Vẫn chơi được, bức tường đã thu theo tầm tay")
        else:
            self.session.said = "Dùng tầm tay mặc định"
        self.setup = None
        self.session.hub.forget()

    # ------------------------------------------------ what the panel shows
    def _look(self, now: float) -> panel.View:
        s, src = self.session, self.source
        good, status, trouble, guide, box = True, "", "", None, None
        if src.kind == CAMERA:
            o = s.hub.seen if not self.setup else src.poll(now)
            fresh = o is not None and o.valid and now - o.captured < 0.25
            hands = o.hands if fresh else ()
            good = fresh
            if src.reason:
                status, trouble = "chưa có hình", src.reason if src.lost else ""
            elif not fresh:
                status = "không có tin mới từ phần nhận dạng"
            elif src.what == "pose" and o.body:
                status = f"thấy {len(o.body.joints)}/13 khớp"
            elif hands:
                status = f"thấy {len(hands)} tay, chắc {round(100 * min(h.score for h in hands))} %"
            else:
                status = "chưa thấy tay"
            if src.reason and not src.lost:
                status = src.reason
            guide, box = src.picture(), src.reach.box() if src.what == "hands" and not self.setup else None
        elif src.kind == MOUSE:
            status = "đang ở trên hình" if src.at else "đưa chuột vào hình"
        p = self.pace.numbers()
        words = [f"{p['fps']:.0f} hình/giây" if p["fps"] else "", f"p95 {p['p95']:.0f} ms" if p["p95"] else "",
                 f"camera đến hình p95 {p['delay p95']:.0f} ms" if p["delay p95"] else "",
                 f"mức {TIERS[self.governor.tier].name}", self.windows.name.upper()]
        q, w = s.question, self.windows
        return panel.View(
            scene=s.key, state=s.state, page=s.page, pages=s.scene.pages, answered=s.answer is not None,
            options=tuple(o.text for o in q.options) if q else (), chosen=s.answer.choice if s.answer else None,
            actions=s.scene.actions, paused=s.paused, black=s.black, calm=s.look.calm, pinned=bool(s.hub.pins), pinch=s.pinch,
            mirror=src.mirror if src.kind == CAMERA else None, playing=src.kind == SCRIPT, source=src.name, good=good,
            status=status, trouble=trouble, camera=src.kind == CAMERA, said=s.said, pace=" · ".join(x for x in words if x),
            wall=self.sender.status() if self.sender else "Tường: đang chiếu" if w.wall else "Tường: mất màn hình" if w.lost_wall else "Chỉ trên laptop",
            lost_wall=w.lost_wall, setup=SETUP if self.setup else "", guide=guide, guide_box=box, help=self.help, over=self._over)
