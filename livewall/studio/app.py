"""The studio on a screen: windows, input, the lesson, the teacher's panel. Agent-owned (system side).

    Studio(session, source, windows).run()

The clock is time.perf_counter, for the camera too: time.monotonic moves in steps of 15.6 ms on Windows before Python 3.13.

One thread draws and decides. The camera has its own two (inputs/camera.py) and is only looked at from here, so the keys, the
black wall and the way out work whatever a camera or a detector does. Of everything that was pressed since the last picture the
way out comes first (the wall is closed before anything is cleaned up), then the dark wall: the dark picture, with its panel,
is handed over before any command is begun, also one that was pressed before it. A question is made in small pieces
(engine.Session.patience).
"""
from __future__ import annotations

import time

from livewall.studio import chart, keys, lesson, panel, tours
from livewall.studio.contract import CAMERA, JOINTS, MOUSE, SCRIPT
from livewall.studio.engine import EXPLORE, Session
from livewall.studio.hub import fresh
from livewall.studio.inputs.mouse import Mouse
from livewall.studio.pace import TIERS, Governor, Pace
from livewall.studio.reach import Reach, Setup

SETUP = "Vươn tay thoải mái ra bốn phía. Đưa tay sang phải mà vòng tròn đi sang trái thì bấm M"
PANEL_S = 0.20                                                # how often the panel is drawn anew without a reason
STUCK = "Camera cũ chưa nhả ra. Rút dây camera ra rồi cắm lại"
QUIET, OPENING, HELD = 2.0, 8.0, 3.0                          # seconds: a camera without an answer, one that opens, one that has to let go
PATIENCE = 0.025                                              # seconds of a picture that may go into the making of a question
BOUNCE, HOLD = 0.20, 1.1                                      # seconds: a key that is held down strikes again within BOUNCE, the
                                                              # first time within HOLD. That does not open a dark wall. A key is
                                                              # as old as it may be: struck just after the last look at the keys
WAITING = 16                                                  # commands that may wait for the next picture, behind a dark wall


class Studio:
    def __init__(self, session: Session, source, windows, *, tour: bool = False, setup: bool = True, reopen=None,
                 governor: Governor | None = None, sender=None, clock=time.perf_counter, check=None):
        self.session, self.source, self.windows, self.clock = session, source, windows, clock
        self.reopen, self.sender = reopen, sender             # reopen(): a new camera source of the same kind
        self.check, self.banner = check, ""                   # check.Check: somebody is led through the steps; banner: a report runs
        self.pace, self.governor = Pace(), governor or Governor()
        self.governor.pace(getattr(windows, "hertz", 60.0))
        windows.set_tier(TIERS[self.governor.tier])           # the window does not know where this begins, and may never be told again
        session.patience = PATIENCE
        self._later: list[tuple[str, str]] = []               # ("key", ...) or ("do", ...)
        self._struck = None                                   # when the key was here that has made the wall dark
        self._polled = None                                   # when the keys were looked at the last time before this
        self._dark, self._black = float("-inf"), float("-inf")                # when it was made dark, and the last B of all
        self.done, self.hidden, self.help, self.trouble = False, False, False, ""
        self.tour = tours.Tour(session) if tour else None
        self._old = []                                        # cameras that were told to stop and may not have yet
        self._wanted = None                                   # (hands or pose, since when, said): opened when they have
        self._camera = None                                   # the last camera, for a way back from the mouse
        self.setup = Setup() if setup and source.kind == CAMERA and source.what == "hands" else None
        self._watch()
        self.buttons, self.boxes = panel.Buttons(), None
        self._view = self._drawn = None
        self._over = None                                     # the button under the pointer
        self._opening = ()                                    # what was said since a camera was wanted
        self._was = self._now()                               # what is on, as the last picture had it
        if windows.lost_wall:
            session.said = getattr(windows, "why", "") or session.said

    def _watch(self) -> None:
        if self.source.kind == CAMERA:
            self.source.watch = self._reached

    def _reached(self, u: float, v: float) -> None:           # called by the camera's thread; appending is all it does
        if self.setup:
            self.setup.take(u, v)

    # ------------------------------------------------ the loop
    def run(self, seconds: float | None = None) -> None:
        from livewall.studio import product
        last = begin = self.clock()
        with product.awake():
            while not self.done and (seconds is None or last - begin < seconds):
                now = self.clock()
                self.turn(now, now - last)
                last = now

    def _now(self) -> tuple:
        """What a report calls a change when it is another."""
        s, src = self.session, self.source
        return (f"scene {s.key}", f"{s.state} {s.page}", s.shown, f"input {src.kind}{'' if src.kind != CAMERA else ' lost' if src.lost else ' opens' if src.reason else ''}",
                s.hub.ledger.generation, f"quality {self.governor.tier + 1}", "paused" if s.paused else "", "dark" if s.black else "",
                "wall lost" if self.windows.lost_wall else "wall" if self.windows.wall else "", "setup" if self.setup else "")

    def turn(self, now: float, elapsed: float) -> None:
        """One picture. A hand is as old as it is when a step uses it, not as it was at `now`: a key may take long."""
        self._events(*self.windows.poll(), now)
        polled, self._polled = self._polled, now
        if self.done:
            return
        s = self.session
        if self._struck is None:                              # else the dark picture comes first, and this one's time is let go
            self._go_on(now, elapsed)
        if s.asking is not None:
            self.pace.change(now)                             # as long as it is being made
        after = self._now()
        if after != self._was:
            what = [str(b) or f"no longer {a}" for a, b in zip(self._was, after) if a != b and isinstance(b, str)]
            self.pace.change(now, ", ".join(what) or "again")
            self._was = after
        if self.check:
            self.check.look(self)
            if self.check.over:
                self.done = True
        frame = chart.frame() if self.check and not s.black and self.check.now and self.check.now.chart else s.frame()
        if self.setup and not s.black:
            lesson.reaching(frame, self.setup, self.source, now)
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
        use = s.hub.ledger.submitted(not s.black and not self.windows.gone)
        self.pace.picture(end, end - now, use if use and use.source == CAMERA else None, still=s.paused or s.black, tier=self.governor.tier,
                          seen=s.hub.observed(end) if self.source.kind == CAMERA and not (s.black or s.paused) else 0)
        before = self.governor.tier                           # never in a frozen picture: its trails would be gone for good
        if self._struck is not None:                          # the first picture after it, and it is dark
            self.pace.run.darks.append((end - self._struck, end - (self._struck if polled is None else polled)))
            self._struck = None
        if s.state == EXPLORE and s.asking is None and not s.paused and not s.black and self.governor.picture(elapsed):
            self._tier(before)
        if self.windows.gone:
            self.done = True

    def _go_on(self, now: float, elapsed: float) -> None:
        """Everything that moves: the trace, the camera, the setup, the scene."""
        if self.tour:
            self.source = self.tour.source(self.source)
        self._arrive()
        self._opened(now)
        if self.setup and not self.session.paused and self.source.reason is None:                 # not while it still opens
            self.setup.shape = self.source.shape
            self.setup.step(elapsed)
            if self.setup.done():
                self._finish_setup(True)
        s = self.session
        if self.setup:                                        # it has its own way to the camera; no step asks for these answers
            s.hub.passed(self.source.poll(now))
        s.hushed = self.setup is not None
        s.advance(None if self.setup else self.source, 0.0 if self.setup and s.state != EXPLORE else elapsed, now, self.clock)

    def close(self) -> None:
        """Every camera. After the windows: one that hangs must not keep the wall lit."""
        for c in (self.source, *self._old):
            c.close()

    def _tier(self, before: int) -> None:
        tier = TIERS[self.governor.tier]
        self.windows.set_tier(tier)
        self.session.set_look(amount=tier.amount)
        self.session.said = (f"Máy chậm lại nên hình đơn giản hơn (mức {tier.name}). Bài học không đổi" if self.governor.tier > before
                             else f"Máy đã nhanh trở lại: hình đầy đủ hơn (mức {tier.name})")

    # ------------------------------------------------ keys, buttons, pointer
    def _events(self, struck, pointer, buttons, now: float) -> None:
        on = self.buttons.at(*pointer) if pointer else None
        self._over = on
        mouse = self.source if self.source.kind == MOUSE else None
        if mouse:
            mouse.move(self._canvas(pointer)) if pointer and self.boxes else mouse.leave()
        wanted = [*self._later, *(("key", k) for k in struck)]
        for name, down in buttons:
            if name == "left" and down and on:
                wanted.append(("do", on))
            elif name == "right" and down and mouse:
                wanted.append(("do", "pin"))
            elif name == "left" and mouse:
                mouse.button(down and self._inside(pointer))
        self._obey(wanted, now)
        if mouse:
            mouse.held = self.session.pinch
        self.session.away = mouse is not None and not self._inside(pointer)

    def _obey(self, wanted: list[tuple[str, str]], now: float) -> None:
        """What was pressed since the last picture, in its order. Before that: the way out, and a wall that is to be dark. After
        that one nothing more is done in this picture. However often B is among it, it counts once."""
        said = [what if kind == "do" else keys.KEYS.get(what) for kind, what in wanted]
        rest = [w for w, s in zip(wanted, said) if s != "black"]
        self._later = []
        if "quit" in said:
            self.do("quit")
            return
        if "black" in said:
            since = now if self._polled is None else self._polled
            held = since - self._dark < HOLD or since - self._black < BOUNCE
            self._black = now
            if not self.session.black:
                self.do("black")
                self._struck = self._dark = now
                self._later = rest[:WAITING]
                return
            if held:
                self.session.said = "Tường đang tắt sáng. Bấm B lần nữa để mở lại"
            else:
                self.do("black")
        for kind, what in rest:
            if what := what if kind == "do" else keys.command(what, self.session.scene):
                self.do(what)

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
        elif what.startswith("task:"):
            if self.check:
                self.check.press({"good": "ĐẠT", "bad": "HỎNG", "skip": "BỎ QUA"}[what[5:]])
        elif what == "help":
            self.help = not self.help
        elif what == "mouse" or (what == "play" and self.source.kind == SCRIPT):
            self._use(Mouse(), "Bây giờ chuột đóng vai bàn tay")
        elif what == "retry":
            self._retry()
        elif what == "reach":
            if self.source.kind == CAMERA and self.source.what == "hands":
                self.setup = Setup(self.source.shape)
                s.forget(pins=False)                          # nobody plays while it is on
                self._watch()
        elif what == "pinch" and self.source.kind != MOUSE:
            s.said = "C chỉ thay cho nút chuột. Với camera thì chụm ngón cái và ngón trỏ"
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
                s.said = "Tường đã mở lại" if self.windows.open_wall() else (
                    self.windows.why or "Chưa thấy màn hình tường. Cắm lại dây, đợi vài giây")
                self.governor.pace(self.windows.hertz)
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
            if what == "pin" and self.source.kind == CAMERA and not self.setup:                   # the newest answer says whether
                s.hub.take(self.source.poll(self.clock()), self.clock())                          # the hand is still there
            s.do(what)
            if what.startswith("scene:") and self.tour:
                self.tour.stop()
                self.tour = None
                self._use(Mouse(), "Chuyển động mẫu đã dừng. Bây giờ chuột đóng vai bàn tay")
            if what.startswith("scene:"):
                self._provider()

    def _use(self, source, said: str) -> None:
        old, self.source, self.tour = self.source, source, None
        if source.kind != CAMERA:
            if self.setup:
                self.session.look_again()
            self.setup = self._wanted = None
        if old is not source:
            self._leave(old)
        self.session.hub.new_source()
        self.session.said, self.trouble = said, ""
        self.pace.rest()

    def _leave(self, source) -> None:
        """Never waits: a camera that hangs must not stop the keys and the black wall."""
        if source.kind != CAMERA:
            source.close()
        elif source not in self._old:
            source.stop()
            self._camera = source
            self._old.append(source)

    def _retry(self) -> None:
        if self.source.kind == CAMERA:
            self._want(self.source.what, "Đang mở lại camera…")
        elif self._camera:
            self._want(self.session.scene.needs, "Đang mở lại camera…")

    def _provider(self) -> None:
        """A scene that needs the body, or no longer: the same camera with another detector. One of them runs, never two."""
        if self.source.kind == CAMERA and self.session.scene.needs != self.source.what:
            self._want(self.session.scene.needs, "Đổi phần nhận dạng, đợi vài giây")

    def _want(self, what: str, said: str) -> None:
        if not self.reopen:
            return
        if self.source.kind == CAMERA:
            self._leave(self.source)
            self.source.reason, self.source.lost = said, False
            self.session.hub.new_source()
        self._wanted = what, self.clock(), said
        self.session.said, self._opening = said, (said,)
        self._arrive()

    def _opened(self, now: float) -> None:
        """What was said about a camera does not stay when it is no longer true."""
        s = self.session
        if s.said in self._opening and self.source.kind == CAMERA and not self._wanted and self.source.reason is None:
            s.said, self._opening = "Camera đang chạy", ()
        elif self._wanted and self.source.kind != CAMERA and now - self._wanted[1] > HELD and STUCK not in self._opening:
            s.said, self._opening = STUCK, (*self._opening, STUCK)              # once: other things are said after it

    def _arrive(self) -> None:
        """Open the camera that is wanted, once the old one has let go of it: it is never opened twice."""
        self._old = [c for c in self._old if c.alive]
        if self._wanted is None or self._old:
            return
        (what, _, said), self._wanted, old = self._wanted, None, self._camera
        try:
            new = self.reopen(what)
        except RuntimeError as e:
            if self.source.kind == CAMERA:
                self.source.reason, self.source.lost = str(e), True                               # retry and mouse are offered
            else:
                self.session.said = str(e)
            return
        new.reach, new.mirror = old.reach, old.mirror
        self._use(new, said)
        if what != "hands":
            self.setup = None
        self._watch()

    def _mirror(self) -> None:
        if self.source.kind == CAMERA:
            self.source.mirror = not self.source.mirror
            if self.setup:
                self.setup.mirror()
            self.source.reach = Reach(1 - self.source.reach.x, self.source.reach.y, self.source.reach.half, self.source.reach.shape)
            self.session.forget(pins=False)
            self.session.said = "Đã đổi gương: đưa tay sang phải, ánh sáng phải đi sang phải"
        else:
            self.session.said = "Đổi gương chỉ có khi dùng camera"

    def _finish_setup(self, use: bool) -> None:
        if use and len(self.setup.places) >= 15:
            self.source.reach = self.setup.result()
            lack = self.setup.missing()
            self.session.said = ("Với tới cả bức tường" if not lack else
                                 f"Tay chưa đưa đủ về phía: {', '.join(lack)}. Vẫn chơi được, bức tường đã thu theo tầm tay")
        elif use:
            self.session.said = "Chưa thấy tay lúc chỉnh: dùng tầm tay mặc định. Bấm K để chỉnh lại"
        else:
            self.session.said = "Dùng tầm tay mặc định"
        if self.windows.lost_wall and getattr(self.windows, "why", ""):         # said at the start, behind the words of the setup
            self.session.said = self.windows.why
        self.setup = None
        self.session.forget()
        self.session.look_again()

    # ------------------------------------------------ what the panel shows
    def _look(self, now: float) -> panel.View:
        s, src = self.session, self.source
        good, status, trouble, guide, box = True, "", "", None, None
        if src.kind == CAMERA:
            o = s.hub.seen if not self.setup else src.poll(now)
            good, slow, silent = fresh(o, self.clock()), src.slow(), src.silent(now)
            hands = o.hands if good else ()
            if self._wanted:
                if now - self._wanted[1] > HELD:
                    trouble = f"{STUCK}, hoặc dùng chuột"
            elif src.lost:
                trouble = src.reason
            elif silent > (OPENING if src.reason else QUIET):
                trouble = f"Camera không trả lời {silent:.0f} giây rồi. Rút dây cắm lại rồi bấm Thử lại camera, hoặc dùng chuột"
            elif slow:
                trouble = f"Máy chỉ kịp nhìn {slow:.1f} lần mỗi giây, quá chậm cho bàn tay. Cắm sạc, đóng bớt chương trình, hoặc dùng chuột"
            if src.reason:
                status = "chưa có hình"
            elif not good:
                status = "không có tin mới từ phần nhận dạng"
            elif src.what == "pose":
                status = _joints(o.body)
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
            retry=("Thử lại camera" if trouble else "") if src.kind == CAMERA else "Dùng lại camera" if self._camera else "",
            reach=src.kind == CAMERA and src.what == "hands" and not self.setup and not trouble,
            wall=(self.sender.status() if self.sender else "Tường: đang chiếu" if w.wall else
                  "Tường: mất màn hình" if w.lost_wall else "Chỉ trên laptop"),
            lost_wall=w.lost_wall, setup=SETUP if self.setup else "", guide=guide, guide_box=box, help=self.help, over=self._over,
            task=self.check.task() if self.check else ("Đang đo", self.banner, ()) if self.banner else None)


def _joints(body) -> str:
    """What the camera sees of a person, and which joint of the arms it lacks: the figure is open there."""
    if body is None:
        return "chưa thấy ai"
    names = {f"{side}_{joint}": f"{vi} {of}" for joint, vi in (("wrist", "cổ tay"), ("elbow", "khuỷu"), ("shoulder", "vai"))
             for side, of in (("left", "trái"), ("right", "phải"))}
    lack = [vi for name, vi in names.items() if name in body.missing]
    return f"thấy {len(body.joints)}/{len(JOINTS)} khớp" + (f", khuất {', '.join(lack[:2])}{'…' if len(lack) > 2 else ''}" if lack else "")
