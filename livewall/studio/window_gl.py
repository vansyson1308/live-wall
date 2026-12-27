"""The laptop's window and the wall, drawn by the graphics card: GLFW and moderngl. Agent-owned (system side).

One picture is drawn once, into a texture. The wall shows it over its whole screen, the laptop smaller, beside the panel. The
two windows share it. The wall's window has no frame and is never moved: if its screen goes away, the window is closed at
once, so that the picture never lands on the teacher's screen by itself.
"""
from __future__ import annotations

import time

import moderngl
import numpy as np

from livewall.studio.render_gl import GL, HEAD

SHOW_V = HEAD + """
uniform vec4 box; out vec2 uv;                 // in pixels of the window: x, y, w, h from the top left
uniform vec2 size;
void main() {
    vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    vec2 p = (box.xy + c * box.zw) / size;
    uv = vec2(c.x, 1.0 - c.y);
    gl_Position = vec4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
}"""
SHOW_F = HEAD + "uniform sampler2D t; in vec2 uv; out vec4 o; void main() { o = vec4(texture(t, uv).rgb, 1.0); }"
FLIP_F = HEAD + "uniform sampler2D t; in vec2 uv; out vec4 o; void main() { o = vec4(texture(t, vec2(uv.x, 1.0 - uv.y)).bgr, 1.0); }"


LEAST = 1000, 600                                             # units in which every button of the panel has its place


class NoGraphics(RuntimeError):
    """There is no OpenGL 3.3 window here."""


class _Show:
    """Draws a texture into a box of a window. One for each context: a vertex array is not shared."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.programs = [ctx.program(vertex_shader=SHOW_V, fragment_shader=f) for f in (SHOW_F, FLIP_F)]
        self.arrays = [ctx.vertex_array(p, []) for p in self.programs]

    def __call__(self, texture, box, size, image: bool = False) -> None:
        q = self.programs[image]
        q["box"], q["size"], q["t"] = tuple(map(float, box)), tuple(map(float, size)), 0
        texture.use(0)
        self.arrays[image].render(moderngl.TRIANGLE_STRIP, 4)

    def release(self) -> None:
        for x in (*self.arrays, *self.programs):
            x.release()


class Windows:
    """size: of the laptop's window. wall: (x, y, w, h) of the wall's screen, or None."""

    name = "gl"

    def __init__(self, title: str, size=(1240, 680), wall=None, picture=(1280, 720), tier=None, visible: bool = True):
        try:
            import glfw
        except ImportError as e:
            raise NoGraphics(f"glfw: {e}") from e
        self.glfw = glfw
        if not glfw.init():
            raise NoGraphics("glfw cannot start: there is no screen")
        self.keys, self.mouse, self.buttons, self.gone = [], None, [], False
        self.wall = self.wall_show = self.wall_ctx = None
        self.lost_wall, self.why = False, ""
        self.wall_box = wall
        try:
            for hint, value in ((glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3),
                                (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE), (glfw.OPENGL_FORWARD_COMPAT, True),
                                (glfw.VISIBLE, visible), (glfw.SCALE_TO_MONITOR, True)):
                glfw.window_hint(hint, value)
            self.laptop = glfw.create_window(*size, title, None, None)
            if not self.laptop:
                raise NoGraphics("no window with OpenGL 3.3: is the graphics driver installed?")
            self._fit()
            glfw.make_context_current(self.laptop)
            glfw.swap_interval(1)
            self.ctx = moderngl.create_context(require=330)
            samples, scale, bloom = (tier.samples, tier.scale, tier.bloom) if tier else (4, 1.0, True)
            self.renderer = GL(self.ctx, picture, scale, samples, bloom)
            self.show, self.panel = _Show(self.ctx), None
            self._listen(self.laptop, True)
            if wall:
                self.open_wall()
        except NoGraphics:
            self.close()
            raise
        except Exception as e:                                # noqa: BLE001  drivers have their own kinds of error
            self.close()
            raise NoGraphics(f"{type(e).__name__}: {e}") from e

    def _fit(self) -> None:
        """The whole window on the main screen: a scale of 150 % or 200 % must not push the buttons out of it."""
        g = self.glfw
        x, y, w, h = g.get_monitor_workarea(g.get_primary_monitor())
        left, top, right, bottom = g.get_window_frame_size(self.laptop)
        ww, wh = g.get_window_size(self.laptop)
        ww, wh = min(ww, w - left - right), min(wh, h - top - bottom)
        g.set_window_size(self.laptop, ww, wh)
        g.set_window_pos(self.laptop, x + left + (w - left - right - ww) // 2, y + top + (h - top - bottom - wh) // 2)

    # ------------------------------------------------ the wall
    def _screen(self):
        """The monitor that starts at the wall's place and has its size, or None."""
        g = self.glfw
        for m in g.get_monitors():
            mode = g.get_video_mode(m)
            if (*g.get_monitor_pos(m), mode.size.width, mode.size.height) == tuple(self.wall_box):
                return m
        return None

    def open_wall(self) -> bool:
        """False if its screen is not there. Nothing is opened anywhere else then."""
        g = self.glfw
        if self.wall:
            return True
        monitor = self._screen()
        if monitor is None:
            self.lost_wall = True
            return False
        x, y, w, h = self.wall_box
        for hint, value in ((g.DECORATED, False), (g.AUTO_ICONIFY, False), (g.FOCUSED, False), (g.FOCUS_ON_SHOW, False),
                            (g.FLOATING, True), (g.VISIBLE, False), (g.SCALE_TO_MONITOR, False)):    # pixels, not points
            g.window_hint(hint, value)
        self.wall = g.create_window(w, h, "LiveWall Studio: tường", None, self.laptop)
        if not self.wall:
            raise NoGraphics("the wall's window cannot be opened")
        g.set_window_pos(self.wall, x, y)
        g.set_window_size(self.wall, w, h)                    # moving it to a screen with another scale may change it
        g.make_context_current(self.wall)
        g.swap_interval(1)                                    # the wall sets the pace, the laptop only follows
        self.wall_ctx = moderngl.create_context(require=330)
        self.wall_show = _Show(self.wall_ctx)
        self.wall_ctx.screen.clear(0, 0, 0)
        g.set_input_mode(self.wall, g.CURSOR, g.CURSOR_HIDDEN)
        g.show_window(self.wall)
        g.swap_buffers(self.wall)
        self._listen(self.wall, False)
        g.make_context_current(self.laptop)
        g.swap_interval(0)
        end = time.perf_counter() + 1                            # a window manager needs a moment
        while (real := self.wall_window()) != (x, y, w, h) and time.perf_counter() < end:
            g.wait_events_timeout(0.02)
        if real != (x, y, w, h):                              # it would lie over the laptop too, or show a part
            self.close_wall()
            self.lost_wall, self.why = True, (f"Cửa sổ tường ra {real[2]}×{real[3]} thay vì {w}×{h}. Đặt Scale của màn hình đó "
                                              "là 100 % trong Windows, rồi mở lại")
            return False
        self.lost_wall, self.why = False, ""
        return True

    def wall_window(self) -> tuple[int, int, int, int] | None:
        """(x, y, width, height) of what the wall's window really takes."""
        return (*self.glfw.get_window_pos(self.wall), *self.glfw.get_framebuffer_size(self.wall)) if self.wall else None

    def close_wall(self) -> None:
        g = self.glfw
        if self.wall:
            g.make_context_current(self.wall)
            self.wall_show.release()
            g.make_context_current(self.laptop)
            g.destroy_window(self.wall)
            g.swap_interval(1)
        self.wall = self.wall_show = self.wall_ctx = None

    @property
    def hertz(self) -> float:
        """Pictures a second of the screen that sets the pace."""
        g = self.glfw
        monitor = (self.wall and self._screen()) or g.get_primary_monitor()
        return (monitor and g.get_video_mode(monitor).refresh_rate) or 60.0

    def about(self) -> dict:
        """For the note of a report: what draws, and on which screens."""
        g, info = self.glfw, self.ctx.info

        def screen(m):
            if not m:
                return None
            mode = g.get_video_mode(m)
            return {"pixels": f"{mode.size.width}x{mode.size.height}", "hertz": mode.refresh_rate, "scale": round(g.get_monitor_content_scale(m)[0], 2)}
        card = info["GL_RENDERER"]
        return {"card": card, "vendor": info["GL_VENDOR"], "OpenGL": info["GL_VERSION"],
                "drawn by the processor": any(n in card.lower() for n in ("llvmpipe", "softpipe", "gdi generic", "basic render", "swiftshader")),
                "picture": "{}x{}".format(*self.renderer.size), "laptop window": "{}x{}".format(*g.get_framebuffer_size(self.laptop)),
                "screens": len(g.get_monitors()), "main screen": screen(g.get_primary_monitor()),
                "wall's screen": screen(self._screen()) if self.wall_box else None,
                "wall's window": "{2}x{3} at {0},{1}".format(*self.wall_window()) if self.wall else None}

    # ------------------------------------------------ keys and mouse
    def _listen(self, window, laptop: bool) -> None:
        g = self.glfw

        def key(_w, code, scan, action, _mods):
            if action == g.PRESS:
                if name := key_name(g, code, scan):
                    self.keys.append(name)
        g.set_key_callback(window, key)
        if laptop:
            g.set_cursor_pos_callback(window, lambda _w, x, y: setattr(self, "mouse", (x, y)))
            g.set_cursor_enter_callback(window, lambda _w, there: None if there else setattr(self, "mouse", None))
            g.set_mouse_button_callback(window, lambda _w, b, action, _m: self.buttons.append(
                (("left", "right", "middle")[min(b, 2)], action == g.PRESS)))

    def poll(self) -> tuple[list[str], tuple | None, list]:
        """Keys struck, the pointer in the laptop's window (None: outside), buttons ("left", pressed?)."""
        g = self.glfw
        g.poll_events()
        if g.window_should_close(self.laptop) or (self.wall and g.window_should_close(self.wall)):
            self.gone = True
        if self.wall and self._screen() is None:
            self.close_wall()
            self.lost_wall = True
        keys, buttons = self.keys, self.buttons
        self.keys, self.buttons = [], []
        k = self._zoom()
        return keys, self.mouse and (self.mouse[0] / k, self.mouse[1] / k), buttons

    def _zoom(self) -> float:
        """Pixels for one unit of the panel: the scale that is set in Windows, less if the buttons would not fit then."""
        w, h = self.glfw.get_window_size(self.laptop)
        return max(min(self.glfw.get_window_content_scale(self.laptop)[0], w / LEAST[0], h / LEAST[1]), 0.2)

    @property
    def size(self) -> tuple[int, int]:
        """Of the laptop's window, in units of the panel. The pointer comes in the same ones."""
        k = self._zoom()
        return tuple(max(round(v / k), 1) for v in self.glfw.get_window_size(self.laptop))

    # ------------------------------------------------ pictures
    def present(self, frame, panel, art_box, sheet=None) -> None:
        """Draw frame once, show it on the wall and in art_box of the laptop. panel: BGR of the whole window, or None if it
        has not changed. sheet: BGR over the preview."""
        g = self.glfw
        w, h = self.size
        self.renderer.draw(frame)
        real = g.get_framebuffer_size(self.laptop)
        if panel is not None:
            self.panel = self._image(self.panel, panel)
        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, *real)
        self.ctx.disable(moderngl.BLEND)
        self.ctx.clear(0, 0, 0)
        if self.panel is not None:
            self.show(self.panel, (0, 0, w, h), (w, h), image=True)
        if sheet is None:
            self.show(self.renderer.picture, art_box, (w, h))
        else:
            t = self._image(None, sheet)
            self.show(t, art_box, (w, h), image=True)
            t.release()
        if self.wall:
            g.make_context_current(self.wall)                 # this also sends off what the other context has drawn
            ww, wh = g.get_framebuffer_size(self.wall)
            c = self.wall_ctx
            c.screen.use()
            c.viewport = (0, 0, ww, wh)
            c.clear(0, 0, 0)
            s = min(ww / 16, wh / 9)                          # letterbox: 16:9 is never stretched
            box = ((ww - 16 * s) / 2, (wh - 9 * s) / 2, 16 * s, 9 * s)
            self.wall_show(self.renderer.picture, box, (ww, wh))
            g.swap_buffers(self.wall)
            g.make_context_current(self.laptop)
        g.swap_buffers(self.laptop)

    def _image(self, old, bgr: np.ndarray):
        size = bgr.shape[1::-1]
        if old is not None and old.size == size:
            old.write(np.ascontiguousarray(bgr))
            return old
        if old is not None:
            old.release()
        t = self.ctx.texture(size, 3, np.ascontiguousarray(bgr), alignment=1)
        t.repeat_x = t.repeat_y = False
        return t

    def set_tier(self, tier) -> None:
        r = self.renderer
        r.samples, r.bloom = min(tier.samples, self.ctx.max_samples), tier.bloom
        r.resize(r.size, tier.scale)

    def close(self) -> None:
        g = self.glfw
        try:
            if getattr(self, "laptop", None):
                self.close_wall()
                g.make_context_current(self.laptop)
                if getattr(self, "renderer", None):
                    self.renderer.release()
                g.destroy_window(self.laptop)
        finally:
            self.laptop = None
            g.terminate()


def key_name(g, code: int, scan: int) -> str:
    """The small letter, digit or sign on the key. By its place on the keyboard: so it works too while a Vietnamese keyboard
    program turns letters into others."""
    if g.KEY_A <= code <= g.KEY_Z:
        name = g.get_key_name(code, scan)                     # an AZERTY keyboard has another letter there
        return name.lower() if name and len(name) == 1 and "a" <= name.lower() <= "z" else chr(code).lower()
    if g.KEY_0 <= code <= g.KEY_9:
        return chr(code)
    if g.KEY_KP_0 <= code <= g.KEY_KP_9:
        return chr(ord("0") + code - g.KEY_KP_0)
    return {g.KEY_ESCAPE: "\x1b", g.KEY_SPACE: " ", g.KEY_MINUS: "-", g.KEY_EQUAL: "+", g.KEY_KP_SUBTRACT: "-",
            g.KEY_KP_ADD: "+"}.get(code, "")

