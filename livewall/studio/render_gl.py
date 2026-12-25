"""Draws a paint.Frame with the graphics card: OpenGL 3.3 through moderngl. Agent-owned (system side).

    r = GL(ctx, (1280, 720))        ctx: a moderngl context that is current
    r.draw(frame)                   the picture is in r.picture (RGBA8 texture, as the display wants it)
    r.read()                        the same as a uint8 BGR array, top line first: for tests and captures

Order: `art` into a 16 bit float buffer in linear light, bloom of what is bright, a film curve and the sRGB curve, half a
grey level of noise against bands in dark skies, then `over` with display colours. The size of `art` can be smaller than
the picture (scale): words and arrows stay sharp when the light is drawn coarser.
"""
from __future__ import annotations

import moderngl
import numpy as np

from livewall.studio import paint, text
from livewall.studio.contract import ASPECT
from livewall.studio.paint import F

HEAD = f"#version 330 core\n#define ASPECT {ASPECT:.8f}\n"
TO_NDC = "vec4 ndc(vec2 p) { return vec4(p.x / ASPECT * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0); }\n"
FULL = HEAD + "void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2.0 - 1.0, 0, 1); }"
QUAD = "vec2 corner() { return vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0; }\n"

DOT_V = HEAD + TO_NDC + QUAD + """
uniform float px;                              // canvas units of one pixel
in vec2 at; in float r; in vec3 rgb;
out vec2 d; out vec3 light;
void main() {
    float R = max(r, 0.75 * px);
    light = rgb * (r / R) * (r / R);           // smaller than a pixel: as much light, not a brighter one
    d = corner() * 2.3;
    gl_Position = ndc(at + d * R);
}"""
DOT_F = HEAD + "in vec2 d; in vec3 light; out vec4 o; void main() { o = vec4(light * exp(-dot(d, d)), 1.0); }"

TRAIL_V = HEAD + TO_NDC + QUAD + """
uniform float px; uniform float r;
in vec2 a; in vec2 b; in vec3 rgb;
out float d; out vec3 light;
void main() {
    vec2 u = b - a; float n = length(u);
    u = n > 1e-7 ? u / n : vec2(1, 0);
    float R = max(r, 0.75 * px);
    vec2 c = corner();
    d = c.y * 2.3;
    light = n > 1e-7 ? rgb * (r / R) : vec3(0);
    gl_Position = ndc((c.x < 0.0 ? a : b) + vec2(-u.y, u.x) * d * R);
}"""
TRAIL_F = HEAD + "in float d; in vec3 light; out vec4 o; void main() { o = vec4(light * exp(-d * d), 1.0); }"

BAND_V = HEAD + TO_NDC + """
in vec2 at; in vec4 rgba; in float side;
out vec4 c; out float s;
void main() { c = rgba; s = side; gl_Position = ndc(at); }"""
BAND_F = HEAD + """
in vec4 c; in float s; out vec4 o;
void main() { o = vec4(c.rgb, c.a * clamp((1.0 - abs(s)) / max(fwidth(s), 1e-6), 0.0, 1.0)); }"""

COPY_F = HEAD + """
uniform sampler2D t; uniform float gain; uniform vec2 size; out vec4 o;
void main() { o = vec4(texture(t, gl_FragCoord.xy / size).rgb * gain, 1.0); }"""
BACK_F = HEAD + """
uniform sampler2D t; uniform float gain; uniform vec2 size; out vec4 o;
void main() { vec2 uv = gl_FragCoord.xy / size; o = vec4(texture(t, vec2(uv.x, 1.0 - uv.y)).rgb * gain, 1.0); }"""
BRIGHT_F = HEAD + """
uniform sampler2D t; uniform vec2 size; out vec4 o;
void main() {
    vec2 uv = gl_FragCoord.xy / size, h = 1.0 / vec2(textureSize(t, 0));
    vec3 c = 0.25 * (texture(t, uv + h * vec2(-1, -1)).rgb + texture(t, uv + h * vec2(1, -1)).rgb
                   + texture(t, uv + h * vec2(-1, 1)).rgb + texture(t, uv + h * vec2(1, 1)).rgb);
    float m = max(c.r, max(c.g, c.b));
    o = vec4(min(c * smoothstep(0.35, 1.2, m), vec3(8.0)), 1.0);
}"""
BLUR_F = HEAD + """
uniform sampler2D t; uniform vec2 size; uniform vec2 step; out vec4 o;
void main() {
    vec2 uv = gl_FragCoord.xy / size; vec3 c = texture(t, uv).rgb * 0.19638;
    c += (texture(t, uv + step * 1.4118).rgb + texture(t, uv - step * 1.4118).rgb) * 0.29675;
    c += (texture(t, uv + step * 3.2941).rgb + texture(t, uv - step * 3.2941).rgb) * 0.09442;
    c += (texture(t, uv + step * 5.1765).rgb + texture(t, uv - step * 5.1765).rgb) * 0.01064;
    o = vec4(c, 1.0);
}"""
FILM_F = HEAD + """
uniform sampler2D t; uniform sampler2D b1; uniform sampler2D b2; uniform float bloom; uniform float exposure;
uniform vec2 size; out vec4 o;
vec3 srgb(vec3 v) { return mix(12.92 * v, 1.055 * pow(max(v, vec3(1e-9)), vec3(1.0 / 2.4)) - 0.055, step(0.0031308, v)); }
void main() {
    vec2 uv = gl_FragCoord.xy / size;
    vec3 c = texture(t, uv).rgb + bloom * (0.55 * texture(b1, uv).rgb + 0.45 * texture(b2, uv).rgb);
    c = srgb(1.0 - exp(-c * exposure));
    float n = fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(0.06711056, 0.00583715)))) - 0.5;
    o = vec4(c + n / 255.0, 1.0);
}"""
WORD_V = HEAD + TO_NDC + """
uniform vec4 box; out vec2 uv;
void main() { uv = vec2(gl_VertexID & 1, gl_VertexID >> 1); gl_Position = ndc(mix(box.xy, box.zw, uv)); }"""
WORD_F = HEAD + """
uniform sampler2D t; uniform vec4 rgba; in vec2 uv; out vec4 o;
void main() { o = vec4(rgba.rgb, rgba.a * texture(t, uv).r); }"""
SHADE_F = """
uniform vec2 size; out vec4 o; vec2 uv;
%s
void main() { uv = gl_FragCoord.xy / size; uv.y = 1.0 - uv.y; o = vec4(shade(uv * vec2(ASPECT, 1.0)), 1.0); }"""

ADD = moderngl.ONE, moderngl.ONE
OVER = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA


class _Stream:
    """A buffer that is filled anew for every use, and the vertex array that reads it."""

    def __init__(self, ctx, program, layout: str, names, instanced: bool = False):
        self.ctx, self.program, self.names, self.instanced = ctx, program, names, instanced
        self.layout = layout + ("/i" if instanced else "")
        self.buffer = self.index = self.vao = None

    def draw(self, data: np.ndarray, tri: np.ndarray | None = None) -> None:
        raw = data.tobytes()
        ids = None if tri is None else np.ascontiguousarray(tri, np.int32).tobytes()
        if self.buffer is None or self.buffer.size < len(raw) or (ids and self.index.size < len(ids)):
            self.release()
            self.buffer = self.ctx.buffer(reserve=max(len(raw) * 3 // 2, 4096), dynamic=True)
            self.index = self.ctx.buffer(reserve=max(len(ids) * 3 // 2, 4096), dynamic=True) if ids else None
            self.vao = self.ctx.vertex_array(self.program, [(self.buffer, self.layout, *self.names)], self.index)
        self.buffer.orphan()
        self.buffer.write(raw)
        if ids:
            self.index.orphan()
            self.index.write(ids)
        if self.instanced:
            self.vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=len(data))
        else:
            self.vao.render(moderngl.TRIANGLES, vertices=tri.size if ids else len(data))

    def release(self) -> None:
        for x in (self.vao, self.buffer, self.index):
            if x is not None:
                x.release()
        self.buffer = self.index = self.vao = None


class GL:
    name = "gl"

    def __init__(self, ctx, size=(1280, 720), scale: float = 1.0, samples: int = 4, bloom: bool = True):
        self.ctx, self.bloom = ctx, bloom
        self.samples = min(samples, ctx.max_samples)
        p = lambda v, f: ctx.program(vertex_shader=v, fragment_shader=f)
        self._film, self._copy, self._back = p(FULL, FILM_F), p(FULL, COPY_F), p(FULL, BACK_F)
        self._bright, self._blur, self._word = p(FULL, BRIGHT_F), p(FULL, BLUR_F), p(WORD_V, WORD_F)
        dot, trail, band = p(DOT_V, DOT_F), p(TRAIL_V, TRAIL_F), p(BAND_V, BAND_F)
        self._dots = _Stream(ctx, dot, "2f 1f 3f", ("at", "r", "rgb"), True)
        self._trail = _Stream(ctx, trail, "2f 2f 3f", ("a", "b", "rgb"), True)
        self._band = _Stream(ctx, band, "2f 4f 1f", ("at", "rgba", "side"))
        self._programs = [self._film, self._copy, self._back, self._bright, self._blur, self._word, dot, trail, band]
        self._empty = {q: ctx.vertex_array(q, []) for q in self._programs[:6]}
        self._shades, self._backs, self._words, self._maps, self._sent = {}, {}, {}, {}, {}
        self._layers: dict[str, list] = {}
        self._targets: list = []
        self.resize(size, scale)

    # ------------------------------------------------ buffers
    def resize(self, size, scale: float = 1.0) -> None:
        self._free_targets()
        self.size, self.scale = tuple(size), scale
        w, h = self.art_size = max(round(size[0] * scale), 16), max(round(size[1] * scale), 9)
        self.px = 1.0 / h
        self._art_t, self._art = self._target((w, h))
        self._many = self._over_many = None
        if self.samples:
            self._many = self._keep(self.ctx.framebuffer([self._keep(self.ctx.renderbuffer((w, h), 4, samples=self.samples,
                                                                                          dtype="f2"))]))
            self._over_many = self._keep(self.ctx.framebuffer([self._keep(self.ctx.renderbuffer(self.size, 4,
                                                                                               samples=self.samples))]))
        self._small = [[self._target((max(w // k, 1), max(h // k, 1))) for _ in range(2)] for k in (4, 12)]
        self.picture = self._keep(self.ctx.texture(self.size, 4))
        self._out = self._keep(self.ctx.framebuffer([self.picture]))

    def _keep(self, x):
        self._targets.append(x)
        return x

    def _target(self, size):
        t = self._keep(self.ctx.texture(size, 4, dtype="f2"))
        t.repeat_x = t.repeat_y = False
        return t, self._keep(self.ctx.framebuffer([t]))

    def _free_targets(self) -> None:
        for x in reversed(self._targets):
            x.release()
        self._targets = []
        for pair in self._layers.values():
            for t, f in pair:
                f.release()
                t.release()
        self._layers = {}

    def release(self) -> None:
        self._free_targets()
        for s in (self._dots, self._trail, self._band):
            s.release()
        for x in [*self._empty.values(), *self._programs, *self._words.values(), *self._backs.values(),
                  *self._maps.values(), *(y for pair in self._shades.values() for y in pair)]:
            x.release()
        self._empty, self._programs = {}, []
        self._words, self._backs, self._maps, self._shades, self._sent = {}, {}, {}, {}, {}

    # ------------------------------------------------ one picture
    def draw(self, frame: paint.Frame) -> None:
        ctx = self.ctx
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        if frame.dark:
            self._out.use()
            self._out.clear(0, 0, 0, 1)
            return
        for op in frame.art:                                  # first the layers, they are pictures of their own
            if isinstance(op, paint.Trails):
                self._expose(op)
        art = self._many or self._art
        art.use()
        art.clear(0, 0, 0, 1)
        ctx.enable(moderngl.BLEND)
        for op in frame.art:
            self._op(op, self.art_size, art)
        if self._many:
            ctx.copy_framebuffer(self._art, self._many)
        ctx.disable(moderngl.BLEND)
        strength = frame.bloom if self.bloom else 0.0
        if strength:
            self._glow()
        out = self._over_many or self._out
        out.use()
        f = self._film
        for i, (name, t) in enumerate((("t", self._art_t), ("b1", self._small[0][0][0]), ("b2", self._small[1][0][0]))):
            t.use(i)
            f[name] = i
        f["bloom"], f["exposure"], f["size"] = strength, frame.exposure, self.size
        self._empty[f].render(moderngl.TRIANGLES, 3)
        ctx.enable(moderngl.BLEND)
        for op in frame.over:
            self._op(op, self.size, out)
        ctx.disable(moderngl.BLEND)
        if self._over_many:
            ctx.copy_framebuffer(self._out, self._over_many)

    def _glow(self) -> None:
        source = self._art_t
        for pair in self._small:
            (t0, f0), (t1, f1) = pair
            f0.use()
            source.use(0)
            q = self._bright if source is self._art_t else self._copy
            q["t"], q["size"] = 0, t0.size
            if q is self._copy:
                q["gain"] = 1.0
            self._empty[q].render(moderngl.TRIANGLES, 3)
            for _ in range(2):
                for (t, _f), (_t, f), step in ((pair[0], pair[1], (1 / t0.width, 0)), (pair[1], pair[0], (0, 1 / t0.height))):
                    f.use()
                    t.use(0)
                    self._blur["t"], self._blur["size"], self._blur["step"] = 0, t0.size, step
                    self._empty[self._blur].render(moderngl.TRIANGLES, 3)
            source = t0

    def _expose(self, op: paint.Trails) -> None:
        pair = self._layers.get(op.key)
        if pair is None:
            pair = self._layers[op.key] = []
            for _ in range(2):
                t = self.ctx.texture(self.art_size, 4, dtype="f2")
                pair.append((t, self.ctx.framebuffer([t])))
                pair[-1][1].clear()
        elif op.fresh:
            pair[0][1].clear()
        if op.elapsed > 0:
            (old, _), (_, f) = pair
            f.use()
            self.ctx.disable(moderngl.BLEND)
            old.use(0)
            self._copy["t"], self._copy["size"] = 0, self.art_size
            self._copy["gain"] = 0.5 ** (op.elapsed / op.half_life)
            self._empty[self._copy].render(moderngl.TRIANGLES, 3)
            pair.reverse()
        if len(op.a):
            pair[0][1].use()
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = ADD
            self._trail.program["px"], self._trail.program["r"] = self.px, op.r
            self._trail.draw(np.concatenate([op.a, op.b, np.broadcast_to(op.rgb, (len(op.a), 3))], 1).astype(F))

    def _op(self, op, size, target) -> None:
        ctx = self.ctx
        if isinstance(op, paint.Dots):
            ctx.blend_func = ADD
            self._dots.program["px"] = 1 / size[1]
            self._dots.draw(np.concatenate([op.xy, op.r[:, None], op.rgb], 1).astype(F))
        elif isinstance(op, (paint.Strokes, paint.Mesh)):
            ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE) if op.add else OVER
            if isinstance(op, paint.Strokes):
                xy, rgba, side, tri = paint.ribbon(op, 0.5 / size[1])
            else:
                xy, rgba, side, tri = op.xy, op.rgba, np.zeros(len(op.xy), F), op.tri
            if len(tri):
                self._band.draw(np.concatenate([xy, rgba, side[:, None]], 1).astype(F), tri)
        elif isinstance(op, paint.Text):
            self._text(op)
        elif isinstance(op, paint.Trails):
            ctx.blend_func = ADD
            self._layers[op.key][0][0].use(0)
            self._copy["t"], self._copy["gain"], self._copy["size"] = 0, op.gain, size
            self._empty[self._copy].render(moderngl.TRIANGLES, 3)
        elif isinstance(op, paint.Backdrop):
            t = self._backs.get(op.key)
            if t is None or t.size != self.art_size:
                if t is not None:
                    t.release()
                t = self._backs[op.key] = self._texture(op.make(*self.art_size))
            ctx.blend_func = ADD
            t.use(0)
            self._back["t"], self._back["gain"], self._back["size"] = 0, op.gain, size
            self._empty[self._back].render(moderngl.TRIANGLES, 3)
        elif isinstance(op, paint.Shade):
            self._shade(op, size)
        else:
            raise TypeError(f"no way to draw {type(op).__name__}")

    def _texture(self, a: np.ndarray, old=None):
        a = np.ascontiguousarray(a, F)
        channels = 1 if a.ndim == 2 else a.shape[2]
        if old is not None and old.size == a.shape[1::-1] and old.components == channels:
            old.write(a)
            return old
        if old is not None:
            old.release()
        t = self.ctx.texture(a.shape[1::-1], channels, a, dtype="f4", alignment=4)
        t.repeat_x = t.repeat_y = False
        return t

    def _shade(self, op: paint.Shade, size) -> None:
        if op.key not in self._shades:
            q = self.ctx.program(vertex_shader=FULL, fragment_shader=HEAD + SHADE_F % op.glsl)
            self._shades[op.key] = q, self.ctx.vertex_array(q, [])
        q, vao = self._shades[op.key]
        for i, (name, a) in enumerate(op.maps.items()):
            key = op.key, name
            if key not in self._maps or a.flags.writeable or self._sent.get(key) is not a:    # a map that never changes goes once
                self._maps[key], self._sent[key] = self._texture(a, self._maps.get(key)), a
            self._maps[key].use(i)
            if name in q:
                q[name] = i
        for name, v in {**op.values, "size": tuple(size)}.items():
            if name in q:                                     # one that the shader does not use is not there
                if isinstance(v, np.ndarray):
                    q[name].write(np.ascontiguousarray(v, F).tobytes())
                else:
                    q[name] = v
        self.ctx.blend_func = ADD if op.add else (moderngl.ONE, moderngl.ZERO)
        vao.render(moderngl.TRIANGLES, 3)

    def _text(self, op: paint.Text) -> None:
        cap = round(op.cap * self.size[1] * 2) / 2
        key = op.text, cap
        t = self._words.pop(key, None)
        ink, down = text.line(op.text, cap)
        if t is None:
            t = self.ctx.texture(ink.shape[1::-1], 1, np.ascontiguousarray(ink), alignment=1)
            if len(self._words) >= 96:
                self._words.pop(next(iter(self._words))).release()
        self._words[key] = t                                  # the last one used is the last one to go
        one = 1 / self.size[1]
        w, h = ink.shape[1] * one, ink.shape[0] * one
        x = op.at[0] - {"start": 0.0, "middle": 0.5, "end": 1.0}[op.align] * text.width(op.text, cap) * one
        x, y = round(x / one) * one, round((op.at[1] - h) / one) * one + down * one
        self.ctx.blend_func = OVER
        t.use(0)
        self._word["t"], self._word["box"], self._word["rgba"] = 0, (x, y, x + w, y + h), (*op.rgb, op.alpha)
        self._empty[self._word].render(moderngl.TRIANGLE_STRIP, 4)

    # ------------------------------------------------ out
    def read(self) -> np.ndarray:
        raw = np.frombuffer(self._out.read(components=3, alignment=1), np.uint8)
        return raw.reshape(self.size[1], self.size[0], 3)[::-1, :, ::-1].copy()


def headless():
    """A context without a window on a screen: for captures and tests. RuntimeError if this computer has none."""
    why = []
    for backend in ({"backend": "egl", "libgl": "libGL.so.1", "libegl": "libEGL.so.1"}, {}):
        try:
            return moderngl.create_context(standalone=True, require=330, **backend)
        except Exception as e:                                # noqa: BLE001  each driver has its own kind of error
            why.append(str(e))
    raise RuntimeError("no OpenGL 3.3 here: " + "; ".join(why))
