// The diagram, laid out and coloured like LiveWall's own (livewall/replay/draw.py): the marked rectangle as a frame, the
// measured path as a thick line, the measurement of now as a ring with a dot. It is no picture of the wall in its true
// place or size, and its title says so.
//
// in0: the path so far (this shader's own out1, one frame back). in1: the 8 texels of receiver.wgsl. in2 and up: the words.
// Every mark below asks the texels first whether it may be drawn.
//
// @param arrow_s float = 0 0..1 -- draw the velocity as an arrow, as long as the way in this many seconds; 0: no arrow
struct Out { @location(0) picture: vec4f, @location(1) path: vec4f }

const WHITE = vec3f(1.0);
const GREY = vec3f(0.58);
const PATH = vec3f(1.0, 0.75, 0.0);
const TOP = 27;              // px from the edge to the words
const SIDE = 60;

fn told(i: i32) -> vec4f { return textureLoad(in1, vec2i(i, 0), 0); }

fn to_segment(p: vec2f, a: vec2f, b: vec2f) -> f32 {
    let ab = b - a;
    let t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
    return length(p - a - ab * t);
}

// 1 inside, 0 outside, with an edge of one pixel
fn ink(distance: f32) -> f32 { return clamp(0.5 - distance, 0.0, 1.0); }

fn over(below: vec4f, colour: vec3f, a: f32) -> vec4f {
    return vec4f(colour * a + below.rgb * (1.0 - a), a + below.a * (1.0 - a));
}

// The word at this pixel, if its picture has its top left corner at `corner`
fn word(t: texture_2d<f32>, pixel: vec2i, corner: vec2i) -> f32 {
    let at = pixel - corner;
    if (any(at < vec2i(0)) || any(at >= vec2i(textureDimensions(t)))) { return 0.0; }
    return textureLoad(t, at, 0).a;
}

@fragment
fn main(v: PnVertex) -> Out {
    let p = v.pos.xy;
    let whole = vec2i(pn.resolution);
    let at = told(3);
    let shown = told(4);
    let more = told(5);
    let act = told(6);
    let also = told(7);
    let live = shown.x == 1.0 && more.z > 0.0 && more.w > 0.0;

    let area = pn.resolution * vec2f(0.75, 0.667) / max(more.zw, vec2f(1e-3));
    let px_m = min(area.x, area.y);
    let size = more.zw * px_m;
    let corner = (pn.resolution - size) * 0.5;

    var path = textureLoad(in0, vec2i(p), 0);
    if (act.y == 1.0 || !live) { path = vec4f(0.0); }
    if (act.x == 1.0 && live) {
        path = max(path, vec4f(PATH, 1.0) * ink(to_segment(p, corner + at.zw * size, corner + at.xy * size) - 7.5));
    }

    var c = vec4f(0.0, 0.0, 0.0, 1.0);
    let middle = (whole - vec2i(textureDimensions(in6))) / 2;
    if (!live) {
        c = over(c, WHITE, word(in6, vec2i(p), middle));
    } else if (also.z != 1.0) {
        let far = abs(p - pn.resolution * 0.5) - size * 0.5;
        c = over(c, GREY, ink(abs(max(far.x, far.y)) - 3.0));
        c = path + c * (1.0 - path.a);
        if (shown.y == 1.0) {
            let ball = corner + at.xy * size;
            let d = length(p - ball);
            c = over(c, vec3f(0.0), ink(d - 40.5));
            c = over(c, WHITE, ink(abs(d - 36.0) - 3.75));
            c = over(c, WHITE, ink(d - 13.5));
            let way = vec2f(more.x, -more.y) * params.arrow_s * px_m;
            if (shown.w == 1.0 && length(way) > 42.0) {
                let along = normalize(way);
                let side = vec2f(-along.y, along.x) * 16.0;
                let tip = ball + way;
                var a = to_segment(p, ball + along * 40.0, tip);
                a = min(a, to_segment(p, tip, tip - along * 28.0 + side));
                a = min(a, to_segment(p, tip, tip - along * 28.0 - side));
                c = over(c, WHITE, ink(a - 3.0));
            }
        }
        let note = vec2i((whole.x - 900) / 2, TOP);
        var w = word(in2, vec2i(p), vec2i(SIDE, TOP));
        if (shown.z != 1.0) {
            w = max(w, word(in3, vec2i(p), note));
        } else if (also.x == 1.0) {
            w = max(w, word(in4, vec2i(p), note));
        } else if (shown.y != 1.0) {
            w = max(w, word(in5, vec2i(p), note));
        }
        if (also.y == 1.0 || also.w == 1.0) {
            // the upper word: calculated; the lower one: from a film. Neither comes from a camera at the wall
            let at_word = vec2i(p) - vec2i(whole.x - SIDE - 900, whole.y - TOP - 110);
            if (at_word.y >= 0 && at_word.y < 110) {
                w = max(w, word(in7, at_word + vec2i(0, select(110, 0, also.y == 1.0)), vec2i(0)));
            }
        }
        c = over(c, WHITE, w);
    }
    return Out(c, path);
}
