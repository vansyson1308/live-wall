// The picture of the wall: light with its glow and a film curve, then what is read, laid out like LiveWall's own window
// (livewall/studio/lesson.py, scenes/field.py). Black as long as nobody sends, or if the Studio says so.
//
// in0: light.wgsl. in1, in2: its glow, narrow and wide. in3: the texels of receiver.wgsl. in4: words.png, one text in a row.
const ASPECT = 1.7777778;
const CORE = 0.050;
const IVORY = vec3f(1.0, 0.93, 0.80);       // these and all colours below: as the display is given them
const TURQUOISE = vec3f(0.38, 0.93, 0.87);
const CORAL = vec3f(1.0, 0.55, 0.42);
const MIST = vec3f(0.72, 0.78, 0.88);
const DARK = vec3f(0.012, 0.018, 0.045);
const CAP = 0.034;                          // height of an H
const GUESS_CAP = 0.028;
const STAGED_CAP = 0.026;
const SAFE = 0.055;
const PLATE_H = 0.090;
const PLATE_Y = 0.820;
const GUESS_Y = 0.845;
const STAGED_Y = 0.955;
const CAP_PX = 40.0;                        // of the sheet: tools/make_penumbra_words.py
const ROW_PX = 92;
const FOOT_PX = 66.0;
const SAMPLE = 2.0;                         // rows of the sheet
const ZERO = 3.0;
const TWICE = 4.0;
const INVITE = 5.0;
const MIDDLE = 6.0;
const SAMPLE_W = 12.099;                    // widths in heights of an H
const CIRCLE = 0;
const SQUARE = 1;
const TRIANGLE = 2;

fn told(i: i32) -> vec4f { return textureLoad(in3, vec2i(i, 0), 0); }
fn to_display(v: vec3f) -> vec3f {
    return select(1.055 * pow(max(v, vec3f(1e-9)), vec3f(1.0 / 2.4)) - 0.055, 12.92 * v, v <= vec3f(0.0031308));
}
fn to_light(v: vec3f) -> vec3f { return select(pow((v + 0.055) / 1.055, vec3f(2.4)), v / 12.92, v <= vec3f(0.04045)); }

struct Pen { p: vec2f, px: f32 }            // the place of this pixel in canvas units, and the size of a pixel

fn inside(d: f32, pen: Pen) -> f32 { return clamp(0.5 - d / pen.px, 0.0, 1.0); }

// How much of a row of the sheet covers this pixel, with the middle of its foot at `at`
fn word(row: f32, at: vec2f, cap: f32, pen: Pen) -> f32 {
    let size = vec2f(textureDimensions(in4));
    let q = (pen.p - at) * CAP_PX / cap + vec2f(size.x / 2.0, FOOT_PX);
    let there = row >= 1.0 && q.x > 0.0 && q.x < size.x && q.y > 1.0 && q.y < f32(ROW_PX) - 1.0;
    let c = textureSampleLevel(in4, pn_clamp, vec2f(q.x, q.y + row * f32(ROW_PX)) / size, 0.0).r;
    return select(0.0, c, there);
}

fn from_line(p: vec2f, a: vec2f, b: vec2f) -> f32 {
    let u = b - a;
    return distance(p, a + u * clamp(dot(p - a, u) / max(dot(u, u), 1e-12), 0.0, 1.0));
}

// A corner of a shape with n sides: distance to the inside, negative there
fn sides(q: vec2f, n: f32, turn: f32, radius: f32) -> f32 {
    let step = 6.2831853 / n;
    let a = select(0.0, atan2(q.y, q.x), dot(q, q) > 1e-12) - turn;
    let k = (floor(a / step) + 0.5) * step;
    return length(q) * cos(a - k) - radius * cos(step / 2.0);
}

fn shape(name: i32, at: vec2f, radius: f32, half_width: f32, pen: Pen) -> f32 {
    let q = pen.p - at;
    var d = length(q) - radius;
    if (name == SQUARE) { d = sides(q, 4.0, 0.78539816, 1.2 * radius); }
    else if (name == TRIANGLE) { d = sides(q, 3.0, -1.57079633, 1.3 * radius); }
    else if (name != CIRCLE) { d = sides(q, 4.0, 0.0, 1.25 * radius); }
    return select(inside(d, pen), inside(abs(d) - half_width, pen), half_width > 0.0);
}

fn arrow(way: vec4f, r: f32, pen: Pen) -> f32 {
    let long = distance(way.xy, way.zw);
    if (long < 2.5 * r) { return inside(distance(pen.p, way.xy) - 1.6 * r, pen); }
    let u = (way.zw - way.xy) / long;
    let head = min(6.5 * r, 0.6 * long);
    let q = vec2f(dot(way.zw - pen.p, u), dot(pen.p - way.xy, vec2f(-u.y, u.x)));       // from the tip backwards, sideways
    let slope = vec2f(0.55, 1.0) / length(vec2f(0.55, 1.0));
    let tip = max(q.x - head, dot(vec2f(-q.x, abs(q.y)), slope));
    let shaft = max(abs(q.y) - r, max(head - r - q.x, q.x - long));
    return inside(min(tip, shaft), pen);
}

// Two strokes with a gap between them across an arrow that is longer in truth, as in a cut axis
fn cut(c: vec3f, way: vec4f, r: f32, colour: vec3f, pen: Pen) -> vec3f {
    let long = distance(way.xy, way.zw);
    if (long < 0.10) { return c; }                                         // it is still growing
    let u = (way.zw - way.xy) / long;
    let slant = (0.8 * vec2f(-u.y, u.x) + 0.6 * u) * (r + 0.012);
    let a = way.xy + u * (long * 0.55 - 0.007);
    let b = way.xy + u * (long * 0.55 + 0.007);
    var out = mix(c, vec3f(0.004, 0.006, 0.016), inside(from_line(pen.p, a, b) - 1.3 * r, pen));
    out = mix(out, colour, inside(from_line(pen.p, a - slant, a + slant) - 0.0022, pen));
    return mix(out, colour, inside(from_line(pen.p, b - slant, b + slant) - 0.0022, pen));
}

fn plate(box: vec4f, corner: f32, pen: Pen) -> f32 {
    let q = abs(pen.p - box.xy - box.zw / 2.0) - box.zw / 2.0 + corner;
    return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - corner;
}

fn grain(c: vec3f, at: vec2f, pen: Pen) -> vec3f {
    let d = distance(pen.p, at);
    var out = mix(c, vec3f(0.02, 0.03, 0.08), 0.9 * inside(d - 0.0125, pen));
    out = mix(out, IVORY, inside(abs(d - 0.0125) - 0.0022, pen));
    return mix(out, IVORY, inside(d - 0.0055, pen));
}

// The dots between the two sources
fn marks(c: vec3f, alpha: f32, pen: Pen) -> vec3f {
    let a = told(13).xy;
    let way = told(14).xy - a;
    let long = length(way);
    let u = way / max(long, 1e-6);
    let t = dot(pen.p - a, u) - 1.5 * CORE;
    let k = clamp(round(t / 0.028), 0.0, max(floor((long - 3.0 * CORE) / 0.028), 0.0));
    return mix(c, IVORY, 0.5 * alpha * inside(distance(pen.p, a + u * (1.5 * CORE + k * 0.028)) - 0.0018, pen));
}

// A stroke across the line between the sources, half-way: the probe lies beside it
fn middle(c: vec3f, pen: Pen) -> vec3f {
    let m = told(29);
    if (m.z != 1.0) { return c; }
    let way = told(14).xy - told(13).xy;
    let across = vec2f(-way.y, way.x) / max(length(way), 1e-6) * 0.030;
    let out = mix(c, IVORY, 0.85 * inside(from_line(pen.p, m.xy - across, m.xy + across) - 0.0024, pen));
    let aside = select(0.0, 0.045, abs(across.x) > abs(across.y));
    return mix(out, IVORY, word(MIDDLE, m.xy + vec2f(aside, 0.066), 0.026, pen));
}

// What the Studio changed so that it can ask
fn staged(c: vec3f, alpha: f32, pen: Pen) -> vec3f {
    return mix(c, MIST, alpha * word(told(29).w, vec2f(ASPECT / 2.0, STAGED_Y), STAGED_CAP, pen));
}

fn sentence(c: vec3f, seconds: f32, pen: Pen) -> vec3f {
    let say = told(21);
    let alpha = min(seconds / 0.4, 1.0) * select(0.0, 1.0, say.y >= 1.0);
    let foot = SAFE + CAP + (say.y - 1.0) * CAP * 1.9;
    let edge = clamp((pen.p.y - foot - 0.02) / 0.10, 0.0, 1.0);
    var out = mix(c, DARK, 0.80 * alpha * (0.5 + 0.5 * cos(3.14159265 * edge)));
    for (var i = 0; i < 3; i++) {
        if (f32(i) < say.y) {
            out = mix(out, IVORY, alpha * word(say.x + f32(i), vec2f(ASPECT / 2.0, SAFE + CAP + f32(i) * CAP * 1.9), CAP, pen));
        }
    }
    return out;
}

fn choices(c: vec3f, pen: Pen) -> vec3f {
    let pick = told(26);
    var out = c;
    for (var i = 0; i < 3; i++) {
        if (f32(i) >= told(22).w) { continue; }
        let o = told(23 + i);                                              // x, width, row, shape
        let mine = pick.y == f32(i + 1);
        let on = pick.x == f32(i + 1);
        let d = plate(vec4f(o.x, PLATE_Y, o.y, PLATE_H), 0.03, pen);
        out = mix(out, DARK, 0.84 * inside(d, pen));
        let edge = select(select(MIST, IVORY, on), TURQUOISE, mine);
        out = mix(out, edge, inside(abs(d) - select(select(0.0014, 0.0026, on), 0.0036, mine), pen));
        let at = vec2f(o.x + 0.052, PLATE_Y + PLATE_H / 2.0);
        out = mix(out, select(IVORY, TURQUOISE, mine), shape(i32(o.w), at, 0.0165, select(0.0028, 0.0, mine), pen));
        if (on && !mine) {                                                 // the time that a hand has rested on it
            let q = pen.p - at;
            let turn = fract(atan2(q.x, -q.y) / 6.2831853 + 1.0);
            out = mix(out, TURQUOISE, inside(abs(length(q) - 0.031) - 0.0030, pen) * select(0.0, 1.0, turn <= max(pick.z, 0.02)));
        }
        out = mix(out, IVORY, word(o.z, vec2f(o.x + 0.094 + (o.y - 0.135) / 2.0, at.y + CAP / 2.0), CAP, pen));
    }
    return out;
}

fn explanation(c: vec3f, seconds: f32, pen: Pen) -> vec3f {
    let page = told(4).x;
    let on = told(20);
    let probe = told(15).xy;
    var out = marks(c, 0.8, pen);
    for (var k = 0; k < 2; k++) {
        let s = told(13 + k);
        if (s.z > 1.5) { out = mix(out, IVORY, word(TWICE, s.xy + vec2f(0.0, 0.013), 0.026, pen)); }
    }
    if (on.x == 1.0) { out = mix(out, IVORY, 0.75 * inside(from_line(pen.p, told(16).xy, told(16).zw) - 0.0022, pen)); }
    if (page < 2.0) { out = grain(out, probe, pen); }
    out = middle(out, pen);
    for (var k = 0; k < 3; k++) {
        if (on[k + 1] < 1.0) { continue; }
        let colour = select(select(CORAL, TURQUOISE, k == 0), IVORY, k == 2);
        let r = select(0.0042, 0.0072, k == 2);
        out = mix(out, colour, arrow(told(17 + k), r, pen));
        if (on[k + 1] == 2.0) { out = cut(out, told(17 + k), r, colour, pen); }
    }
    if (told(14).w == 1.0) {
        out = mix(out, IVORY, inside(abs(distance(pen.p, probe) - 0.030 - 0.003 * sin(3.0 * seconds)) - 0.0026, pen));
    }
    if (told(13).w == 1.0) { out = grain(out, told(15).zw, pen); }
    if (told(28).z == 1.0) { out = mix(out, IVORY, word(ZERO, told(28).xy, 0.026, pen)); }
    return out;
}

fn guess(c: vec3f, pen: Pen) -> vec3f {
    let g = told(22);                                                      // row, shape, width, number of choices
    let alpha = told(21).w;
    if (alpha <= 0.0 || g.x < 1.0) { return c; }
    let x = (ASPECT - g.z) / 2.0;
    var out = mix(c, DARK, 0.75 * alpha * inside(plate(vec4f(x, GUESS_Y, g.z, 0.068), 0.02, pen), pen));
    out = mix(out, TURQUOISE, alpha * shape(i32(g.y), vec2f(x + 0.036, GUESS_Y + 0.034), 0.0125, 0.0, pen));
    return mix(out, IVORY, alpha * word(g.x, vec2f(x + 0.070 + (g.z - 0.11) / 2.0, GUESS_Y + 0.034 + GUESS_CAP / 2.0), GUESS_CAP, pen));
}

@fragment
fn main(v: PnVertex) -> @location(0) vec4f {
    let act = told(3);
    if (act.x != 1.0 || act.y == 1.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    let pen = Pen(v.pos.xy / pn.resolution.y, 1.0 / pn.resolution.y);
    let page = told(4);
    let seconds = page.y;
    var c = textureLoad(in0, vec2i(v.pos.xy), 0).rgb + 0.6 * (0.55 * textureSampleLevel(in1, pn_clamp, v.uv, 0.0).rgb
        + 0.45 * textureSampleLevel(in2, pn_clamp, v.uv, 0.0).rgb);
    c = to_display(1.0 - exp(-c * page.z));
    if (act.w == 0.0) {
        c = mix(c, IVORY, told(21).z * word(INVITE, vec2f(ASPECT / 2.0, 0.905), 0.040, pen));
    } else if (act.w == 1.0) {
        c = grain(middle(marks(c, 0.5, pen), pen), told(15).xy, pen);
        c = sentence(c, seconds, pen);
        c = staged(c, min(seconds / 0.4, 1.0), pen);
        c = choices(c, pen);
        let hands = told(27);
        for (var k = 0; k < 2; k++) {
            if (f32(k) < told(26).w) {
                let at = select(hands.xy, hands.zw, k == 1);
                c = mix(c, IVORY, 0.9 * inside(abs(distance(pen.p, at) - 0.013) - 0.0022, pen));
            }
        }
    } else {
        c = explanation(c, seconds, pen);
        c = sentence(c, seconds, pen);
        c = guess(staged(c, 1.0, pen), pen);
    }
    if (told(5).w == 1.0) {
        c = mix(c, MIST, 0.75 * word(SAMPLE, vec2f(ASPECT - 0.04 - 0.020 * SAMPLE_W / 2.0, 0.968), 0.020, pen));
    }
    let up = min(page.w / 0.3, 1.0);                                       // out of the black, softly
    return vec4f(to_light(clamp(c, vec3f(0.0), vec3f(1.0)) * up), 1.0);
}
