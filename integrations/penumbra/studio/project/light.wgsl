// The light of the scene, without an upper limit: night (in0), the ways of the lights (in1), the threads (in2: their heights),
// the lights (in3), and the rims of the sources. in4: the texels of receiver.wgsl. During the lesson all of it stands still
// and is darker, and the rims are at the two sources of the lesson. (In a question it can move for a moment until then.)
const ASPECT = 1.7777778;
const CORE = 0.050;
const LINES = 15;

fn told(i: i32) -> vec4f { return textureLoad(in4, vec2i(i, 0), 0); }

// How far a source draws a thread to itself at p
fn lean(p: vec2f, i: i32, strength: f32) -> vec2f {
    let d = told(7 + 2 * i).xy - p;
    let r = length(d) + 1e-6;
    let reach = clamp((0.12 + 1.5 * told(8 + 2 * i).z - r) / 0.2, 0.0, 1.0);
    return d / r * min(0.055 * strength * reach / (r + 0.10) * exp(-(r / 0.55) * (r / 0.55)), 0.7 * r);
}

// Where the piece of the threads that is seen at p would be without any source
fn unbent(p: vec2f, strength: vec2f) -> vec2f {
    var q = p;
    for (var k = 0; k < 5; k++) { q = p - lean(q, 0, strength.x) - lean(q, 1, strength.y); }
    return q;
}

fn thread(line: i32, x: f32) -> f32 {
    let size = f32(textureDimensions(in2).x);
    let k = clamp((x + 0.05) / (ASPECT + 0.1), 0.0, 1.0) * (size - 1.0);
    let j = i32(k);
    return mix(textureLoad(in2, vec2i(j, line), 0).x, textureLoad(in2, vec2i(min(j + 1, i32(size) - 1), line), 0).x, fract(k));
}

fn stroke(distance: f32, half_width: f32, px: f32) -> f32 { return clamp((half_width - distance) / px + 0.5, 0.0, 1.0); }

fn threads(p: vec2f, px: f32) -> f32 {
    let strength = told(6).xy;
    let q = unbent(p, strength);
    let e = 2.0 * px;
    let along_x = (unbent(p + vec2f(e, 0.0), strength) - q) / e;           // how the bending stretches the plane here
    let along_y = (unbent(p + vec2f(0.0, e), strength) - q) / e;
    let moved = clamp(distance(p, q) / 0.06, 0.0, 1.0);
    let ends = pow(clamp(sin(3.14159265 * clamp((q.x + 0.05) / (ASPECT + 0.1), 0.0, 1.0)), 0.0, 1.0), 0.7);
    var light = 0.0;
    for (var i = 0; i < LINES; i++) {
        let y = thread(i, q.x);
        let slope = (thread(i, q.x + 0.01) - thread(i, q.x - 0.01)) / 0.02;
        let steep = vec2f(along_x.y - slope * along_x.x, along_y.y - slope * along_y.x);
        light += stroke(abs(q.y - y) / max(length(steep), 0.2), 0.0009 + 0.0010 * moved, px);
    }
    return light * (0.10 + 0.55 * moved) * ends;
}

fn rim(c: vec3f, p: vec2f, at: vec2f, strength: f32, shine: f32, px: f32) -> vec3f {
    let r = CORE * (0.72 + 0.28 * sqrt(max(strength, 0.0)));
    let d = distance(p, at);
    let hole = 0.86 * shine * clamp((1.9 * r - d) / (0.9 * r), 0.0, 1.0);  // a dark middle, so that the edge is a jewel
    var out = mix(c, vec3f(0.002, 0.003, 0.010), hole);
    out += vec3f(1.7, 1.45, 1.05) * shine * stroke(abs(d - r), 0.0016, px);
    out += vec3f(0.5, 0.34, 0.15) * 0.35 * shine * stroke(abs(d - 1.12 * r), 0.0030, px);
    out += vec3f(0.4, 0.26, 0.10) * 0.16 * shine * stroke(abs(d - 1.24 * r), 0.0045, px);
    return out;
}

@fragment
fn main(v: PnVertex) -> @location(0) vec4f {
    let act = told(3);
    if (act.x != 1.0 || act.y == 1.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    let pixel = vec2i(v.pos.xy);
    let px = 1.0 / pn.resolution.y;
    let p = v.pos.xy * px;
    let lesson = act.w > 0.0;
    var c = textureLoad(in0, pixel, 0).rgb * select(1.0, 0.6, lesson);
    c += textureLoad(in1, pixel, 0).rgb * select(1.0, 0.45, lesson);
    c += (vec3f(0.16, 0.62, 0.66) * threads(p, px) + textureLoad(in3, pixel, 0).rgb) * select(1.0, 0.30, lesson);
    if (lesson && told(28).w != 1.0) {
        c = rim(c, p, told(13).xy, told(13).z, 1.0, px);
        c = rim(c, p, told(14).xy, told(14).z, 1.0, px);
    } else {
        for (var k = 0; k < 2; k++) {
            let s = told(7 + 2 * k);
            let m = told(8 + 2 * k);
            if (m.y > 0.0) {
                let from_ = select(told(12).xy, told(12).zw, k == 1);
                let front = 1.15 * m.z;
                if (front < 1.6) {
                    c += vec3f(0.5, 1.0, 0.95) * select(0.32, 0.15, told(6).w == 1.0) * exp(-2.0 * m.z) * stroke(abs(distance(p, from_) - 0.02 - front), 0.0016, px);
                }
                c = rim(c, p, s.xy, m.y, select(max(1.0 - m.w / 0.5, 0.0), min(m.z / 0.25, 1.0), m.x == 1.0), px);
            }
        }
    }
    return vec4f(c, 1.0);
}
