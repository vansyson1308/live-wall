// The place of every light in the sky, its weight and its phase: x, y, weight 0..1, phase 0..1. Made once.
// Most hang on the threads (in0) like dew, in knots and gaps, some lie in loose drifts, few alone.
const ASPECT = 1.7777778;
const TAU = 6.2831853;

fn dice(n: u32, k: u32) -> vec3f { return vec3f(pn_hash(vec3u(n, k, 2026u)) >> vec3u(8u)) / 16777216.0; }

fn normal(d: vec2f) -> vec2f {
    let r = sqrt(-2.0 * log(max(d.x, 1e-7)));
    return r * vec2f(cos(TAU * d.y), sin(TAU * d.y));
}

fn thread(line: i32, x: f32) -> f32 {
    let size = vec2f(textureDimensions(in0));
    let k = clamp((x + 0.05) / (ASPECT + 0.1), 0.0, 1.0) * (size.x - 1.0);
    let j = i32(k);
    return mix(textureLoad(in0, vec2i(j, line), 0).x, textureLoad(in0, vec2i(min(j + 1, i32(size.x) - 1), line), 0).x, fract(k));
}

@fragment
fn main(v: PnVertex) -> @location(0) vec4f {
    let n = u32(v.pos.x) + u32(v.pos.y) * u32(pn.resolution.x);
    let one = dice(n, 1u);
    let two = dice(n, 2u);
    let three = dice(n, 3u);
    let veil = one.xy * vec2f(ASPECT + 0.1, 1.1) - 0.05;
    var at = veil;
    if (one.z < 0.60) {
        let line = i32(two.x * 15.0);
        var k = two.y * 95.0;
        for (var i = 0; i < 3; i++) { k += 5.0 * sin(k / (4.1 + 1.7 * f32(i)) + f32(line) * 2.4 + f32(i)); }
        let x = -0.05 + (ASPECT + 0.1) * clamp(k, 0.0, 95.0) / 95.0;
        at = vec2f(x, thread(line, x)) + normal(three.xy) * (0.0035 + 0.022 * three.z * three.z * three.z);
    } else if (one.z < 0.80) {
        let drift = 1000000u + u32(two.x * 7.0);
        let a = dice(drift, 4u);
        let b = dice(drift, 5u);
        let turn = -0.45 + 0.35 * normal(b.xy).x;
        let s = normal(three.xy) * vec2f(0.10 + 0.18 * a.z, 0.015 + 0.030 * b.z);
        at = a.xy * vec2f(ASPECT, 1.0) + vec2f(s.x * cos(turn) - s.y * sin(turn) + 0.25 * s.x * s.x, s.x * sin(turn) + s.y * cos(turn));
    }
    if (any(at < vec2f(-0.08)) || any(at > vec2f(ASPECT + 0.08, 1.08))) { at = veil; }
    let last = dice(n, 6u);
    return vec4f(at, last.x, last.y);
}
