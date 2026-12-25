// The way of every light since the last picture as 16 points, for tex.scatter: out has their places in pixels, out1 the light
// of each. trail.wgsl keeps them like a long exposure.
//
// in0: stars.wgsl one picture ago. in1, in2: now. in3: places.wgsl.
//
// @param high float = 1080 -- height of the picture that they are scattered into
struct Out { @location(0) at: vec4f, @location(1) light: vec4f }

@fragment
fn main(v: PnVertex) -> Out {
    let cell = vec2i(v.pos.xy);
    let star = cell / 4;
    let before = textureLoad(in0, star, 0).xy;
    let s = textureLoad(in1, star, 0);
    let more = textureLoad(in2, star, 0);
    let home = textureLoad(in3, star, 0);
    let life = 5.0 + 9.0 * fract(home.w * 7.31 + home.z);
    let way = s.xy - before;
    let long = length(way);
    let quick = length(s.zw);
    let heat = clamp(quick / 0.9, 0.0, 1.0);
    let alive = clamp(more.x / 0.8, 0.0, 1.0) * clamp((life - more.x) / 1.2, 0.0, 1.0);
    let glow = (0.25 + 0.75 * heat) * alive * clamp((quick - 0.02) / 0.15, 0.0, 1.0) * 0.055;
    if (long > 0.15 || long < 1e-6 || glow <= 0.0) { return Out(vec4f(-10.0, -10.0, 0.0, 1.0), vec4f(0.0)); }
    let k = f32((cell.x % 4) + 4 * (cell.y % 4));
    let part = (k + fract(home.w * 13.7 + pn_time.frame * 0.618)) / 16.0;
    let warm = select(vec3f(1.0, 0.86, 0.64), vec3f(1.0, 0.60, 0.24), home.z > 0.72);
    let wide = 0.00128 * params.high;                                      // as much light as the Studio's own line at 1080
    let share = glow * long * params.high * wide / 16.0;
    return Out(vec4f((before + way * part) * params.high, 0.0, 1.0), vec4f(mix(warm, vec3f(0.10, 0.72, 0.80), heat) * share, 0.0));
}
