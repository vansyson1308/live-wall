// Every light as 4 x 4 pixels with a soft edge, for tex.scatter: out has their places in pixels, out1 the light of each.
// So a light glides from pixel to pixel instead of jumping.
//
// in0, in1: stars.wgsl. in2: places.wgsl. in3: the texels of receiver.wgsl.
//
// @param high float = 1080 -- height of the picture that they are scattered into
struct Out { @location(0) at: vec4f, @location(1) light: vec4f }

const TAU = 6.2831853;

@fragment
fn main(v: PnVertex) -> Out {
    let cell = vec2i(v.pos.xy);
    let star = cell / 4;
    let s = textureLoad(in0, star, 0);
    let more = textureLoad(in1, star, 0);
    let home = textureLoad(in2, star, 0);
    let life = 5.0 + 9.0 * fract(home.w * 7.31 + home.z);
    let alive = clamp(more.x / 0.8, 0.0, 1.0) * clamp((life - more.x) / 1.2, 0.0, 1.0);
    let twinkle = 0.75 + 0.25 * sin(TAU * home.w + more.x * (0.6 + home.z));     // its own age, which stands in a pause
    let heat = clamp(length(s.zw) / 0.9, 0.0, 1.0);
    let warm = select(vec3f(1.0, 0.86, 0.64), vec3f(1.0, 0.60, 0.24), home.z > 0.72);
    let big = pow(home.z, 9.0);
    let calm = select(1.0, 1.0 - clamp(length(s.zw) / 0.35, 0.0, 0.8), textureLoad(in3, vec2i(6, 0), 0).w == 1.0);
    let light = alive * (0.13 + 1.1 * big + 0.10 * heat + 1.3 * more.y) * twinkle * 1.9 * calm;
    let r = max(0.0009 + 0.0011 * big, 0.75 / params.high) * params.high;
    let at = s.xy * params.high;                                           // canvas units are heights of the picture
    let pixel = floor(at - 1.5) + 0.5 + vec2f(cell % vec2i(4));
    let d = (pixel - at) / r;
    // the light of a dot that is larger than 4 pixels goes into its middle: bloom makes the size of the bright ones
    return Out(vec4f(pixel, 0.0, 1.0), vec4f(mix(warm, vec3f(0.10, 0.72, 0.80), heat) * light * (1.0 + 1.6 * big) * exp(-dot(d, d)), 0.0));
}
