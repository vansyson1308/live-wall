// What is bright in in0, small: tex.blur makes the glow of it.
@fragment
fn main(v: PnVertex) -> @location(0) vec4f {
    let c = pn_area(in0, pn_clamp, v.uv, vec2f(textureDimensions(in0)) / pn.resolution).rgb;
    return vec4f(min(c * smoothstep(0.35, 1.2, max(c.r, max(c.g, c.b))), vec3f(8.0)), 1.0);
}
