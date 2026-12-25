// A long exposure: what was there fades, what the streaks (in1) bring is added. in0: this picture one frame ago. in2: the
// texels of receiver.wgsl. While the lights stand, the light of their ways stands too. Alpha is a short name of the epoch:
// after a new beginning nothing old is left.
//
// @param half_life float = 0.55 0.05..5 -- seconds until half of the light is gone

@fragment
fn main(v: PnVertex) -> @location(0) vec4f {
    let pixel = vec2i(v.pos.xy);
    let dt = textureLoad(in2, vec2i(2, 0), 0).w;
    let first = vec2i(textureLoad(in2, vec2i(5, 0), 0).xy);
    let name = f32(1 + ((first.x % 997) * 31 + first.y) % 2039);           // a whole number that a half float holds
    let calm = textureLoad(in2, vec2i(6, 0), 0).w;
    let old = textureLoad(in0, pixel, 0);
    var light = select(vec3f(0.0), old.rgb, old.a == name);
    if (dt > 0.0) {
        light = light * exp2(-dt / (params.half_life * select(1.0, 0.45, calm == 1.0))) + textureLoad(in1, pixel, 0).rgb;
    }
    return vec4f(light, name);
}
