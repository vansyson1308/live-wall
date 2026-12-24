// Two words in one picture, in0 above in1: a shader has only 8 inputs, and `diagram` needs 10 pictures.
@fragment
fn main(v: PnVertex) -> @location(0) vec4f {
    let p = vec2i(v.pos.xy);
    let height = i32(pn.resolution.y) / 2;
    if (p.y < height) { return textureLoad(in0, p, 0); }
    return textureLoad(in1, p - vec2i(0, height), 0);
}
