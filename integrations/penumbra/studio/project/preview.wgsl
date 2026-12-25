// The wall (in0) for the window beside the editor, with a word for the operator while nobody sends. The projector gets the
// wall itself, which is black then. in1: the texels of receiver.wgsl. in2: words.png.
const ROW_PX = 92.0;
const ROW = 1.0;

@fragment
fn main(v: PnVertex) -> @location(0) vec4f {
    let c = textureSampleLevel(in0, pn_clamp, v.uv, 0.0).rgb;
    if (textureLoad(in1, vec2i(3, 0), 0).x == 1.0) { return vec4f(c, 1.0); }
    let size = vec2f(textureDimensions(in2));
    let q = (v.pos.xy - pn.resolution / 2.0) * size.x / pn.resolution.x + vec2f(size.x, ROW_PX) / 2.0;
    let there = q.y > 1.0 && q.y < ROW_PX - 1.0;
    let ink = textureSampleLevel(in2, pn_clamp, vec2f(q.x, q.y + ROW * ROW_PX) / size, 0.0).r;
    return vec4f(c + vec3f(0.30) * select(0.0, ink, there), 1.0);
}
