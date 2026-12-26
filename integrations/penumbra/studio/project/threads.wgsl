// The long threads of the sky: 15 rows, one for each, with its height at 384 places from the left edge to the right one.
// Made once. LiveWall's own sky (livewall/studio/scenes/field.py) has the same kind of curves, drawn from another dice.
const ASPECT = 1.7777778;

@fragment
fn main(v: PnVertex) -> @location(0) vec4f {
    let i = floor(v.pos.y);
    let x = -0.05 + (ASPECT + 0.1) * floor(v.pos.x) / (pn.resolution.x - 1.0);
    let dice = vec3f(pn_hash(vec3u(u32(i), 71u, 5u)) >> vec3u(8u)) / 16777216.0;
    let y = (i + 0.5 + 0.5 * (dice.x - 0.5)) / pn.resolution.y + 0.060 * sin(1.7 * x + 0.9 + 0.16 * i)
        + 0.020 * sin(3.9 * x + 0.35 * i + 2.5 * dice.y) + 0.006 * sin(9.0 * x + 6.2831853 * dice.z);
    return vec4f(y, 0.0, 0.0, 1.0);
}
