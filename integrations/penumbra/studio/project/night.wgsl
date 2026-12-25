// The sky behind everything: indigo, a little lighter in places, with a dust of stars that never move. Made once.
const ASPECT = 1.7777778;

@fragment
fn main(v: PnVertex) -> @location(0) vec4f {
    let p = v.uv * vec2f(ASPECT, 1.0);
    var cloud = 0.0;
    for (var k = 1; k < 5; k++) {
        let d = vec3f(pn_hash(vec3u(u32(k), 7u, 3u)) >> vec3u(8u)) / 16777216.0;
        let turn = 0.9 * d.z - 0.6;
        let f = f32(k);
        cloud += sin(2.3 * f * (p.x * cos(turn) + p.y * sin(turn)) + 6.2831853 * d.x)
            * sin(2.9 * f * (p.y - 0.3 * p.x) + 6.2831853 * d.y) / f;
    }
    cloud = clamp(0.5 + 0.32 * cloud, 0.0, 1.0);
    cloud *= cloud;
    let edge = 1.0 - 0.55 * clamp(dot(v.uv - 0.5, v.uv - 0.5) * 2.2, 0.0, 1.0);
    var c = (vec3f(0.0030, 0.0042, 0.0165) + vec3f(0.0075, 0.0090, 0.0300) * cloud) * edge;
    let dust = vec3f(pn_hash(vec3u(vec2u(v.pos.xy), 11u)) >> vec3u(8u)) / 16777216.0;
    if (dust.x < 900.0 / (pn.resolution.x * pn.resolution.y)) {
        c += (0.02 + 0.10 * dust.y * dust.y * dust.y * dust.y * dust.y) * vec3f(1.0, 0.92, 0.80);
    }
    return vec4f(c, 1.0);
}
