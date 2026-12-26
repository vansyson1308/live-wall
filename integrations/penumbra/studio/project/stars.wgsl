// The lights: one texel each. They are moved here, live, by the hands that the Studio sends (receiver.wgsl): no film and no
// positions of lights come from outside.
//
// The pull is the law of the lesson, a = s d / (|d|^2 + EPS^2)^(3/2), with the numbers of livewall/studio/scenes/field.py.
// Round it is the same second layer as there, which is a picture and no physics: lights go home where nothing pulls, get a
// turn round a source instead of a heap in its middle, are carried by a quick hand, grow old and begin anew.
//
//   out   x, y, vx, vy
//   out1  age (s), light left over from a ripple, the epoch it belongs to: session and seq of its first packet
//
// in0, in1: the same one step ago. in2: their places in the sky. in3: the texels of receiver.wgsl.
struct Out { @location(0) at: vec4f, @location(1) more: vec4f }

const ASPECT = 1.7777778;
const TAU = 6.2831853;
const EPS = 0.075;
const PULL = 0.085;
const CORE = 0.050;

fn told(i: i32) -> vec4f { return textureLoad(in3, vec2i(i, 0), 0); }

@fragment
fn main(v: PnVertex) -> Out {
    let texel = vec2i(v.pos.xy);
    let home = textureLoad(in2, texel, 0);
    let first = told(5).xy;
    let life = 5.0 + 9.0 * fract(home.w * 7.31 + home.z);
    var state = textureLoad(in0, texel, 0);
    var more = textureLoad(in1, texel, 0);
    if (any(more.zw != first) || all(first == vec2f(0.0))) {                         // another beginning: everything at its place
        return Out(vec4f(home.xy, 0.0, 0.0), vec4f(fract(home.w * 3.17 + home.z) * life, 0.0, first));
    }
    let dt = told(2).w / f32(pn.iterations) * select(1.0, 0.5, told(6).w == 1.0);          // calm: the same ways at half the speed
    if (dt <= 0.0) { return Out(state, more); }
    var x = state.xy;
    var speed = state.zw;
    var pull = vec2f(0.0);
    var older = 1.0;
    var held = 0;
    for (var k = 0; k < 2; k++) {
        let s = told(7 + 2 * k);
        let m = told(8 + 2 * k);                                           // there, strength, age, gone
        if (m.x != 1.0) { continue; }
        held++;
        let d = s.xy - x;
        let r2 = dot(d, d);
        let r = sqrt(r2) + 1e-6;
        let reach = clamp((0.10 + 1.9 * m.z - r) / 0.25, 0.0, 1.0);        // it spreads from the hand outwards
        let g = PULL * m.y * reach / pow(r2 + EPS * EPS, 1.5);
        pull += d * g;
        let near = exp(-(r / 0.50) * (r / 0.50)) * reach;
        let side = vec2f(-d.y, d.x) / r * told(11)[k];
        pull += (side * sqrt(g) * r - speed) * 3.2 * near;
        older += 3.0 * exp(-(r / 0.16) * (r / 0.16));
        pull -= d / r * 9.0 * clamp(1.0 - r / (1.25 * CORE), 0.0, 1.0);
        let quick = length(s.zw);
        if (quick > 0.05) { pull += (s.zw - speed) * min(quick, 1.5) * 9.0 * exp(-(r / 0.10) * (r / 0.10)); }
        let front = 1.15 * m.z;                                            // one soft ripple when the hand comes
        if (front < 1.6) {
            let hit = exp(-((r - front) / 0.035) * ((r - front) / 0.035)) * exp(-1.6 * m.z);
            pull -= d / r * 2.4 * hit;
            more.y = max(more.y, hit);
        }
    }
    let phase = TAU * home.w;
    if (held == 2 && home.z < 0.085) {                                     // one light in twelve goes from hand to hand
        let p = told(7).xy;
        let way = told(9).xy - p;
        let long = length(way);
        if (long > 3.0 * CORE) {
            let u = way / long;
            let across_u = vec2f(-u.y, u.x);
            let part = dot(x - p, u) / long;
            let across = dot(x - p, across_u);
            if (part > 0.10 && part < 0.93 && abs(across) < 0.09) {
                let bow = 0.020 * sin(part * TAU + pn_time.seconds * 1.3) + 0.012 * sin(phase + 5.0 * part);
                pull = (0.42 * u + across_u * (bow - across) * 7.0 - speed) * 9.0;
            } else if (more.x > 0.35 * life) {                             // begins again at the first rim
                let turn = phase * 0.12 - 0.38;
                let away = fract(home.z * 120.0 + pn_time.seconds * 0.37);         // not all on one line: it would show
                x = p + vec2f(u.x * cos(turn) - u.y * sin(turn), u.y * cos(turn) + u.x * sin(turn)) * (CORE * 1.4 + 0.30 * long * away);
                speed = 0.3 * u;
                more.x = 0.05 * home.w * life;
            }
        }
    }
    let to = home.xy - x;
    let far = dot(to, to);
    let free = 1.0 / (1.0 + pow(dot(pull, pull) / 0.12, 1.5));             // where nothing pulls, a light goes home
    let near = free * exp(-far / 0.01);
    let swell = 0.004 * sin(pn_time.seconds * 0.8);
    pull += (to + swell * (home.xy - vec2f(ASPECT / 2.0, 0.5))) * 2.2 * near - speed * (0.10 + 1.1 * free + 1.4 * near);
    if (held == 0) { older += 6.0 * (1.0 - exp(-far / 0.0025)); }          // one that is lost far away fades there
    speed += pull * dt / (0.65 + 0.7 * home.z);
    speed *= min(1.0, 2.2 / max(length(speed), 1e-6));
    x += speed * dt;
    more.y *= exp(-dt / 0.35);
    more.x += dt * older;
    if (more.x > life) {                                                   // begins again at its place in the sky
        more.x = 0.0;
        x = home.xy;
        speed = vec2f(0.0);
    }
    return Out(vec4f(x, speed), more);
}
