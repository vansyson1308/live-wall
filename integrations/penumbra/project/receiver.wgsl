// What LiveWall says at the moment, and whether anybody still says it. The answer is 8 texels that go round through a
// tex.feedback (in0), so this shader remembers. The picture reads only these texels and never the channels themselves:
// a channel keeps its last number when the sender is gone, and it takes a late packet like any other.
//
// A packet counts when its seq is later than the last one that counted. A packet of another session counts from its
// second one on, and only if that session began later or nobody is sending. So a number that was left in the channels,
// a doubled packet and a late one count for nothing. The first packet after the start or a reset of the node only says
// where the count stands. `hold` seconds without a packet that counts, or one with `ended`: nobody is sending, and the
// next one that counts begins a new history. The same if more packets came since the last picture than anybody sends in
// the time between: then Penumbra's show clock stands. This shader gets the state of the same old picture again and again,
// and no silence has an age.
//
//   0  session, seq, time of the last packet that counted, 16777215 (if that number does not survive, the texture is
//      too coarse for all the others, and nothing counts)
//   1  epoch, run, t_s, time of this frame
//   2  session and seq that may take over, 0 nobody yet / 1 sending / 2 said goodbye, 0
//   3  u, v_down, and those of the position to draw the line from (the same one: only a dot)
//   4  live, valid, playing, speed_valid: 0 as soon as nobody is sending
//   5  vx, vy (m/s, up), width, height of the marked rectangle (m)
//   6  1: a new position to draw, 1: something was measured so far, session and seq of the packet that began the history
//      (no signal "throw it away now": a picture that is not cooked at that moment would miss it)
//   7  outside, synthetic, dark, video
//
// @param proto int = 0
// @param session int = 0
// @param seq int = 0
// @param epoch int = 0
// @param run int = 0
// @param t_s float = 0
// @param playing bool
// @param valid bool
// @param seen bool
// @param speed_valid bool
// @param outside bool
// @param synthetic bool
// @param video bool
// @param dark bool
// @param begins bool
// @param ended bool
// @param place vec2 = [0, 0]
// @param speed vec2 = [0, 0]
// @param size_m vec2 = [0, 0]
// @param hold float = 0.18 0.05..1 -- seconds without a packet until the picture is empty
// @param max_hz float = 200 1..10000 -- more packets than this in a second of the show clock: the clock stands
// @param max_join float = 0.1 0..1 -- no line over more seconds of the recording than this
const COUNT = 16777216;
const MARK = 16777215.0;
const BURST = 100.0;            // a busy computer reads the packets long after the time that its picture stands for

fn old(i: i32) -> vec4f { return textureLoad(in0, vec2i(i, 0), 0); }

// a comes after b in a count that starts again at 0
fn later(a: i32, b: i32) -> bool {
    let d = (a - b + COUNT) % COUNT;
    return d > 0 && d < COUNT / 2;
}

@fragment
fn main(v: PnVertex) -> @location(0) vec4f {
    let now = pn_time.seconds;
    var who = old(0);
    var past = old(1);
    var next = old(2);
    var at = old(3);
    var shown = old(4);
    var more = old(5);
    var seen = old(6).y;
    var history = old(6).zw;
    var also = old(7);
    let whole = who.w == MARK;
    if (!whole) {
        who = vec4f(0.0, 0.0, 0.0, MARK);
        past = vec4f(0.0);
        next = vec4f(f32(params.session), f32(params.seq), 0.0, 0.0);
        at = vec4f(0.0);
        shown = vec4f(0.0);
        more = vec4f(0.0);
        also = vec4f(0.0);
    }
    let age = now - who.z;
    let quiet = shown.x != 1.0;                  // nobody was sending in the last picture, however long ago that was
    let same = next.z != 0.0 && params.session == i32(who.x);
    let skipped = same && f32((params.seq - i32(who.y) + COUNT) % COUNT) > BURST + params.max_hz * (now - past.w);
    let follows = !same && params.session == i32(next.x) && later(params.seq, i32(next.y));
    let newer = !same && later(params.session, i32(who.x));
    let counts = whole && params.proto == 1
        && ((same && later(params.seq, i32(who.y))) || (follows && (quiet || newer)));
    if (!same || quiet) {
        next = vec4f(f32(params.session), f32(params.seq), next.z, 0.0);
    }
    var draws = false;
    if (counts) {
        let is_valid = params.valid != 0u;
        let dt = params.t_s - past.z;
        let begins = !same || quiet || params.begins != 0u || params.epoch != i32(past.x);
        let joins = !begins && shown.y == 1.0 && params.run == i32(past.y) && dt >= 0.0 && dt <= params.max_join;
        draws = is_valid;
        if (is_valid) {
            at = vec4f(params.place, select(params.place, at.xy, joins));
        }
        who = vec4f(f32(params.session), f32(params.seq), now, MARK);
        seen = f32(params.seen);
        history = select(history, who.xy, begins);
        past = vec4f(f32(params.epoch), f32(params.run), params.t_s, 0.0);
        next.z = select(1.0, 2.0, params.ended != 0u);
        shown = vec4f(1.0, f32(params.valid), f32(params.playing), f32(params.valid * params.speed_valid));
        more = vec4f(params.speed, params.size_m);
        also = vec4f(f32(params.outside), f32(params.synthetic), f32(params.dark), f32(params.video));
    }
    if (next.z != 1.0 || (counts && skipped) || (!counts && (age > params.hold || age < 0.0))) {
        shown = vec4f(0.0);
        draws = false;
    }
    past.w = now;
    let i = i32(v.pos.x);
    if (i == 0) { return who; }
    if (i == 1) { return past; }
    if (i == 2) { return next; }
    if (i == 3) { return at; }
    if (i == 4) { return shown; }
    if (i == 5) { return more; }
    if (i == 6) { return vec4f(f32(draws), seen, history); }
    return also;
}
