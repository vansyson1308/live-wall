// What the Studio says at the moment, and whether it still says it. The answer is 30 texels that go round through a
// tex.feedback (in0), so this shader remembers. The other shaders read only these texels, never the channels themselves: a
// channel keeps its last number when the sender is gone, and takes a late packet like any other.
//
// A packet counts when it is of this format, it is whole (`check`: a channel whose field was missing or no number still has
// the number of the packet before), its numbers are within their limits, its seq and its time come after those of the last
// one that counted, and it did not wait on the way for longer than `max_lag`. That is counted against the quickest packet so
// far, which is slowly forgotten (CLOCKS): the show clock may count the pictures of a display, and then it does not run as
// fast as the clock of the sender. A packet of another session counts from its second one on, and only if that session began
// later or nobody is sending. So a number that was left in the channels, a doubled packet and a late one count for nothing.
// The first packet after the start or a reset of the node only says where the count stands. After `stale` seconds without
// one that counts no hand is there any more: the lights let go. After `hold` seconds, or after a goodbye (`ended`), nobody
// is sending: `live` is 0 and the wall is black.
// The same if more packets came since the last picture than anybody sends in the time between: then the show clock of
// Penumbra stands, and no silence has an age. (A pause of the lesson is something else: packets go on, `paused` is 1.)
//
//   0  session, seq, time of the last packet that counted, 16777215 (if that number does not survive, the texture is too
//      coarse for all the others, and nothing counts)
//   1  epoch, t_ms, how much later than the quickest one it came (s), time of this frame
//   2  session and seq that may take over, 0 nobody yet / 1 sending / 2 said goodbye, time that the lights move on (s)
//   3  live, dark, paused, state (0 explore, 1 predict, 2 explain)
//   4  page, seconds since state or page began, brightness, seconds since `live`
//   5  the first packet of this epoch: session, seq; number of hands, shown as a sample
//   6  how strong the threads lean to source a and b, seconds of the last frame, calm
//   7  source a: x, y, vx, vy              9  source b
//   8  its hand is there, strength, age, seconds since the hand was lost               10
//  11  turn of a and b, pinned a and b     12  where a began x, y, and b
//  13  lesson: source p x, y, strength, there is a grain                               14  q x, y, strength, no sum to draw
//  15  probe x, y, grain x, y              16  way      17, 18, 19  arrows: from x, y to x, y
//  20  there is a way, arrow one, two, sum (2: longer in truth)    21  first row of the sentence, rows, invitation, own guess
//  22  row, shape and width of the guess, number of choices        23, 24, 25  each choice: x, width, row, shape
//  26  choice under a hand, chosen one, part of the resting time, number of hands to draw      27  their x, y, x, y
//  28  foot of the words "sum = 0": x, y, they are there; the lights move (also in a question, until they stand)
//  29  the middle between the sources: x, y, it is marked, because the probe lies beside it; row of what the Studio changed
//
// @param proto int = 0
// @param check int = 0
// @param session int = 0
// @param seq int = 0
// @param t_ms int = 0
// @param epoch int = 0
// @param ended bool
// @group state
// @param dark bool
// @param paused bool
// @param sample bool
// @param calm bool
// @param bright float = 0
// @param state int = 0
// @param page int = 0
// @param state_s float = 0
// @param moving bool
// @param hands int = 0
// @group sources
// @param a vec4 = [0, 0, 0, 0]
// @param a_on bool
// @param a_more vec4 = [0, 0, 0, 0]
// @param a_turn int = 0
// @param a_pin bool
// @param a_from vec2 = [0, 0]
// @param b vec4 = [0, 0, 0, 0]
// @param b_on bool
// @param b_more vec4 = [0, 0, 0, 0]
// @param b_turn int = 0
// @param b_pin bool
// @param b_from vec2 = [0, 0]
// @group lesson
// @param p vec3 = [0, 0, 0]
// @param q vec3 = [0, 0, 0]
// @param still bool
// @param probe vec2 = [0, 0]
// @param grain_on bool
// @param grain vec2 = [0, 0]
// @param zero_on bool
// @param zero vec2 = [0, 0]
// @param way_on bool
// @param way vec4 = [0, 0, 0, 0]
// @param one_on bool
// @param one_cut bool
// @param one vec4 = [0, 0, 0, 0]
// @param two_on bool
// @param two_cut bool
// @param two vec4 = [0, 0, 0, 0]
// @param sum_on bool
// @param sum_cut bool
// @param sum vec4 = [0, 0, 0, 0]
// @group words
// @param say vec4 = [0, 0, 0, 0]
// @param guess vec4 = [0, 0, 0, 0]
// @param o1 vec4 = [0, 0, 0, 0]
// @param o2 vec4 = [0, 0, 0, 0]
// @param o3 vec4 = [0, 0, 0, 0]
// @param pick vec4 = [0, 0, 0, 0]
// @param cursors vec4 = [0, 0, 0, 0]
// @param beside vec4 = [0, 0, 0, 0]
// @group limits
// @param stale float = 0.2 0.05..2 -- seconds without a packet until no hand counts any more
// @param hold float = 0.4 0.05..2 -- seconds without a packet until the wall is black
// @param max_lag float = 0.25 0.05..2 -- a packet that came this much later than the quickest one does not count
// @param max_hz float = 200 1..10000 -- more packets than this in a second of the show clock: the clock stands
const VERSION = 2;
const COUNT = 16777216;
const MARK = 16777215.0;
const BURST = 100.0;            // a busy computer reads the packets long after the time that its picture stands for
const CLOCKS = 0.02;            // the show clock may run this much faster than the clock of the Studio. Penumbra follows displays within 1 % of 60 Hz
const LONGEST = 0.05;           // the lights never move on by more than this in one picture

fn old(i: i32) -> vec4f { return textureLoad(in0, vec2i(i, 0), 0); }

// How far a is after b in a count that starts again at 0; more than half of it: a is before b
fn ahead(a: i32, b: i32) -> i32 { return (a - b + 2 * COUNT) % COUNT; }
fn later(a: i32, b: i32) -> bool { return ahead(a, b) > 0 && ahead(a, b) < COUNT / 2; }

fn whole(n: u32, x: i32) -> u32 { return n * 31u + bitcast<u32>(x); }
fn one_(n: u32, x: f32) -> u32 { return n * 31u + bitcast<u32>(i32(round(x * 4096.0))); }
fn two_(n: u32, v: vec2f) -> u32 { return one_(one_(n, v.x), v.y); }
fn four(n: u32, v: vec4f) -> u32 { return two_(two_(n, v.xy), v.zw); }

// `check` of livewall/studio/penumbra.py: the fields in its order
fn total() -> i32 {
    var n = one_(0u, f32(params.proto));
    n = whole(whole(whole(whole(n, params.session), params.seq), params.t_ms), params.epoch);
    n = four(n, vec4f(f32(params.ended), f32(params.dark), f32(params.paused), f32(params.sample)));
    n = four(n, vec4f(f32(params.calm), params.bright, f32(params.state), f32(params.page)));
    n = two_(one_(n, params.state_s), vec2f(f32(params.moving), f32(params.hands)));
    n = four(two_(n, vec2f(f32(params.a_on), f32(params.a_pin))), params.a);
    n = two_(four(n, vec4f(params.a_more.xyz, f32(params.a_turn))), params.a_from);
    n = four(two_(n, vec2f(f32(params.b_on), f32(params.b_pin))), params.b);
    n = two_(four(n, vec4f(params.b_more.xyz, f32(params.b_turn))), params.b_from);
    n = two_(four(n, vec4f(params.p.xy, params.q.xy)), vec2f(params.p.z, params.q.z));
    n = two_(one_(n, f32(params.still)), params.probe);
    n = two_(one_(n, f32(params.grain_on)), params.grain);
    n = two_(one_(n, f32(params.zero_on)), params.zero);
    n = four(one_(n, f32(params.way_on)), params.way);
    n = four(one_(n, f32(params.one_on)), params.one);
    n = four(one_(n, f32(params.two_on)), params.two);
    n = four(one_(n, f32(params.sum_on)), params.sum);
    n = one_(two_(n, vec2f(f32(params.one_cut), f32(params.two_cut))), f32(params.sum_cut));
    n = four(four(n, params.say), params.guess);
    n = four(four(four(n, params.o1.zwxy), params.o2.zwxy), params.o3.zwxy);
    n = four(four(four(n, params.pick), params.cursors), params.beside.zxyw);
    return i32(n >> 8u);
}

// Nothing that the Studio could say is outside of these limits (livewall/studio/penumbra.py, FIELDS)
fn possible() -> bool {
    let places = max(max(abs(params.a), abs(params.b)), max(vec4f(abs(params.p.xy), abs(params.q.xy)), abs(vec4f(params.probe, params.grain))));
    let lines = max(max(max(abs(params.way), abs(params.one)), max(abs(params.two), abs(params.sum))), abs(vec4f(params.zero, params.beside.xy)));
    let strong = max(vec4f(params.a_more.x, params.b_more.x, params.p.z, params.q.z), vec4f(0.0));
    return all(places.xy <= vec2f(3.0)) && all(places.zw <= vec2f(32.0)) && all(lines <= vec4f(3.0)) && all(strong <= vec4f(8.0))
        && all(abs(vec4f(params.a_more.yz, params.b_more.yz)) <= vec4f(600.0)) && params.bright >= 0.0 && params.bright <= 2.0
        && params.state >= 0 && params.state <= 2 && params.page >= 0 && params.page <= 7 && params.hands >= 0 && params.hands <= 2;
}

// One result and no `return` inside the switch: a compiler of Direct3D refuses that (Penumbra's shaders.md).
fn told(i: i32, moving: bool) -> vec4f {
    var r = vec4f(0.0);
    switch i {
        case 3: { r = vec4f(1.0, f32(params.dark), f32(params.paused), f32(params.state)); }
        case 7: { r = params.a; }
        case 8: { r = vec4f(f32(params.a_on), params.a_more.xyz); }
        case 9: { r = params.b; }
        case 10: { r = vec4f(f32(params.b_on), params.b_more.xyz); }
        case 11: { r = vec4f(f32(params.a_turn), f32(params.b_turn), f32(params.a_pin), f32(params.b_pin)); }
        case 12: { r = vec4f(params.a_from, params.b_from); }
        case 13: { r = vec4f(params.p, f32(params.grain_on)); }
        case 14: { r = vec4f(params.q, f32(params.still)); }
        case 15: { r = vec4f(params.probe, params.grain); }
        case 16: { r = params.way; }
        case 17: { r = params.one; }
        case 18: { r = params.two; }
        case 19: { r = params.sum; }
        case 20: { r = vec4f(f32(params.way_on), f32(params.one_on + params.one_cut), f32(params.two_on + params.two_cut), f32(params.sum_on + params.sum_cut)); }
        case 21: { r = params.say; }
        case 22: { r = params.guess; }
        case 23: { r = params.o1; }
        case 24: { r = params.o2; }
        case 25: { r = params.o3; }
        case 26: { r = params.pick; }
        case 27: { r = params.cursors; }
        case 28: { r = vec4f(params.zero, f32(params.zero_on), f32(params.moving)); }
        case 29: { r = params.beside; }
        default: {}
    }
    return select(r, old(i), i >= 7 && i <= 12 && !moving);          // when the lights stand, their sources stand too
}

@fragment
fn main(v: PnVertex) -> @location(0) vec4f {
    let now = pn_time.seconds;
    let i = i32(v.pos.x);
    var who = old(0);
    var past = old(1);
    var next = old(2);
    let before = old(3);
    let known = who.w == MARK;
    if (!known) {
        who = vec4f(0.0, 0.0, 0.0, MARK);
        past = vec4f(0.0, 0.0, 0.0, now);
        next = vec4f(f32(params.session), f32(params.seq), 0.0, 0.0);
    }
    let frame = max(now - past.w, 0.0);
    let age = now - who.z;
    let quiet = !known || before.x != 1.0;       // nobody was sending in the last picture, however long ago that was
    let same = next.z != 0.0 && params.session == i32(who.x);
    let newer = same && later(params.seq, i32(who.y));
    let skipped = same && f32(ahead(params.seq, i32(who.y))) > BURST + params.max_hz * frame && newer;
    let follows = !same && params.session == i32(next.x) && later(params.seq, i32(next.y));
    let took = ahead(params.t_ms, i32(past.y));
    let lag = select(max(past.z + age * (1.0 - CLOCKS) - f32(took) / 1000.0, 0.0), 0.0, !same || quiet);
    let in_time = took < COUNT / 2 && lag <= params.max_lag + 2.0 * frame;          // a slow picture reads all of them late
    let counts = known && params.proto == VERSION && params.check == total() && possible()
        && ((newer && in_time) || (follows && (quiet || later(params.session, i32(who.x)))));
    if (!same || quiet) {
        next = vec4f(f32(params.session), f32(params.seq), next.z, 0.0);
    }
    let begins = counts && (!same || params.epoch != i32(past.x));
    if (counts) {
        who = vec4f(f32(params.session), f32(params.seq), now, MARK);
        past = vec4f(f32(params.epoch), f32(params.t_ms), lag, 0.0);
        next.z = select(1.0, 2.0, params.ended != 0u);
    }
    past.w = now;
    let gone = next.z != 1.0 || (counts && skipped) || (!counts && (age > params.hold || age < 0.0));
    let moving = params.moving != 0u;
    var out = old(i);
    if (!known) { out = vec4f(0.0); }
    if (counts) { out = told(i, moving); }
    let stale = !counts && age > params.stale;
    if (stale && (i == 8 || i == 10)) { out.x = 0.0; out.w += frame; }     // as if its hand was lost: it fades
    if (stale && i == 26) { out.w = 0.0; }
    // the state that holds in this picture: of the packet that came, or of the last one that counted
    var act = before;
    if (counts) { act = told(3, moving); }
    if (gone) { act = vec4f(0.0); }
    let go = select(old(28).w == 1.0, moving, counts);
    next.w = select(0.0, min(frame, LONGEST), act.x == 1.0 && act.z == 0.0 && go);
    if (i == 0) { out = who; }
    if (i == 1) { out = past; }
    if (i == 2) { out = next; }
    if (i == 3) { out = act; }
    if (i == 4) {
        let up = select(old(4).w + frame, 0.0, quiet || !known);
        out = select(vec4f(old(4).xyz, up), vec4f(f32(params.page), params.state_s, params.bright, up), counts);
    }
    if (i == 5) {
        out = select(vec4f(0.0), old(5), known);
        if (counts) { out = vec4f(select(out.xy, who.xy, begins), f32(params.hands), f32(params.sample)); }
    }
    if (i == 6) {
        // the threads follow a hand softly, and fall back when it is gone
        var lean = select(vec2f(0.0), old(6).xy, known);
        let aim = select(vec2f(f32(params.a_on) * params.a_more.x, f32(params.b_on) * params.b_more.x), vec2f(0.0), stale);
        if (act.x == 1.0 && go) { lean += (aim - lean) * (1.0 - exp(-next.w / 0.12)); }
        if (begins) { lean = vec2f(0.0); }
        out = vec4f(lean, frame, f32(params.calm));
    }
    return out;
}
