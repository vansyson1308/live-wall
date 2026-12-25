"""`python -m livewall compare` on small encoded films (livewall/compare): the clock, the window, the sealed clicks, the report.

The film shows an orange ball on a grey wall at places that a formula gives; its own number stands in every frame as bits.
The log is written from the same formula with a known delay and a known error. The operator is a function that clicks
where the formula says the ball is. Nothing of this comes from the code that is tested. All numbers are synthetic."""
import inspect
import json
import os
import shutil
import struct
import sys
import tracemalloc

import cv2
import numpy as np
import pytest

from livewall import app, evidence, poslog
from livewall.__main__ import build_parser, main
from livewall.compare import align, beforehand, clicks, film, selection, window
from livewall.geometry import apply_h, estimate_homography
from livewall.hardware import Refused

SIZE = 640, 360
RECT = [[0, 0], [3, 0], [3, 1.5], [0, 1.5]]
MARKS = [[40, 313], [600, 309], [590, 53], [48, 59]]                         # in the film
H = estimate_homography(np.array(RECT, float), np.array(MARKS, float))       # film <- wall
TICKS = 15360                                                                 # of a second, in what OpenCV writes at 240 fps
START, LAG = 0.2, 0.031       # the film begins 0.2 s after the moment 0; the log has every picture 31 ms late
HEAD = ("frame,picture_time_s,waited_for_picture_ms,status,measured_x_m,measured_y_m,marker_time_s,marker_x_m,marker_y_m,"
        "no_marker_reason,motion_to_photon_ms,motion_to_photon_source,calibration")
MADE = "2026-12-25 10:00"


def ball(t):
    """Held still, let go, there and back with less and less width: nothing in it comes twice."""
    s = np.maximum(np.asarray(t, float) - 0.9, 0)
    swing = np.exp(-0.15 * s) * np.cos(4.4 * s)
    return np.c_[1.5 - 0.9 * swing, 0.45 + 0.35 * swing ** 2]


# ---------------------------------------------------------------- the film
def boxes(b, lo, hi):
    while lo + 8 <= hi:
        n, kind = struct.unpack_from(">I4s", b, lo)
        yield kind, lo, lo + n
        lo += n


def set_times(path, ticks):
    """Frame i of a film that OpenCV wrote stays for ticks[i]. The table of times ("stts") is replaced."""
    b = path.read_bytes().replace(b"edts", b"free")                           # the list of cuts knows the old length

    def edit(lo, hi, names):
        out = b""
        for kind, a, z in boxes(b, lo, hi):
            if kind != names[0]:
                out += b[a:z]
                continue
            body = edit(a + 8, z, names[1:]) if names[1:] else struct.pack(">II", 0, len(ticks)) + b"".join(
                struct.pack(">II", 1, int(t)) for t in ticks)
            out += struct.pack(">I4s", 8 + len(body), kind) + body
        return out
    assert [k for k, *_ in boxes(b, 0, len(b))][-1] == b"moov"                # last: nothing else moves
    path.write_bytes(edit(0, len(b), [b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stts"]))


def add_tag(path, fps):
    """com.android.capture.fps, as Android's camera writes it."""
    def box(kind, body):
        return struct.pack(">I4s", 8 + len(body), kind) + body
    key = b"com.android.capture.fps"
    keys = struct.pack(">II", 0, 1) + struct.pack(">I4s", 8 + len(key), b"mdta") + key
    item = box(struct.pack(">I", 1), box(b"data", struct.pack(">II", 23, 0) + struct.pack(">f", fps)))
    meta = box(b"meta", box(b"hdlr", b"\0" * 25) + box(b"keys", keys) + box(b"ilst", item))
    b = path.read_bytes()
    at = b.rfind(b"moov") - 4
    path.write_bytes(b[:at] + struct.pack(">I", len(b) - at + len(meta)) + b[at + 4:] + meta)


def index_first(path):
    """The same film with its index before the pictures, as many phones and converters write it."""
    b = path.read_bytes()
    top = {k: b[a:z] for k, a, z in boxes(b, 0, len(b))}
    moov = bytearray(top.pop(b"moov"))
    at = moov.find(b"stco") + 8
    for k in range(struct.unpack_from(">I", moov, at)[0]):
        where = at + 4 + 4 * k
        struct.pack_into(">I", moov, where, struct.unpack_from(">I", moov, where)[0] + len(moov))
    ftyp = top.pop(b"ftyp")
    return ftyp + bytes(moov) + b"".join(top.values())


def make_film(path, taken, ticks=None, fps=240):
    """Frames taken at the moments `taken` (s), each stored for ticks[i]."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, SIZE)
    assert out.isOpened()
    for i, p in enumerate(apply_h(H, ball(taken))):
        img = np.full((SIZE[1], SIZE[0], 3), 130, np.uint8)
        for m in MARKS:
            cv2.drawMarker(img, m, (0, 0, 0), cv2.MARKER_CROSS, 9, 2)
        cv2.circle(img, (round(16 * p[0]), round(16 * p[1])), 16 * 8, (0, 120, 255), -1, cv2.LINE_AA, 4)
        for k in range(12):
            img[4:16, 60 + 24 * k:76 + 24 * k] = 255 * (i >> k & 1)
        out.write(img)
    out.release()
    if ticks is not None:
        set_times(path, ticks)
    return path


def number(img):
    return sum(int(img[10, 68 + 24 * k].mean() > 128) << k for k in range(12))


def centre(img):
    y, x = np.nonzero(img[:, :, 2].astype(int) - img[:, :, 0] > 90)
    return np.array([x.mean(), y.mean()])


def uneven(seconds):
    """(s at which frames were taken, how long each is stored): 240 fps, up to a sixth of a frame early or late, 3 % lost."""
    rng = np.random.default_rng(0)
    d = TICKS // 240 + rng.integers(-10, 11, round(240 * seconds))
    keep = np.r_[True, rng.random(len(d) - 2) > 0.03, True]
    at = np.r_[0, np.cumsum(d)[:-1]][keep]
    return at / TICKS, np.diff(np.r_[at, at[-1] + TICKS // 240])


# ---------------------------------------------------------------- the log and the calibration
def make_log(path, off=(0.0, 0.0), begins=-1.0, seconds=6.0, lost=(), late=((0.1, 5),), motion=ball, made=" made " + MADE,
             came=lambda k: True):
    """60 pictures a second, of which those came for which came(their number). The first is there at the moment `begins`, which is 0 on the log's clock, and was taken LAG
    before. off: how far it is wrong, m. lost: [from, to] on the log's clock without a ball. late: (at, n): n rows from then
    on, each with a picture that is 25 ms older than the others' and was there at once. Returns what must be added to a time
    of the film to get the log's."""
    i = np.arange(round(60 * seconds))
    taken, wait = begins - LAG + i / 60, np.full(len(i), 8.3)
    for at, n in late:
        k = int(at * 60)
        wait[k:k + n], taken[k:k + n] = 0.3, taken[k:k + n] - 0.025
    rows, last = [HEAD], -1
    for k, (t, xy) in enumerate(zip(i / 60, motion(taken) + off)):
        if not came(k):
            continue
        wait[k], last = wait[k] + 1000 / 60 * (k - last - 1), k
        there = not any(a <= t < b for a, b in lost)
        rows.append(f"{len(rows) - 1},{t:.4f},{'' if k == 0 else f'{wait[k]:.1f}'}," + (f"ball,{xy[0]:.4f},{xy[1]:.4f}" if there else "no ball,,")
                    + f",,,,the ball has just come,62,given,room.json{made}")
    path.write_text("\n".join(rows) + "\n")
    return START - begins + LAG


def make_room(path, made=MADE):
    from livewall.synth.projcam import ProjectorCameraSim
    sim = ProjectorCameraSim()
    path.write_text(json.dumps({
        "image_size": [sim.cam.width_px, sim.cam.height_px], "webcam": 0, "H_img_from_world": sim.cam.H_img_from_world.tolist(),
        "width_m": 3.0, "height_m": 1.5, "H_cam_from_proj": sim.H_cam_from_proj.tolist(), "marks_m": RECT,
        "marks_px": apply_h(sim.cam.H_img_from_world, RECT).tolist(), "made": made}))
    return path


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    """(film with uneven times and lost frames, the moments at which its frames were taken)."""
    taken, ticks = uneven(4.0)
    return make_film(tmp_path_factory.mktemp("film") / "film.mp4", taken + START, ticks), taken + START


@pytest.fixture
def scene(original, tmp_path):
    shutil.copy(original[0], tmp_path / "film.mp4")
    make_room(tmp_path / "room.json")
    return tmp_path


@pytest.fixture(scope="module")
def sealed_once(original, tmp_path_factory):
    folder = tmp_path_factory.mktemp("clicked")
    shutil.copy(original[0], folder / "film.mp4")
    make_room(folder / "room.json")
    make_log(folder / "roll.csv")
    with pytest.MonkeyPatch.context() as m:
        Operator(m, original[1])
        compare(folder)
    return folder / "film.clicks.json"


@pytest.fixture
def clicked(scene, sealed_once, monkeypatch):
    """A folder in which the clicks are sealed already. No window can be opened."""
    shutil.copy(sealed_once, scene / "film.clicks.json")
    monkeypatch.setattr(app, "gui_problem", lambda *a, **k: "there is no window here")
    return scene


# ---------------------------------------------------------------- the operator
class Operator:
    """Stands in for the window, the mouse and the keyboard. Clicks where the ball is by the formula."""

    def __init__(self, monkeypatch, taken, stop_after=None, wrong=None, unusable=()):
        self.px, self.stop, self.wrong, self.unusable = apply_h(H, ball(taken)), stop_after, dict(wrong or {}), set(unusable)
        self.work, self.keys, self.clicked, self.shown = None, [], 0, None
        self.reasons = ["1"]                                                   # the keys for it, one after another
        made = window.Work

        def work(*a):
            self.work = made(*a)
            return self.work
        monkeypatch.setattr(window, "Work", work)
        monkeypatch.setattr(app, "gui_problem", lambda *a, **k: None)
        for name, f in {"namedWindow": lambda *a: None, "resizeWindow": lambda *a: None, "destroyWindow": lambda *a: None,
                        "imshow": lambda n, img: setattr(self, "shown", img), "getWindowProperty": lambda *a: 1.0,
                        "setWindowProperty": lambda *a: None, "setMouseCallback": lambda n, f: setattr(self, "mouse", f),
                        "waitKeyEx": self._key}.items():
            monkeypatch.setattr(cv2, name, f)

    def press(self, px, button=cv2.EVENT_LBUTTONDOWN):
        self.mouse(button, *(int(round(v)) for v in self.work.view.to_window(px)), 0, None)

    def _key(self, ms):
        self.keys = self.keys or self.next()
        k = self.keys.pop(0)
        return ord(k) if isinstance(k, str) else k

    def next(self):
        w = self.work
        assert self.shown.shape == (720 + window.TEXT_PX, 1280, 3)
        if "Press y" in w.message:
            return ["y"]
        if w.stage == "marks":
            w.points.clear()                                                   # of a set that was refused
            for m in self.wrong.pop(w.end, MARKS):
                self.press(m)
        elif w.stage == "visible" and not w.state.visible:
            return ["v", *"w" * 40, "v"]
        elif w.stage == "ball" and not w.complete:
            if self.clicked == self.stop:
                return ["q"]
            self.clicked += 1
            if w.i in self.unusable:
                self.reasons.append(self.reasons.pop(0))
                return ["x", self.reasons[-1]]
            self.press(self.px[w.i])
        return ["\r"]


def compare(folder, *more, log="roll.csv", code=0):
    with pytest.raises(SystemExit) as e:
        main(["compare", "--video", str(folder / "film.mp4"), "--log", str(folder / log), "--calib", str(folder / "room.json"), *more])
    assert e.value.code == code
    out = folder / f"film.{log.removesuffix('.csv')}.compare.json"
    return json.loads(out.read_text()) if out.exists() else None


# ---------------------------------------------------------------- the clock and the pictures
def test_the_times_of_the_file_count_and_not_the_number_of_the_frame(original):
    path, taken = original
    f = film.scan(path)
    assert f.size == SIZE and len(f.t) == len(taken) and f.clock["source"] == "file" and f.clock["dropped_frames"] > 10
    assert np.abs(f.t - (taken - taken[0])).max() < 0.0015
    assert np.abs(np.arange(len(taken)) / f.clock["capture_fps"] - (taken - taken[0])).max() > 0.08     # what number / rate would say


def test_any_picture_again_by_its_time(original):
    path, taken = original
    r, px = film.Reader(film.scan(path)), apply_h(H, ball(taken))
    order = [0, 5, 4, 3, 700, 701, 699, 690, 12, len(taken) - 1, 400, 401, 380, 0]
    for i in order + np.random.default_rng(0).integers(0, len(taken), 12).tolist():
        img = r.picture(i)
        assert number(img) == i and np.linalg.norm(centre(img) - px[i]) < 1 and len(r._kept) <= film.CACHE
    r.close()


def test_a_long_film_does_not_grow_in_memory(tmp_path):
    def peak(n):
        path = make_film(tmp_path / f"{n}.mp4", np.zeros(n))
        tracemalloc.start()
        film.scan(path)
        most = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return most
    assert peak(1500) - peak(200) < SIZE[0] * SIZE[1] * 3                        # less than one more picture for 1300 more frames


@pytest.mark.parametrize("tag, given, source", [(240.0, None, "tag"), (None, 240.0, "argument"), (240.0, 240.0, "tag")])
def test_a_slowed_down_film_needs_its_rate(tmp_path, tag, given, source):
    path = make_film(tmp_path / "slow.mp4", np.arange(240) / 240, fps=30)
    with pytest.raises(Refused, match=r"does not say how fast it was filmed.*--capture-fps 240"):
        film.scan(path)
    if tag:
        add_tag(path, tag)
    f = film.scan(path, given)
    assert np.allclose(f.t, np.arange(240) / 240, atol=1e-6) and f.clock["source"] == source and f.clock["slowed_by"] == pytest.approx(8)


def test_clocks_that_contradict_themselves_are_refused(tmp_path):
    path = make_film(tmp_path / "a.mp4", np.arange(240) / 240)
    with pytest.raises(Refused, match="another rate than the one given"):
        film.scan(path, 120)
    slow = make_film(tmp_path / "b.mp4", np.arange(240) / 240, fps=30)
    with pytest.raises(Refused, match="less than 100 pictures per second"):
        film.scan(slow, 60)
    add_tag(slow, 240.0)
    with pytest.raises(Refused, match="not the one that the phone wrote"):
        film.scan(slow, 120)


@pytest.mark.parametrize("slow", [40, 250])
def test_a_film_with_two_speeds_is_refused(tmp_path, slow):
    """A slow-motion export: the ends at normal speed, the middle eight times slower. With a short middle most of the
    file looks like real time, and the slow part like a row of lost frames."""
    ticks = np.full(400, TICKS // 240)
    ticks[100:100 + slow] *= 8
    path = make_film(tmp_path / "mixed.mp4", np.arange(400) / 240, ticks)
    for given in (None, 240):
        with pytest.raises(Refused, match="no usable clock"):
            film.scan(path, given)


def test_damaged_films_are_refused(original, tmp_path):
    whole = original[0].read_bytes()
    for name, data in (("cut.mp4", whole[:len(whole) // 2]), ("junk.mp4", b"not a film" * 99), ("empty.mp4", b"")):
        (tmp_path / name).write_bytes(data)
        with pytest.raises(ValueError, match=f"cannot read {name}"):
            film.scan(tmp_path / name)
    with pytest.raises(ValueError, match="there is no file"):
        film.scan(tmp_path / "none.mp4")
    half, first = tmp_path / "half.mp4", index_first(original[0])
    half.write_bytes(first)
    assert len(film.scan(half).t) == len(original[1])
    half.write_bytes(first[:len(first) // 2])
    with pytest.raises(Refused, match=r"promises \d+ frames and only \d+ can be read"):
        film.scan(half)


# ---------------------------------------------------------------- from the first click to the report
def test_a_known_error_of_3_cm_and_a_known_shift_come_out(scene, original, monkeypatch, capsys):
    shift = make_log(scene / "roll.csv", (0.030, 0), late=((0.1, 5), (2.0, 3)))
    op = Operator(monkeypatch, original[1])
    r = compare(scene)
    s, fit = r["score"], r["offset"]
    assert r["result"] == "measured" and fit["seconds"] == pytest.approx(shift, abs=0.0015)
    assert s["median"] == {"infinite": False, "cm": pytest.approx(3.0, abs=0.15)} and s["within_limit"] is False
    assert fit["constant_part_cm"] == pytest.approx([3.0, 0.0], abs=0.15) and fit["spread_cm"] < 0.3
    assert s["clicks"] == 200 == s["used"] + s["beside_a_late_row"] and s["beside_a_late_row"] >= 2 and s["missed"] == 0
    assert sum(c["state"] == "late row" for c in r["clicks_audit"]) == s["beside_a_late_row"] and r["late_rows"]["late"] == 9
    out = capsys.readouterr().out
    assert "WARNING: UNVERIFIED: roll.csv has no manifest" in out and "over the limit" in out and "not a sign-off" in out
    assert op.clicked == 200 and not (scene / "film.clicks.unfinished.json").exists()


def test_with_sealed_clicks_no_window_opens_and_the_report_is_the_same_every_time(clicked, capsys):
    """And a log without an error: the control for the 3 cm above."""
    shift = make_log(clicked / "roll.csv")
    r = compare(clicked)
    assert r["score"]["median"]["cm"] < 0.4 and r["score"]["within_limit"] and "within the limit" in capsys.readouterr().out
    assert r["offset"]["seconds"] == pytest.approx(shift, abs=0.0015)
    first = (clicked / "film.roll.compare.json").read_bytes()
    compare(clicked, code=2)                                                     # never over a report
    assert "is there already" in capsys.readouterr().err and (clicked / "film.roll.compare.json").read_bytes() == first
    (clicked / "film.roll.compare.json").unlink()
    compare(clicked)
    assert (clicked / "film.roll.compare.json").read_bytes() == first


def test_a_delay_that_is_always_the_same_is_not_in_the_distance_and_the_report_says_so(clicked, capsys):
    """A tracker that shows where the ball was 80 ms ago. Film and log have no common clock, so nobody can see it here."""
    shift = make_log(clicked / "roll.csv", (0.005, 0), motion=lambda t: ball(t - 0.08))
    r = compare(clicked)
    assert r["score"]["median"]["cm"] < 0.8 and r["offset"]["seconds"] == pytest.approx(shift + 0.08, abs=0.0015)
    assert "the tracker" in clicks.__doc__ + align.__doc__ and "80 ms" in align.__doc__
    out = capsys.readouterr().out.splitlines()
    for text in (r["offset"]["delay"], *out[-4:-3]):
        assert "a constant delay of the whole chain" in text and "NOT in the distance" in text
        assert "g2g measures camera and projector without the tracker; only the green ring in the film shows the tracker's delay" in text
    assert "a constant delay not counted; limit 2 cm: within the limit" in out[-2]


def test_a_film_that_is_clicked_again_after_a_result_says_so(clicked, original, monkeypatch, capsys):
    """The ball is lost in the last part of the film. The second time only the part before it is marked as visible."""
    make_log(clicked / "roll.csv", (0.005, 0), lost=[(2.6, 6)])
    first = compare(clicked)
    whole, said = (clicked / "film.roll.compare.json").read_bytes(), capsys.readouterr().out
    assert first["score"]["median"]["infinite"] and first["clicked"]["earlier"] == [] and "again after" not in said
    last = len(original[1]) - 1
    assert first["clicked"]["visible_parts"] == [[0, last]] and f"visible in 100 % of the film, frames 0 to {last}\n" in said
    assert first["clicked"]["sealed_utc"] in said
    op = Operator(monkeypatch, original[1])
    step = op.next
    op.next = lambda: ["v", *"w" * 6, "v"] if op.work.stage == "visible" and not op.work.state.visible else step()
    more = "--clicks", str(clicked / "good.json"), "--out", str(clicked / "good.compare.json")
    compare(clicked, *more)
    said, second = capsys.readouterr().out, json.loads((clicked / "good.compare.json").read_text())
    assert second["score"]["within_limit"] and second["clicked"]["visible_share_of_the_film"] == pytest.approx(361 / (last + 1))
    assert [(f["name"], f["sha256"]) for f in second["clicked"]["earlier"]] == [
        (n, evidence.sha256_of(clicked / n)) for n in ("film.clicks.json", "film.roll.compare.json")]
    assert "WARNING: clicked again after earlier clicks or results: film.clicks.json, film.roll.compare.json" in said
    assert "visible in 39 % of the film, frames 0 to 360" in said
    again = (clicked / "good.compare.json").read_bytes()
    for name in ("good.compare.json", "film.roll.compare.json"):               # what lies there now changes neither report
        (clicked / name).unlink()
    compare(clicked, *more)
    compare(clicked)
    assert (clicked / "good.compare.json").read_bytes() == again and (clicked / "film.roll.compare.json").read_bytes() == whole
    compare(clicked, "--clicks", str(clicked / "more.txt"), code=2)
    assert "must end in .json" in capsys.readouterr().err


def test_an_app_that_was_started_during_the_film_costs_the_clicks_before_it(clicked):
    """Then the log's clock is behind the film's: a negative offset."""
    shift = make_log(clicked / "roll.csv", begins=0.7)
    r = compare(clicked)
    assert shift < -0.4 and r["offset"]["seconds"] == pytest.approx(shift, abs=0.0015)
    assert r["score"]["missed_share"] == pytest.approx(0.5 / 4, abs=0.03) and set(r["score"]["why_missed"]) == {"outside the log"}


def test_an_error_of_2_cm_is_neither_within_nor_over_the_limit(clicked, monkeypatch, capsys):
    """The first report gives the range of the median; then the limit is put into that range."""
    make_log(clicked / "roll.csv", (0.02, 0))
    s = compare(clicked)["score"]
    low, high = (v["cm"] for v in s["median_range"])
    assert low < high and low <= s["median"]["cm"] <= high < low + 0.4
    (clicked / "film.roll.compare.json").unlink()
    monkeypatch.setattr(align, "LIMIT_M", (low + high) / 200)
    capsys.readouterr()
    assert compare(clicked)["score"]["within_limit"] is None and "at the limit: within what the clocks can do" in capsys.readouterr().out


WATCH: dict = {}


def _audit(event, args):
    if event == "open" and WATCH and str(args[0]) == WATCH["log"]:
        WATCH["seen"].append(os.path.exists(WATCH["sealed"]))
        if not WATCH["seen"][-1]:
            raise PermissionError("the log was opened before the clicks were sealed")


def test_nobody_reads_the_log_before_the_clicks_are_sealed(scene, original, monkeypatch):
    """Every open of the log is refused as long as the sealed file is not there. And another log changes neither the frames
    nor anything else in the sealed file."""
    make_log(scene / "roll.csv", (0.01, 0))
    sys.addaudithook(_audit)
    WATCH.update(log=str(scene / "roll.csv"), sealed=str(scene / "film.clicks.json"), seen=[])
    try:
        with pytest.raises(ValueError, match="before the clicks were sealed"):
            poslog.read_log(scene / "roll.csv")
        WATCH["seen"].clear()
        with monkeypatch.context() as m:
            Operator(m, original[1])
            assert compare(scene)["result"] == "measured"
        assert WATCH["seen"] and all(WATCH["seen"])
    finally:
        WATCH.clear()
    sealed = json.loads((scene / "film.clicks.json").read_text())
    (scene / "film.clicks.json").unlink()
    (scene / "film.roll.compare.json").unlink()
    (scene / "roll.csv").write_text("no log at all")
    Operator(monkeypatch, original[1])
    compare(scene, code=2)                                                        # sealed first, then the log is found unusable
    again = json.loads((scene / "film.clicks.json").read_text())
    for d in (sealed, again):
        del d["sealed_utc"], d["sha256"]
    assert again == sealed and len(again["selection"]["list"]) == 200


def test_the_annotation_is_not_told_where_the_log_is():
    assert "log" not in " ".join(inspect.signature(window.annotate).parameters)
    for part in (window, clicks, film, selection):
        assert not {"read_log", "poslog", "report", "align", "rows"} & set(vars(part))


def test_work_that_was_stopped_goes_on_and_only_with_the_same_film_and_calibration(scene, original, monkeypatch, capsys):
    make_log(scene / "roll.csv")
    part = scene / "film.clicks.unfinished.json"
    for stop, done in ((1, 1), (60, 61)):
        with monkeypatch.context() as m:
            op = Operator(m, original[1], stop)
            assert compare(scene, code=1) is None
            frames = op.work.frames()
            assert "the same command goes on" in capsys.readouterr().err
            assert len(clicks.state(json.loads(part.read_text())["events"]).clicks) == done
            assert not (scene / "film.clicks.json").exists() and not list(scene.glob("*.compare.json"))
    kept, room, whole = part.read_text(), (scene / "room.json").read_bytes(), original[0].read_bytes()
    op = Operator(monkeypatch, original[1])
    for name, file, other in (("another calibration", "room.json", room + b" "), ("another film", "film.mp4", whole + b"\0" * 9)):
        (scene / file).write_bytes(other)
        compare(scene, code=1)
        assert f"was begun with {name}" in capsys.readouterr().err and part.read_text() == kept
        (scene / file).write_bytes(room if file == "room.json" else whole)
    r = compare(scene)
    assert op.clicked == 200 - 61 and op.work.frames() == frames and not part.exists() and r["score"]["median"]["cm"] < 0.4


def test_an_unfinished_file_of_another_rule_or_a_damaged_one_is_refused(scene, original, monkeypatch, capsys):
    make_log(scene / "roll.csv")
    part = scene / "film.clicks.unfinished.json"
    with monkeypatch.context() as m:
        Operator(m, original[1], 1)
        compare(scene, code=1)
    good = json.loads(part.read_text())
    Operator(monkeypatch, original[1])
    for change, code, why in ((lambda d: d["head"].update(rule="every 7th"), 1, "another version of this program"),
                              (lambda d: d["head"]["clock"].update(capture_fps=120), 1, "another clock"),
                              (lambda d: d.update(version=0), 2, "an older version of this program"), (lambda d: d["events"].append({}), 2, "is damaged"),
                              (lambda d: d.pop("events"), 2, "is damaged")):
        d = json.loads(json.dumps(good))
        change(d)
        part.write_text(json.dumps(d))
        capsys.readouterr()
        compare(scene, code=code)
        assert why in capsys.readouterr().err
    part.write_text(json.dumps(good)[:99])
    compare(scene, code=2)
    assert "cannot read" in capsys.readouterr().err


def test_frames_that_cannot_be_used_are_replaced_and_listed(scene, original, monkeypatch, capsys):
    make_log(scene / "roll.csv")
    first, reserve = selection.choose([[0, len(original[1]) - 1]])
    op = Operator(monkeypatch, original[1], unusable=[first[7], first[100], reserve[0]])
    op.reasons = ["1", 0x1E3, "K"]                      # also of a Vietnamese keyboard, and a letter for every keyboard
    r = compare(scene)
    assert [(u["frame"], selection.WHY.index(u["why"])) for u in r["unusable_frames"]] == [
        (first[7], 0), (first[100], 1), (reserve[0], 0)]                       # asked for in the order of the film
    assert [c["frame"] for c in r["clicks_audit"]] == sorted({*first, reserve[1], reserve[2]} - {first[7], first[100]})
    assert "3 frames replaced" in capsys.readouterr().out


def test_only_a_key_that_is_a_reason_throws_a_frame_out(scene, original, monkeypatch):
    """After x, whoever sees that the ball can be clicked presses any other key, perhaps one that worked a moment ago:
    an arrow (X11 names; also Insert, Print), a frame back or on, also with Caps Lock."""
    make_log(scene / "roll.csv")
    first, _ = selection.choose([[0, len(original[1]) - 1]])
    op = Operator(monkeypatch, original[1], unusable=[first[7]])
    others = [0xFF51, 0xFF52, 0xFF53, 0xFF54, 0xFF63, 0xFF61, *"QRSTasdwbnuvyBN", " ", "\r", 0xFFE5]
    op.reasons = [*others, "m"]
    r = compare(scene)
    assert [(u["frame"], selection.WHY.index(u["why"])) for u in r["unusable_frames"]] == [(first[7], 3)]
    assert op.reasons == [*others, "m"]                                        # each was pressed, and "m" ended it


def test_marks_that_are_wrong_are_not_taken(scene, original, monkeypatch):
    """First in a wrong order: said, and clicked again. Then the phone seems to have moved: both sets again."""
    make_log(scene / "roll.csv")
    said, draw = [], window.Work.draw
    monkeypatch.setattr(window.Work, "draw", lambda w: (said.append(w.message), draw(w))[1])
    Operator(monkeypatch, original[1], wrong={"first": MARKS[1:] + MARKS[:1], "last": [[x + 5, y] for x, y in MARKS]})
    assert compare(scene)["result"] == "measured"
    said = [s for s in dict.fromkeys(said) if s and "Press y" not in s]
    assert len(said) == 2 and "another order" in said[0] and "the phone has moved" in said[1]
    assert json.loads((scene / "film.clicks.json").read_text())["film_to_wall"]["marks_moved_cm"] < 0.5


AGAIN, BETTER, USABLE = "record again now: ", "better once more: ", "usable as far as its times go: "
BUSY = "this computer was too busy (close other programs): up to "
LIGHT = "the camera left out pictures (more light, 1280x720 or less): up to "


def _both(folder, name, code, **log):
    """What the app says about this log, and what compare says after the clicks."""
    make_log(folder / name, **log)
    said = beforehand.line(folder / name)
    assert said.startswith("for compare: ") and "\n" not in said
    return said.removeprefix("for compare: "), compare(folder, log=name, code=code)


def test_what_the_app_says_at_its_end_is_what_compare_says_after_the_clicks(clicked):
    """Four logs: without a busy second, busy the whole time, without a ball, and in order."""
    said, r = _both(clicked, "no.csv", 1, late=())
    assert "the smallest wait for a picture is 8.3 ms" in said and said == f"{AGAIN}this log will be refused: {r['reason']}"
    said, r = _both(clicked, "always.csv", 1, late=((0.1, 340),))
    assert "the smallest wait for a picture is 0.3 ms" in r["reason"] and said.startswith(
        AGAIN + "this computer was too busy the whole time") and "busy once" not in said
    said, r = _both(clicked, "empty.csv", 1, lost=[(-2, 1000)])
    assert r["result"] == "refused" and said == AGAIN + "this log will be refused: the ball was never measured in it"
    said, r = _both(clicked, "good.csv", 0)
    assert r["result"] == "measured" and said.startswith(USABLE + "at most 3 % of the clicks lost in any 4 s")


@pytest.mark.parametrize("words, when, lost, code, log", [
    # a minute in good order, and the filmed motion on a busy computer: 8 % of the whole log
    (AGAIN + BUSY + "97 % of the clicks in 4 s would be left out", (4, 0), "late", 1,
     dict(begins=-40.0, seconds=45, late=[(41, 230)])),
    # the other way round: waved for 8 s on a busy computer, every other row late, and filmed after that
    (AGAIN + BUSY + "100 % of the clicks in 4 s would be left out", (15, 6), "", 0,
     dict(begins=-10.0, seconds=15, late=[(1 + k / 30 + 0.001, 1) for k in range(240)])),
    # the busy second with the ball in the hand, before the film
    (BETTER + BUSY + "26 % of the clicks in 4 s would be left out", (9, 6), "", 0,
     dict(begins=-4.0, seconds=9, late=[(1, 60)])),
    # every third row late, all through the film
    (AGAIN + BUSY + "67 % of the clicks in 4 s would be left out", (6, 0), "late", 1,
     dict(late=[(k / 20 + 0.001, 1) for k in range(120)])),
    # 45 a second: every fourth picture is left out. And 30 a second from the middle of the film on
    (AGAIN + LIGHT + "50 % of the clicks in 4 s would count as infinitely far", (5, 0), "gaps", 0,
     dict(came=lambda k: k < 60 or k % 4 != 3, late=((0.1, 5),), lost=[(0, 0.5)])),
    (AGAIN + LIGHT + "95 % of the clicks in 4 s would count as infinitely far", (4, 0), "gaps", 1,
     dict(came=lambda k: k < 132 or k % 2 == 0, lost=[(0, 0.5)])),
    # the camera sends nothing for 1 s and for 2.3 s, and after that the tracker does not find the ball at once
    (BETTER + LIGHT + "26 % of the clicks in 4 s would count as infinitely far", (4, 2), "", 0,
     dict(came=lambda k: not 150 <= k < 210, lost=[(0, 0.5), (3.4, 3.6)])),
    (AGAIN + LIGHT + "58 % of the clicks in 4 s would count as infinitely far", (4, 1), "gaps", 1,
     dict(came=lambda k: not 150 <= k < 288, lost=[(4.7, 4.9)])),
    # 50 a second: compare measures it, and the median is worse
    (BETTER + LIGHT + "34 % of the clicks in 4 s would count as infinitely far", (6, 0), "", 0,
     dict(came=lambda k: k % 6 != 5, lost=[(0, 0.5)]))])
def test_a_bad_time_is_named_and_what_compare_makes_of_it_if_it_was_filmed(clicked, words, when, lost, code, log):
    """The operator knows when the film ran, the app does not. The first row has no wait, so it is late in every log: that is
    why a bad time in the first seconds begins with it."""
    said, r = _both(clicked, "g.csv", code, **log)
    assert said == (f"{words}, between {when[0]} and {when[1]} s before the app ended. If you did not film then, its times are good")
    assert len(said) < 240                                                       # two rows of a terminal
    late, missed = r["score"]["beside_a_late_row"], r["score"]["missed"]
    assert (late > 100) == (lost == "late") and (missed >= 100) == (lost == "gaps")
    if not lost:
        assert r["result"] == "measured" and not r["score"]["median"]["infinite"] and late == 0
    else:
        assert r["result"] == "refused" or r["score"]["median"]["infinite"]


def test_a_ball_that_was_lost_makes_the_median_infinite_and_the_json_still_works(clicked, capsys):
    make_log(clicked / "roll.csv", (0.005, 0), lost=[(2.6, 6)])
    make_log(clicked / "less.csv", (0.005, 0), lost=[(4.0, 6)])
    s = compare(clicked)["score"]
    assert s["missed_share"] > 0.5 and s["median"] == {"infinite": True, "cm": None} and s["within_limit"] is False
    assert s["diagnostic_median_of_the_measured_ones_cm"] == pytest.approx(0.5, abs=0.2)
    text = (clicked / "film.roll.compare.json").read_text()
    assert "NaN" not in text and "Infinity" not in text
    assert "median distance infinite" in (out := capsys.readouterr().out) and "diagnostic only" in out and "over the limit" in out
    less = compare(clicked, log="less.csv")["score"]
    assert 0.2 < less["missed_share"] < 0.5 and less["why_missed"] == {"no measured position": less["missed"]}
    assert less["median"]["cm"] > less["diagnostic_median_of_the_measured_ones_cm"]


def test_exactly_half_of_the_clicks_without_a_position_make_the_median_infinite(clicked):
    """Of 200, the two in the middle are then the last measured one and an infinite one. One click more is a number."""
    make_log(clicked / "roll.csv", (0.005, 0))
    rows = sorted(c["log_rows"][1] for c in compare(clicked)["clicks_audit"])          # the row after each click
    for first, missed in (100, 100), (101, 99):
        make_log(clicked / "half.csv", (0.005, 0), lost=[(rows[first] / 60 - 0.001, 99)])
        s = compare(clicked, log="half.csv")["score"]
        assert s["missed"] == missed and s["median"]["infinite"] == (missed == 100)
        assert s["within_limit"] == (missed == 99) and s["diagnostic_median_of_the_measured_ones_cm"] < 0.6
        (clicked / "film.half.compare.json").unlink()


def test_a_ball_that_is_lost_in_two_rows_of_five_gives_an_infinite_median_and_no_excuse(clicked, capsys):
    make_log(clicked / "roll.csv", (0.005, 0), lost=[(k / 12 + 0.01, k / 12 + 0.04) for k in range(72)])
    s = compare(clicked)["score"]
    assert s["median"]["infinite"] and s["within_limit"] is False and 0.5 < s["missed_share"] < 0.7
    out = capsys.readouterr().out
    assert "median distance infinite (whatever the clocks can do)" in out and "REFUSED" not in out and "Is it the log" not in out


def test_a_refused_film_also_says_how_often_the_ball_was_lost(clicked, capsys):
    make_log(clicked / "roll.csv", (0.12, 0), lost=[(2.0, 2.8)])
    r = compare(clicked, code=1)
    assert "the whole log is moved" in r["reason"] and r["offset"]["constant_part_cm"] == pytest.approx([12, 0], abs=0.2)
    assert 0.15 < r["score"]["missed_share"] < 0.25
    assert f"{r['score']['missed']} of them ({100 * r['score']['missed_share']:.1f} %) have no measured position at the offset that " \
        "fits best; no measured position: " in capsys.readouterr().out


def test_a_clock_that_is_a_little_off_is_a_warning(clicked, capsys):
    make_log(clicked / "roll.csv", motion=lambda t: ball(t * 0.998))
    r = compare(clicked)
    assert r["offset"]["log_seconds_per_film_second"] == pytest.approx(1 / 0.998, abs=4e-4) and r["offset"]["unsure_ms"] > 3
    assert "WARNING: the clocks do not run equally fast: a second of the film is 1.002" in capsys.readouterr().out


def test_many_clicks_beside_late_rows_are_a_warning(clicked, capsys):
    make_log(clicked / "roll.csv", late=((0.1, 5), (2.0, 40)))
    s = compare(clicked)["score"]
    assert 20 < s["beside_a_late_row"] < 50 and "WARNING: " + str(s["beside_a_late_row"]) + " of 200 clicks lie" in capsys.readouterr().out


@pytest.mark.parametrize("make, why", [
    (dict(late=()), "not below a quarter of the median"),
    (dict(motion=lambda t: np.c_[0.9 + 0.4 * np.asarray(t), 0.5 + 0 * np.asarray(t)]), "do not fit together"),
    (dict(made=" made 2026-12-24 08:00"), "with a calibration made 2026-12-24 08:00"), (dict(lost=[(0, 9)]), "50 of the 200 clicks")])
def test_logs_that_give_no_number_leave_a_report_with_the_reason(clicked, capsys, make, why):
    make_log(clicked / "roll.csv", **make)
    r = compare(clicked, code=1)
    assert r["result"] == "refused" and why in r["reason"] and "median" not in (r["score"] or {})
    out = capsys.readouterr()
    assert "REFUSED: " in out.out and "RESULT" not in out.out and "refused: no median distance" in out.err


def test_another_camera_number_or_picture_size_is_a_warning_of_its_own(clicked, capsys):
    make_log(clicked / "roll.csv", made=f" made {MADE}; webcam 1 not 0; pictures of 960x540 not 1280x720")
    assert len(compare(clicked)["warnings"]) == 3                                # and the missing manifest
    out = capsys.readouterr().out
    assert "WARNING: room.json made 2026-12-25 10:00, and the log says: webcam 1 not 0. That is right only if it is the same camera " \
        "with a new number" in out
    assert "the log says: pictures of 960x540 not 1280x720. That is right only if both sizes show the same part of the wall" in out


def test_no_warning_is_said_twice(clicked):
    """The app adds the picture size to the notes of a row while it is another one: the log then has two notes with one webcam."""
    make_log(clicked / "roll.csv", made=f" made {MADE}; webcam 1 not 0")
    head, *rest = (clicked / "roll.csv").read_text().splitlines()
    (clicked / "roll.csv").write_text("\n".join([head, *rest[:200], *(r + "; pictures of 960x540 not 1280x720" for r in rest[200:])]) + "\n")
    said = compare(clicked)["warnings"]
    assert len(said) == len(set(said)) == 3 and sum("webcam 1 not 0" in w for w in said) == 1


def test_a_calibration_without_a_date_is_none_of_another_date(scene, original, monkeypatch):
    """hardware.read_room takes it, and the app then writes "at an unknown time"."""
    room = json.loads((scene / "room.json").read_text())
    del room["made"]
    (scene / "room.json").write_text(json.dumps(room))
    make_log(scene / "roll.csv", made=" made at an unknown time")
    Operator(monkeypatch, original[1])
    assert compare(scene)["result"] == "measured"
    make_log(scene / "dated.csv")
    assert "room.json was made at an unknown time" in compare(scene, log="dated.csv", code=1)["reason"]


def test_a_log_with_a_manifest_is_verified_or_refused(clicked, capsys):
    make_log(clicked / "roll.csv")
    make_log(clicked / "other.csv")
    evidence.write_manifest(clicked / "roll.csv", "position_log", session="s1", trial="t1", calibration=clicked / "room.json")
    make_room(clicked / "room2.json", "2026-12-26 09:00")
    evidence.write_manifest(clicked / "other.csv", "position_log", session="s1", trial="t2", calibration=clicked / "room2.json")
    r = compare(clicked)
    assert r["log_belongs_to_calibration"]["state"] == "verified" and r["trial"]["trial"] == "t1"
    assert "UNVERIFIED" not in capsys.readouterr().out
    assert "made with another calibration" in compare(clicked, log="other.csv", code=1)["reason"]


def test_a_sealed_file_cannot_be_changed_or_used_for_something_else(clicked, capsys):
    make_log(clicked / "roll.csv")
    sealed = clicked / "film.clicks.json"
    good = sealed.read_text()

    def again(d):
        d["sha256"] = clicks._hash({k: v for k, v in d.items() if k != "sha256"})

    def one_less(d):
        d["events"].append({"do": "undo"})
        again(d)

    def moved(d):
        d["frames"][3]["px"][0] += 20
        again(d)
    for change, code, why in ((lambda d: d["frames"][3]["px"].__setitem__(0, 1.0), 2, "was changed after it was sealed"),
                              (moved, 2, "contradicts itself"), (one_less, 1, "1 of 200 frames are not clicked"),      # 199 clicks
                              (lambda d: d.update(version=1), 2, "an older version of this program: click the film again"),
                              (lambda d: d.update(version=99), 2, "of version 99")):
        d = json.loads(good)
        change(d)
        sealed.write_text(json.dumps(d))
        capsys.readouterr()
        compare(clicked, code=code)
        assert why in capsys.readouterr().err
    sealed.write_text(good)
    compare(clicked, "--capture-fps", "120", code=1)
    assert "were sealed with" in (said := capsys.readouterr().err) and "the new report will name it" in said
    make_room(clicked / "room.json", "2026-12-26 09:00")
    compare(clicked, code=1)
    assert "made with another calibration (room.json)" in capsys.readouterr().err


def test_what_can_be_checked_is_checked_before_a_window_opens(scene, monkeypatch, capsys):
    for name in ("namedWindow", "imshow", "VideoCapture"):
        monkeypatch.setattr(cv2, name, lambda *a: (_ for _ in ()).throw(AssertionError(name)))
    compare(scene, code=2)
    assert "there is no file" in capsys.readouterr().err
    make_log(scene / "roll.csv")
    (scene / "film.roll.compare.json").write_text("{}")
    compare(scene, code=2)
    assert "is there already" in capsys.readouterr().err
    (scene / "film.roll.compare.json").unlink()
    monkeypatch.setattr(app, "gui_problem", lambda *a, **k: "no display (DISPLAY / WAYLAND_DISPLAY not set)")
    compare(scene, code=2)
    assert "cannot open a window" in capsys.readouterr().err


# ---------------------------------------------------------------- the window
def test_a_click_is_the_same_place_in_the_film_at_every_zoom():
    v, rng = window.View((1920, 1080)), np.random.default_rng(0)
    for _ in range(200):
        at = rng.uniform((0, 0), (1279, 719))
        held, before = v.to_film(at), v.zoom
        assert np.allclose(v.to_window(held), at)
        v.zoom_at(at, rng.choice([1.25, 0.8]))
        corners = v.to_film([[-0.5, -0.5], [1279.5, 719.5]])
        assert 1 <= v.zoom <= window.MAX_ZOOM and (corners[0] > -1).all() and (corners[1] < [1920, 1080]).all()
        if v.zoom > 4 and before > 4 and (corners[0] > 1).all() and (corners[1] < [1918, 1078]).all():
            assert np.allclose(v.to_film(at), held, atol=1e-6)                    # what is under the mouse stays there


def test_the_window_shows_the_place_that_a_click_means():
    v, img = window.View((480, 270)), np.zeros((270, 480), np.uint8)
    img[100, 300] = 255
    for zoom in (1, 3, 7):
        v.zoom, v.centre = float(zoom), np.array([310.0, 95.0]) if zoom > 1 else v.centre
        y, x = np.nonzero(v.draw(img) > 100)
        assert np.allclose(v.to_film([x.mean(), y.mean()]), [300, 100], atol=0.1)


def test_the_ring_is_a_separate_number(scene, original, monkeypatch, capsys):
    make_log(scene / "roll.csv")
    op = Operator(monkeypatch, original[1])
    step = op.next

    def with_ring():
        w = op.work
        if w.stage == "ball" and not w.complete and w.i % 2:
            op.press(apply_h(H, ball(original[1][w.i:w.i + 1]) + [0.04, 0])[0], cv2.EVENT_RBUTTONDOWN)
        return step()
    op.next = with_ring
    r = compare(scene)
    assert r["ring_to_ball"]["median_cm"] == pytest.approx(4, abs=0.3) and 50 < r["ring_to_ball"]["frames"] < 150
    assert r["score"]["median"]["cm"] < 0.4 and "ring to ball in the same film frame" in capsys.readouterr().out


def test_the_operator_can_go_back_correct_and_undo(original, tmp_path):
    f, room = film.scan(original[0]), make_room(tmp_path / "room.json")
    saved, blank = [], np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    assert f.size == SIZE

    def said(what):
        """It is in the text, and no line of that is wider than the window."""
        assert what in " ".join(w.text())
        assert max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for s in w.text()) < window.SIZE[0] - 24
    w = window.Work(f, clicks.head_of(f, json.loads(room.read_text()), room), [], lambda e: saved.append(len(e)), lambda i: blank)

    def click(*places):
        for px in places:
            w.mouse(cv2.EVENT_LBUTTONDOWN, *w.view.to_window(px))

    def keys(text):
        for k in text:
            w.key(k)
    said("zoom in (+ or wheel)")
    click(*MARKS[:3], [10, 10])
    keys("u")                                                                      # the last mark was wrong
    click(MARKS[3])
    keys("ww")
    assert w.i == int(0.1 * len(f.t))                                              # not further than near the beginning
    keys("\r")
    click(*MARKS)
    keys("\r")
    assert w.stage == "visible" and w.state.marks["last"][0] == len(f.t) - 1 and w.draw().shape == (820, 1280, 3)
    keys("vw\r")
    assert "press v at the last frame" in w.message
    keys("v\r")
    assert "insufficient coverage" in w.message
    at = w.i
    keys(" ")
    w.key("")                                                                      # no key: the film plays on
    assert w.i == at + window.PLAY
    keys("u")
    assert not w.state.visible
    w.i = 0
    keys("v" + "w" * 40 + "v\r")
    assert w.stage == "visible" and "Press y if" in w.message
    keys("\r" * 50)                                                                # Enter held down fixes nothing
    keys("ay")                                                                     # nor a y that nobody asked for
    assert w.stage == "visible"
    keys("\ry")
    assert w.stage == "ball" and w.frames() == selection.choose([[0, len(f.t) - 1]])[0]
    a, b, c, d = w.frames()[:4]
    said("Zoom in (+ or wheel)")
    for px in ([100, 100], [110, 100], [120, 100]):
        click(px)
        keys(" ")
    assert w.i == d
    keys("bb")
    assert w.i == b
    click([115, 101])
    keys("\r")
    assert w.i == d and w.state.clicks[b] == pytest.approx([115, 101], abs=1)      # corrected, then on with the next one
    keys("u")
    assert w.state.clicks[b] == pytest.approx([110, 100], abs=1)
    w.i = d
    keys("x")
    said("2/k " + selection.WHY[1])
    keys("2")
    assert w.state.unusable == {d: selection.WHY[1]} and d not in w.frames() and len(w.frames()) == 200
    keys("xb")                                                                     # no reason, no change
    assert len(w.state.unusable) == 1
    keys("u" * 30)
    assert w.state.frozen and not w.state.clicks and not w.state.unusable
    assert saved == list(range(1, len(saved) + 1))                                 # on the disk after every event, and nothing is erased


def test_nothing_is_sealed_while_enter_is_held_down(scene, original, monkeypatch):
    make_log(scene / "roll.csv")
    op, asked = Operator(monkeypatch, original[1]), []
    step = op.next

    def careful():
        if op.work.complete:
            asked.append(op.work.message)
            if len(asked) == 2:                                                    # a last correction, and y without Enter
                op.press(op.px[op.work.i] + [0.5, 0])
            return [["\r"] * 50 + ["b", "y", "0", "\r"], ["y", " ", "\r"], ["y"]][len(asked) - 1]
        return step()
    op.next = careful
    assert compare(scene)["result"] == "measured" and len(asked) == 3 and "will be sealed" in asked[1] and asked[2] == asked[1]


def test_the_command_is_in_the_help_and_says_how_to_film(capsys):
    a = build_parser().parse_args(["compare", "--video", "film.mp4", "--log", "roll.csv", "--calib", "room.json"])
    assert a.capture_fps is None and "within 10 cm of the webcam" in a.filming and "1.7 cm at 50 cm" in a.filming
    with pytest.raises(SystemExit):
        build_parser().parse_args(["compare", "--help"])
    assert "sealed" in capsys.readouterr().out
