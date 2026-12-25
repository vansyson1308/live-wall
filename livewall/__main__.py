"""CLI: python -m livewall {bench,demo,app,doctor,calibrate,dot-check,scale-check,g2g,compare,replay,lesson,studio,...} ..."""
import argparse
import math

APP_MODES = ("throw", "walk", "off")   # = livewall.app.MODES (kept here so parsing imports no cv2)
PROJECTOR_NOTES = (                    # in the help and at the start of `app --projector`
    "The marker is a ring round the ball. The ball inside it stays unlit: our light on it would change its colour.",
    "If the ring trails behind the moving ball or runs ahead of it, --motion-to-photon-ms is wrong: measure it.")

SHEETS = (                             # in the help and at the start of `scale-check`
    "plain white A4, 4 or more, flat on the wall, one near each tape mark, half of them lying and half upright. Bare "
    "paper: no sleeve or frame, tape only at the corners, nothing printed near the edges. The edges of the paper are "
    "measured, and what covers them is measured with them.")

FILMING = (                            # in the help and at the start of `compare`
    "on a tripod, within 10 cm of the webcam: the two see a ball in front of the wall against different places of it, 0.3 cm "
    "apart at 10 cm, 1.7 cm at 50 cm. 240 fps, all four tape marks in the picture, the original file. In every film the ball "
    "must turn back or fly, best from rest: held still, then let go. Before a throw or a roll wave it to and fro by hand for "
    "three or four seconds. Start the app before the film and stop it after, and in every log make the computer very busy "
    "once, for a second, before the film begins")


def _numbers(n: int, kind=float, least=None, each=None):
    """Argument type: `n` numbers separated by commas, e.g. x,y,w,h; with `each` (the name of a thing) n for each."""
    def parse(text: str):
        try:
            v = tuple(kind(p) for p in text.split(","))
        except ValueError:
            v = ()
        if (not v or (len(v) % n if each else len(v) != n) or not all(map(math.isfinite, v))
                or (least is not None and min(v) < least)):
            raise argparse.ArgumentTypeError(f"needs {n} numbers{f' for each {each}' if each else ''} separated by "
                                             f"commas, got {text!r}")
        return v
    return parse


_roi = _numbers(4, int, 0)


def _projector_screen(p) -> None:
    p.add_argument("--display", type=int, default=None, metavar="N",
                   help="screen of the projector: 0 is the main screen, 1 the next one (default 1)")
    p.add_argument("--display-pos", type=_numbers(2, int), default=None, metavar="X,Y",
                   help="instead of --display: top-left corner of the projector's screen on the desktop, "
                        "--display-pos=-1280,0 for one on the left")


def _camera_size(p, default=("1280", "720")) -> None:
    p.add_argument("--width", type=int, default=None, help=f"requested webcam width, px (default {default[0]})")
    p.add_argument("--height", type=int, default=None, help=f"requested webcam height, px (default {default[1]})")


def _run_folder(p) -> None:
    p.add_argument("--run", default=None, metavar="FOLDER",
                   help="keep the files of one visit together. new: make a folder in runs/, last: the newest one there."
                        " The files get their names there (room1.json, presses1.json, ...), so none has to be given")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="livewall")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench", help="run all benchmarks and check acceptance.yaml")
    b.add_argument("--tracker", default="baseline")
    b.add_argument("--quiet", action="store_true")
    b.add_argument("--seeds", type=int, default=2, help="seeds per clip")
    b.add_argument("--seed-start", type=int, default=0, help="first seed (QC uses hidden seeds >= 1000)")
    d = sub.add_parser("demo", help="render a synthetic clip with the live overlay to MP4")
    d.add_argument("--scene", default="projectile")
    d.add_argument("--suite-nuisance", default="CLEAN")
    d.add_argument("--delay-ms", type=float, default=0.0, help="injected display latency")
    d.add_argument("--out", default="reports/demo.mp4")
    o = sub.add_parser("doctor", help="is this computer ready for a visit, and what to do if not. Without an option it "
                                      "opens no camera and no window, and it never writes a file",
                       epilog="Exit code 0: nothing failed (warnings and unknown things are listed), 1: something did.")
    o.add_argument("--webcam", type=int, default=None, metavar="INDEX",
                   help="take pictures from this camera and measure how fast they come; none is kept")
    o.add_argument("--frames", type=int, default=300, metavar="N", help="--webcam: pictures to measure (default 300)")
    _camera_size(o)
    o.add_argument("--display", type=int, default=None, metavar="N",
                   help="this screen is meant to be the projector: 0 is the main screen, 1 the next one")
    o.add_argument("--display-pos", type=_numbers(2, int), default=None, metavar="X,Y",
                   help="instead of --display: top-left corner of its screen on the desktop, --display-pos=-1280,0")
    o.add_argument("--show", action="store_true",
                   help="show a test picture on that screen, and ask what you see: right screen, whole, not distorted?")
    o.add_argument("--calib", default=None, metavar="ROOM.JSON", help="does this calibration still fit?")
    o.add_argument("--json", action="store_true", help="print the same result as JSON")
    p = sub.add_parser("app", help="live screen demo: webcam (or a recorded clip) -> tracker -> overlay; "
                                   "keeps no video", epilog=" ".join(("With --projector:", *PROJECTOR_NOTES)))
    p.set_defaults(notes=PROJECTOR_NOTES)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--webcam", type=int, default=None, metavar="INDEX", help="camera index (default 0)")
    src.add_argument("--video", default=None, metavar="FILE", help="recorded clip instead of a webcam (read only)")
    p.add_argument("--headless", action="store_true", help="no window: process frames, print timing (smoke run)")
    p.add_argument("--max-frames", type=int, default=None, help="stop after N frames (headless default 300)")
    p.add_argument("--calib", default=None, metavar="JSON",
                   help="wall calibration: wall_points (m) + image_points (px), or H_img_from_world")
    p.add_argument("--wall-width-m", type=float, default=4.0,
                   help="without --calib: width of the camera view on the wall, metres (approximate scale)")
    p.add_argument("--tracker", default="baseline", help="tracker key in livewall.track.REGISTRY")
    p.add_argument("--mode", choices=APP_MODES, default="throw", help="start mode (key m cycles)")
    p.add_argument("--no-hud", action="store_true", help="start with the latency HUD hidden (key h)")
    p.add_argument("--fullscreen", action="store_true", help="start full screen (key f)")
    _camera_size(p)
    hw = p.add_argument_group("projector (docs/HARDWARE_RUNBOOK.md)")
    which = hw.add_mutually_exclusive_group()
    which.add_argument("--projector", default=None, nargs="?", const=True, metavar="ROOM.JSON",
                       help="show the marker on the ball with the projector, calibrated with `calibrate`. With --run "
                            "no file is needed: the last calibration of the visit")
    which.add_argument("--g2g", action="store_true",
                       help="latency test: the wall lights up when the camera sees the LED. No tracker runs")
    _projector_screen(hw)
    hw.add_argument("--motion-to-photon-ms", type=float, default=None, metavar="MS",
                    help="--projector: delay from camera to wall, the median of `g2g --video`. Measure it first: an "
                         "error of 10 ms puts the marker 3 cm off a ball at 3 m/s (default 60, assumed)")
    hw.add_argument("--log-positions", default=None, metavar="CSV",
                    help="--projector: write a new file with one row per camera frame: time, measured position of the "
                         "ball, position of the marker, status. Numbers and words, no pictures")
    hw.add_argument("--led-roi", type=_roi, default=None, metavar="X,Y,W,H",
                    help="--g2g: region round the LED in the camera picture, at most 120 px wide; its image must be at "
                         "least 4 px wide (default: draw it)")
    hw.add_argument("--log", default=None, metavar="JSON", help="--g2g: write the presses here, for `g2g --log`")
    _run_folder(hw)
    c = sub.add_parser("calibrate", help="find where the projector's picture is in the camera's and on the wall")
    c.add_argument("--webcam", type=int, default=0, metavar="INDEX", help="camera index (default 0)")
    out = c.add_mutually_exclusive_group(required=True)
    out.add_argument("--out", default=None, metavar="ROOM.JSON", help="new file; nothing is written if refused")
    _run_folder(out)
    _projector_screen(c)
    _camera_size(c)
    c.add_argument("--marks-m", type=_numbers(2), default=(3.0, 1.5), metavar="W,H",
                   help="size of the rectangle of the 4 tape marks, metres (default 3,1.5)")
    c.add_argument("--marks-px", type=_numbers(8), default=None, metavar="U,V,...",
                   help="camera pixels of the marks instead of clicks: bottom left, bottom right, top right, top left")
    c.add_argument("--settle-ms", type=float, default=400.0, help="wait after each pattern (default 400)")
    d = sub.add_parser("dot-check", help="does light still land where the calibration says? With dots it did not use")
    d.add_argument("--calib", default=None, metavar="ROOM.JSON",
                   help="file written by `calibrate`; it is not changed (default with --run: the last one of the visit)")
    d.add_argument("--out", default=None, metavar="JSON", help="write all distances to this new file")
    _run_folder(d)
    d.add_argument("--webcam", type=int, default=None, metavar="INDEX", help="camera index (default: as calibrated)")
    _projector_screen(d)
    _camera_size(d, ("as calibrated",) * 2)
    d.add_argument("--settle-ms", type=float, default=400.0, help="wait after each dot (default 400)")
    k = sub.add_parser("scale-check", help="are the metres of a calibration right? Compare them with A4 sheets",
                       epilog="Sheets: " + SHEETS)
    k.set_defaults(sheets=SHEETS)
    k.add_argument("--calib", default=None, metavar="ROOM.JSON",
                   help="file written by `calibrate`; it is not changed (default with --run: the visit's last one)")
    k.add_argument("--out", default=None, metavar="JSON", help="write the numbers to this new file, no picture")
    _run_folder(k)
    k.add_argument("--webcam", type=int, default=None, metavar="INDEX", help="camera index (default: as calibrated)")
    k.add_argument("--image", default=None, metavar="FILE",
                   help="a still from the camera of the calibration, not moved, instead of the camera")
    k.add_argument("--sheets-px", type=_numbers(8, each="sheet"), default=None, metavar="U,V,...",
                   help="camera pixels of the sheets' corners instead of clicks, 4 corners for each sheet")
    _projector_screen(k)
    _camera_size(k)
    g = sub.add_parser("g2g", help="latency from a slow-motion film of the LED and the wall patch (app --g2g)")
    g.add_argument("--video", required=True, metavar="FILE", help="the phone's film")
    g.add_argument("--led-roi", type=_roi, default=None, metavar="X,Y,W,H", help="LED in the film (default: draw it)")
    g.add_argument("--wall-roi", type=_roi, default=None, metavar="X,Y,W,H",
                   help="the wall patch in the film (default: draw it)")
    g.add_argument("--presses", type=int, default=None, metavar="N", help="how many presses were really made")
    g.add_argument("--log", default=None, metavar="JSON", help="file written by `app --g2g --log`")
    g.add_argument("--capture-fps", type=float, default=None, help="rate the phone filmed at, if the file does not say")
    g.add_argument("--exposure-ms", type=float, default=None, help="shutter time of the phone, if known")
    g.add_argument("--transfer", default=None, help="colour curve of the film, if the file does not say (bt709, srgb)")
    g.add_argument("--display-hz", type=float, default=60.0, help="refresh rate of the projector (default 60)")
    g.add_argument("--out", default=None, metavar="JSON",
                   help="also write the verdict, with its reasons and all numbers, to this new file")
    _run_folder(g)
    v = sub.add_parser("compare", help="is the ball where the position log says? Clicks in a slow-motion film against the "
                       "log of `app --projector --log-positions` (AC-6.4)", epilog="Phone: " + FILMING)
    v.set_defaults(filming=FILMING)
    v.add_argument("--video", required=True, metavar="FILM", help="the phone's original film, 240 fps, under a minute")
    v.add_argument("--log", required=True, metavar="CSV", help="file of --log-positions, one start of the app for one film. It is "
                                                               "read only after the clicks are sealed")
    v.add_argument("--calib", required=True, metavar="ROOM.JSON", help="the calibration that the log was made with")
    v.add_argument("--clicks", default=None, metavar="JSON",
                   help="file for the sealed clicks (default: FILM.clicks.json). If it is there, nothing is clicked again and no "
                        "window opens")
    v.add_argument("--out", default=None, metavar="JSON", help="new file for the report (default: FILM.CSV.compare.json)")
    v.add_argument("--capture-fps", type=float, default=None,
                   help="rate the phone filmed at, if the file is slowed down and does not say it")
    r = sub.add_parser("replay", help="show a recorded throw again, slowly, as a diagram: no camera. Only --renderer "
                                       "penumbra sends anything, and only to this computer (127.0.0.1)")
    r.add_argument("--log", default=None, metavar="CSV", help="file of `app --projector --log-positions`")
    r.add_argument("--calib", default=None, metavar="ROOM.JSON", help="the calibration that the log was made with")
    r.add_argument("--example", action="store_true", help="instead of --log and --calib: a synthetic throw")
    r.add_argument("--speed", type=float, default=0.25, help="1: as fast as the throw (default 0.25; keys 1 and 4)")
    r.add_argument("--renderer", choices=("native", "penumbra"), default="native",
                   help="penumbra: also send it to a Penumbra project on this computer, which draws the picture for the "
                        "class (integrations/penumbra/README.md)")
    r.add_argument("--port", type=int, default=None, help="UDP port of the Penumbra project (default 7000)")
    r.add_argument("--display", type=int, default=None, metavar="N",
                   help="also show it on the projector, screen N, after a question: 0 is the main screen, 1 the next one "
                        "(default: only a window on this screen)")
    r.add_argument("--display-pos", type=_numbers(2, int), default=None, metavar="X,Y",
                   help="instead of --display: top-left corner of the projector's screen on the desktop")
    r.add_argument("--on-wall", type=_numbers(4), default=None, metavar="X1,Y1,X2,Y2",
                   help="with --display: draw the path at its real place on the wall, not as a diagram. First two "
                        "crosses are shown, and you say whether they are on the tape marks that you measured at these "
                        "places, in metres from the bottom left mark. Take points that the calibration did not use, "
                        "far apart: the middles of the left and the right side, 0,0.75,3,0.75 (with a negative first "
                        "number write --on-wall=-0.2,0.75,3.2,0.75). The crosses do not show a projector that was "
                        "moved and aimed back at them (simulated: moved by 10 cm, a throw up to 4 cm off, by 30 cm, "
                        "8 cm), nor a webcam that was moved before the throw. Never while something is measured")
    r.add_argument("--run", default=None, metavar="FOLDER",
                   help="--on-wall: keep the two answers in the folder of this visit; last: the newest visit in runs/")
    r.add_argument("--show-marker", action="store_true",
                   help="for a fault: also show where the live marker was put. It is a prediction, no measurement")
    r.add_argument("--png", default=None, metavar="FOLDER", help="write pictures there instead of opening a window")
    r.add_argument("--at", type=_numbers(1, each="picture"), default=None, metavar="S,S,...",
                   help="--png: times in the log, seconds (default: the end)")
    le = sub.add_parser("lesson", help="the lesson \"Doan dinh quy dao\": guess the top of a throw, throw, look at it")
    le.add_argument("--run", default=None, metavar="FOLDER",
                    help="a throw now, with the last calibration of this visit; its files go there. last: the newest visit")
    le.add_argument("--display", type=int, default=None, metavar="N",
                    help="the projector: screen N, 0 is the main screen, 1 the next one. With --run it is needed")
    le.add_argument("--display-pos", type=_numbers(2, int), default=None, metavar="X,Y",
                    help="instead of --display: top-left corner of the projector's screen on the desktop")
    le.add_argument("--motion-to-photon-ms", type=float, default=None, metavar="MS",
                    help="--run: as for `app --projector`")
    le.add_argument("--log", default=None, metavar="CSV", help="instead of a throw now: a log that is there")
    le.add_argument("--calib", default=None, metavar="ROOM.JSON",
                    help="the calibration of --log; with --run: instead of the last one of the visit")
    le.add_argument("--example", action="store_true", help="instead of a throw now: a synthetic one, no hardware")
    le.add_argument("--preset", choices=("pendulum",), default=None,
                    help="another question: where is a pendulum fastest, left, in the middle or right?")
    sub.add_parser("feasibility", help="reference implementations vs gate values -> reports/FEASIBILITY.md")
    sub.add_parser("protect", help="OWNER/QC ONLY: rewrite PROTECTED.sha256")
    st = sub.add_parser("studio", help="lessons with light that follows a hand, a mouse or a written trace. No measurement; "
                                       "it opens a camera or takes the projector only when told to")
    parse = st.parse_known_args

    def with_options(args=None, namespace=None):              # looked up when it is used: no other command loads the studio
        from livewall.studio.cli import add_arguments
        st.parse_known_args = parse
        add_arguments(st)
        return parse(args, namespace)
    st.parse_known_args = with_options
    return ap


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.cmd == "bench":
        from livewall.bench import main as bench_main
        bench_main(a.tracker, a.quiet, tuple(range(a.seed_start, a.seed_start + a.seeds)),
                   write=a.seed_start == 0)   # hidden-seed runs never overwrite reports/
    elif a.cmd == "feasibility":
        from livewall.feasibility import main as feas_main
        feas_main()
    elif a.cmd == "protect":
        from livewall.protect import main as protect_main
        protect_main()
    elif a.cmd == "demo":
        from livewall.demo import render_demo
        render_demo(a.scene, a.suite_nuisance, a.delay_ms, a.out)
    elif a.cmd == "doctor":
        from livewall import doctor
        raise SystemExit(doctor.main(a))
    elif a.cmd == "app":
        for flag, ok in (("display", a.projector or a.g2g), ("display_pos", a.projector or a.g2g), ("led_roi", a.g2g),
                         ("log", a.g2g), ("motion_to_photon_ms", a.projector), ("log_positions", a.projector),
                         ("run", a.projector or a.g2g), ("calib", not (a.projector or a.g2g))):
            if getattr(a, flag) is not None and not ok:
                ap.error(f"--{flag.replace('_', '-')} does not go with this mode: see `python -m livewall app --help`")
        if a.projector or a.g2g:
            from livewall.hardware import app_main as cli_main
        else:
            from livewall.app import cli_main
        raise SystemExit(cli_main(a))
    elif a.cmd == "dot-check":
        from livewall import dotcheck
        raise SystemExit(dotcheck.main(a))
    elif a.cmd == "scale-check":
        from livewall import scalecheck
        raise SystemExit(scalecheck.main(a))
    elif a.cmd == "compare":
        from livewall.compare import command
        raise SystemExit(command.main(a))
    elif a.cmd == "replay":
        from livewall.replay.main import main as replay_main
        raise SystemExit(replay_main(a))
    elif a.cmd == "lesson":
        from livewall.replay.lesson_main import main as lesson_main
        raise SystemExit(lesson_main(a))
    elif a.cmd == "studio":
        from livewall.studio.cli import main as studio_main
        raise SystemExit(studio_main(a))
    elif a.cmd in ("calibrate", "g2g"):
        from livewall import hardware
        raise SystemExit(hardware.calibrate_main(a) if a.cmd == "calibrate" else hardware.g2g_main(a))


if __name__ == "__main__":
    main()
