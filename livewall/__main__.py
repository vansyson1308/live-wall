"""CLI: python -m livewall {bench,demo,app,feasibility,protect} ..."""
import argparse

APP_MODES = ("throw", "walk", "off")   # = livewall.app.MODES (kept here so parsing imports no cv2)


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
    p = sub.add_parser("app", help="live screen demo: webcam (or a recorded clip) -> tracker -> overlay; "
                                   "keeps no video")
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
    p.add_argument("--width", type=int, default=None, help="requested webcam width, px")
    p.add_argument("--height", type=int, default=None, help="requested webcam height, px")
    sub.add_parser("feasibility", help="reference implementations vs gate values -> reports/FEASIBILITY.md")
    sub.add_parser("protect", help="OWNER/QC ONLY: rewrite PROTECTED.sha256")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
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
    elif a.cmd == "app":
        from livewall.app import cli_main
        raise SystemExit(cli_main(a))


if __name__ == "__main__":
    main()
