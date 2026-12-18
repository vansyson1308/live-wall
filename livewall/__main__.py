"""CLI: python -m livewall {bench,demo} ..."""
import argparse


def main():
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
    sub.add_parser("feasibility", help="reference implementations vs gate values -> reports/FEASIBILITY.md")
    sub.add_parser("protect", help="OWNER/QC ONLY: rewrite PROTECTED.sha256")
    a = ap.parse_args()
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


if __name__ == "__main__":
    main()
