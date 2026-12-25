"""The command: python -m livewall compare --video film.mp4 --log roll.csv --calib room.json. See the package's docstring."""
from __future__ import annotations

import os
from pathlib import Path

from livewall import evidence, hardware
from livewall.compare import clicks, report, window
from livewall.hardware import Refused
from livewall.latency.video import RATE_TOL


def main(a) -> int:
    def run():
        film, log, calib = Path(a.video), Path(a.log), Path(a.calib)
        for p in (film, log, calib):                          # that the log is there, not what is in it
            if not p.is_file():
                raise ValueError(f"there is no file {p}")
        sealed = Path(a.clicks) if a.clicks else film.with_name(f"{film.stem}.clicks.json")
        out = Path(a.out) if a.out else film.with_name(f"{film.stem}.{log.stem}.compare.json")
        for p in (sealed, out):
            if p.suffix != ".json":                           # clicks.earlier looks for them by it
                raise ValueError(f"{p}: the names of clicks and report must end in .json")
        evidence.refuse_taken(out)
        room = hardware.read_room(calib)
        if os.path.lexists(sealed):
            print(f"using the sealed clicks in {sealed}: nothing is clicked again")
        else:
            print(f"Phone: {a.filming}")
            window.annotate(film, room, calib, sealed, a.capture_fps)             # this knows nothing of the log
            print(f"sealed {sealed}")
        result(sealed, film, log, calib, out, a.capture_fps)
    return hardware._exit("compare", run)


def result(sealed, film, log, calib, out, capture_fps: float | None = None) -> None:
    """Compare and write the report `out`, also when the comparison is refused."""
    d = clicks.read_sealed(sealed, film, calib)
    if capture_fps is not None and abs(capture_fps / d["clock"]["capture_fps"] - 1) > RATE_TOL:
        raise Refused(f"--capture-fps {capture_fps:g}, but the clicks in {sealed} were sealed with "
                      f"{d['clock']['capture_fps']:.1f} pictures per second. If that was wrong, these clicks cannot be used. "
                      "Keep the file, and tell the owner why the film is clicked again (--clicks): the new report will name it")
    r = report.compare(d, sealed, log, calib)
    evidence.write_new(out, evidence.to_json(r))
    print("\n".join(report.lines(r)), f"saved {out}", sep="\n")
    if r["result"] != "measured":
        raise Refused("no median distance from this film and this log. The reason is above and in the report")
