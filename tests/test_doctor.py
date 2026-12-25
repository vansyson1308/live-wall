"""Unit tests of `python -m livewall doctor`. Everything is an imitation: a camera with a clock of its own, screens, the
Windows calls, an operator at the keyboard. No camera, no projector and no Windows was used."""
import ctypes
import importlib.metadata
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from livewall import app, doctor, hardware, projector_lock
from livewall.__main__ import build_parser, main
from livewall.projector import PROJ_H, PROJ_W

ROOT = Path(__file__).parent.parent
LAPTOP, BEAMER = (0, 0, 1920, 1080), (1920, 0, 1280, 720)
NOISE = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), np.uint8)
GUI = "opencv-python"


class Camera:
    """gaps: seconds before each picture. What it was asked for is in `asked`, how it was left in `released`."""

    def __init__(self, gaps, size=(1280, 720), repeat=0, nominal=60.0):
        self.gaps, self.size, self.repeat, self.nominal = list(gaps), size, repeat, nominal
        self.t, self.i, self.asked, self.released, self.index = 100.0, 0, {}, 0, None

    def open(self, index):
        self.index = index
        return self

    def isOpened(self):
        return self.gaps is not None

    def set(self, prop, value):
        self.asked[prop] = value

    def get(self, prop):
        return {cv2.CAP_PROP_FPS: self.nominal}[prop]

    def getBackendName(self):
        return "FAKE"

    def grab(self):
        if self.i == len(self.gaps):
            return False
        gap = self.gaps[self.i]
        if isinstance(gap, BaseException):
            raise gap
        self.t, self.i = self.t + gap, self.i + 1
        return True

    def retrieve(self):
        w, h = self.size
        shown = self.i - self.i % self.repeat if self.repeat else self.i              # repeat=9999: never another one
        return True, np.roll(NOISE, shown, 1)[:h, :w].copy()

    def release(self):
        self.released += 1


@pytest.fixture
def ready(monkeypatch, tmp_path):
    """A computer without a fault: two screens, one OpenCV, which can open windows."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app, "gui_problem", lambda *a, **k: None)
    monkeypatch.setattr(hardware, "displays", lambda: [LAPTOP, BEAMER])
    monkeypatch.setattr(doctor, "wheels", lambda: [(GUI, "5.1.0")])
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: (_ for _ in ()).throw(AssertionError("a camera was opened")))
    monkeypatch.setattr(cv2, "namedWindow", lambda *a: (_ for _ in ()).throw(AssertionError("a window was opened")))
    return monkeypatch


def _camera(monkeypatch, *a, **k) -> Camera:
    cam = Camera(*a, **k)
    monkeypatch.setattr(cv2, "VideoCapture", cam.open)
    monkeypatch.setattr(hardware, "clock", lambda: cam.t)
    return cam


@pytest.fixture
def run(capsys, tmp_path):
    """run(*arguments) -> {name of the check: line}. True for every run: strict JSON and nothing else on stdout, a known
    status, something to do for all that is not ok, the exit code, no folder of this computer, the text says it all."""
    def go(*args) -> dict:
        def once(*more):
            with pytest.raises(SystemExit) as e:
                main(["doctor", *map(str, args), *more])
            return e.value.code, capsys.readouterr().out
        code, out = once("--json")
        rep = json.loads(out, parse_constant=lambda c: pytest.fail(f"{c} is not JSON"))
        assert (rep["format"], rep["version"]) == ("livewall.doctor", 1)
        states = [r["status"] for r in rep["checks"]]
        assert set(states) <= set(doctor.STATUSES) and rep["counts"] == {s: states.count(s) for s in doctor.STATUSES}
        assert code == ("failed" in states)
        assert rep["result"] == next((word for s, word in (("failed", "failed"), ("warning", "warning"),
                                                           ("unavailable", "incomplete")) if s in states), "ok")
        for r in rep["checks"]:
            assert set(r) == {"check", "status", "found", "action", "values"} and r["found"]
            assert r["action"] or r["status"] == "ok", r
        for private in (str(tmp_path), str(Path.home()), sys.prefix, str(ROOT)):
            assert private not in out and json.dumps(private)[1:-1] not in out
        text = "\n".join(doctor.lines(rep))
        assert f"\nResult: {rep['result']} (" in text                  # the same word in both
        assert all(r["found"] in text and (r["action"] or "") in text for r in rep["checks"])
        assert "\n" not in "".join(r["found"] for r in rep["checks"])
        names = [r["check"] for r in rep["checks"]]
        assert len(names) == len(set(names))
        return {r["check"]: r for r in rep["checks"]}
    return go


def _python(code: str, folder) -> subprocess.CompletedProcess:
    """In a process of its own, not in the project's folder: if a .venv-desktop is there, doctor rightly warns."""
    return subprocess.run([sys.executable, "-B", "-c", code], cwd=folder, env={**os.environ, "PYTHONPATH": str(ROOT)},
                          capture_output=True, text=True, timeout=100)


def _states(found: dict) -> dict:
    return {k: r["status"] for k, r in found.items()}


# ---------------------------------------------------------------- without an option
def test_without_an_option_it_only_looks(tmp_path):
    """Watched from inside Python in a process of its own: no file for writing, no folder made or removed, no network,
    no other program than xrandr; and cv2 opens neither camera nor window."""
    watch = """
import os, sys
bad = []
WRITE = os.O_WRONLY | os.O_RDWR | os.O_CREAT
def hook(event, args):
    if event == "open" and (set(str(args[1] or "")) & set("wax+") or (args[2] or 0) & WRITE):
        bad.append((event, str(args[0])))
    elif event.split(".")[0] in ("socket", "shutil", "tempfile", "urllib", "ftplib", "http") or event in (
            "os.mkdir", "os.rename", "os.remove", "os.rmdir", "os.link", "os.symlink", "os.truncate", "os.chmod"):
        bad.append((event, str(args)))
    elif event == "subprocess.Popen" and args[1][0] != "xrandr":
        bad.append((event, str(args[1])))
sys.addaudithook(hook)
import cv2
for name in ("VideoCapture", "namedWindow", "imshow", "moveWindow", "waitKey"):
    setattr(cv2, name, lambda *a, _n=name: bad.append(("cv2", _n)))
from livewall.__main__ import main
try:
    main(["doctor", "--json"])
except SystemExit as e:
    print("code", e.code, "bad", bad, file=sys.stderr)
"""
    p = _python(watch, tmp_path)
    assert p.stderr.strip().endswith("bad []"), p.stderr
    # not the file either that says who has the projector: `doctor` can run beside a command that measures
    found = {r["check"]: r["status"] for r in json.loads(p.stdout)["checks"]}
    assert {found[k] for k in ("camera", "projector screen", "calibration", "operator")} == {"unavailable"}
    assert found["python"] == found["packages"] == "ok" and not list(tmp_path.iterdir())


def test_what_nobody_asked_for_is_unknown_and_not_ok(ready, run):
    found = run()
    assert _states(found) == {
        "python": "ok", "packages": "ok", "opencv": "ok", "window": "ok", "output folder": "ok", "screens": "ok",
        "projector screen": "unavailable", "refresh rate and scaling": "unavailable", "camera": "unavailable",
        "calibration": "unavailable", "operator": "unavailable"}
    assert "--webcam N" in found["camera"]["action"] and "--display N" in found["projector screen"]["action"]
    assert found["packages"]["values"]["numpy"] == np.__version__
    assert found["python"]["values"]["version"] == sys.version.split()[0]


def test_the_text_says_what_a_warning_does(ready, capsys):
    ready.setattr(hardware, "displays", lambda: [LAPTOP, (1920, 0, 1280, 800)])
    with pytest.raises(SystemExit) as e:
        main(["doctor", "--display", "1"])
    out = capsys.readouterr().out
    assert e.value.code == 0 and "\nwarning      projector screen: screen 1 is 1280x800 at 1920,0" in out
    assert "1 warning, 0 failed" in out and "The visit can go on, but its numbers may suffer" in out
    ready.setattr(hardware, "displays", lambda: [LAPTOP])
    with pytest.raises(SystemExit) as e:
        main(["doctor", "--display", "1"])
    out = capsys.readouterr().out
    assert e.value.code == 1 and "\nFAILED       projector screen: there is no screen 1" in out and "NOT READY" in out


def test_parsing_and_the_module_need_no_opencv(tmp_path):
    """The program must start where cv2 is broken, to say so."""
    code = ("import sys; sys.modules['cv2'] = None\n"
            "from livewall.__main__ import main\nmain(['doctor', '--webcam', '0', '--json'])")
    p = _python(code, tmp_path)
    found = {r["check"]: r for r in json.loads(p.stdout)["checks"]}
    assert p.returncode == 1 and found["opencv"]["status"] == "failed" and "Traceback" not in p.stderr
    for name in ("window", "screens", "camera", "calibration", "operator"):
        assert found[name]["status"] == "unavailable" and '"opencv"' in found[name]["action"]
    assert found["python"]["status"] == found["packages"]["status"] == found["output folder"]["status"] == "ok"


@pytest.mark.parametrize("args, why", [("--show", "--show needs --display"), ("--frames 5", "at least 30"),
                                       ("--display one", "invalid int"), ("--display-pos 1", "needs 2 numbers")])
def test_options_that_make_no_sense(ready, capsys, args, why):
    with pytest.raises(SystemExit) as e:
        main(["doctor", *args.split()])
    assert e.value.code == 2 and why in capsys.readouterr().err


def test_a_check_that_breaks_off_leaves_the_others_alone(ready, run):
    """It failed if it was asked for: the visit would stop there. Else nobody knows."""
    ready.setattr(hardware, "displays", lambda: 1 / 0)
    for args, status in (((), "unavailable"), (("--display", 1), "failed"), (("--display", 0), "failed"),
                         (("--display-pos", "1920,0"), "failed")):
        found = run(*args)
        assert found["screens"]["status"] == status and "ZeroDivisionError" in found["screens"]["found"]
        assert found["camera"] and found["operator"]
    for number in 1, 0:
        cam = _camera(ready, [1 / 60] * 100 + [RuntimeError("boom")] * 2)
        assert run("--webcam", number)["camera"]["status"] == "failed" and cam.released == 1


def test_the_whole_is_not_ok_while_something_is_not_known(ready, run, capsys):
    run()
    with pytest.raises(SystemExit) as e:
        main(["doctor"])
    last = capsys.readouterr().out.splitlines()[-1]
    assert e.value.code == 0 and last.startswith("Result: incomplete (") and "means not known, not ok" in last
    known = doctor.report([doctor.result("x", "ok", "y")])
    assert known["result"] == "ok" and "All of it was looked at" in doctor.lines(known)[-1]


# ---------------------------------------------------------------- what is installed
def test_two_opencv_packages_fail_with_the_commands_of_the_app(ready, run):
    ready.setattr(doctor, "wheels", lambda: [(GUI, "4.12.0.88"), ("opencv-python-headless", "4.10.0.84")])
    r = run()["opencv"]
    assert r["status"] == "failed" and "opencv-python 4.12.0.88, opencv-python-headless 4.10.0.84" in r["found"]
    typed = re.findall(r'"(python -m pip [^"]+)"', r["action"])
    assert typed == ["python -m pip uninstall -y opencv-python-headless opencv-python",
                     "python -m pip install opencv-python"]
    assert typed == re.findall(r"python -m pip .*", app.NO_GUI_HELP)
    ready.setattr(doctor, "wheels", lambda: [("opencv-contrib-python", "4.12"), ("opencv-python-headless", "4.10")])
    assert "uninstall -y opencv-python-headless opencv-python opencv-contrib-python\"" in run()["opencv"]["action"]


def test_the_opencv_packages_are_those_that_pip_knows(monkeypatch):
    names = ["numpy", "opencv_python", "OpenCV-Contrib-Python-headless", "opencv-stubs", "my-opencv-python", None]
    monkeypatch.setattr(importlib.metadata, "distributions", lambda: [
        SimpleNamespace(metadata={"Name": n}, version="1") for n in names + names])
    assert doctor.wheels() == [("opencv-contrib-python-headless", "1"), ("opencv-python", "1")]


def test_what_is_left_of_opencv_is_told_from_a_working_one(ready, run):
    """After `pip uninstall` of one of two packages Python still imports an empty cv2 (seen in a real environment)."""
    ready.setitem(sys.modules, "cv2", SimpleNamespace())
    found = run("--webcam", 0)
    assert found["opencv"]["status"] == "failed" and "__version__" in found["opencv"]["found"]
    assert "pip install opencv-python" in found["opencv"]["action"]
    assert found["camera"]["status"] == found["window"]["status"] == "unavailable"


def test_an_opencv_that_pip_does_not_know(ready, run):
    ready.setattr(doctor, "wheels", lambda: [])
    r = run()["opencv"]
    assert r["status"] == "unavailable" and cv2.__version__ in r["found"]


def test_a_headless_opencv_or_no_desktop_fails(ready, run):
    ready.setattr(app, "gui_problem", lambda *a, **k: "this OpenCV build has no GUI support (opencv-python-headless)")
    ready.setattr(doctor, "wheels", lambda: [("opencv-python-headless", "5.1.0")])
    found = run()
    assert (found["opencv"]["status"], found["window"]["status"]) == ("ok", "failed")
    assert "uninstall -y opencv-python-headless opencv-python\"" in found["window"]["action"]
    ready.setattr(app, "gui_problem", lambda *a, **k: "no display (DISPLAY not set)")
    r = run()["window"]
    assert r["status"] == "failed" and "pip" not in r["action"] and "desktop session" in r["action"]


def test_python_and_packages(ready, run, tmp_path):
    (tmp_path / ".venv-desktop").mkdir()
    r = run()["python"]
    assert r["status"] == "warning" and "$env:Path" in r["action"]     # forgotten in a new PowerShell window
    ready.setattr(sys, "prefix", str(tmp_path / ".venv-desktop"))
    assert run()["python"]["status"] == "ok"
    ready.setattr(sys, "version_info", (3, 9, 1))
    assert run()["python"]["status"] == "failed"
    ready.setitem(sys.modules, "yaml", None)
    r = run()["packages"]
    assert r["status"] == "failed" and r["values"]["pyyaml"] is None and "reinstall pyyaml\"" in r["action"]


def test_versions_are_compared_with_what_the_project_asks_for(ready, run):
    needs = dict(re.findall(r'^  "([\w-]+)>=([\d.]+)"', (ROOT / "pyproject.toml").read_text(), re.M))
    assert set(needs) >= {"numpy", "scipy", "pyyaml", "opencv-python-headless"}
    ready.setattr(np, "__version__", needs["numpy"])
    assert run()["packages"]["status"] == "ok"
    ready.setattr(np, "__version__", "1.9.3")                          # as text it would be newer than 1.24
    r = run()["packages"]
    assert r["status"] == "failed" and f"numpy 1.9.3 (too old: the program needs {needs['numpy']})" in r["found"]
    assert r["action"] == 'type "python -m pip install --upgrade numpy"'
    ready.setattr(cv2, "__version__", "4.5.1")
    r = run()["opencv"]
    assert r["status"] == "failed" and f"needs {needs['opencv-python-headless']}" in r["found"]
    assert r["action"] == 'type "python -m pip install --upgrade opencv-python"'


def test_the_output_folder_is_judged_without_writing(ready, run, tmp_path):
    free = 50e9
    ready.setattr(doctor.shutil, "disk_usage", lambda p: SimpleNamespace(free=free))
    r = run()["output folder"]
    assert r["status"] == "ok" and "not tried" in r["found"] and r["values"] == {"may_write": True}
    free = 0.4e9
    r = run()["output folder"]
    assert r["status"] == "warning" and "less than 1 GB" in r["found"]
    (tmp_path / "runs").write_text("a file where the folder of the visits should be")
    assert run()["output folder"]["status"] == "failed"
    (tmp_path / "runs").unlink()
    free = 50e9
    ready.setattr(doctor.os, "access", lambda *a: False)
    r = run()["output folder"]
    assert r["status"] == "failed" and r["values"]["may_write"] is False
    ready.setattr(doctor.os, "access", lambda *a: True)               # as Windows says of every folder
    ready.setattr(sys, "platform", "win32")
    ready.setattr(hardware, "_real_pixels", lambda: None)
    r = run()["output folder"]
    assert r["status"] == "unavailable" and r["values"]["may_write"] is None and "Windows tells only" in r["found"]
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- screens
def test_screens_left_of_the_main_one_and_by_position(ready, run):
    ready.setattr(hardware, "displays", lambda: [LAPTOP, (-1280, -40, 1280, 720)])
    for args in (("--display", 1), ("--display-pos=-1280,-40",), ("--display-pos=-1,679",)):    # any point on it
        found = run(*args)
        assert found["screens"]["values"]["screens"] == [[0, 0, 1920, 1080], [-1280, -40, 1280, 720]]
        assert "1: 1280x720 at -1280,-40" in found["screens"]["found"]
        r = found["projector screen"]
        assert r["status"] == "ok" and r["values"] == {"display": 1, "position": [-1280, -40], "size": [1280, 720]}
        assert found["operator"]["status"] == "unavailable"           # that it is the projector nobody has seen
    r = run("--display-pos=5000,5")["projector screen"]
    assert r["status"] == "failed" and "no screen at 5000,5 among the 2" in r["found"]


@pytest.mark.parametrize("screens, display, check, status, why, do", [
    ([LAPTOP], 1, "projector screen", "failed", "no screen 1 among the 1", '"Extend"'),
    ([LAPTOP], 1, "screens", "ok", "off or shows a copy", None),
    ([LAPTOP, BEAMER], -1, "projector screen", "failed", "no screen -1", '"Extend"'),
    ([LAPTOP, (0, 0, 1280, 720)], 1, "screens", "failed", "the same picture", '"Extend"'),
    ([LAPTOP, BEAMER], 0, "projector screen", "warning", "the main screen", "number of the projector"),
    ([LAPTOP, (1920, 0, 1280, 800)], 1, "projector screen", "warning", "not 16:9", "1280x720"),
    ([LAPTOP, (1920, 0, 1366, 768)], 1, "projector screen", "ok", "1366x768", None),
    ([], 1, "projector screen", "unavailable", "not known", "--show")])
def test_what_the_list_of_screens_says(ready, run, screens, display, check, status, why, do):
    ready.setattr(hardware, "displays", lambda: screens)
    r = run("--display", display)[check]
    assert r["status"] == status and why in r["found"] and (do or "") in (r["action"] or "")


def test_screens_that_cannot_be_listed_are_unknown(ready, run):
    ready.undo()
    ready.setattr(app, "gui_problem", lambda *a, **k: None)
    ready.setattr(hardware.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("xrandr")))
    ready.setattr(sys, "platform", "linux")
    found = run("--display", 1)
    assert found["screens"]["status"] == found["projector screen"]["status"] == "unavailable"
    assert "xrandr" in found["screens"]["found"] and "--display-pos=X,Y" in found["screens"]["action"]


class DevMode(ctypes.Structure):
    """DEVMODEW as wingdi.h has it, for a display."""
    _fields_ = [("device", ctypes.c_uint16 * 32), ("spec", ctypes.c_uint16), ("driver", ctypes.c_uint16),
                ("size", ctypes.c_uint16), ("extra", ctypes.c_uint16), ("fields", ctypes.c_uint32),
                ("x", ctypes.c_int32), ("y", ctypes.c_int32), ("orientation", ctypes.c_uint32),
                ("fixed", ctypes.c_uint32), ("color", ctypes.c_int16), ("duplex", ctypes.c_int16),
                ("yres", ctypes.c_int16), ("tt", ctypes.c_int16), ("collate", ctypes.c_int16),
                ("form", ctypes.c_uint16 * 32), ("logpixels", ctypes.c_uint16), ("bits", ctypes.c_uint32),
                ("width", ctypes.c_uint32), ("height", ctypes.c_uint32), ("flags", ctypes.c_uint32),
                ("hz", ctypes.c_uint32), ("rest", ctypes.c_uint32 * 8)]


class MonitorInfo(ctypes.Structure):
    """MONITORINFOEXW as winuser.h has it."""
    _fields_ = [("size", ctypes.c_uint32), ("monitor", ctypes.c_int32 * 4), ("work", ctypes.c_int32 * 4),
                ("flags", ctypes.c_uint32), ("device", ctypes.c_uint16 * 32)]


def _windows(monkeypatch, screens, modes, dpi=96, awareness=1):
    """modes: for every screen (width, height, Hz) of its signal, or None if the driver does not say."""
    def at(point, flag):
        return next((2**40 + i for i, (x, y, w, h) in enumerate(screens)
                     if x <= point.x < x + w and y <= point.y < y + h), None)

    def info(handle, buffer):
        i = MonitorInfo.from_buffer(buffer)
        assert i.size == ctypes.sizeof(MonitorInfo) == len(buffer)
        name = f"\\\\.\\DISPLAY{handle.value - 2**40}\0".encode("utf-16-le")
        ctypes.memmove(i.device, name, len(name))
        return 1

    def settings(name, which, buffer):
        d, mode = DevMode.from_buffer(buffer), modes[int(re.fullmatch(r"\\\\\.\\DISPLAY(\d)", name)[1])]
        assert d.size == ctypes.sizeof(DevMode) == len(buffer) and which == -1
        if mode is None:
            return 0
        d.width, d.height, d.hz = mode
        return 1

    def level(process, out):
        out._obj.value = awareness
        return 0
    monkeypatch.setattr(hardware, "displays", lambda: screens)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(
        user32=SimpleNamespace(MonitorFromPoint=at, GetMonitorInfoW=info, EnumDisplaySettingsW=settings,
                               GetDpiForSystem=lambda: dpi, SetProcessDPIAware=lambda: 1),
        shcore=SimpleNamespace(GetProcessDpiAwareness=level)), raising=False)


def test_refresh_rate_and_scaling_as_an_imitation_of_windows_tells_them(ready, run):
    name = "refresh rate and scaling"
    _windows(ready, [LAPTOP, (1920, 0, 1920, 1080)], [(1920, 1080, 144), (1920, 1080, 59)])
    r = run("--display", 1)[name]
    assert r["status"] == "ok" and "screen 1: 1920x1080, 59 Hz, 100 %" in r["found"]
    assert r["values"]["scaling_told_of"] == "the main screen"
    # laptop at 150 %, projector at 100 %: a program that is told only the main scaling sees the projector 1.5 times as
    # large
    mixed = [LAPTOP, (1920, 0, 2880, 1620)], [(1920, 1080, 60), (1920, 1080, 30)]
    _windows(ready, *mixed, dpi=144)
    r = run("--display", 1)[name]
    assert r["status"] == "warning" and "told 2880x1620 there" in r["found"] and "60 Hz" in r["action"]
    assert [s["scale_percent"] for s in r["values"]["screens"]] == [150, 100] and "--show" in r["action"]
    assert run()[name]["status"] == "ok"                               # which one is the projector was not said
    _windows(ready, [LAPTOP, (1920, 0, 1920, 1080)], [(1920, 1080, 60)] * 2, dpi=144, awareness=2)
    r = run("--display", 1)[name]                                      # real pixels say nothing of the scaling
    assert r["status"] == "unavailable" and [s["scale_percent"] for s in r["values"]["screens"]] == [None, None]
    assert "60 Hz, scaling not known" in r["found"] and "the projector's own menu" in r["action"]
    _windows(ready, [LAPTOP, BEAMER], [(1920, 1080, 60), (1280, 720, 1)])
    r = run("--display", 1)[name]
    assert r["status"] == "unavailable" and r["values"]["screens"][1]["hz"] is None
    _windows(ready, [LAPTOP, BEAMER], [(1920, 1080, 60), None])
    assert run("--display", 1)[name]["status"] == "unavailable"
    del ctypes.windll.shcore
    r = run("--display", 1)[name]
    assert r["status"] == "unavailable" and "Windows did not answer" in r["found"]


# ---------------------------------------------------------------- camera
def test_a_camera_at_60_fps(ready, run):
    cam = _camera(ready, [0.5] * 30 + [1 / 60] * 150 + [0.05] + [1 / 60] * 500)
    r = run("--webcam", 2, "--frames", 300)["camera"]
    v = r["values"]
    assert r["status"] == "ok" and cam.index == 2 and cam.released == 1
    assert v["left_out_before"] == 30 and v["pictures"] == 300         # the slow start is not in the numbers
    assert v["gap_ms"] == {"p50": 16.7, "p95": 16.7, "max": 50.0} and v["arrival_per_s"] == 59.6
    assert v["asked_size"] == v["size"] == [1280, 720] and v["backend"] == "FAKE"
    assert v["same_as_before"] == 0 and v["nominal_fps"] == 60
    assert "when a picture arrives" in v["clock"] and "arrived at 59.6 per second" in r["found"]
    assert "proves nothing" in r["found"] and not re.search("photon|unique|latency", json.dumps(r))


@pytest.mark.parametrize("args", [(), ("--width", 960, "--height", 540), ("--width", 640)])
def test_the_camera_is_asked_like_in_the_visit(ready, run, args):
    """What doctor reports as asked for is what `calibrate` asks for with the same options."""
    cam = _camera(ready, [1 / 60] * 500)
    want = run("--webcam", 1, *args)["camera"]["values"]["asked_size"]
    a = build_parser().parse_args(["calibrate", "--out", "r.json", "--webcam", "1", *map(str, args)])
    other = _camera(ready, [1 / 60] * 5)
    hardware.open_source(a)
    assert cam.asked == other.asked and cam.index == other.index == 1
    assert [other.asked.get(p) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)] == want


def test_a_slow_camera_gets_advice(ready, run):
    _camera(ready, [1 / 30] * 500)
    r = run("--webcam", 1)["camera"]
    assert r["status"] == "warning" and r["values"]["arrival_per_s"] == 30.0 and r["values"]["nominal_fps"] == 60
    for word in ("light", "exposure", "USB port", "other programs", "MJPG", "--width 960 --height 540 to every"):
        assert word in r["action"]
    _camera(ready, [1 / 30] * 500, size=(960, 540))
    r = run("--webcam", 1, "--width", 960, "--height", 540)["camera"]
    assert "--width" not in r["action"]
    _camera(ready, [1 / 54] * 500)
    assert run("--webcam", 1)["camera"]["status"] == "warning"
    _camera(ready, [1 / 56] * 500)
    assert run("--webcam", 1)["camera"]["status"] == "ok"


def test_repeated_pictures_are_counted_and_not_taken_for_new_ones(ready, run):
    _camera(ready, [1 / 60] * 500, repeat=2)
    r = run("--webcam", 1)["camera"]
    assert r["values"]["same_as_before"] == 149 and r["values"]["arrival_per_s"] == 60.0
    assert r["status"] == "warning" and "light" in r["action"] and "149 the same as the one before" in r["found"]


def test_a_picture_that_never_changes_is_no_camera(ready, run, tmp_path):
    """A covered lens, a virtual camera or a placeholder of the driver: it opens, has the right size and 60 fps."""
    cam = _camera(ready, [1 / 60] * 500, repeat=9999)
    found = run("--webcam", 1, "--calib", _room(tmp_path))
    r = found["camera"]
    assert r["status"] == "failed" and "never changes: 299 of 299" in r["found"] and cam.released == 1
    for word in ("virtual camera", "cover", "dark", "another program", "another number: --webcam 0, 1 or 2"):
        assert word in r["action"]
    assert "light" not in r["action"] and "no picture from the camera" in found["calibration and camera"]["found"]


def test_a_camera_with_another_size(ready, run):
    _camera(ready, [1 / 60] * 500, size=(640, 480), nominal=float("nan"))
    r = run("--webcam", 1)["camera"]
    assert r["status"] == "warning" and "asked for 1280x720, got 640x480;" in r["found"]
    assert "in every command the same" in r["action"]
    assert r["values"]["nominal_fps"] is None


def test_a_camera_that_does_not_open_or_sends_nothing(ready, run):
    cam = _camera(ready, [])
    ready.setattr(cam, "isOpened", lambda: False)
    r = run("--webcam", 7)["camera"]
    assert r["status"] == "failed" and "cannot open webcam 7" in r["found"] and "USB port" in r["action"]
    for sent in ([], [1 / 60] * 20, [1 / 60] * 31, [0.0] * 400):       # the last: a clock that stands still
        cam = _camera(ready, sent)
        r = run("--webcam", 0)["camera"]
        assert r["status"] == "failed" and "picture" in r["found"] and cam.released == 1


@pytest.mark.parametrize("sent", [1, 31, 33, 130, 329])
def test_a_camera_that_stops_fails_and_has_no_rate(ready, run, sent):
    cam = _camera(ready, [1 / 60] * sent)
    r = run("--webcam", 0)["camera"]
    assert r["status"] == "failed" and f"stopped after {sent} pictures" in r["found"] and "USB port" in r["action"]
    assert "p50" not in r["found"] and "gap_ms" not in r["values"] and cam.released == 1


def test_a_healthy_camera_is_not_blamed_for_the_30_seconds(ready, run):
    _camera(ready, [1 / 60] * 5000)
    r = run("--webcam", 0, "--frames", 3000)["camera"]
    assert r["status"] == "ok" and "30 s were over before all 3000 came" in r["found"] and r["action"] is None
    assert 1770 <= r["values"]["pictures"] <= 1773 and r["values"]["arrival_per_s"] == 60.0
    _camera(ready, [1.0] * 100)
    r = run("--webcam", 0)["camera"]
    assert r["status"] == "failed" and "only 32 pictures in 30 s" in r["found"]


def test_a_very_slow_camera_does_not_hold_the_visit_up(ready, run):
    cam = _camera(ready, [0.25] * 5000)
    r = run("--webcam", 0)["camera"]
    assert r["status"] == "warning" and r["values"]["pictures"] == 92 and cam.t - 100 < 31


def test_the_camera_is_released_when_the_operator_stops_it(ready, capsys):
    cam = _camera(ready, [1 / 60] * 50 + [KeyboardInterrupt()])
    with pytest.raises(SystemExit) as e:
        main(["doctor", "--webcam", "0"])
    said = capsys.readouterr()
    assert e.value.code == 130 and cam.released == 1 and said.out == "" and "interrupted" in said.err


def test_the_other_windows_driver_is_named_only_there(ready, run):
    _camera(ready, [])
    assert "OPENCV_VIDEOIO" not in run("--webcam", 0)["camera"]["action"]
    _windows(ready, [LAPTOP], [(1920, 1080, 60)])
    assert "$env:OPENCV_VIDEOIO_PRIORITY_MSMF=0" in run("--webcam", 0)["camera"]["action"]


# ---------------------------------------------------------------- calibration
def _room(tmp_path, made="2026-12-20 19:30", webcam=1, **change) -> Path:
    """A camera that sees a wall of 4 x 2.25 m, and a projector whose picture fills it."""
    room = {"image_size": [1280, 720], "webcam": webcam, "made": made, "width_m": 3.0, "height_m": 1.5,
            "H_img_from_world": [[300, 0, 40], [0, -300, 700], [0, 0, 1]],
            "H_cam_from_proj": [[0.9, 0, 60], [0, 0.9, 35], [0, 0, 1]], **change}
    f = tmp_path / "room.json"
    f.write_text(json.dumps(room))
    return f


def test_a_calibration_that_fits_still_proves_no_view(ready, run, tmp_path):
    _camera(ready, [1 / 60] * 500)
    found = run("--calib", _room(tmp_path), "--webcam", 1, "--display", 1)
    r = found["calibration"]
    assert r["status"] == "ok" and r["found"].endswith("room.json: webcam 1, 1280x720, made 2026-12-20 19:30")
    r = found["calibration and camera"]
    assert r["status"] == "unavailable" and "do not prove" in r["found"] and "two extra marks" in r["action"]
    r = found["calibration and projector"]                             # the file does not say what the projector was
    assert r["status"] == "unavailable" and "3.84 x 2.16 m" in r["found"] and "now 1280x720" in r["found"]
    assert "with the tape" in r["action"] and "scale-check" in r["action"] and r["values"]["screen_then"] is None


@pytest.mark.parametrize("then, status, text, do", [
    ([1920, 1080], "warning", "is now 1280x720, at the calibration it was 1920x1080. Its picture", "set it back"),
    ([1280, 720], "unavailable", "the projector's screen is still 1280x720. That does not prove", "with the tape"),
    (None, "unavailable", "the file does not say which resolution", "with the tape"),
    ("wide", "unavailable", "the file does not say which resolution", "with the tape")])
def test_the_screen_of_the_calibration_is_compared_with_the_one_found_now(ready, run, tmp_path, then, status, text, do):
    r = run("--calib", _room(tmp_path, projector_screen=then), "--display", 1)["calibration and projector"]
    assert r["status"] == status and text in r["found"] and do in r["action"] and "3.84 x 2.16 m" in r["found"]
    assert r["values"]["screen_then"] == (then if isinstance(then, list) else None)
    assert r["values"]["screen_now"] == [1280, 720]


def test_without_a_screen_to_compare_with_the_report_says_what_it_was(ready, run, tmp_path):
    f = _room(tmp_path, projector_screen=[1920, 1080])
    for more in (), ("--display", 7):
        r = run("--calib", f, *more)["calibration and projector"]
        assert r["status"] == "unavailable" and "1920x1080 at the calibration" in r["found"]
        assert "--display N" in r["action"] and r["values"]["screen_now"] is None


def test_the_camera_is_asked_for_the_size_of_the_calibration(ready, run, tmp_path):
    f = _room(tmp_path, image_size=[960, 540])
    cam = _camera(ready, [1 / 60] * 500, size=(960, 540))
    assert run("--calib", f, "--webcam", 1)["camera"]["values"]["asked_size"] == [960, 540]
    assert cam.asked[cv2.CAP_PROP_FRAME_WIDTH] == 960


def test_another_size_or_webcam_must_be_checked_or_calibrated_again(ready, run, tmp_path, capsys):
    f, name = _room(tmp_path), "calibration and camera"
    view = hardware.ProjectorView(hardware.read_room(f), 0.06, "baseline")
    _camera(ready, [1 / 60] * 500, size=(960, 540))
    capsys.readouterr()
    view._fit((960, 540))
    said = capsys.readouterr().out.strip().removeprefix("WARNING: ")
    r = run("--calib", f, "--webcam", 0)[name]
    assert r["status"] == "warning" and said in r["found"] and "same part of the wall" in said
    assert "webcam 0 is not the number of the calibration, 1" in r["found"] and "calibrate again" in r["action"]
    _camera(ready, [1 / 60] * 500, size=(640, 480))
    r = run("--calib", f, "--webcam", 1)[name]
    assert r["status"] == "failed" and "another aspect ratio" in r["found"]
    assert r["action"] == doctor.REDO                                  # it was asked for that size just now
    _camera(ready, [1 / 60] * 500, size=(640, 480))
    r = run("--calib", f, "--webcam", 1, "--width", 640)[name]
    assert "add --width 1280 --height 720, or calibrate again, then scale-check" in r["action"]
    r = run("--calib", f)[name]                                        # no camera was asked for
    assert r["status"] == "unavailable" and "it was 1" in r["action"]


def test_a_file_that_does_not_say_which_camera(ready, run, tmp_path):
    """An old one: hardware.read_room puts a 0 there, which nobody ever said."""
    f = _room(tmp_path)
    room = json.loads(f.read_text())
    del room["webcam"]
    f.write_text(json.dumps(room))
    for number in 0, 1:
        _camera(ready, [1 / 60] * 500)
        found = run("--calib", f, "--webcam", number)
        r = found["calibration and camera"]
        assert r["status"] == "unavailable" and "does not say which camera" in r["found"] and "0" not in r["found"]
        assert r["values"]["webcam_then"] is None and r["values"]["webcam_now"] == number
        assert "does not say which webcam" in found["calibration"]["found"]
    assert "add --webcam N" in run("--calib", f)["calibration and camera"]["action"]


@pytest.mark.parametrize("change, status, why", [
    ({"H_cam_from_proj": None}, "failed", "H_cam_from_proj"),
    ({"image_size": None}, "failed", "no projector calibration"), ({"webcam": "x"}, "failed", "camera index"),
    ({"H_cam_from_proj": [[0.9, 0, 9000], [0, 0.9, 35], [0, 0, 1]]}, "failed", "")])
def test_a_calibration_that_the_app_would_refuse(ready, run, tmp_path, change, status, why):
    r = run("--calib", _room(tmp_path, made=5))["calibration"]
    assert r["status"] == "ok" and "does not say when" in r["found"] and r["values"]["made"] is None
    r = run("--calib", _room(tmp_path, **change))["calibration"]
    assert r["status"] == status and why in r["found"] and "calibrate again" in r["action"]


def test_a_calibration_file_that_is_no_calibration(ready, run, tmp_path):
    """The reason of the app names the file with its folder; the report leaves the folder out."""
    deep = tmp_path / "a folder of Name" / "room.json"
    r = run("--calib", deep)["calibration"]
    assert r["status"] == "failed" and "room.json" in r["found"] and "a folder" not in r["found"]
    deep.parent.mkdir()
    for text in ("{", "[]", '{"H_cam_from_proj": 1, "image_size": [4, 3], "wall_points": [[0,0],[1,0],[1,1],[0,1]], '
                 '"image_points": [[0,9],[9,9],[9,0],[0,0]]}'):
        deep.write_text(text)
        assert run("--calib", deep)["calibration"]["status"] == "failed"


def test_folders_are_left_out_also_as_windows_and_repr_write_them():
    known = [r"C:\Users\Name\wall", r"C:\Users\Name"]
    text = r"no 'C:\\Users\\Name\\wall\\room.json' and c:\users\name\x.json" + "\n or C:\\Users\\Name\\wall"
    assert doctor.without_folders(text, known) == "no 'room.json' and x.json or"
    assert doctor.without_folders("no 'C:/Users/Name//wall/room.json'", known) == "no 'room.json'"


@pytest.mark.parametrize("typed", ["C:/Users/Lan Nguyen/room.json", r"..\Lan Nguyen\room.json", "An/room.json",
                                   "/tmp//Lan Nguyen//room.json", "./Lan Nguyen/../Lan Nguyen/room.json"])
def test_the_folder_of_a_file_is_left_out_as_it_was_typed(ready, run, typed):
    found = run("--calib", typed)["calibration"]["found"]
    assert found.startswith("cannot read calibration room.json: ") and "Lan" not in found and "An/" not in found
    text = f"no {typed}: {typed!r}"
    assert doctor.without_folders(text, [], typed) == "no room.json: 'room.json'"


# ---------------------------------------------------------------- the operator
class Operator:
    """Presses the keys, one for each new question; a key can also be the name of the window that is closed. early: keys
    pressed before the first question. held: how often a key repeats itself after its answer."""

    def __init__(self, monkeypatch, keys, early=(), held=0):
        self.keys, self.shown, self.events, self.gone = list(keys), {}, [], set()
        self.early, self.held = list(early), held
        for name, f in {"namedWindow": lambda n, *a: self.events.append(("open", n)),
                        "destroyWindow": lambda n: self.events.append(("close", n)),
                        "moveWindow": lambda *a: self.events.append(("move", *a)),
                        "setWindowProperty": lambda *a: self.events.append(("prop", *a)),
                        "resizeWindow": lambda *a: self.events.append(("size", *a)),
                        "getWindowProperty": lambda n, *a: 0.0 if n in self.gone else 1.0,
                        "imshow": lambda n, p: self.shown.setdefault(n, []).append(p.copy()),
                        "waitKey": lambda ms: -1, "waitKeyEx": self._key}.items():
            monkeypatch.setattr(cv2, name, f)
        self.idle = 0

    def _key(self, ms):
        self.idle += 1
        if self.early:
            self.idle = 0
            return ord(self.early.pop(0))
        if self.idle % (hardware.LOOK_MS // ms + 1):                          # nobody answers at once
            return -1
        key = self.keys.pop(0)
        if len(key) > 1:
            self.gone.add(key)
            return -1
        self.early = [key] * self.held
        return ord(key)


def test_the_operator_says_what_only_he_can_see(ready, run, capsys):
    cam = _camera(ready, [1 / 60] * 500)
    op = Operator(ready, "yYynn")
    args = ["doctor", "--webcam", "1", "--display", "1", "--show", "--json"]
    with pytest.raises(SystemExit) as e:
        main(args)
    said = capsys.readouterr()
    found = {r["check"]: r for r in json.loads(said.out)["checks"]}
    assert e.value.code == 0 and "operator" not in found
    assert [found[n]["status"] for n, *_ in doctor.QUESTIONS] == ["ok", "ok", "ok", "warning", "warning"]
    for n, question, _, do in doctor.QUESTIONS:
        r = found[n]
        assert question in said.err and r["found"].startswith("operator said ") and question in r["found"]
        assert r["values"]["source"] == "operator" and r["action"] == (None if r["status"] == "ok" else do)
    assert found["edges"]["values"]["answer"] == "no"
    assert ("move", hardware.PROJECTOR, 1960, 40) in op.events and cam.released == 1
    assert {("close", hardware.PROJECTOR), ("close", hardware.LAPTOP)} <= set(op.events)
    camera, dark = op.shown[hardware.LAPTOP][:2]                       # first the camera's picture, to know it by
    assert (camera[:600] == np.roll(NOISE, cam.i, 1)[:600, :1280]).all() and not dark[:600].any()


def test_the_picture_for_the_projector_has_its_line_at_the_very_edge_and_a_round_circle():
    p = doctor.screen_picture("SCREEN 1", "1920x1080")
    assert p.shape == (PROJ_H, PROJ_W, 3)
    for edge in (p[0], p[-1], p[:, 0], p[:, -1]):
        assert (edge == 255).all()
    y, x = np.nonzero(p[4:-4, 4:-4, 0])
    r = np.hypot(x + 4 - PROJ_W / 2, y + 4 - PROJ_H / 2)
    ring = r > 310
    assert ring.sum() > 5000 and np.ptp(r[ring]) < 4.1 and r[ring].max() < PROJ_H / 2 - 20
    assert (~ring).sum() > 20000                                       # large text, inside
    assert (doctor.screen_picture("SCREEN 2", "1920x1080") != p).any()
    assert (doctor.screen_picture("SCREEN 1", "1280x720") != p).any()


@pytest.mark.parametrize("keys, want", [
    ("n", {"right screen": "failed", "edges": "unavailable", "circle": "unavailable"}),
    ("yn", {"right screen": "ok", "not a copy": "failed", "edges": "unavailable", "circle": "unavailable"}),
    ("yq", {"right screen": "ok", "not a copy": "unavailable", "edges": "unavailable", "circle": "unavailable"}),
    ([hardware.LAPTOP], {"right screen": "unavailable", "edges": "unavailable", "circle": "unavailable"})])
def test_what_the_operator_did_not_answer_stays_unknown(ready, run, keys, want):
    op = Operator(ready, [*keys, *keys])                               # `run` runs it once: with --json
    found = run("--display", 1, "--show")
    assert {k: found[k]["status"] for k in want} == want and "right camera" not in found
    for k, status in want.items():
        assert (found[k]["values"]["answer"] is None) == (status == "unavailable")
    assert ("close", hardware.PROJECTOR) in op.events


def test_a_key_from_before_a_question_is_no_answer(ready, run):
    """Pressed while the windows opened, or held down since the question before."""
    Operator(ready, "ynyn", early="yyy", held=9)                       # `run` runs it once more, with --json
    found = run("--display", 1, "--show")
    assert (found["right screen"]["status"], found["not a copy"]["status"]) == ("ok", "failed")


def test_the_wrong_camera_does_not_stop_the_questions_about_the_screen(ready, run):
    _camera(ready, [1 / 60] * 500)
    Operator(ready, "nyyyy")
    found = run("--webcam", 1, "--display", 1, "--show")
    assert [found[n]["status"] for n, *_ in doctor.QUESTIONS] == ["failed", "ok", "ok", "ok", "ok"]


def test_ctrl_c_at_a_question_keeps_what_was_found_before(ready, run):
    _camera(ready, [1 / 60] * 500)
    op = Operator(ready, "y")
    press = op._key

    def key(ms):
        if not op.keys:
            raise KeyboardInterrupt
        return press(ms)
    ready.setattr(cv2, "waitKeyEx", key)
    found = run("--webcam", 1, "--display", 1, "--show")
    assert found["camera"]["status"] == found["right camera"]["status"] == "ok"
    assert found["right screen"]["status"] == found["circle"]["status"] == "unavailable"
    assert ("close", hardware.PROJECTOR) in op.events


def test_the_test_picture_where_the_screens_are_not_listed(ready, run):
    ready.setattr(hardware, "displays", lambda: (_ for _ in ()).throw(ValueError("cannot find the screens")))
    op = Operator(ready, "yyyy")
    found = run("--display-pos=-1280,0", "--show")
    assert found["right screen"]["status"] == "ok" and ("move", hardware.PROJECTOR, -1240, 40) in op.events


def test_the_test_picture_after_a_check_of_the_screens_that_broke_off(ready, run):
    """What that check found is not known then, but the operator gave the number."""
    def screens(a, seen):
        yield 1 / 0
    ready.setattr(doctor, "CHECKS", tuple((screens, *c[1:]) if c[0] is doctor.screens else c for c in doctor.CHECKS))
    op = Operator(ready, "yyyy")
    found = run("--display", 1, "--show")
    assert found["screens"]["status"] == "failed" and found["right screen"]["status"] == "ok"
    want = doctor.screen_picture("SCREEN 1", "size not known")
    assert (op.shown[hardware.PROJECTOR][1][100:-100] == want[100:-100]).all()


def test_the_questions_keep_the_projector_for_themselves(ready, run):
    """Another command would show its picture over the test picture, or this one its picture over a measurement."""
    op, held = Operator(ready, "yyyy"), []
    show, close = cv2.imshow, cv2.destroyWindow

    def free() -> bool:
        try:
            with projector_lock.hold("replay"):
                return True
        except projector_lock.Busy as e:
            assert "`livewall doctor`" in str(e)
            return False
    ready.setattr(cv2, "imshow", lambda *a: (held.append(not free()), show(*a)))
    ready.setattr(cv2, "destroyWindow", lambda n: (held.append(not free()), close(n)))     # first dark, then free
    assert run("--display", 1, "--show")["circle"]["status"] == "ok"
    assert len(held) >= 11 and all(held) and free()
    assert ("close", hardware.PROJECTOR) in op.events


def test_no_test_picture_over_the_picture_of_another_command(ready, run):
    op = Operator(ready, "")
    with projector_lock.hold("app"):
        r = run("--display", 1, "--show")["operator"]
        assert r["status"] == "failed" and "`livewall app`" in r["found"] and "run it again" in r["action"]
        assert not op.events and not op.shown
        found = run("--display", 1)                                    # without --show it does not matter
        assert found["operator"]["status"] == "unavailable" and "failed" not in _states(found).values()


def test_no_test_picture_without_a_window_or_on_a_missing_screen(ready, run):
    op = Operator(ready, "")
    for where in ("--display", 5), ("--display-pos=9000,500",):
        r = run(*where, "--show")["operator"]
        assert r["status"] == "failed" and "no such screen" in r["found"] and not op.events
    ready.setattr(app, "gui_problem", lambda *a, **k: "this OpenCV build has no GUI support")
    r = run("--display", 1, "--show")["operator"]
    assert r["status"] == "failed" and "cannot open a window" in r["found"] and not op.shown


# ---------------------------------------------------------------- its advice
def test_the_commands_in_its_advice_are_ones_that_the_program_takes():
    text = Path(doctor.__file__).read_text(encoding="utf-8")
    p = build_parser()
    for line in re.findall(r"^ +python -m livewall (doctor.*?)(?:   .*)?$", text, re.M):
        assert p.parse_args(shlex.split(line)).cmd == "doctor"
    assert "--width 960 --height 540" in text and p.parse_args("doctor --width 960 --height 540".split()).width == 960
    for option in ("--display-pos=5,5", "--show", "--webcam=1", "--display=1", "--calib=r.json"):
        assert option.split("=")[0] in text and p.parse_args(["doctor", option])
