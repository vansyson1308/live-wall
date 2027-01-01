"""Try the setup of the studio for real, in a copy of the project, and break it in the ways that happen. Development only.

    py -3.11 tools\\check_setup.py "C:\\some folder\\LiveWall lớp học"          a new folder: about 700 MB, needs the network

The copy gets its own `.venv-studio`. On Windows Studio.cmd is started as by a double click, with nobody at the keyboard: `pause`
goes on by itself then, and the menu closes. Elsewhere scripts/setup_studio.py is started directly. "Without a network" means
that every address goes to a port of this computer on which nobody listens. No camera and no projector is opened. A computer
that runs this for a pull request (.github/workflows/studio-windows.yml) has no graphics card either: that this passes says
that the installation works, and nothing about a classroom.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
NOBODY = "http://127.0.0.1:9"
NEEDS = "livewall", "scripts", "tools", "tests", "Studio.cmd", "pyproject.toml", "NOTICE", ".gitignore", "integrations", "docs", "packaging"
PIP = "-m pip install"                                        # what the setup writes when it asks for packages


class Copy:
    def __init__(self, root: Path):
        self.root, self.results = root, []
        self.python = root / ".venv-studio" / ("Scripts/python.exe" if WINDOWS else "bin/python")
        self.ready = root / ".venv-studio" / "ready.txt"
        self.models = root.parent / "các model"               # not the ones of this computer

    def env(self, network=True) -> dict:
        out = os.environ | {"LIVEWALL_CACHE": str(self.models), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "0"}
        if not network:
            out |= {k: NOBODY for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")}
            out |= {"PIP_INDEX_URL": NOBODY, "PIP_RETRIES": "0", "PIP_TIMEOUT": "3", "NO_PROXY": "", "no_proxy": ""}
        return out

    def run(self, *args, network=True, seconds=1500) -> tuple[int, str]:
        done = subprocess.run([str(a) for a in args], cwd=self.root, env=self.env(network), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=seconds)
        return done.returncode, done.stdout.decode("utf-8", "replace")

    def studio(self, *args, **k):
        return self.run(self.python, "-m", "livewall", "studio", *args, **k)

    def start(self, network=True) -> tuple[int, str]:
        """A double click, or the setup alone."""
        return self.run("cmd", "/c", "Studio.cmd", network=network) if WINDOWS else self.setup(network=network)

    def setup(self, *args, network=True):
        return self.run(sys.executable, "scripts/setup_studio.py", *args, network=network)

    def check(self) -> tuple[int, str]:
        return self.run(self.python, "-B", "scripts/setup_studio.py", "--check")

    def step(self, what: str, good: bool, said: str = "") -> bool:
        self.results.append({"step": what, "result": "PASS" if good else "FAIL"})
        print(f"{'PASS' if good else 'FAIL'}  {what}", flush=True)
        if not good:
            print("\n".join("      " + line for line in said.splitlines()[-40:]), flush=True)
        return good


def copy(root: Path) -> Copy:
    root.mkdir(parents=True)
    for name in NEEDS:
        a = HERE / name
        if a.is_dir():
            shutil.copytree(a, root / name, ignore=shutil.ignore_patterns("__pycache__"))
        elif a.exists():
            shutil.copy(a, root / name)
    return Copy(root)


def installing(c: Copy) -> None:
    a = time.perf_counter()
    code, said = c.start()
    c.step(f"first start: installs everything, {time.perf_counter() - a:.0f} s", c.ready.exists() and PIP in said and (WINDOWS or code == 0), said)
    if WINDOWS:
        c.step("... and then opens the menu", "LIVEWALL STUDIO" in said, said)
    a = time.perf_counter()
    code, said = c.check()
    c.step(f"the check finds nothing wrong, {time.perf_counter() - a:.1f} s", code == 0 and "đúng bản, còn nguyên" in said, said)
    before = c.ready.stat().st_mtime_ns
    code, said = c.start(network=False)
    c.step("the next start needs no network and installs nothing", PIP not in said and c.ready.exists()
           and (not WINDOWS or c.ready.stat().st_mtime_ns == before and "LIVEWALL STUDIO" in said), said)


def breaking(c: Copy) -> None:
    c.ready.write_text("setup_studio.py\n", encoding="utf-8")                                # what round 5 wrote
    code, said = c.check()
    c.step("an old note is not trusted", code == 1 and "bản cài cũ" in said, said)
    code, said = c.start(network=False)
    c.step("... and a whole environment is taken over without a network", c.ready.exists() and PIP not in said and c.check()[0] == 0, said)

    lock = c.root / "scripts" / "studio.lock"
    kept = lock.read_bytes()
    lock.write_bytes(kept + b"# changed\n")
    code, said = c.check()
    c.step("another list of packages is noticed", code == 1 and "danh sách gói" in said, said)
    lock.write_bytes(kept)

    site = next(p.parent for p in (c.root / ".venv-studio").rglob("scipy") if (p / "__init__.py").exists())
    (site / "scipy" / "__init__.py").unlink()
    (site / "matplotlib" / "mpl-data" / "matplotlibrc").unlink()                             # no program; without it MediaPipe does not start
    code, said = c.check()
    c.step("a file that is gone is noticed, also one that is no program", code == 1 and "matplotlib, scipy" in said, said)
    code, said = c.start(network=False)
    c.step("without a network it says so and is not called ready", not c.ready.exists() and "Có mạng không?" in said, said)
    code, said = c.start()
    c.step("with one it is repaired", c.ready.exists() and c.check()[0] == 0, said)

    c.run(c.python, "-m", "pip", "uninstall", "-y", "mediapipe", "opencv-contrib-python")
    p = subprocess.Popen([sys.executable, "scripts/setup_studio.py"], cwd=c.root, env=c.env(), stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in p.stdout:                                     # killed in the middle of pip's work
        if b"Installing collected" in line or b"Downloading" in line:
            break
    time.sleep(1.0)
    _kill(p)
    code, said = c.check()
    c.step("a setup that was stopped is not called ready", not c.ready.exists() and code == 1, said)
    code, said = c.start()
    c.step("the next start goes on with it", c.ready.exists() and c.check()[0] == 0, said)


def _kill(p) -> None:
    """With its children: pip runs in one."""
    if WINDOWS:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        subprocess.run(["pkill", "-9", "-P", str(p.pid)])
        p.kill()
    p.wait(timeout=60)
    time.sleep(1.0)


def models(c: Copy) -> None:
    code, said = c.studio("--doctor")
    c.step("the doctor misses the models, and mouse mode is ready", code == 0 and said.count("chưa tải") == 2, said)
    code, said = c.studio("--prepare-models", network=False)
    c.step("without a network they are refused in words", code == 1 and "Kiểm tra mạng" in said and "Traceback" not in said, said)
    code, said = c.studio("--prepare-models")
    if not c.step("they are downloaded once", code == 0, said):
        return
    c.step("... and then never again", c.studio("--prepare-models", network=False)[0] == 0)
    file = next(c.models.rglob("hand_landmarker.task"))
    data = file.read_bytes()
    file.write_bytes(data[:1000] + bytes([data[1000] ^ 1]) + data[1001:])
    code, said = c.studio("--doctor")
    c.step("one changed bit is noticed", "không đúng bản" in said, said)
    code, said = c.run(c.python, "-c", "from livewall.studio.inputs import camera; camera._detector('hands')")
    c.step("... and such a model is never used", code != 0 and "Unavailable" in said, said)
    code, said = c.studio("--prepare-models")
    c.step("... but repaired", code == 0 and "không đúng bản" not in c.studio("--doctor")[1], said)
    code, said = c.run(c.python, "-c", "from livewall.studio.inputs import camera\nfor k in ('hands', 'pose'): camera._detector(k).close()\n"
                                       "print('both')", network=False)
    c.step("both start from a folder with spaces and accents, without a network", code == 0 and "both" in said, said)


def playing(c: Copy, window: bool) -> None:
    code, said = c.studio("--self-test", "--headless", "--scene", "field", network=False)
    c.step("a lesson goes through, without a window", code == 0 and "1/1" in said, said)
    if not window:
        return
    code, said = c.studio("--scene", "field", "--input", "script", "--seconds", "6", network=False, seconds=180)
    c.step("the window opens, shows a trace and closes: " + (said.strip().splitlines() or [""])[-1], code == 0 and "hình trong" in said, said)
    code, said = c.studio("--scene", "field", "--input", "hands", "--webcam", "9", "--seconds", "4", network=False, seconds=180)
    c.step("a camera that is not there ends nothing", code == 0 and "Traceback" not in said, said)


def carried(c: Copy) -> None:
    """What --pack made is enough for a computer without a network."""
    pack = c.root / "gói mang đi"
    code, said = c.setup("--pack", pack.name)
    if not c.step("everything is packed for another computer", code == 0 and (pack / "wheels").is_dir(), said):
        return
    other = copy(c.root.parent / "máy không mạng")
    other.models = c.root.parent / "model của máy không mạng"
    shutil.move(str(pack), other.root / pack.name)
    code, said = other.setup("--from", pack.name, network=False)
    c.step("... and installed there without a network", code == 0 and other.check()[0] == 0 and "chưa tải" not in said, said)


def main() -> int:
    if len(sys.argv) != 2 or Path(sys.argv[1]).exists():
        sys.exit(__doc__)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    c = copy(Path(sys.argv[1]).resolve())
    print(platform.platform(), platform.python_version(), flush=True)
    window = WINDOWS or bool(os.environ.get("DISPLAY"))
    for part in (installing, breaking, models, lambda c: playing(c, window), carried):
        try:
            part(c)
        except (OSError, subprocess.SubprocessError, StopIteration) as e:
            c.step(f"{getattr(part, '__name__', part)}: {type(e).__name__}: {e}"[:300], False)
    bad = sum(r["result"] == "FAIL" for r in c.results)
    (c.root.parent / "check_setup.json").write_text(json.dumps(
        {"system": platform.platform(), "python": platform.python_version(), "steps": c.results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(c.results) - bad} of {len(c.results)} steps passed. No camera, no projector, no graphics card was tried")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
