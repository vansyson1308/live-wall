"""Set up this computer for a visit (docs/HARDWARE_RUNBOOK.md, section 0): an environment of its own, `.venv-desktop`.

    py -3.11 scripts\\setup_desktop.py        PowerShell or cmd, in the folder of the repository

It needs the network the first time. Then, once in every new PowerShell window, in the same folder:

    $env:Path = "$PWD\\.venv-desktop\\Scripts;$env:Path"

and `python -m livewall ...` uses it. Why not `pip install -e .`: the project depends on opencv-python-headless, which
cannot open windows, the visit needs opencv-python, and the two write over each other's files. So this installs what
pyproject.toml asks for with the one instead of the other. The program itself is run from the repository's folder and
not installed. Nothing outside `.venv-desktop` is changed, not even pip's cache; to get rid of it all, delete that
folder.

It can be run again, also after Ctrl-C: what is right stays (no network needed then), what is missing is put in. With a
second OpenCV in there (from a later `pip install -e .`), or one that does not work, all are taken out and one is put
back. It deletes no folder: if the environment cannot be used it says so. Plain Python, so no script has to be allowed
in PowerShell and it does the same on every system. Not tried on Windows yet.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv-desktop"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
AGAIN = f"delete the folder {VENV} and run this again"
LOOK = """
import json, sys
from importlib.metadata import distributions
names = {(d.metadata["Name"] or "").lower().replace("_", "-") for d in distributions()}
try:
    import cv2
    works = bool(cv2.__version__)
except Exception:
    works = False
print(json.dumps(["%d.%d" % sys.version_info[:2], sorted(n for n in names if n.startswith("opencv-")), works]))
"""


def requirements(pyproject: str) -> list[str]:
    """What the project needs to run, with the OpenCV that has windows. (No tomllib: Python 3.10 has none.)"""
    listed = re.search(r"^dependencies = \[(.*?)^\]", pyproject, re.S | re.M)[1]
    return [r.replace("opencv-python-headless", "opencv-python") for r in re.findall(r'"([^"]+)"', listed)]


def run(*args) -> None:
    print("\n> python " + " ".join(args), flush=True)
    subprocess.run([PYTHON, *args], cwd=ROOT, check=True)


def make() -> None:
    print(f"making {VENV.name} with Python {sys.version.split()[0]}", flush=True)
    subprocess.run([sys.executable, "-m", "venv", VENV], check=True)


def main() -> int:
    if not PYTHON.exists():
        make()
    version, there, works = json.loads(subprocess.run([PYTHON, "-"], input=LOOK, cwd=ROOT, stdout=subprocess.PIPE,
                                                      text=True, check=True).stdout)
    if version != (mine := "%d.%d" % sys.version_info[:2]):
        sys.exit(f"stopped: {VENV.name} was made with Python {version}, and this is Python {mine}. To have it with "
                 f"{mine}, {AGAIN}")
    if subprocess.run([PYTHON, "-m", "pip", "--version"], cwd=ROOT, capture_output=True).returncode:
        print("it has no pip: an earlier run was stopped", flush=True)
        make()                                                # over what is there: that puts pip in
    if there and not (works and there == ["opencv-python"]):
        run("-m", "pip", "uninstall", "-y", *there)
    run("-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir",
        *requirements((ROOT / "pyproject.toml").read_text(encoding="utf-8")))
    print("\n> python -m livewall doctor", flush=True)
    code = subprocess.run([PYTHON, "-B", "-m", "livewall", "doctor"], cwd=ROOT).returncode
    print(f"\nIn every new PowerShell window, in the folder {ROOT}, type this first:\n"
          '    $env:Path = "$PWD\\.venv-desktop\\Scripts;$env:Path"')
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("\nstopped. Run this again to go on")
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        why = " ".join(map(str, e.cmd)) + " did not work" if isinstance(e, subprocess.CalledProcessError) else e
        sys.exit(f"\nstopped: {why}\nIs there internet? If yes, {AGAIN}")
