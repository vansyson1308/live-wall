"""Set up this computer for LiveWall Studio: an environment of its own, `.venv-studio`, beside whatever is there.

    py -3.11 scripts\\setup_studio.py                    needs the network, about 140 MB
    py -3.11 scripts\\setup_studio.py --pack FOLDER      also keep everything in FOLDER, for a computer without a network
    py -3.11 scripts\\setup_studio.py --from FOLDER      on that computer: the same version of Windows and Python, no network

It installs exactly the packages of scripts/studio.lock, each one checked against its checksum, and only ready-made ones:
nothing is compiled. It never touches `.venv-desktop`, a room file, `runs/` or a camera. Run it again as often as you like:
what is right stays. To get rid of the studio, delete the folder `.venv-studio`; the measuring programs do not need it.
The landmark models are not part of it: `python -m livewall studio --prepare-models`. Not tried on Windows yet.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv-studio"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
LOCK = ROOT / "scripts" / "studio.lock"
READY = VENV / "ready.txt"                                    # written last: Studio.cmd starts the studio only if it is there
WANTED = (3, 11)
ONE = "opencv-contrib-python"                                 # MediaPipe asks for this one; it has windows too
LOOK = """
import json, sys
from importlib.metadata import distributions
names, torn = set(), []
for d in distributions():
    names.add((d.metadata["Name"] or "").lower().replace("_", "-"))
    if not all(f.locate().exists() for f in d.files or () if f.suffix in (".py", ".pyd", ".so", ".dll")):
        torn.append(d.metadata["Name"])
try:
    import cv2
    works = bool(cv2.__version__)
except Exception:
    works = False
print(json.dumps(["%d.%d" % sys.version_info[:2], sorted(n for n in names if n.startswith("opencv-")), works, sorted(torn)]))
"""


class Stop(Exception):
    """What is wrong and what to do, in Vietnamese."""


def run(*args) -> None:
    print("\n> python " + " ".join(map(str, args)), flush=True)
    subprocess.run([PYTHON, *args], cwd=ROOT, check=True)


def make() -> None:
    print(f"Đang tạo {VENV.name} bằng Python {sys.version.split()[0]}", flush=True)
    subprocess.run([sys.executable, "-m", "venv", VENV], check=True)


def install(source: Path | None) -> None:
    """The packages of the lock, from the network or from a folder. Those that are there already are kept."""
    where = ["--no-index", "--find-links", source / "wheels"] if source else []
    run("-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir", "--require-hashes", "--only-binary=:all:",
        *where, "-r", LOCK)


def models(*args) -> bool:
    return subprocess.run([PYTHON, "-B", "-m", "livewall", "studio", "--prepare-models", *args], cwd=ROOT).returncode == 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Makes .venv-studio for LiveWall Studio")
    way = ap.add_mutually_exclusive_group()
    way.add_argument("--pack", type=Path, metavar="FOLDER", help="also keep packages and models in this new folder")
    way.add_argument("--from", type=Path, metavar="FOLDER", dest="source", help="take them from there, without a network")
    a = ap.parse_args(argv)
    if sys.version_info[:2] != WANTED:
        raise Stop(f"Đây là Python {sys.version.split()[0]}. Studio cần Python 3.11 bản 64 bit: tải ở python.org, cài xong thì gõ "
                   "py -3.11 scripts\\setup_studio.py")
    if sys.maxsize < 2 ** 32:
        raise Stop("Đây là Python 32 bit. MediaPipe chỉ có bản 64 bit: cài Python 3.11 bản \"Windows installer (64-bit)\"")
    if a.source and not (a.source / "wheels").is_dir():
        raise Stop(f"{a.source} không phải thư mục do --pack tạo ra: trong đó phải có thư mục wheels")
    if a.pack and a.pack.exists():
        raise Stop(f"{a.pack} đã có. Chọn một tên thư mục mới")
    READY.unlink(missing_ok=True)
    if not PYTHON.exists():
        make()
    said = subprocess.run([PYTHON, "-"], input=LOOK, cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True).stdout
    version, there, works, torn = json.loads(said.strip().splitlines()[-1])     # a broken package has a word to say before that
    if version != "%d.%d" % WANTED:
        raise Stop(f"{VENV.name} được tạo bằng Python {version}. Xóa thư mục {VENV} rồi chạy lại lệnh này")
    if subprocess.run([PYTHON, "-m", "pip", "--version"], cwd=ROOT, capture_output=True).returncode:
        make()                                                # an earlier run was stopped before pip was in
    if there and not (works and there == [ONE]):              # two of them write over each other's files
        run("-m", "pip", "uninstall", "-y", *there)
    if torn := [n for n in torn if n not in ("pip", "setuptools") and not n.startswith("opencv-")]:       # files were deleted
        run("-m", "pip", "uninstall", "-y", *torn)
    source = a.source.resolve() if a.source else None
    install(source)
    if source:
        models("--models-from", source / "models")
    if a.pack:
        run("-m", "pip", "download", "--disable-pip-version-check", "--no-cache-dir", "--require-hashes", "--only-binary=:all:",
            "-r", LOCK, "-d", a.pack.resolve() / "wheels")
        if not models("--models-to", a.pack.resolve() / "models"):
            raise Stop("Chưa tải được model. Kiểm tra mạng rồi chạy lại với một thư mục mới")
        shutil.copy(LOCK, a.pack)
        (a.pack / ".gitignore").write_text("*\n", encoding="utf-8")             # the models must never be committed
        print(f"\nĐã đóng gói vào {a.pack.resolve()}. Chép thư mục đó và thư mục dự án sang máy kia, rồi ở máy kia:\n"
              f"    py -3.11 scripts\\setup_studio.py --from {a.pack.name}")
    print("\n> python -m livewall studio --doctor", flush=True)
    code = subprocess.run([PYTHON, "-B", "-m", "livewall", "studio", "--doctor"], cwd=ROOT).returncode
    if code:
        print("\nChưa xong: các gói đã cài, nhưng máy này chưa chạy được Studio. Làm theo dòng HỎNG ở trên rồi chạy lại lệnh này")
        return code
    hands = subprocess.run([PYTHON, "-B", "-c", "import sys; from livewall.studio import models as m; "
                            "sys.exit(any(m.problem(x) for x in m.ALL.values()))"], cwd=ROOT).returncode == 0
    READY.write_text("setup_studio.py\n", encoding="utf-8")
    print(f"\nXong. Mở bằng cách bấm đúp Studio.cmd, hoặc trong PowerShell ở thư mục {ROOT}:\n"
          '    $py = ".\\.venv-studio\\Scripts\\python.exe"\n'
          "    & $py -m livewall studio --scene field --input mouse")
    print("Chơi bằng bàn tay thật:\n    & $py -m livewall studio --scene field --input hands --webcam 0" if hands else
          "Muốn chơi bằng bàn tay thật, chạy một lần khi có mạng (14 MB):\n"
          "    & $py -m livewall studio --prepare-models")
    return code


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("\nĐã dừng. Chạy lại lệnh này để làm tiếp")
    except Stop as e:
        sys.exit(f"\nDừng: {e}")
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        why = " ".join(map(str, e.cmd)) + " bị lỗi" if isinstance(e, subprocess.CalledProcessError) else e
        if any(a.startswith("--fr") for a in sys.argv):
            sys.exit(f"\nDừng: {why}\nThư mục mang tới có thể thiếu hoặc hỏng tệp: chép lại cả thư mục từ máy đã chạy --pack")
        sys.exit(f"\nDừng: {why}\nCó mạng không? Nếu có, xóa thư mục {VENV} rồi chạy lại lệnh này")
