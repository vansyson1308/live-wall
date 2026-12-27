"""Set up this computer for LiveWall Studio: an environment of its own, `.venv-studio`, beside whatever is there.

    py -3.11 scripts\\setup_studio.py                    needs the network, about 140 MB
    py -3.11 scripts\\setup_studio.py --pack FOLDER      also keep everything in FOLDER, for a computer without a network
    py -3.11 scripts\\setup_studio.py --from FOLDER      on that computer: the same version of Windows and Python, no network

It installs exactly the packages of scripts/studio.lock, each one checked against its checksum, and only ready-made ones:
nothing is compiled. It never touches `.venv-desktop`, a room file, `runs/` or a camera. Run it again as often as you like:
what is right stays, and if nothing is missing no network is needed. To get rid of the studio, delete the folder
`.venv-studio`; the measuring programs do not need it. The landmark models are not part of it: `python -m livewall studio
--prepare-models`.

    .venv-studio\\Scripts\\python.exe scripts\\setup_studio.py --check      is this environment still the right one? Reads only

Studio.cmd asks that before every start. ready.txt, written last, says what the environment was made for (`mark`): another
lock, another version of this script or another kind of Python is not it, and neither is one whose packages are not the ones
of the lock or have lost a file.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from importlib.metadata import distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv-studio"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
LOCK = ROOT / "scripts" / "studio.lock"
READY = VENV / "ready.txt"                                    # written last: Studio.cmd starts the studio only with a right one
SETUP = 2                                                     # goes up when this script makes something that it did not make before
WANTED = (3, 11)
ONE = "opencv-contrib-python"                                 # MediaPipe asks for this one; it has windows too
OWN = "pip", "setuptools"                                     # they come with Python, no lock names them


class Stop(Exception):
    """What is wrong and what to do, in Vietnamese."""


# ------------------------------------------------ what is there, and what should be
def plain(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name or "").lower()


def locked() -> dict[str, str]:
    """{package: version} of the lock."""
    return {plain(n): v for n, v in re.findall(r"^([\w.-]+)==(\S+)", LOCK.read_text(encoding="utf-8"), re.M)}


def mark() -> dict:
    """What an environment that this script makes now is made for."""
    text = LOCK.read_bytes().replace(b"\r\n", b"\n")           # another editor or a ZIP file changes no package
    return {"setup": SETUP, "lock": hashlib.sha256(text).hexdigest(), "python": "%d.%d" % WANTED, "system": sysconfig.get_platform()}


def look(deep: bool = False) -> dict:
    """The environment of the Python that runs this: `--look` and `--check` are for the one of the studio. deep: also what is
    in the files, and does OpenCV start? Without it a file counts by its name and size."""
    packages, torn = {}, []
    for d in distributions():
        name, at = plain(d.metadata["Name"]), str(getattr(d, "_path", ""))
        if not name or os.path.basename(at).startswith("~"):  # pip was stopped while it took this one out
            continue
        packages[name] = d.version
        files = d.files or []                                 # its list names itself and ends with a line: one that is empty or cut short does not
        whole = any(f.name == "RECORD" for f in files) and (d.read_text("RECORD") or "").endswith("\n")
        if not whole or not all(_whole(f, deep) for f in files if "__pycache__" not in f.parts):
            torn.append(name)
    works = None
    if deep:
        try:
            import cv2
            works = bool(cv2.__version__)
        except Exception:                                     # half a package can fail in any way
            works = False
    return {"python": "%d.%d" % sys.version_info[:2], "system": sysconfig.get_platform(), "packages": packages, "torn": sorted(torn),
            "works": works}


def _whole(f, deep: bool) -> bool:
    """Is a file that a package came with still there as it came?"""
    at = f.locate()
    try:
        if f.size is not None and os.stat(at).st_size != f.size or f.size is None and not os.path.exists(at):
            return False
        if not deep or f.hash is None or f.hash.mode != "sha256":
            return True
        import base64
        with open(at, "rb") as data:
            digest = hashlib.sha256(data.read()).digest()
        return base64.urlsafe_b64encode(digest).decode().rstrip("=") == f.hash.value
    except OSError:
        return False


def wrong(found: dict) -> str | None:
    """Why the studio must not be started from what look() found, in Vietnamese; None: it is the right one."""
    try:
        there = json.loads(READY.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "lần cài trước chưa xong"
    except (OSError, ValueError):                             # up to round 5 it held one word
        return "môi trường này do bản cài cũ tạo ra"
    want = mark()
    if not isinstance(there, dict) or there.get("setup") != want["setup"]:
        return "môi trường này do bản cài khác tạo ra"
    if there.get("lock") != want["lock"]:
        return "danh sách gói của Studio đã đổi từ lần cài trước"
    if there != want or (found["python"], found["system"]) != (want["python"], want["system"]):
        return f"môi trường này dùng Python {found['python']} {found['system']}, Studio cần Python {want['python']} bản 64 bit"
    return amiss(found)


def amiss(found: dict) -> str | None:
    """The packages alone."""
    has, want = found["packages"], locked()
    if lack := sorted(n for n in want if n not in has):
        return f"thiếu gói {', '.join(lack)}"
    if other := sorted(f"{n} {has[n]}" for n, v in want.items() if has[n] != v):
        return f"gói không đúng bản: {', '.join(other)}"
    if more := sorted(n for n in has if n.startswith("opencv-") and n != ONE):
        return f"thừa gói {', '.join(more)}"                  # two of them write over each other's files
    if torn := sorted(set(found["torn"]) & set(want)):
        return f"gói thiếu hoặc hỏng tệp: {', '.join(torn)}"
    return None


def ask() -> dict | None:
    """look(), by the environment's own Python. None: that one does not start."""
    try:
        done = subprocess.run([PYTHON, "-B", Path(__file__).resolve(), "--look"], cwd=ROOT, stdout=subprocess.PIPE, text=True,
                              encoding="utf-8")
        return json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 else None     # a broken package has a word to
    except (OSError, ValueError, IndexError):                                                         # say before that
        return None


# ------------------------------------------------ the steps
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
    way.add_argument("--check", action="store_true", help="only look, with the Python of .venv-studio: 0 if it is the right one")
    way.add_argument("--look", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.look:
        print(json.dumps(look(deep=True)))
        return 0
    if a.check:
        why = wrong(look())
        print(f"Phải cài lại hoặc sửa .venv-studio: {why}" if why else "Bản cài .venv-studio: đúng bản, còn nguyên")
        return int(why is not None)
    if sys.version_info[:2] != WANTED:
        raise Stop(f"Đây là Python {sys.version.split()[0]}. Studio cần Python 3.11 bản 64 bit: tải ở python.org, cài xong thì gõ "
                   "py -3.11 scripts\\setup_studio.py")
    if sys.maxsize < 2 ** 32:
        raise Stop("Đây là Python 32 bit. MediaPipe chỉ có bản 64 bit: cài Python 3.11 bản \"Windows installer (64-bit)\"")
    if os.name == "nt" and sysconfig.get_platform() != "win-amd64":
        raise Stop(f"Đây là Python cho {sysconfig.get_platform()}. Các gói của Studio chỉ có cho win-amd64: cài Python 3.11 bản "
                   "\"Windows installer (64-bit)\"")
    if a.source and not (a.source / "wheels").is_dir():
        raise Stop(f"{a.source} không phải thư mục do --pack tạo ra: trong đó phải có thư mục wheels")
    if a.pack and a.pack.exists():
        raise Stop(f"{a.pack} đã có. Chọn một tên thư mục mới")
    READY.unlink(missing_ok=True)
    if not PYTHON.exists():
        make()
    found = ask()
    if found is None:                                         # the Python that it was made with is gone, or the file is broken
        PYTHON.unlink(missing_ok=True)
        make()
        found = ask()
        if found is None:
            raise Stop(f"Python trong {VENV} không chạy được. Xóa thư mục đó rồi chạy lại lệnh này")
    if (found["python"], found["system"]) != ("%d.%d" % WANTED, sysconfig.get_platform()):
        raise Stop(f"{VENV.name} được tạo bằng Python {found['python']} {found['system']}. Xóa thư mục {VENV} rồi chạy lại lệnh này")
    if subprocess.run([PYTHON, "-m", "pip", "--version"], cwd=ROOT, capture_output=True).returncode:
        make()                                                # an earlier run was stopped before pip was in
    there = sorted(n for n in found["packages"] if n.startswith("opencv-"))
    if there and not (found["works"] and there == [ONE]):     # two of them write over each other's files
        run("-m", "pip", "uninstall", "-y", *there)
    if torn := [n for n in found["torn"] if n not in OWN and not n.startswith("opencv-")]:                # files were deleted
        run("-m", "pip", "uninstall", "-y", *torn)
    source = a.source.resolve() if a.source else None
    if amiss(ask() or found) is None:                         # so nobody asks the network for anything
        print("\nMọi gói đã có và còn nguyên: không cài gì thêm, không cần mạng", flush=True)
    else:
        install(source)
        if why := amiss(ask() or found):
            raise Stop(f"Cài xong mà vẫn còn {why}. Chạy lại lệnh này. Nếu vẫn vậy, xóa thư mục {VENV} rồi chạy lại")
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
    READY.write_text(json.dumps(mark(), indent=1) + "\n", encoding="utf-8")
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
