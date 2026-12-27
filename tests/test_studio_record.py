"""livewall/studio/record.py: which program, which computer, which screens and which camera a number belongs to."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from livewall.studio import models, record

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def copy(tmp_path):
    """The files that a run of the studio uses, without Git and without the referee."""
    root = tmp_path / "bản chép"
    for name in ("livewall", "scripts", "tools"):
        shutil.copytree(ROOT / name, root / name, ignore=shutil.ignore_patterns("__pycache__", "synth", "metrics", "bench.py", "feasibility.py"))
    shutil.copy(ROOT / "Studio.cmd", root)
    return root


def test_the_same_program_has_the_same_number_from_git_and_from_a_zip_file(copy):
    want = record.code()
    assert len(want) == 64 and record.code(copy) == want
    for f in copy.rglob("*.py"):                              # Git for Windows writes other line ends
        f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert record.code(copy) == want
    said = record.revision(copy)
    assert said["code"] == want and said["commit"] is None and "ZIP" in said["why"]


@pytest.mark.parametrize("name", ["livewall/studio/scenes/field.py", "livewall/projector_lock.py", "scripts/studio.lock", "Studio.cmd", "tools/studio_report.py",
                                  "livewall/studio/font/atlas.json", "livewall/studio/font/atlas.png"])
def test_another_program_has_another_number(copy, name):
    (copy / name).write_bytes((copy / name).read_bytes() + b"\n# one word more\n")
    assert record.code(copy) != record.code()


def test_every_file_that_a_running_studio_loads_is_in_the_number_and_the_referee_is_not_read():
    """What it loads, asked of a new Python: a file that is added later must be in it too."""
    ask = ("import json, sys; from livewall.studio import app, record, panel, cli, menu, scenes, selftest, tours, window_cv; "
           "print(json.dumps([getattr(m, '__file__', None) for n, m in sys.modules.items() if n.split('.')[0] == 'livewall']))")
    done = subprocess.run([sys.executable, "-c", ask], cwd=ROOT, capture_output=True, text=True, check=True)
    loaded = {Path(f).resolve().relative_to(ROOT).as_posix() for f in json.loads(done.stdout) if f}
    assert "livewall/studio/engine.py" in loaded <= set(record.files())
    assert not [f for f in record.files() if f.startswith(tuple(f"livewall/{x}" for x in record.REFEREE))]


def test_every_other_file_that_a_lesson_opens_is_in_the_number():
    """Seen by Python itself: which files of this project does a lesson open, drawn once? The packages are not of it, also where
    `.venv-studio` lies in the folder of the project, as on the laptop: the note names them by their versions."""
    ask = ("import json, sys; seen = []; sys.addaudithook(lambda e, a: seen.append(str(a[0])) if e == 'open' else None); "
           "from livewall.studio import selftest; from livewall.studio.render_cpu import CPU; "
           "selftest.response('light', CPU((320, 180)), 1); print(json.dumps(seen))")
    done = subprocess.run([sys.executable, "-c", ask], cwd=ROOT, capture_output=True, text=True, check=True)
    opened = {Path(ROOT, f).resolve() for f in json.loads(done.stdout.splitlines()[-1])}
    ours = {p.relative_to(ROOT).as_posix() for p in opened if ROOT in p.parents and Path(sys.prefix).resolve() not in p.parents and p.is_file()}
    assert "livewall/studio/font/atlas.png" in ours and not {f for f in ours if "__pycache__" not in f} - set(record.files())


def test_a_change_that_is_not_in_the_commit_is_named(tmp_path):
    root = tmp_path / "kho"
    (root / "livewall" / "studio").mkdir(parents=True)
    file = root / "livewall" / "studio" / "a.py"
    file.write_text("x = 1\n")

    def git(*words):
        subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *words], check=True, capture_output=True)
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "one")
    clean = record.revision(root)
    assert clean["changed files"] == clean["files that are not in the commit"] == [] and len(clean["commit"]) >= 40 and len(clean["tree"]) >= 40
    file.write_text("x = 2\n")
    dirty = record.revision(root)
    assert dirty["changed files"] == ["livewall/studio/a.py"] and dirty["commit"] == clean["commit"] and dirty["code"] != clean["code"]
    (root / "livewall" / "studio" / "mới.py").write_text("y = 1\n")
    (root / "thư riêng.txt").write_text("nobody's business\n")
    new = record.revision(root)
    assert new["files that are not in the commit"] == ["livewall/studio/mới.py"] and "thư" not in json.dumps(new, ensure_ascii=False)


def test_what_is_not_known_is_said_and_nothing_is_guessed(monkeypatch):
    def broken():
        raise OSError("no registry")
    monkeypatch.setattr(record, "_processor", broken)
    monkeypatch.setattr(record, "_memory", lambda: None)
    said = record.machine()
    assert said["processor"] is None and {"processor", "memory GB"} <= set(said["not known"]) and said["cores"] >= 1


def test_no_name_of_the_computer_or_of_a_folder_is_in_a_note():
    note = json.dumps(record.about(record.plain(["tool", "C:\\Users\\somebody\\room.json", "/home/somebody/x"])), ensure_ascii=False)
    import platform
    assert "somebody" not in note and str(ROOT) not in note and str(Path.home()) not in note
    assert f'"{platform.node()}"' not in note
    assert '"command": "tool room.json x"' in note


@pytest.mark.parametrize("said, told", [
    (r"Mất camera: C:\Users\Nguyen Van A\AppData\Local\x.dll không mở được", "Mất camera: x.dll không mở được"),
    (r"No such file: 'C:\\Users\\An\\kho\\hand_landmarker.task'", "No such file: 'hand_landmarker.task'"), (r"không ghi được vào C:\Users\An", "không ghi được vào <folder>"),
    (r"\\server\lop hoc\a.png hỏng", "a.png hỏng"), ("C:/Users/An/x.dll", "x.dll"), ("open /home/an/kho/a.py failed", "open a.py failed"),
    ("/home/an/kho", "<folder>"), ("C:/Users/Nguyen Van A/x.task", "x.task"), (r"\\?\C:\Users\An Binh\x.dll", "x.dll"), ("file:///home/an/x.so", "x.so"),
    (r"ở C:\Users\Nguyen Van A", "ở <folder>"), ("error:/home/an/x/y.so: gone", "error:y.so: gone"), (r"(C:\Users\An\x.dll), tiếp", "(x.dll), tiếp"),
    ("/home/nguyen van b/kho x/a.py failed", "a.py failed"), ("in /home/Nguyen Van B, no space left", "in <folder>, no space left"),
    (r"OpenCV D:\a\opencv\src\cap.cpp:166: error", "OpenCV cap.cpp:166: error"), ("/srv/Lop cua An/live-wall/livewall/studio/app.py:12", "app.py:12"),
    ("in /srv/Lop cua An/live-wall: gone", "in <folder>: gone"),
    ("GeForce RTX 3050 (OEM)/PCIe/SSE2", None), ("có/không, 30/60", None), ("tools/studio_report.py pilot --hands 2", None), ("15,08 hình/giây", None), ("AMD Radeon(TM) R7/PCIe/SSE2", None),
    ("https://example.org/a/b.html", None), ("Mesa/X.org / llvmpipe (LLVM 17, 256 bits)", None), ("light 1: 30.0, needs >= 30", None)])
def test_no_folder_of_anybody_is_in_what_a_report_holds(said, told, monkeypatch):
    monkeypatch.setattr(record.Path, "home", lambda: Path("/home/Nguyen Van B"))
    monkeypatch.setattr(record, "ROOT", Path("/srv/Lop cua An/live-wall"))
    assert record.nowhere({"a": [said, 3.5, None, True]}) == {"a": [told or said, 3.5, None, True]}


def test_a_camera_is_told_with_its_mode_and_the_model_that_really_is_there(monkeypatch):
    assert record.camera(None) is None and record.camera(SimpleNamespace(kind="mouse")) is None
    eyes = SimpleNamespace(kind="camera", what="hands", index=1, mode={"size": "1280x720"}, mirror=True)
    monkeypatch.setattr(models, "problem", lambda m: None)
    said = record.camera(eyes)
    assert said["mode"] == {"size": "1280x720"} and said["model"]["sha256"] == models.ALL["hands"].sha256 and "why" not in said
    monkeypatch.setattr(models, "problem", lambda m: "sai mã")
    assert record.camera(eyes)["model"] | {"file": ""} == {"file": "", "sha256": None, "why": "sai mã"}
    assert "why" in record.camera(SimpleNamespace(kind="camera", what="hands", index=1, mode=None))


def test_windows_that_tell_nothing_do_not_stop_a_measurement():
    def broken():
        raise RuntimeError("no context")
    w = SimpleNamespace(name="OpenGL", wall=None, lost_wall=False, about=broken)
    assert record.windows(w) == {"renderer": "OpenGL", "wall": False, "wall lost": False, "why": "the window does not say what draws, and on which screens"}
    assert record.windows(None)["renderer"] is None


@pytest.mark.skipif(sys.platform not in ("win32", "linux"), reason="the two systems whose words are known")
def test_this_computer_says_what_it_is():
    """On Windows it is the registry and two calls of the kernel; a mistake in them would only show as a missing number."""
    said = record.machine()
    assert len(said["processor"]) > 3 and 1 < said["memory GB"] < 10_000 and "processor" not in said.get("not known", {})
    if sys.platform == "win32":
        record._power()                                       # a server may not know it, but the question itself has no fault
