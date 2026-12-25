"""Installing and starting the studio without a network, a window or a device: pip and the new environment are imitated. The
script was run for real on Linux, also without a network (docs/STUDIO.md); never on Windows."""
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from livewall.__main__ import build_parser
from livewall.studio import cli, menu, models, wall
from livewall.studio.scenes import ORDER

ROOT = Path(__file__).resolve().parents[1]
LOCK = (ROOT / "scripts" / "studio.lock").read_text(encoding="utf-8")


@pytest.fixture
def setup(tmp_path, monkeypatch):
    (tmp_path / "scripts").mkdir()
    for name in ("setup_studio.py", "studio.lock"):
        (tmp_path / "scripts" / name).write_bytes((ROOT / "scripts" / name).read_bytes())
    spec = importlib.util.spec_from_file_location("setup_studio", tmp_path / "scripts" / "setup_studio.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "WANTED", sys.version_info[:2])
    return module


def steps(setup, monkeypatch, there=(), works=True, version=None, pip=True, args=()):
    done, version = [], version or "%d.%d" % sys.version_info[:2]

    def run(cmd, input=None, **k):
        assert "shell" not in k and k.get("cwd") in (None, setup.ROOT)
        if input:
            return SimpleNamespace(stdout=json.dumps([version, list(there), works]))
        if cmd[-1] == "--version":
            return SimpleNamespace(returncode=not pip)
        done.append(" ".join(map(str, cmd[1:])))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(setup.subprocess, "run", run)
    assert setup.main(list(args)) == 0
    return done


# ------------------------------------------------ the script
def test_it_makes_its_own_environment_and_takes_only_what_the_lock_names(setup, monkeypatch, capsys):
    done = steps(setup, monkeypatch)
    assert done[0] == f"-m venv {setup.ROOT / '.venv-studio'}" and len(done) == 3
    assert "--require-hashes" in done[1] and "--only-binary=:all:" in done[1] and done[1].endswith("studio.lock")
    assert done[2] == "-B -m livewall studio --doctor"
    assert "desktop" not in " ".join(done)
    assert "Studio.cmd" in capsys.readouterr().out


def test_a_second_opencv_is_taken_out_and_the_right_one_alone_stays(setup, monkeypatch):
    setup.PYTHON.parent.mkdir(parents=True)
    setup.PYTHON.touch()
    assert not any("uninstall" in s or "venv" in s.split()[1] for s in steps(setup, monkeypatch, [setup.ONE]))
    both = steps(setup, monkeypatch, ["opencv-contrib-python", "opencv-python-headless"])
    assert both[0] == "-m pip uninstall -y opencv-contrib-python opencv-python-headless" and "install" in both[1]
    assert "uninstall" in steps(setup, monkeypatch, [setup.ONE], works=False)[0]


def test_another_python_or_an_old_environment_is_told_and_nothing_is_done(setup, monkeypatch):
    monkeypatch.setattr(setup, "WANTED", (2, 7))
    with pytest.raises(setup.Stop, match="Studio cần Python 3.11"):
        setup.main([])
    monkeypatch.setattr(setup, "WANTED", sys.version_info[:2])
    with pytest.raises(setup.Stop, match="Xóa thư mục"):
        steps(setup, monkeypatch, version="3.7")


def test_a_pack_is_made_and_used_without_the_network(setup, monkeypatch, tmp_path):
    pack = tmp_path / "pack"
    monkeypatch.setattr(setup.shutil, "copy", lambda a, b: None)
    done = steps(setup, monkeypatch, args=("--pack", str(pack)))
    assert any("pip download" in s and "--require-hashes" in s for s in done) and any("--models-to" in s for s in done)
    with pytest.raises(setup.Stop, match="wheels"):
        setup.main(["--from", str(pack)])
    (pack / "wheels").mkdir(parents=True)
    done = steps(setup, monkeypatch, args=("--from", str(pack)))
    assert "--no-index --find-links" in done[1] and any("--models-from" in s for s in done)
    with pytest.raises(setup.Stop, match="tên thư mục mới"):
        setup.main(["--pack", str(pack)])


def test_the_lock_has_one_opencv_checksums_for_everything_and_the_version_the_program_checks():
    names = re.findall(r"^([A-Za-z0-9-]+)==(\S+) \\$", LOCK, re.M)
    assert len(names) > 20 and [n for n, _ in names if "opencv" in n] == ["opencv-contrib-python"]
    assert dict(names)["mediapipe"] == models.MEDIAPIPE
    for part in re.split(r"^\S+==", LOCK, flags=re.M)[1:]:
        assert re.search(r"--hash=sha256:[0-9a-f]{64}", part)
    assert not {"ultralytics", "torch", "pytest"} & {n.lower() for n, _ in names}


# ------------------------------------------------ the double click
def test_the_launcher_is_plain_and_changes_no_protection_of_windows():
    raw = (ROOT / "Studio.cmd").read_bytes()
    assert raw.count(b"\r\n") == raw.count(b"\n") > 10 and not raw.startswith(b"\xef\xbb\xbf")
    code = raw.decode("utf-8")
    assert 'cd /d "%~dp0"' in code and "-m livewall studio --menu" in code and "setup_studio.py" in code
    assert not re.search(r"powershell|ExecutionPolicy|reg add|runas|desktop\\", code, re.I)
    for label in re.findall(r"goto (\w+)", code):
        assert f":{label}\r\n" in code


def ask(replies, screens=((0, 0, 1366, 768), (1366, 0, 1280, 720)), monkeypatch=None):
    monkeypatch.setattr(wall, "screens", lambda: list(screens))
    replies, said = iter(replies), []

    def reply(_):
        try:
            return next(replies)
        except StopIteration:
            raise EOFError from None
    return menu.ask(build_parser().parse_args(["studio", "--menu"]), reply, said.append), said


def test_the_menu_starts_with_the_mouse_on_the_laptop(monkeypatch):
    a, said = ask(["", "", ""], monkeypatch=monkeypatch)
    assert (a.input, a.scene, a.display, a.webcam) == ("mouse", "field", None, None)
    assert any("Vũ điệu lực hút" in s for s in said)


def test_the_menu_takes_a_camera_and_a_wall_only_when_they_are_chosen(monkeypatch):
    a, said = ask(["3", "x", "9", "1", "1", "2"], monkeypatch=monkeypatch)
    assert (a.input, a.scene, a.webcam, a.display) == ("hands", ORDER[0], 1, 1)
    assert any("Đang đo R4" in s for s in said)
    a, _ = ask(["2", ""], monkeypatch=monkeypatch)
    assert a.tour and a.input == "script" and a.display is None
    assert ask([], monkeypatch=monkeypatch)[0] is None
    a, said = ask(["", ""], screens=((0, 0, 1366, 768),), monkeypatch=monkeypatch)
    assert a.display is None and any("một màn hình" in s for s in said)


# ------------------------------------------------ the command
@pytest.mark.parametrize("args, why", [
    (["--tour"], "--input script"), (["--webcam", "0"], "--input hands"), (["--headless"], "--self-test")])
def test_options_that_do_not_go_together_are_refused(args, why, capsys):
    assert cli.main(build_parser().parse_args(["studio", *args])) == 2
    assert why in capsys.readouterr().err


def test_the_wall_is_taken_only_after_a_yes_typed_by_a_person_and_never_the_laptop(monkeypatch, tmp_path):
    for name in ("TMPDIR", "TMP"):
        monkeypatch.setenv(name, str(tmp_path))                # another folder than that of a real projector
    monkeypatch.setattr(wall, "screens", lambda: [(0, 0, 1366, 768), (-1280, 0, 1280, 720)])
    monkeypatch.setattr(wall.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    with wall.taken(1, ask=lambda q: "c") as box:
        assert box == (-1280, 0, 1280, 720)                    # a projector on the left has a negative place
        with pytest.raises(wall.Refused, match="đang giữ máy chiếu"):
            with wall.taken(1, ask=lambda q: "c"):
                pass                                          # the lock of all LiveWall programs
    for reply in ("", "k", "n", "không"):
        with pytest.raises(wall.Refused, match="Chưa lấy"):
            with wall.taken(1, ask=lambda q, r=reply: r):
                pass
    with pytest.raises(wall.Refused, match="màn hình chính"):
        with wall.taken(0, ask=lambda q: "c"):
            pass
    with pytest.raises(wall.Refused, match="Extend"):
        with wall.taken(2, ask=lambda q: "c"):
            pass
    monkeypatch.setattr(wall.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    with pytest.raises(wall.Refused, match="gõ đồng ý"):
        with wall.taken(1, ask=lambda q: "c"):
            pass
    monkeypatch.setattr(wall.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    with pytest.raises(RuntimeError), wall.taken(1, ask=lambda q: "c"):
        raise RuntimeError("a crash in the middle")
    with wall.taken(1, ask=lambda q: "c"):
        pass                                                  # ... gave it back


def test_doctor_opens_nothing_and_ends_with_one_verdict(monkeypatch, capsys):
    import cv2

    from livewall.studio import doctor
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: pytest.fail("a camera was opened"))
    code = cli.main(build_parser().parse_args(["studio", "--doctor"]))
    out = capsys.readouterr().out
    assert code in (0, 1) and out.count("KẾT LUẬN") == 1
    for result, thing, _, do in doctor.checks():
        assert do or result == doctor.GOOD, thing              # every problem comes with one step


def test_git_does_not_see_the_environment_and_the_font_goes_with_the_package():
    assert ".venv-studio/" in (ROOT / ".gitignore").read_text().split()
    assert '"livewall.studio" = ["font/*"]' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "Be Vietnam Pro" in (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert (ROOT / "livewall/studio/font/OFL.txt").exists()
