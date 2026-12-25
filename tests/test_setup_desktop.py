"""scripts/setup_desktop.py without a network: pip and the new environment are imitated here. The script itself was run
for real on Linux (PR text), never on Windows."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parent.parent


@pytest.fixture
def setup(tmp_path):
    """The script in a folder of its own, with the project's pyproject.toml beside it."""
    (tmp_path / "scripts").mkdir()
    copy = tmp_path / "scripts" / "setup_desktop.py"
    copy.write_bytes((ROOT / "scripts" / "setup_desktop.py").read_bytes())
    (tmp_path / "pyproject.toml").write_bytes((ROOT / "pyproject.toml").read_bytes())
    spec = importlib.util.spec_from_file_location("setup_desktop", copy)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _steps(setup, monkeypatch, there, works=True, fails=None, version=None, pip=True) -> tuple[list[str], int]:
    """What it runs in the new environment when these OpenCV packages are in it, and its exit code."""
    steps, version = [], version or "%d.%d" % sys.version_info[:2]

    def run(cmd, input=None, **k):
        assert "shell" not in k and k.get("cwd") in (None, setup.ROOT)
        if input:
            return SimpleNamespace(stdout=json.dumps([version, there, works]))
        if cmd[-1] == "--version":
            return SimpleNamespace(returncode=not pip)
        steps.append(" ".join(map(str, cmd[1:])))
        if fails and fails in steps[-1]:
            raise subprocess.CalledProcessError(1, cmd)
        return SimpleNamespace(returncode=1 if "doctor" in cmd else 0)
    monkeypatch.setattr(setup.subprocess, "run", run)
    return steps, setup.main()


def test_it_asks_for_what_the_project_needs_with_exactly_one_opencv(setup):
    tomllib = pytest.importorskip("tomllib")
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    needs, got = tomllib.loads(text)["project"]["dependencies"], setup.requirements(text)
    assert len(got) == len(needs) and [r for r in got if "opencv" in r] == ["opencv-python>=4.8"]
    assert [r for r in needs if "opencv" not in r] == [r for r in got if "opencv" not in r]


@pytest.mark.parametrize("there, works, taken_out", [
    ([], False, None), (["opencv-python"], True, None), (["opencv-python"], False, "opencv-python"),
    (["opencv-python-headless"], True, "opencv-python-headless"),
    (["opencv-python", "opencv-python-headless"], True, "opencv-python opencv-python-headless")])
def test_the_steps(setup, monkeypatch, there, works, taken_out):
    steps, code = _steps(setup, monkeypatch, there, works)
    assert steps[0] == f"-m venv {setup.ROOT / '.venv-desktop'}" and code == 1        # what doctor said
    assert steps[1:-2] == ([f"-m pip uninstall -y {taken_out}"] if taken_out else [])
    assert steps[-2].startswith("-m pip install") and steps[-2].count("opencv") == 1 and "headless" not in steps[-2]
    assert "--no-cache-dir" in steps[-2]                              # nothing outside the folder is written
    assert steps[-1] == "-B -m livewall doctor"


def test_a_second_time_it_keeps_the_environment(setup, monkeypatch, capsys):
    _there(setup)
    steps, _ = _steps(setup, monkeypatch, ["opencv-python"])
    assert not any("venv" in s for s in steps) and len(steps) == 2
    out = capsys.readouterr().out
    assert '$env:Path = "$PWD\\.venv-desktop\\Scripts;$env:Path"' in out and f"in the folder {setup.ROOT}, type" in out


def _there(setup):
    setup.PYTHON.parent.mkdir(parents=True)
    setup.PYTHON.touch()


def test_an_environment_that_ctrl_c_left_without_pip_is_finished(setup, monkeypatch, capsys):
    _there(setup)
    steps, _ = _steps(setup, monkeypatch, [], pip=False)
    assert steps[0] == f"-m venv {setup.VENV}" and steps[1].startswith("-m pip install")
    assert "an earlier run was stopped" in capsys.readouterr().out and setup.PYTHON.exists()


def test_an_environment_of_another_python_is_not_kept_silently(setup, monkeypatch):
    _there(setup)
    with pytest.raises(SystemExit) as e:
        _steps(setup, monkeypatch, ["opencv-python"], version="3.7")
    mine = "%d.%d" % sys.version_info[:2]
    assert f"was made with Python 3.7, and this is Python {mine}" in e.value.code
    assert f"delete the folder {setup.VENV} and run this again" in e.value.code and setup.PYTHON.exists()


def test_the_last_words_say_what_to_do_in_plain_words(setup):
    """The script itself in a process of its own, with an environment that cannot start: as without a network."""
    _there(setup)
    p = subprocess.run([sys.executable, setup.ROOT / "scripts" / "setup_desktop.py"], capture_output=True, text=True,
                       timeout=60)
    assert p.returncode == 1 and "Traceback" not in p.stderr
    assert p.stderr.splitlines()[-1] == f"Is there internet? If yes, delete the folder {setup.VENV} and run this again"


def test_a_step_that_fails_stops_it(setup, monkeypatch):
    with pytest.raises(subprocess.CalledProcessError):
        _steps(setup, monkeypatch, [], fails="pip install")


def test_the_question_to_the_new_environment_is_one_that_python_can_answer(setup):
    p = subprocess.run([sys.executable, "-"], input=setup.LOOK, capture_output=True, text=True, timeout=60)
    version, there, works = json.loads(p.stdout)
    assert version == "%d.%d" % sys.version_info[:2] and works and all(n.startswith("opencv-") for n in there)


def test_git_does_not_see_the_environment():
    assert ".venv-desktop/" in (ROOT / ".gitignore").read_text().split()
