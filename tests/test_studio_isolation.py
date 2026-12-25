"""The studio beside the measuring programs: none of them loads it, and it is found under its own command."""
import subprocess
import sys
from pathlib import Path

import pytest

from livewall.__main__ import build_parser

ROOT = Path(__file__).resolve().parents[1]


def test_no_other_command_loads_anything_of_the_studio():
    """Not even the names of its options: a mistake in the studio must not stop a measurement."""
    code = ("import sys\n"
            "class Refuse:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.startswith(('livewall.studio', 'mediapipe', 'moderngl', 'glfw')):\n"
            "            raise SystemExit('loaded ' + name)\n"
            "sys.meta_path.insert(0, Refuse())\n"
            "from livewall import app, demo, hardware, scalecheck\n"
            "from livewall.__main__ import build_parser, main\n"
            "p = build_parser()\n"
            "p.format_help()\n"
            "p.parse_args(['bench', '--quiet'])\n"
            "try:\n"
            "    main(['app', '--help'])\n"
            "except SystemExit as e:\n"
            "    assert not e.code, e.code\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_studio_has_its_options_help_and_mistakes(capsys):
    p = build_parser()
    for _ in range(2):                                        # asked twice: the options are added once
        a = p.parse_args(["studio", "--scene", "field", "--input", "hands", "--webcam", "1"])
        assert (a.cmd, a.scene, a.input, a.webcam, a.display) == ("studio", "field", "hands", 1, None)
    with pytest.raises(SystemExit):
        p.parse_args(["studio", "--scene", "nothing"])
    assert "--scene" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        build_parser().parse_args(["studio", "--help"])
    assert e.value.code == 0 and "--prepare-models" in capsys.readouterr().out
