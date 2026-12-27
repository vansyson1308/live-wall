"""Every command line that the documents tell the operator to type must be one that the program takes."""
import re
import shlex
from pathlib import Path

import pytest

from livewall import app, hardware
from livewall.__main__ import build_parser, main

ROOT = Path(__file__).parent.parent
DOCS = ("README.md", "docs/HARDWARE_RUNBOOK.md", "docs/LATENCY_MEASUREMENT.md", "docs/HANDOFF.md",
        "docs/STUDY_PROTOCOL.md", "docs/BUOI_DO.md", "docs/BAI_HOC_DINH_QUY_DAO.md", "integrations/penumbra/README.md",
        "integrations/penumbra/studio/README.md", "docs/STUDIO.md", "docs/studio/PHIEU_THU_MAY_CHIEU.md")
START = "python -m livewall"
PLACEHOLDER = re.compile(r"<[^<>]+>|\b[A-Z][A-Z_]*(?:\.[A-Z]+)?\b|(?<=[ ,=])[xywhXYWHUV](?=[, ]|$)")


def commands(text: str) -> list[str]:
    """The command lines in a text: `inline code`, also over a line end, and lines of their own up to a comment."""
    found = []

    def take(code):
        body = " ".join(code[1].split())
        found.append(body) if body.startswith(START) else None
        return code[0] if START in body and not body.startswith(START) else ""
    fence = re.compile(r"^\s*```.*?^\s*```", re.S | re.M)
    rest = re.sub(r"`([^`]+)`", take, fence.sub("", text))
    for code in [*fence.findall(text), rest]:
        code = re.sub(r"[\\`]\n\s*", " ", code)               # a line that goes on, in bash and in PowerShell
        found += [START + m[1] for m in re.finditer(START + r"([^\n#]*)", code)]
    return found


def filled(command: str) -> list[str]:
    """The arguments, with a number where the reader has to put something: files can be called 60 too."""
    return shlex.split(PLACEHOLDER.sub("60", command))[len(START.split()):]


def read(doc: str) -> str:
    """The studio has a python of its own, named in two ways."""
    return re.sub(r"(& \$py|\.\\\.venv-studio\\Scripts\\python\.exe) -m livewall", lambda m: START, (ROOT / doc).read_text(encoding="utf-8"))


ALL = [(doc, c) for doc in DOCS for c in commands(read(doc))]


def test_the_commands_are_found():
    text = ("Do:\n```bash\npython -m livewall bench   # all\n```\nthen `python -m livewall app --g2g\n   --display 1`, "
            "or\n    python -m livewall g2g --video FILE --led-roi x,y,w,h\nand `app --g2g` with `<median>`.\n"
            "   ```\n   python -m livewall app --projector room.json `\n     --motion-to-photon-ms <median>\n   ```\n")
    got = [filled(c) for c in commands(text)]
    assert sorted(got) == sorted([["bench"], ["app", "--g2g", "--display", "1"],
                                  ["g2g", "--video", "60", "--led-roi", "60,60,60,60"],
                                  ["app", "--projector", "room.json", "--motion-to-photon-ms", "60"]])
    for doc in DOCS:
        written = read(doc).count(START)
        assert len([d for d, _ in ALL if d == doc]) == written, f"a command of {doc} was not understood by this test"
    assert len(ALL) >= 20


@pytest.mark.parametrize("doc, command", ALL)
def test_a_documented_command_is_one_the_program_takes(doc, command, monkeypatch):
    args = filled(command)
    try:
        a = build_parser().parse_args(args)
    except SystemExit as e:
        assert e.code == 0 and "--help" in args, f"{doc}: {command}"
        return
    if a.cmd == "app":                                        # which options go together is checked after the parser
        monkeypatch.setattr(app, "cli_main", lambda a: 0)
        monkeypatch.setattr(hardware, "app_main", lambda a: 0)
        with pytest.raises(SystemExit) as e:
            main(args)
        assert e.value.code == 0, f"{doc}: {command}"
