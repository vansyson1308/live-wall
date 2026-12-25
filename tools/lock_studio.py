"""Write scripts/studio.lock: the exact packages of the studio's environment with the checksums that PyPI lists for them.

    python tools/lock_studio.py > scripts/studio.lock

Only for whoever changes a version below. It uses the network (pypi.org) and installs nothing. scripts/setup_studio.py lets
pip take these files and no others. Wheels for Python 3.11 on 64-bit Windows, Linux (x86-64) and macOS.
"""
import json
import re
import sys
import urllib.request

PACKAGES = """absl-py==2.5.1 cffi==2.1.1 contourpy==1.3.3 cycler==0.12.1 flatbuffers==25.12.19 fonttools==4.69.1 glcontext==3.3.0
glfw==2.11.1 kiwisolver==1.5.1 matplotlib==3.11.2 mediapipe==0.10.32 moderngl==5.13.0 numpy==2.4.6 opencv-contrib-python==5.1.0.95
packaging==26.4 pillow==13.0.0 pycparser==3.12 pyparsing==3.3.4 python-dateutil==4.0.0 PyYAML==6.0.5 scipy==1.17.1
sounddevice==0.5.6 tzdata==2026.6""".split()
PYTHON = re.compile(r"^(cp311-cp311|cp3\d+-abi3|(py2\.)?py3-none)")
SYSTEM = re.compile(r"(win_amd64|manylinux.*x86_64|macosx.*|any)$")


def main() -> int:
    print("# Made by tools/lock_studio.py: do not edit. mediapipe stays at this version: later ones send usage statistics")
    print("# (docs/STUDIO.md).")
    for p in PACKAGES:
        name, version = p.split("==")
        with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=60) as r:
            files = json.load(r)["urls"]
        found = {f["digests"]["sha256"]: f["filename"] for f in files if f["packagetype"] == "bdist_wheel" and _fits(f["filename"])}
        if not found:
            sys.exit(f"{p}: no wheel")
        print(f"{p} \\\n" + " \\\n".join(f"    --hash=sha256:{h}" for h in sorted(found, key=found.get)))
    return 0


def _fits(name: str) -> bool:
    tags = "-".join(name[:-4].split("-")[-3:])
    return bool(PYTHON.match(tags) and SYSTEM.search(tags)) and "musllinux" not in tags


if __name__ == "__main__":
    sys.exit(main())
