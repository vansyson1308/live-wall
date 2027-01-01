"""Makes LiveWall Studio for Windows as a program: one folder with a Python of its own, for somebody who has neither Python
nor Git nor a network. For the CI (.github/workflows/studio-package.yml); Windows, Python 3.11, 64 bit, with a network.

    python packaging/windows/build.py FOLDER          a new folder; then: iscc packaging\\windows\\studio.iss /DFrom=FOLDER

Packages: exactly those of scripts/studio.lock, each checked against its checksum. Models: the two of livewall/studio/models.py,
checked the same way. Python: the one that runs this, without its tests and its Tk. The licences of everything go along.
"""
import compileall
import html
import os
import re
import shutil
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path
from py_compile import PycInvalidationMode

HERE = Path(__file__).resolve().parents[2]
NOT = shutil.ignore_patterns("__pycache__", "test", "tests", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "site-packages", "*.pdb", "*.lib",
                             "_test*", "_tkinter*", "tcl*", "tk*", "venv")
CARDS = ("light", "field", "waves", "orbits", "shoal", "symmetry", "garden")


def python(out: Path) -> Path:
    base, to = Path(sys.base_prefix), out / "python"
    to.mkdir()
    for f in base.iterdir():
        if f.is_file() and (f.suffix == ".dll" or f.name in ("python.exe", "pythonw.exe", "LICENSE.txt")):
            shutil.copy2(f, to)
    shutil.copytree(base / "DLLs", to / "DLLs", ignore=NOT)
    shutil.copytree(base / "Lib", to / "Lib", ignore=NOT)
    (to / "Lib" / "site-packages").mkdir()
    # Nothing of this computer's other Pythons: no PYTHONPATH, no registry, no packages of the user
    (to / f"python{sys.version_info[0]}{sys.version_info[1]}._pth").write_text("Lib\nDLLs\nLib\\site-packages\n..\n", encoding="ascii")
    return to


def packages(site: Path) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir", "--require-hashes", "--only-binary=:all:",
                    "--no-compile", "--target", str(site), "-r", str(HERE / "scripts" / "studio.lock")], check=True)
    shutil.rmtree(site / "bin", ignore_errors=True)


def imports(file: Path) -> set[str]:
    """Names of the DLLs that a program file asks Windows for (also those it asks for late)."""
    import struct
    b = file.read_bytes()
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    if b[:2] != b"MZ" or b[pe:pe + 4] != b"PE\0\0":
        return set()
    n, optional = struct.unpack_from("<H", b, pe + 6)[0], struct.unpack_from("<H", b, pe + 20)[0]
    first = pe + 24 + (112 if struct.unpack_from("<H", b, pe + 24)[0] == 0x20B else 96)
    parts = [struct.unpack_from("<4I", b, pe + 24 + optional + 40 * i + 8) for i in range(n)]

    def at(rva):
        return next((raw + rva - v for size, v, rawsize, raw in parts if v <= rva < v + max(size, rawsize)), None)
    out = set()
    for which, step, name in ((1, 20, 12), (13, 32, 4)):
        p = at(struct.unpack_from("<I", b, first + 8 * which)[0] or 1 << 31)
        while p is not None and (rva := struct.unpack_from("<I", b, p + name)[0]):
            q = at(rva)
            out.add(b[q:b.index(b"\0", q)].decode("ascii", "replace").lower())
            p += step
    return out


def runtime(out: Path) -> None:
    """Microsoft's C++ runtime beside python.exe, as far as something asks for it: a new Windows has none, and this computer does."""
    files = [f for f in (out / "python").rglob("*") if f.suffix.lower() in (".pyd", ".dll", ".exe")]
    wanted = {d for f in files for d in imports(f) if re.fullmatch(r"(msvcp|vcruntime|concrt|vcomp|mfc|vccorlib)\d+(_\w+)?\.dll", d)}   # not numpy's own, msvcp140-<hash>.dll
    lack = sorted(wanted - {f.name.lower() for f in (out / "python").iterdir()})
    vs = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Microsoft Visual Studio"
    for name in lack:
        found = sorted(f for f in vs.glob(f"*/*/VC/Redist/MSVC/*/x64/*/{name}") if "debug" not in str(f).lower())
        if not found:
            sys.exit(f"{name} is asked for and is in no redistributable folder of this computer")
        shutil.copy2(found[-1], out / "python")
    print(f"C++ runtime, added: {', '.join(lack) or 'nothing'}")


def program(out: Path) -> None:
    for name in ("livewall", "scripts", "tools"):
        shutil.copytree(HERE / name, out / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("LICENSE", "NOTICE", "Studio.cmd"):
        shutil.copy2(HERE / name, out)
    (out / "packed.txt").write_text("LiveWall Studio, installed program. livewall/studio/product.py looks for this file.\n", encoding="utf-8")
    (out / "LiveWall Studio.cmd").write_text('@start "" "%~dp0python\\pythonw.exe" -m livewall studio --start\r\n', encoding="ascii", newline="")


def models(out: Path, exe: Path) -> None:
    env = os.environ | {"LIVEWALL_CACHE": str(out.parent / "model cache"), "PYTHONUTF8": "1"}
    subprocess.run([exe, "-m", "livewall", "studio", "--prepare-models", "--models-to", out / "models"], check=True, cwd=out, env=env)


def licences(out: Path, site: Path) -> None:
    """One folder with every licence, and a table of contents. A package without one stops the build."""
    to, table, without = out / "GIAY_PHEP", [], []
    to.mkdir()
    for d in sorted(distributions(path=[str(site)]), key=lambda d: d.metadata["Name"].lower()):
        name = f"{d.metadata['Name']} {d.version}"
        kind = d.metadata.get("License-Expression") or next((c.split(" :: ")[-1] for c in d.metadata.get_all("Classifier") or [] if c.startswith("License")), None) \
            or (d.metadata.get("License") or "").strip().split("\n")[0][:80]
        texts = [f for f in d.files or [] if re.search(r"licen[cs]e|copying|notice|authors", f.name, re.I) and f.suffix.lower() in ("", ".txt", ".md", ".rst", ".apache", ".bsd")]
        for i, f in enumerate(texts):
            shutil.copyfile(f.locate(), to / f"{name}{f' {i + 1}' if i else ''}.txt")
        if not texts and not kind:
            without.append(name)
        table.append(f"{name}: {kind or 'see the text'}{'' if texts else ' (the package brings no text)'}")
    if without:
        sys.exit(f"no licence is known of: {', '.join(without)}")
    shutil.copy2(out / "python" / "LICENSE.txt", to / "Python.txt")
    shutil.copy2(HERE / "livewall" / "studio" / "font" / "OFL.txt", to / "Be Vietnam Pro.txt")
    (to / "DOC-TRUOC.txt").write_text("LiveWall Studio: Apache 2.0 (LICENSE, NOTICE).\nIt comes with:\n\n" + "\n".join(
        [f"Python {sys.version.split()[0]}: PSF License", *table, "Be Vietnam Pro: SIL Open Font License 1.1",
         "hand_landmarker.task, pose_landmarker_lite.task: Google, Apache 2.0"]) + "\n", encoding="utf-8")


# ------------------------------------------------ pages
STYLE = ("body{font:17px/1.6 system-ui,Segoe UI,sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem;color:#1c2430}h1{font-size:1.7rem}h2{font-size:1.25rem;margin-top:2rem}"
         "table{border-collapse:collapse}td,th{border:1px solid #d5dae0;padding:.35rem .6rem;text-align:left;vertical-align:top}code,kbd{background:#eef1f4;padding:.1em .35em;border-radius:4px}")


def words(t: str) -> str:
    t = html.escape(t, quote=False)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: f'<a href="{m[2]}">{m[1]}</a>' if m[2].startswith("https://") else
               f'<a href="{m[2][:-3]}.html">{m[1]}</a>' if m[2].removesuffix(".md") in CARDS else m[1], t)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t))


def page(text: str) -> str:
    """The little Markdown that the cards use: headings, paragraphs, lists, tables."""
    out, title = [], "LiveWall Studio"
    for block in re.split(r"\n\s*\n", text.strip()):
        rows = block.split("\n")
        if m := re.match(r"(#+) (.*)", rows[0]):
            title = m[2] if len(m[1]) == 1 else title
            out.append(f"<h{len(m[1])}>{words(m[2])}</h{len(m[1])}>")
            rows = rows[1:]
        if not rows:
            continue
        if rows[0].startswith("|"):
            cells = [[words(c.strip()) for c in r.strip().strip("|").split("|")] for r in rows if not re.match(r"\|[\s|:-]+$", r)]
            out.append("<table>" + "".join("<tr>" + "".join(f"<{'th' if i == 0 else 'td'}>{c}</{'th' if i == 0 else 'td'}>" for c in r) + "</tr>" for i, r in enumerate(cells)) + "</table>")
        elif m := re.match(r"(- |(\d+)\. )", rows[0]):
            items = re.split(r"\n(?:- |\d+\. )", "\n" + "\n".join(rows))[1:]
            tag = f'ol start="{m[2]}"' if m[2] else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{words(' '.join(i.split()))}</li>" for i in items) + f"</{tag.split()[0]}>")
        else:
            out.append(f"<p>{words(' '.join(' '.join(rows).split()))}</p>")
    return f'<!doctype html><html lang="vi"><meta charset="utf-8"><title>{html.escape(title)}</title><style>{STYLE}</style>{"".join(out)}</html>\n'


def pages(out: Path) -> None:
    guide = page((HERE / "docs" / "studio" / "HUONG_DAN.md").read_text(encoding="utf-8"))
    (out / "HUONG_DAN.html").write_text(re.sub(r'href="(\w+\.html)"', r'href="THE_BAI/\1"', guide), encoding="utf-8")
    (out / "THE_BAI").mkdir()
    for key in CARDS:
        (out / "THE_BAI" / f"{key}.html").write_text(page((HERE / "docs" / "studio" / f"{key}.md").read_text(encoding="utf-8")), encoding="utf-8")


def icon(out: Path, exe: Path) -> None:
    """Three lamps whose light adds up: the first lesson."""
    subprocess.run([exe, "-c", """
import sys, numpy as np
from PIL import Image
n = 256
y, x = np.mgrid[0:n, 0:n].astype(float)
img = np.zeros((n, n, 4))
d = np.hypot(np.maximum(abs(x - 127.5) - 84, 0), np.maximum(abs(y - 127.5) - 84, 0))
img[..., 3] = np.clip(43 - d, 0, 1)
img[..., :3] = (.05, .07, .11)
for (cx, cy), rgb in zip(((128, 96), (96, 150), (160, 150)), ((1, .2, .16), (.2, .92, .3), (.2, .42, 1))):
    img[..., :3] += np.clip(56 - np.hypot(x - cx, y - cy), 0, 1)[..., None] * np.array(rgb) * .95
Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8)).save(sys.argv[1], sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
""", str(out / "studio.ico")], check=True)


def main() -> int:
    if os.name != "nt" or sys.version_info[:2] != (3, 11) or sys.maxsize < 2 ** 32:
        sys.exit("Windows with Python 3.11, 64 bit")
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True)
    exe = python(out) / "python.exe"
    site = out / "python" / "Lib" / "site-packages"
    packages(site)
    runtime(out)
    program(out)
    models(out, exe)
    licences(out, site)
    pages(out)
    icon(out, exe)
    compileall.compile_dir(out, quiet=2, workers=0, stripdir=str(out), invalidation_mode=PycInvalidationMode.UNCHECKED_HASH)                # the installer changes the times
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{out}: {size / 1e6:.0f} MB, {sum(1 for _ in out.rglob('*'))} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
