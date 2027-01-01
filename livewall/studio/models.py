"""The two landmark models: where they come from, what they may be used for, and whether they are here. Agent-owned.

    python -m livewall studio --prepare-models          downloads them once, checks them, and keeps them outside the project

Only that command uses the network. A file whose checksum is not the one below is never loaded.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from livewall.studio import product

FROM = "https://storage.googleapis.com/mediapipe-models"
MEDIAPIPE = "0.10.32"                                         # the last one without usage statistics in it: docs/STUDIO.md


@dataclass(frozen=True)
class Model:
    key: str
    path: str
    size: int
    sha256: str
    what: str

    @property
    def url(self) -> str:
        return f"{FROM}/{self.path}"

    @property
    def file(self) -> Path:
        """The one that came with the installed program, else the one that was downloaded."""
        name = Path(self.path).name
        own = product.bundled() / name
        return own if own.is_file() else cache() / name


HANDS = Model("hands", "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", 7819105,
              "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1", "bàn tay: 21 điểm mỗi tay")
POSE = Model("pose", "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task", 5777746,
             "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a", "dáng người: 33 khớp")
ALL = {m.key: m for m in (HANDS, POSE)}


def command() -> str:
    """What to type for them, with the Python that runs now: after a double click there may be no other."""
    exe, root = Path(sys.executable), Path(__file__).resolve().parents[2]
    return f"{exe.relative_to(root) if exe.is_relative_to(root) else 'python'} -m livewall studio --prepare-models"


def cache() -> Path:
    """Outside the project: nothing of it can be committed, and a second checkout finds the same files."""
    if os.environ.get("LIVEWALL_CACHE"):
        return Path(os.environ["LIVEWALL_CACHE"]) / "studio"
    base = os.environ.get("LOCALAPPDATA") if sys.platform == "win32" else os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "livewall" / "studio"


def problem(m: Model) -> str | None:
    """None if the file is there and is the right one; else what is wrong, in Vietnamese."""
    try:
        data = m.file.read_bytes()
    except OSError:
        return "chưa tải"
    if len(data) != m.size:
        return f"tải dở: {len(data):,} trên {m.size:,} byte".replace(",", ".")
    return None if hashlib.sha256(data).hexdigest() == m.sha256 else "nội dung không đúng bản đã kiểm tra"


def prepare(say=print, fetch=None, source=None, target=None) -> bool:
    """Download what is missing, or take it from the folder source. True if both are here now. target: a folder that gets a
    copy, for a computer without a network. fetch(url, file): for the tests."""
    if source:
        fetch = lambda url, file: shutil.copyfile(Path(source) / Path(url).name, file)            # noqa: E731
    fetch, good = fetch or _fetch, True
    for m in ALL.values():
        if problem(m) is None:
            say(f"đã có  {m.file.name}  ({m.what})")
            continue
        say(f"tải    {m.url}  ({m.size / 1e6:.1f} MB)")
        part = None
        try:
            m.file.parent.mkdir(parents=True, exist_ok=True)
            handle, part = tempfile.mkstemp(dir=m.file.parent, suffix=".part")
            os.close(handle)
            fetch(m.url, part)
            digest = hashlib.sha256(Path(part).read_bytes()).hexdigest()
            if digest != m.sha256:
                raise ValueError(f"checksum {digest[:12]}… thay vì {m.sha256[:12]}…: không dùng file này")
            os.replace(part, m.file)
            say(f"xong   {m.file.name}")
        except (OSError, ValueError) as e:
            good = False
            say(f"HỎNG   {m.file.name}: {e}. {'File đó phải nằm trong ' + str(source) if source else 'Kiểm tra mạng rồi chạy lại'}")
        finally:
            if part and os.path.exists(part):
                os.unlink(part)
    if good and target:
        Path(target).mkdir(parents=True, exist_ok=True)
        for m in ALL.values():
            shutil.copyfile(m.file, Path(target) / m.file.name)
    return good


def _fetch(url: str, target: str) -> None:
    import urllib.request
    ask = urllib.request.Request(url, headers={"User-Agent": "python"})
    with urllib.request.urlopen(ask, timeout=60) as r, open(target, "wb") as f:
        while block := r.read(1 << 16):
            f.write(block)
