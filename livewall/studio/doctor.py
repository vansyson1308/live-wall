"""Is this computer ready for the studio? Agent-owned (system side).

Reads only: no camera, no window, no network, no file is written. One line for each thing, and for each problem one step that
solves it.
"""
from __future__ import annotations

import importlib.metadata as meta
import os
import platform
import re
import sys
from pathlib import Path

GOOD, WARN, BAD = "ĐƯỢC", "LƯU Ý", "HỎNG"
PENUMBRA = "0.12.0"                                           # the version that integrations/penumbra/studio was tested with
OPENCV = ("opencv-python", "opencv-contrib-python", "opencv-python-headless", "opencv-contrib-python-headless")


def version(name: str) -> str | None:
    try:
        return meta.version(name)
    except meta.PackageNotFoundError:
        return None


def whole(name: str) -> bool:
    """Are the files of an installed package still there?"""
    return all(f.locate().exists() for f in meta.files(name) or () if f.suffix in (".py", ".pyd", ".so", ".dll"))


def penumbra() -> tuple[str, str, str]:
    """Is the optional program there? It is not started: only a Penumbra that runs says its version, so its folder has to do."""
    known = os.environ.get("PENUMBRA")
    there = [Path(known)] if known else sorted(Path("C:/penumbra").glob("*/penumbra.exe")) if os.name == "nt" else []
    there = [p for p in there if p.is_file()]
    if not there:
        return GOOD, "không thấy, và không cần: Studio tự vẽ mọi cảnh", ""
    named = re.search(r"penumbra-(\d+\.\d+\.\d+)", there[-1].parent.name)
    found = f"có, thư mục ghi bản {named[1]}" if named else "có, thư mục không ghi bản nào"
    return (GOOD, found, "") if named and named[1] == PENUMBRA else (
        WARN, found, f"Bản đã thử là {PENUMBRA}. Hỏi bản đang chạy: penumbra-cli ctl app.about. Xem integrations/penumbra/studio/README.md")


def checks() -> list[tuple[str, str, str, str]]:
    """(result, thing, what was found, what to do)"""
    from livewall.studio import models
    out = []

    def add(result, thing, found, do=""):
        out.append((result, thing, found, do))
    from livewall.studio import record
    add(GOOD, "Bản Studio", record.code()[:12])               # the same number for the same program, also from a ZIP file
    right = sys.version_info[:2] == (3, 11)
    add(GOOD if right else WARN, "Python", platform.python_version(), "" if right else "Bản đã thử là 3.11: py -3.11 "
                                                                                     "scripts\\setup_studio.py")
    there = [f"{n} {version(n)}" for n in OPENCV if version(n)]
    try:
        from livewall.app import gui_problem
        why = gui_problem()
    except ImportError as e:                                  # numpy or cv2 is not there at all
        why = str(e)
    if len(there) != 1:
        add(BAD, "OpenCV", ", ".join(there) or "chưa cài", "Phải có đúng một gói OpenCV: chạy lại scripts/setup_studio.py")
    else:
        add(GOOD if why is None else BAD, "OpenCV", there[0] + ("" if why is None else ", không mở được cửa sổ"),
            "" if why is None else "Ở đây chỉ chạy được --self-test --headless. Để có cửa sổ: chạy lại scripts/setup_studio.py")
    gl = [n for n in ("moderngl", "glfw") if not (version(n) and whole(n))]
    add(GOOD if not gl else WARN, "Vẽ bằng card đồ họa", "có" if not gl else f"thiếu {', '.join(gl)}",
        "" if not gl else "Vẫn chạy bằng CPU, chậm và thô hơn. Chạy lại scripts/setup_studio.py để có đủ")
    lack = [n for n in ("numpy", "scipy", "PyYAML") if not (version(n) and whole(n))]
    if lack:
        add(BAD, "Thư viện tính toán", f"thiếu {', '.join(lack)}", "Chạy scripts/setup_studio.py")
    mp = version("mediapipe")
    good = mp == models.MEDIAPIPE and whole("mediapipe")
    add(GOOD if good else WARN, "MediaPipe (nhìn bàn tay)", (mp + ("" if good or mp != models.MEDIAPIPE else ", thiếu tệp"))
        if mp else "chưa cài", "" if good else f"Cần đúng bản {models.MEDIAPIPE}: chạy lại scripts/setup_studio.py. Chuột và chuyển "
                                          "động mẫu không cần nó")
    for m in models.ALL.values():
        problem = models.problem(m)
        add(GOOD if problem is None else WARN, f"Model {m.what}", "đúng bản đã kiểm tra" if problem is None else problem,
            "" if problem is None else f"Khi có mạng: {models.command()}")
    try:
        from livewall.studio import wall
        found = wall.screens()                                # in real pixels, also at a scale of 150 %
        add(GOOD, "Màn hình", "; ".join(f"{i}: {w}×{h}" for i, (_, _, w, h) in enumerate(found)) or "không thấy",
            "" if len(found) > 1 else "Một màn hình là đủ để tập. Có máy chiếu thì đặt Windows ở chế độ Extend (Mở rộng)")
    except (ValueError, ImportError):
        add(WARN, "Màn hình", "không hỏi được hệ thống", "Chạy lệnh này trên chính laptop sẽ dùng")
    result, found, do = penumbra()
    add(result, "Penumbra (tùy chọn)", found, do)
    return out


def main(say=print) -> int:
    """Exit code 0 if mouse mode can run."""
    found = checks()
    say("Kiểm tra máy cho LiveWall Studio. Không mở camera, không mở cửa sổ, không ghi gì.\n")
    for result, thing, what, do in found:
        say(f"  {result:6} {thing}: {what}" + (f"\n         → {do}" if do else ""))
    bad = any(r == BAD for r, *_ in found)
    say("\nKẾT LUẬN: " + ("chưa chạy được, làm theo dòng HỎNG ở trên" if bad else "chạy được chế độ chuột và chuyển động mẫu")
        + ("" if bad or any(r == WARN and ("MediaPipe" in t or "Model" in t) for r, t, *_ in found) else
           "; phần nhìn bàn tay đã đủ, chưa thử camera"))
    return int(bad)
