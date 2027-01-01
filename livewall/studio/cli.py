"""python -m livewall studio. Agent-owned (system side). Everything heavy is imported when it is needed."""
from __future__ import annotations

import sys

INPUTS = "mouse", "script", "hands", "pose"


def add_arguments(p) -> None:
    from livewall.studio.scenes import ORDER
    what = p.add_argument_group("instead of a lesson")
    what = what.add_mutually_exclusive_group()
    what.add_argument("--doctor", action="store_true", help="is this computer ready? Reads only: no camera, no window, no network")
    what.add_argument("--prepare-models", action="store_true", help="download the two landmark models once, and check them. The only "
                                                                    "option that uses the network")
    what.add_argument("--self-test", action="store_true", help="play every scene's trace and check what it did. With --headless "
                                                               "without a window")
    what.add_argument("--start", action="store_true", help="the program's own first window, and no console: what the installed shortcut opens")
    what.add_argument("--menu", action="store_true", help="ask for input, scene and screen, in Vietnamese")
    p.add_argument("--models-from", default=None, metavar="FOLDER", help="--prepare-models: take them from there, no network")
    p.add_argument("--models-to", default=None, metavar="FOLDER", help="--prepare-models: put a copy there too")
    p.add_argument("--scene", choices=(*ORDER, "all"), default="all",
                   help="where to begin (all: with the first one). The number keys change it at any time")
    p.add_argument("--input", choices=INPUTS, default="mouse", help="mouse (default), script: a written trace, shown as \"Chuyển động "
                                                                    "mẫu\", hands or pose: a webcam that sees the person")
    p.add_argument("--tour", action="store_true", help="play all scenes one after the other, 15 to 20 s each. Needs --input script")
    p.add_argument("--webcam", type=int, default=None, metavar="N", help="camera for hands and pose (default 0). It looks at the "
                                                                         "person, not at the wall")
    p.add_argument("--no-mirror", action="store_true", help="the camera's picture is mirrored already (key M changes it too)")
    p.add_argument("--skip-setup", action="store_true", help="hands: no reach setup at the start")
    p.add_argument("--display", type=int, default=None, metavar="N", help="also show it full screen on screen N, the projector, after a "
                                                                         "question (default: only a window on this computer)")
    p.add_argument("--display-pos", type=_place, default=None, metavar="X,Y",
                   help="instead of --display: top-left corner of that screen on the desktop")
    p.add_argument("--renderer", choices=("auto", "gl", "cpu", "penumbra"), default="auto",
                   help="auto: the graphics card, else the processor. penumbra: also send the scene `field` to Penumbra on this "
                        "computer, which draws it for the class (integrations/penumbra/studio)")
    p.add_argument("--port", type=int, default=None, metavar="N", help="--renderer penumbra: its port on this computer (default 7015)")
    p.add_argument("--quality", type=int, choices=(1, 2, 3, 4), default=None, help="1: most lights, 4: fewest. Default: as many as the "
                                                                                  "computer can")
    p.add_argument("--calm", action="store_true", help="less motion")
    p.add_argument("--brightness", type=float, default=1.0, metavar="F", help="0.15 to 1.6 (default 1)")
    p.add_argument("--seed", type=int, default=1, help="another arrangement of the lights (default 1)")
    p.add_argument("--headless", action="store_true", help="--self-test: no window")
    p.add_argument("--out", default=None, metavar="FOLDER", help="--self-test: also write pictures and numbers into this new folder")
    p.add_argument("--seconds", type=float, default=None, metavar="S", help="stop by itself after so long")


def _place(text: str):
    import argparse
    try:
        x, y = (int(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"needs X,Y, got {text!r}") from None
    return x, y


def main(a) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")              # an old Windows console has not every letter
    try:
        return _main(a)
    except KeyboardInterrupt:
        print("livewall studio: đã dừng", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError) as e:
        print(f"livewall studio: {e}", file=sys.stderr)
        return 2


def _main(a) -> int:
    if a.doctor:
        from livewall.studio import doctor
        return doctor.main()
    if a.prepare_models:
        from livewall.studio import models
        return 0 if models.prepare(source=a.models_from, target=a.models_to) else 1
    if a.self_test:
        from livewall.studio import selftest
        return selftest.main(a)
    if a.start:
        from livewall.studio import desktop
        return desktop.main(a)
    if a.headless:
        raise ValueError("--headless chỉ đi cùng --self-test")
    if a.menu:
        from livewall.studio import menu
        a = menu.ask(a)
        if a is None:
            return 0
    if a.tour and a.input != "script":
        raise ValueError("--tour chỉ chạy chuyển động mẫu: thêm --input script")
    if a.webcam is not None and a.input not in ("hands", "pose"):
        raise ValueError("--webcam cần --input hands hoặc --input pose. Studio không tự mở camera")
    if a.port is not None and a.renderer != "penumbra":
        raise ValueError("--port chỉ đi cùng --renderer penumbra")
    return _show(a)


def _show(a) -> int:
    from livewall.studio import wall
    if a.renderer == "penumbra":
        return _through_penumbra(a)
    if a.display is None and a.display_pos is None:
        return _windows(a, None)
    with wall.taken(a.display, a.display_pos) as box:
        return _windows(a, box)


def _through_penumbra(a) -> int:
    """The lesson and the keys stay here, in a small window. One program covers the wall, never two: so no --display."""
    from livewall.studio import penumbra, wall
    if a.display is not None or a.display_pos is not None:
        raise ValueError("--renderer penumbra: bỏ --display. Chỉ một chương trình phủ kín tường, và lúc này là Penumbra: chọn màn "
                         "hình ở ô `projector` của nó. Muốn Studio tự chiếu thì bỏ --renderer penumbra")
    if a.scene not in (penumbra.SCENE, "all") or a.tour or a.input == "pose":
        raise ValueError("Penumbra chỉ vẽ cảnh Vũ điệu lực hút: dùng --scene field, bỏ --tour và --input pose. Các cảnh khác Studio "
                         "tự vẽ")
    port = penumbra.PORT if a.port is None else a.port
    if not 1024 <= port <= 65535:
        raise ValueError(f"--port {port}: cần một số từ 1024 đến 65535")
    a.scene, a.renderer, a.quality = penumbra.SCENE, "auto", a.quality or 4
    with wall.lent():
        print(f"Studio gửi sang Penumbra, cổng {port}. Penumbra phải đang mở một bản sao của integrations/penumbra/studio/project")
        with penumbra.Sender(port) as sender:
            code = _windows(a, None, sender)
        print(sender.words())
        return code


def _windows(a, box, sender=None) -> int:
    from livewall.studio.app import Studio
    from livewall.studio.engine import Look, Session
    from livewall.studio.inputs.mouse import Mouse
    from livewall.studio.pace import TIERS, Governor
    from livewall.studio.scenes import ORDER, make, warm
    from livewall.studio.tours import Loop

    first = ORDER[0] if a.scene == "all" else a.scene
    if a.input == "pose" and make(first).needs != "pose":
        print("Cảnh này dùng bàn tay: camera chạy phần nhận dạng bàn tay. Cả thân người chỉ dùng ở cảnh Gương đối xứng (phím 6)")
    look = Look(1.0, a.calm, min(max(a.brightness, 0.15), 1.6))

    def camera(what: str, later: bool = True):
        from livewall.studio.inputs.camera import Camera
        return Camera(a.webcam or 0, what, not a.no_mirror).start(later)
    source = windows = None
    try:
        if a.input in ("hands", "pose"):                      # first, so that what is missing is said before a window opens
            source = camera(make(first).needs, later=False)
        warm(a.seed)                                          # before the wall is covered
        windows = _open(a, box)
        fast = windows.name == "gl"
        governor = Governor((a.quality or (1 if fast else 4)) - 1, a.quality is not None)
        tier = TIERS[governor.tier]
        session = Session(first, a.seed, Look(tier.amount, look.calm, look.bright))
        if source is None:
            source = Mouse()
        studio = Studio(session, source, windows, tour=a.tour, setup=not a.skip_setup, reopen=camera, governor=governor,
                        sender=sender)
        if a.input == "script" and not a.tour:
            studio.tour = Loop(session)
        source = None                                         # the studio closes it from now on
        print("Studio đang chạy. Q hoặc Esc để thoát, H để xem mọi phím")
        try:
            studio.run(a.seconds)
        finally:
            windows.close()                                   # first: a camera that hangs must not keep the wall lit
            windows = None
            studio.close()
        print(_words(studio.pace.run.numbers()))
        return 0
    finally:
        if source is not None:
            source.close()
        if windows is not None:
            windows.close()


def _open(a, box):
    from livewall.studio.pace import TIERS
    title, tier = "LiveWall Studio", TIERS[(a.quality or 1) - 1]
    if a.renderer != "cpu":
        try:
            from livewall.studio.window_gl import Windows
            return Windows(title, wall=box, tier=tier)
        except (ImportError, RuntimeError) as e:              # no moderngl, or no OpenGL 3.3
            if a.renderer == "gl":
                raise ValueError(f"Card đồ họa không dùng được: {e}. Bỏ --renderer gl để vẽ bằng CPU") from e
            print(f"Card đồ họa không dùng được ({e}). Vẽ bằng CPU: thô hơn, bài học không đổi")
    from livewall.studio.window_cv import Windows
    return Windows(title, wall=box)


def _words(n: dict) -> str:
    """The whole run in one line: every picture, also the slow ones after a change."""
    a, camera = n["all"], n["camera picture to submission"]
    if not a["fps"]:
        return "chưa có hình nào"
    parts = "".join(f"{q} {a[q]} ms, " for q in ("p50", "p95", "p99") if a[q] is not None)                             # too few pictures: not said
    text = f"{n['pictures']} hình trong {n['seconds']:.0f} giây, {a['fps']} hình/giây; khoảng cách giữa hai hình {parts}dài nhất {a['max']} ms; " \
           f"{a['over 40 ms %']} % chậm hơn 40 ms"
    return text + (f"; từ lúc hình camera đến máy tới lúc gửi hình đi p95 {camera['p95']} ms trên {camera['samples']} lần thấy tay (chưa tính "
                   "camera và máy chiếu)" if camera["p95"] else "")
