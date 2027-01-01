"""The installed program from its first window to its last. Agent-owned (system side).

    python -m livewall studio --start

The first window (start.py), what was chosen there, and the first window again: nobody has to start the program anew for
another lesson. There is no console: what would be printed there goes into a log (product.py), and a fault ends with a
sentence in a box, never with a window that is simply gone.
"""
from __future__ import annotations

import traceback

from livewall.studio import check, product, record, start, wall
from livewall.studio.engine import Look, Session
from livewall.studio.inputs.mouse import Mouse
from livewall.studio.pace import TIERS, Governor
from livewall.studio.scenes import make
from livewall.studio.tours import Loop


def main(a) -> int:
    if not product.first():
        return 0
    log = product.log()
    try:
        return _main(a)
    except Exception:                                         # noqa: BLE001  whatever it is, nobody reads a console here
        product.failed(log)
        return 1


def _open(a, box):
    """The windows of cli.py. If they die with the whole program, product.crashed() knows it the next time."""
    from livewall.studio import cli
    if a.renderer == "cpu":
        return cli._open(a, box)
    product.trying(True)
    try:
        windows = cli._open(a, box)
    except Exception:
        product.trying(False)
        raise
    present, close, left = windows.present, windows.close, [FIRST]

    def first(*pictures):
        present(*pictures)
        left[0] -= 1
        if left[0] == 0:
            product.trying(False)

    def last():
        close()
        product.trying(False)
    windows.present, windows.close = first, last
    return windows


FIRST = 60                                                    # pictures after which a driver is trusted


def _main(a) -> int:
    plan = saved = None
    slow = a.renderer != "cpu" and product.crashed()
    if slow:
        print("the graphics driver ended this program the last time: the processor draws now")
        a.renderer = "cpu"
    while True:
        windows = _open(a, None)
        try:
            page = start.Start(windows, plan, saved)
            if slow:
                page.said, slow = SLOW, False
            plan = page.run(a.seconds)
        finally:
            windows.close()
        if plan is None:
            return 0
        saved = None
        print(f"{plan.what}: {plan.scene}, {plan.input}, {'wall %dx%d' % plan.box[2:] if plan.box else 'laptop only'}")
        try:
            if plan.what == "check":
                saved = _check(a, plan)
            elif plan.box:
                with wall.taken(None, plan.box, agreed=True) as box:
                    _play(a, plan, box)
            else:
                _play(a, plan, None)
        except (wall.Refused, RuntimeError, ValueError) as e: # a cable, a camera, another LiveWall: said, and back to the first window
            product.tell(str(e))


def _play(a, plan: start.Plan, box, steps: check.Check | None = None) -> dict:
    """One lesson window, as `livewall studio` puts it together. Gives back the note about the windows."""
    from livewall.studio import cli
    from livewall.studio.app import Studio

    def camera(what: str, later: bool = True):
        from livewall.studio.inputs.camera import Camera
        return Camera(plan.webcam, what).start(later)
    source = camera(make(plan.scene).needs, later=False) if plan.input == "hands" and not steps else Mouse()
    windows = studio = None
    try:
        windows = _open(a, box)
        governor = Governor(0 if windows.name == "gl" else 3)
        session = Session(plan.scene, a.seed, Look(TIERS[governor.tier].amount))
        studio = Studio(session, source, windows, reopen=camera, governor=governor, check=steps)
        if plan.input == "script" and not steps:
            studio.tour = Loop(session)
        note = record.about("studio --start", windows)
        NOTE[:] = [note]
        studio.run(a.seconds)
        print(cli._words(studio.pace.run.numbers()))
        return note
    finally:
        if windows is not None:
            windows.close()                                   # first: a camera that hangs must not keep the wall lit
        (studio or source).close()


def _check(a, plan: start.Plan) -> check.Saved:
    """Whatever happens in it, what was done until then is in a file: a fault with a projector is what this is there to find."""
    steps, numbers = check.Check(), None
    NOTE.clear()
    try:
        with wall.taken(None, plan.box, agreed=True) as box:
            _play(a, plan, box, steps)
    except wall.Refused:                                      # before anything was done
        raise
    except Exception as e:                                    # noqa: BLE001
        print(traceback.format_exc())
        steps.stopped(f"{type(e).__name__}: {e}"[:300])
    note = NOTE[0] if NOTE else record.about("studio --start", None)
    if plan.speed and steps.over:                             # somebody who left in the middle does not want to wait for numbers
        numbers = check.speed(plan.box, *plan.speed, renderer=note["windows"].get("renderer") or "cpu")
    return check.save(steps, numbers, note)


SLOW = "Lần trước card đồ họa làm chương trình tắt ngang, nên lần này máy vẽ bằng CPU: thô hơn, bài học không đổi. Cập nhật driver rồi cài lại để thử lại"
NOTE = []                                                     # about the windows of the last lesson, also if it ended with a fault
