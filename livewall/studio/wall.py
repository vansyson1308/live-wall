"""Before anything covers the projector's screen: which one, is it free, and a yes at the keyboard. Agent-owned.

The lock is the one of all LiveWall commands (livewall/projector_lock.py): while a measurement has the projector, the studio
is refused, and the other way round.
"""
from __future__ import annotations

import re
import sys
from contextlib import ExitStack, contextmanager

from livewall import hardware, projector_lock


class Refused(ValueError):
    """Why the wall is not taken, in Vietnamese."""


def screens() -> list[tuple[int, int, int, int]]:
    """(x, y, width, height) in real pixels, also if the laptop and the projector have a different scale in Windows."""
    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)    # before anything else asks: the first one decides
        except (AttributeError, OSError):
            pass                                              # Windows before 8.1, or already decided
    hardware._real_pixels()
    return hardware.displays()


def names(found) -> list[str]:
    return [f"{i}: {w}×{h} tại {x},{y}{' (màn hình chính, laptop)' if i == 0 else ''}" for i, (x, y, w, h) in enumerate(found)]


def choose(display: int | None, pos=None) -> tuple[int, int, int, int]:
    """(x, y, width, height) of the screen that is meant."""
    try:
        found = screens()
    except ValueError as e:
        raise Refused("Không hỏi được hệ thống đang có những màn hình nào. Chạy lệnh này trên chính laptop, trong màn hình "
                      "Windows của nó") from e
    text = "; ".join(names(found)) or "không có"
    if pos is not None:
        box = next((d for d in found if d[:len(pos)] == tuple(pos)), None)     # its corner, or its corner and size
        if box is None:
            size = f" và rộng {pos[2]}×{pos[3]}" if len(pos) == 4 else ""
            raise Refused(f"Không có màn hình nào bắt đầu ở {pos[0]},{pos[1]}{size}. Đang thấy: {text}")
    elif not 0 <= display < len(found):
        raise Refused(f"Không có màn hình {display}. Đang thấy: {text}. Máy chiếu đã bật chưa, Windows đã đặt \"Extend\" (Mở rộng) "
                      "chưa? \"Duplicate\" (Nhân bản) chỉ cho một màn hình")
    else:
        box = found[display]
    if box == found[0]:
        raise Refused("Đó là màn hình chính, nơi có bảng điều khiển. Studio không phủ kín nó. Muốn xem trên laptop thì bỏ "
                      "--display")
    return box


def _lock(what: str, last: ExitStack) -> None:
    try:
        last.enter_context(projector_lock.hold(what))
    except projector_lock.Busy as e:
        who = re.search(r"`(.+?)`, process (\d+)", str(e))
        who = f" (lệnh {who[1]}, tiến trình số {who[2]})" if who else ""
        raise Refused(f"Một lệnh LiveWall khác đang giữ máy chiếu{who}. Đóng lệnh đó trước. Studio chưa đổi gì") from e
    except ValueError as e:
        raise Refused("Không kiểm tra được máy chiếu có đang bận không: không ghi được vào thư mục tạm của máy. Khởi động lại "
                      "máy rồi thử lại. Studio chưa đổi gì") from e


def _agreed(question: str, ask) -> None:
    if sys.stdin is None or not sys.stdin.isatty():
        raise Refused("Chỉ phủ kín màn hình tường sau khi có người gõ đồng ý ở cửa sổ lệnh")
    try:
        reply = ask(f"{question} (c/K) ")
    except EOFError:
        reply = ""
    if reply.strip().lower() not in ("c", "co", "có", "y", "yes"):
        raise Refused("Chưa lấy màn hình tường")


@contextmanager
def taken(display: int | None, pos=None, ask=input, agreed: bool = False):
    """The wall for the time of the block. Refused if it cannot be had. agreed: somebody has just said yes to this very
    screen with a click (start.Start), so nobody is asked at a console that is not there."""
    with ExitStack() as last:
        _lock("studio", last)
        x, y, w, h = box = choose(display, pos)
        if not agreed:
            _agreed(f"Phủ kín màn hình {w}×{h} tại {x},{y}? Đó có đúng là máy chiếu, và không chương trình nào khác đang cần nó?", ask)
        try:
            yield box
        finally:
            print("Đã trả lại màn hình tường")


@contextmanager
def lent(ask=input):
    """Penumbra shows the picture, perhaps on the wall: no other LiveWall command gets the projector for the time of the
    block. Which screen it covers is chosen in Penumbra, and nobody here can see it or take it back."""
    with ExitStack() as last:
        _lock("studio --renderer penumbra", last)
        _agreed("Penumbra sẽ vẽ hình cho lớp, có thể ở máy chiếu. Máy chiếu có đang rảnh không?", ask)
        try:
            yield
        finally:
            print("Nếu Penumbra còn mở: tắt `active` của ô `projector` trong Penumbra, hoặc thoát Penumbra, trước khi lệnh khác dùng "
                  "máy chiếu. LiveWall không thấy được việc đó")
