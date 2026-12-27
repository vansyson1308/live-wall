"""For a double click: what to play, with whose hand, on which screen. Agent-owned (system side)."""
from __future__ import annotations

from livewall.studio.panel import TITLES
from livewall.studio.scenes import ORDER

WAYS = (("mouse", "Chơi thử bằng chuột trên máy này (không cần gì thêm)"),
        ("script", "Xem chuyển động mẫu của mọi cảnh"),
        ("hands", "Bàn tay thật, qua webcam nhìn về phía người chơi (cảnh Gương đối xứng: cả thân người)"))


def pick(question: str, choices, ask, say, default: int = 1) -> int:
    say(f"\n{question}")
    for i, words in enumerate(choices, 1):
        say(f"  {i}. {words}")
    while True:
        reply = ask(f"Gõ số rồi Enter (Enter = {default}): ").strip()
        if not reply:
            return default - 1
        if reply.isdigit() and 1 <= int(reply) <= len(choices):
            return int(reply) - 1
        say("Chỉ gõ một số trong danh sách")


def _models(ask, say) -> bool:
    """Are the models here? If not, the download is offered: nothing is loaded from the network without a yes."""
    from livewall.studio import models
    lack = [m for m in models.ALL.values() if models.problem(m)]
    if not lack:
        return True
    say(f"\nMáy này chưa có model nhìn bàn tay ({sum(m.size for m in lack) / 1e6:.0f} MB, tải một lần từ Google, sau đó không cần mạng)")
    return ask("Tải bây giờ? (c/K): ").strip().lower() in ("c", "co", "có", "y", "yes") and models.prepare(say)


def ask(a, ask=input, say=print):
    """The options that were chosen, put into a; None: closed."""
    from livewall.studio import wall
    say("LIVEWALL STUDIO: bài học với ánh sáng")
    try:
        a.input = WAYS[pick("Chơi bằng gì?", [w for _, w in WAYS], ask, say)][0]
        while a.input == "hands":
            say("\nLúc này chỉ người lớn đã đồng ý đứng trước webcam; học sinh chơi bằng chuột (docs/STUDIO.md, mục 10).")
            if _models(ask, say):
                break
            a.input = WAYS[pick("Chưa chơi bằng tay được. Chơi bằng gì?", [w for _, w in WAYS], ask, say)][0]
        if a.input == "script":
            a.tour = True
        else:
            a.scene = ORDER[pick("Bắt đầu từ cảnh nào? (đổi cảnh lúc nào cũng được bằng phím số)",
                                 [TITLES[k] for k in ORDER], ask, say)]
        if a.input == "hands":
            say("\nWebcam phải nhìn về phía người chơi, không nhìn vào tường. Đang đo R4 thì đừng dời webcam đó: dùng webcam "
                "thứ hai, hoặc chơi bằng chuột")
            reply = ask("Số của webcam (Enter = 0): ").strip()
            a.webcam = int(reply) if reply.isdigit() else 0
        try:
            found = wall.screens()
        except ValueError:
            found = []
        if len(found) > 1:
            n = pick("Chiếu ở đâu?", ["Chỉ trên laptop", *wall.names(found)[1:]], ask, say)
            a.display = n or None
        else:
            say("\nChỉ thấy một màn hình: chơi trên laptop. Có máy chiếu thì cắm vào và đặt Windows ở chế độ Extend (Mở rộng)")
    except EOFError:
        return None
    return a
