"""Keys and buttons mean the same: the names of what the studio can do. Agent-owned (system side)."""
from __future__ import annotations

from livewall.studio.scenes import ORDER

ESC = "\x1b"
KEYS = {**{str(i + 1): f"scene:{key}" for i, key in enumerate(ORDER)}, "e": "next", "s": "skip", " ": "pause", "r": "reset",
        "b": "black", "q": "quit", ESC: "quit", "h": "help", "p": "pin", "c": "pinch", "m": "mirror", "l": "calm",
        "-": "darker", "+": "brighter", "=": "brighter", "t": "play", "w": "wall", "o": "retry", "u": "mouse",
        "k": "reach"}
TAKEN = set(KEYS)                                             # an Action of a scene has another key

HELP = ("E   câu hỏi, rồi giải thích, rồi về Khám phá", "S   bỏ qua phần đoán", "Space   tạm dừng, chạy tiếp",
        "R   làm lại cảnh này từ đầu", "B   tắt sáng tường ngay, bấm lại để mở", "P   ghim bàn tay lại một chỗ",
        "C   chụm tay (thay cho giữ chuột trái)", "M   đổi gương trái, phải", "L   chuyển động nhẹ", "– và +   độ sáng",
        "O   thử lại camera", "U   dùng chuột thay camera", "K   chỉnh lại tầm tay",
        "T   thôi xem mẫu, tự chơi bằng chuột", "W   mở lại tường",
        f"1 … {len(ORDER)}   chọn cảnh" if len(ORDER) > 1 else "1   cảnh này từ đầu", "Q hoặc Esc   thoát")


def command(key: str, scene) -> str | None:
    """What a key does now. key: a small letter, a digit or a sign."""
    if key in KEYS:
        return KEYS[key]
    return f"act:{key}" if any(a.key == key for a in scene.actions) else None
