"""Where the studio looks for hands: made-up pictures with bright discs for hands, and models that are as short-sighted as
the real one (docs/studio/REPORT.md, "How far away?"). No MediaPipe, no camera."""
import math

import numpy as np
import pytest

pytest.importorskip("cv2")
from livewall.studio.inputs.closer import HANDS, MISSES, TURNS, Closer, turns  # noqa: E402

HIGH, WIDE = 360, 640
SHAPE = WIDE / HIGH


def picture(*hands):
    """hands: (x, y, size) in heights of the picture."""
    import cv2
    out = np.full((HIGH, WIDE, 3), 40, np.uint8)
    for x, y, size in hands:
        cv2.circle(out, (round(x * HIGH), round(y * HIGH)), round(size * HIGH / 2), (255, 255, 255), -1)
    return out


class Eyes:
    """Finds discs that are large enough in what it gets, the largest first. One that remembers goes on with the disc that it
    had, as long as there is one near that place; only if not it searches, in the next picture."""
    def __init__(self, hands, remembers=False):
        self.hands, self.asked, self.closed, self.remembers, self.last = hands, [], False, remembers, None

    def __call__(self, bgr, now):
        import cv2
        high, wide = bgr.shape[:2]
        self.asked.append((wide, high))
        n, _, box, middle = cv2.connectedComponentsWithStats((bgr[..., 0] > 200).astype(np.uint8))
        out = []
        for (u, v), b in sorted(zip(middle[1:], box[1:]), key=lambda t: -t[1][4]):
            size = 2 * math.sqrt(b[4] / math.pi)
            if size >= 0.08 * max(high, wide):
                out.append({"palm": (u / wide, v / high), "tip": (u / wide, v / high), "gap": 1.0, "size": size / high, "side": None,
                            "score": 1.0})
        if not self.remembers:
            return out[:self.hands]
        if self.last:
            out = sorted((h for h in out if math.dist(h["palm"], self.last) < 0.15), key=lambda h: math.dist(h["palm"], self.last))
        self.last = out[0]["palm"] if out else None
        return out[:1]

    def close(self):
        self.closed = True


@pytest.fixture
def look():
    made = Closer([Eyes(1, True) for _ in range(HANDS)], Eyes(HANDS))
    yield made
    made.close()


def places(found):
    return sorted((round(h["palm"][0] * SHAPE, 2), round(h["palm"][1], 2)) for h in found)


def until(look, pic, n, start=0):
    for i in range(start, start + 60):
        found = look(pic, i / 30)
        if len(found) >= n:
            return i, found
    raise AssertionError("not found")


def test_a_hand_that_is_too_small_in_the_whole_picture_is_found_at_its_place(look):
    for x, y in ((0.2, 0.2), (0.89, 0.5), (1.6, 0.85)):
        far = picture((x, y, 0.06))
        assert Eyes(1)(far, 0) == []
        one = Closer(look.follow, look.search)
        i, found = until(one, far, 1)
        assert i <= len(turns(SHAPE)) and places(found)[0] == pytest.approx((x, y), abs=0.011)
        assert found[0]["size"] == pytest.approx(0.06, rel=0.1)


def test_no_place_of_the_picture_is_left_out():
    """A hand of 0.2 of a small part, anywhere: some part has it whole."""
    r = 0.06
    for shape in (16 / 9, 4 / 3, 1.0):
        for x in np.linspace(r, shape - r, 25):
            for y in np.linspace(r, 1 - r, 25):
                assert any(p and p[0] <= x - r + 1e-6 and x + r <= p[0] + p[2] + 1e-6 and p[1] <= y - r + 1e-6 and y + r <= p[1] + p[2] + 1e-6
                           for p in turns(shape)), (shape, x, y)


def test_a_hand_is_told_only_when_it_was_seen_twice(look):
    assert look(picture((0.89, 0.5, 0.3)), 0.0) == []
    assert look(picture(), 1 / 30) == [] and look.known == []  # once is a pattern on a wall
    assert look(picture((0.89, 0.5, 0.3)), 2 / 30) == []
    assert len(until(look, picture((0.89, 0.5, 0.3)), 1, 3)[1]) == 1


def test_a_fast_hand_is_not_lost_and_not_late(look):
    i, _ = until(look, picture((0.3, 0.5, 0.08)), 1)
    for k in range(1, 20):                                    # 2 heights a second
        x = 0.3 + 2 * k / 30
        assert places(look(picture((x, 0.5, 0.08)), (i + k) / 30))[0] == pytest.approx((x, 0.5), abs=0.011)
    assert places(look(picture((x, 0.5, 0.08)), (i + k + 1) / 30))[0][0] == pytest.approx(x, abs=0.011)     # and stops


def test_two_hands_near_each_other_stay_two(look):
    for gap in (0.5, 0.2, 0.12):
        i, found = until(look, picture((0.9 - gap / 2, 0.5, 0.08), (0.9 + gap / 2, 0.5, 0.08)), 2)
        assert places(found) == [pytest.approx((0.9 - gap / 2, 0.5), abs=0.011), pytest.approx((0.9 + gap / 2, 0.5), abs=0.011)]
        assert {k.model for k in look.known} == {0, 1}
        look.known.clear()


def test_a_hand_that_is_gone_is_given_up_and_looked_for_again(look):
    i, _ = until(look, picture((0.5, 0.5, 0.1)), 1)
    for k in range(1, MISSES + 1):
        assert look(picture(), (i + k) / 30) == [] and len(look.known) == 1
    assert look(picture(), (i + k + 1) / 30) == [] and look.known == []
    assert until(look, picture((1.4, 0.3, 0.1)), 1, i + k + 2)


def test_what_it_costs(look):
    """The search is the slow half: not in every picture as soon as somebody is there."""
    empty = picture()
    for i in range(10):
        look(empty, i / 30)
    assert len(look.search.asked) == 10 * TURNS[0][0] and not look.follow[0].asked
    both = picture((0.5, 0.5, 0.1), (1.3, 0.5, 0.1))
    i, _ = until(look, both, 2, 10)
    a, b = len(look.search.asked), [len(m.asked) for m in look.follow]
    for k in range(1, 49):
        assert len(look(both, (i + k) / 30)) == 2
    assert len(look.search.asked) - a == 2 and [len(m.asked) - n for m, n in zip(look.follow, b)] == [48, 48]


def test_somebody_who_comes_much_nearer_gets_the_place(look):
    far = (0.3, 0.5, 0.08), (0.7, 0.5, 0.08)
    i, _ = until(look, picture(*far), 2)
    for k in range(1, 120):
        found = look(picture(*far, (1.4, 0.5, 0.2)), (i + k) / 30)
        if any(p[0] > 1.3 for p in places(found)):
            break
    assert any(p[0] > 1.3 for p in places(found)) and len(look.known) == HANDS and k <= 3 * TURNS[2][1]


def test_the_models_are_closed(look):
    look.close()
    assert look.search.closed and all(m.closed for m in look.follow)
