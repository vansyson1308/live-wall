"""Glass-to-glass (motion-to-photon) latency tools for the hardware phase.

Method (docs/LATENCY_MEASUREMENT.md): a phone films at >=240 fps, seeing both a physical
event (an LED switched on, or the ball crossing a taped line) and the projected response
(LiveWall flips a response patch when *it* sees the event). Latency = response onset -
event onset, per trial. A frame-counter barcode in the projected image additionally tells
which camera frame each response came from, so the end-to-end delay can be split into
camera+capture vs processing vs display.

Everything here is testable now on simulated recordings (tests/test_units.py, bench G2G).
"""
from __future__ import annotations

import cv2
import numpy as np

N_BITS = 16


# ---------- frame-counter barcode ----------
def _gray(n: int) -> int:
    return n ^ (n >> 1)


def _ungray(g: int) -> int:
    n = 0
    while g:
        n ^= g
        g >>= 1
    return n


def encode_bits(counter: int) -> list[int]:
    g = _gray(counter % (1 << N_BITS))
    bits = [(g >> (N_BITS - 1 - i)) & 1 for i in range(N_BITS)]
    parity = sum(bits) % 2
    return [1, 0, 1] + bits + [parity, 0, 1]  # start guard, payload, parity, stop guard


FRAME = 4   # white quiet-frame thickness (px at native scale) so the strip can be located
MARGIN = 4  # dark gap between frame and cells


def render_barcode(counter: int, cell: int = 12, height: int = 24) -> np.ndarray:
    """Cells inside a white frame: [frame][margin][cells][margin][frame]."""
    bits = encode_bits(counter)
    w_cells = cell * len(bits)
    pad = FRAME + MARGIN
    img = np.zeros((height + 2 * pad, w_cells + 2 * pad), np.uint8)
    img[:FRAME, :] = img[-FRAME:, :] = 255
    img[:, :FRAME] = img[:, -FRAME:] = 255
    for i, b in enumerate(bits):
        if b:
            img[pad:pad + height, pad + i * cell: pad + (i + 1) * cell] = 255
    return img


def locate_barcode(gray: np.ndarray) -> np.ndarray | None:
    """Find the white frame of the strip; returns its 4 outer corners TL,TR,BR,BL or None."""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    n = len(encode_bits(0))
    want = (n * 12 + 2 * (FRAME + MARGIN)) / (24 + 2 * (FRAME + MARGIN))
    best, best_score = None, 0.0
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 500:
            continue
        rect = cv2.minAreaRect(c)
        (w, h) = rect[1]
        if min(w, h) < 5:
            continue
        ar = max(w, h) / min(w, h)
        score = a / (1 + abs(ar - want))
        if score > best_score:
            best, best_score = c, score
    if best is None:
        return None
    approx = cv2.approxPolyDP(best, 0.02 * cv2.arcLength(best, True), True)
    if len(approx) != 4:
        approx = cv2.boxPoints(cv2.minAreaRect(best))
    p = np.asarray(approx, np.float32).reshape(4, 2)
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    return np.float32([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]])


def decode_barcode(img: np.ndarray, locate: bool = True) -> int | None:
    """Decode a (possibly warped, blurred, noisy) barcode somewhere in `img`. The strip is located
    by its white frame (locate=False: img is exactly the rendered strip). None if not found or
    guards/parity fail. A frame blending two consecutive codes decodes to one of them or None
    (Gray code: consecutive counters differ in one bit)."""
    n = len(encode_bits(0))
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pad = FRAME + MARGIN
    W, H = n * 12 + 2 * pad, 24 + 2 * pad
    if locate:
        corners = locate_barcode(g)
        if corners is None:
            return None
        M = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
        g = cv2.warpPerspective(g, M, (W, H))
    g = g[pad:-pad, pad:-pad]
    h, w = g.shape
    row = g[h // 4: 3 * h // 4].mean(0)
    centres = ((np.arange(n) + 0.5) * w / n).astype(int)
    vals = np.array([row[max(0, c - 2): c + 3].mean() for c in centres])
    thr = (vals.max() + vals.min()) / 2
    bits = (vals > thr).astype(int).tolist()
    if bits[:3] != [1, 0, 1] or bits[-2:] != [0, 1]:
        return None
    payload, parity = bits[3:3 + N_BITS], bits[3 + N_BITS]
    if sum(payload) % 2 != parity:
        return None
    gcode = 0
    for b in payload:
        gcode = (gcode << 1) | b
    return _ungray(gcode)


# ---------- onset-pair latency analysis ----------
def onsets(t: np.ndarray, signal: np.ndarray, hi: float, lo: float) -> np.ndarray:
    """Rising-edge times with hysteresis; sub-frame by linear interpolation at `hi`."""
    out, armed = [], True
    for i in range(1, len(signal)):
        if armed and signal[i - 1] < hi <= signal[i]:
            f = (hi - signal[i - 1]) / (signal[i] - signal[i - 1])
            out.append(t[i - 1] + f * (t[i] - t[i - 1]))
            armed = False
        elif not armed and signal[i] < lo:
            armed = True
    return np.array(out)


def paired_latencies(t, event_sig, response_sig, max_latency_s=1.0, thresholds=(0.5, 0.3)) -> np.ndarray:
    """For each event onset, latency to the first response onset that follows it."""
    hi, lo = thresholds
    ev = onsets(t, event_sig, hi, lo)
    rs = onsets(t, response_sig, hi, lo)
    lat = []
    for e in ev:
        after = rs[(rs > e) & (rs <= e + max_latency_s)]
        if len(after):
            lat.append(after[0] - e)
    return np.array(lat)
