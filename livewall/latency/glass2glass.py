"""Glass-to-glass (motion-to-photon) latency tools for the hardware phase.

Method (docs/LATENCY_MEASUREMENT.md): a phone films at >=240 fps, seeing both a physical
event (an LED switched on, or the ball crossing a taped line) and the projected response
(LiveWall flips a response patch when *it* sees the event). Latency = response onset -
event onset, per trial. A frame-counter barcode in the projected image additionally tells
which camera frame each response came from, so the end-to-end delay can be split into
camera+capture vs processing vs display.

Everything here is testable now on simulated recordings (tests/test_glass2glass.py).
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


def render_barcode(counter: int, cell: int = 12, height: int = 24) -> np.ndarray:
    bits = encode_bits(counter)
    img = np.zeros((height, cell * len(bits)), np.uint8)
    for i, b in enumerate(bits):
        if b:
            img[:, i * cell:(i + 1) * cell] = 255
    return img


def decode_barcode(img: np.ndarray, corners: np.ndarray | None = None) -> int | None:
    """Decode a (possibly warped, blurred, noisy) barcode. `corners` = 4 points TL,TR,BR,BL of
    the strip in `img`; None = img is already the strip. Returns None if guards/parity fail."""
    n = len(encode_bits(0))
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if corners is not None:
        w, h = n * 12, 24
        M = cv2.getPerspectiveTransform(np.float32(corners), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        g = cv2.warpPerspective(g, M, (w, h))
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
