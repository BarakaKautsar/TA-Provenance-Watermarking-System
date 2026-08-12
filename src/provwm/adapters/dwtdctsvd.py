from __future__ import annotations
import numpy as np
import pywt
from scipy.fft import dctn, idctn

from .base import Substrate

BLOCK = 8

def _rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y  =  0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr =  0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return np.stack([y, cb, cr], axis=-1)

def _ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    y, cb, cr = ycbcr[..., 0], ycbcr[..., 1], ycbcr[..., 2]
    r = y + 1.402 * (cr - 128.0)
    g = y - 0.344136 * (cb - 128.0) - 0.714136 * (cr - 128.0)
    b = y + 1.772 * (cb - 128.0)
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def _dwt(y):
    ll, (lh, hl, hh) = pywt.dwt2(y, "haar")
    return ll, lh, hl, hh

def _idwt(ll, lh, hl, hh):
    return pywt.idwt2((ll, (lh, hl, hh)), "haar")


def _embed_bit(s: float, bit: int, Q: float) -> float:
    k = round(s / Q)
    if int(k) % 2 != bit:
        k = k + 1 if (s / Q) >= k else k - 1
    return k * Q

def _extract_bit(s: float, Q: float) -> int:
    return int(round(s / Q)) % 2


class DWTDCTSVD(Substrate):
    def __init__(self, n_bits: int, Q: float = 200.0):
        self.n_bits = int(n_bits)
        self.Q = float(Q)

    def _positions(self, h, w):
        for i in range(h // BLOCK):
            for j in range(w // BLOCK):
                yield i * BLOCK, j * BLOCK

    def encode(self, image: np.ndarray, bits: np.ndarray) -> np.ndarray:
        bits = np.asarray(bits, dtype=np.uint8).ravel()
        assert bits.size == self.n_bits, f"expected {self.n_bits} bits, got {bits.size}"

        ycbcr = _rgb_to_ycbcr(image)
        y = ycbcr[..., 0]
        ll, lh, hl, hh = _dwt(y)
        hl = hl.copy()

        h, w = hl.shape
        cap = (h // BLOCK) * (w // BLOCK)
        assert cap >= self.n_bits, f"too small: HL holds {cap} blocks < {self.n_bits} bits"

        for idx, (r, c) in enumerate(self._positions(h, w)):
            if idx >= self.n_bits:
                break
            block = hl[r:r+BLOCK, c:c+BLOCK]
            D = dctn(block, norm="ortho")
            U, S, Vt = np.linalg.svd(D)
            S[0] = _embed_bit(S[0], int(bits[idx]), self.Q)
            hl[r:r+BLOCK, c:c+BLOCK] = idctn((U * S) @ Vt, norm="ortho")

        y2 = _idwt(ll, lh, hl, hh)[:y.shape[0], :y.shape[1]]
        out = np.stack([y2, ycbcr[..., 1], ycbcr[..., 2]], axis=-1)
        return _ycbcr_to_rgb(out)

    def decode(self, image: np.ndarray) -> np.ndarray:
        ycbcr = _rgb_to_ycbcr(image)
        y = ycbcr[..., 0]
        _, _, hl, _ = _dwt(y)
        h, w = hl.shape
        out = np.empty(self.n_bits, dtype=np.uint8)
        for idx, (r, c) in enumerate(self._positions(h, w)):
            if idx >= self.n_bits:
                break
            block = hl[r:r+BLOCK, c:c+BLOCK]
            S = np.linalg.svd(dctn(block, norm="ortho"), compute_uv=False)
            out[idx] = _extract_bit(S[0], self.Q)
        return out