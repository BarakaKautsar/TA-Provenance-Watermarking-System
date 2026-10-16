import numpy as np
import galois


def _parent_code(k_payload: int) -> galois.BCH:
    # smallest valid k >= payload  ->  most parity  ->  largest t
    for k in range(k_payload, 256):
        try:
            return galois.BCH(255, k)
        except ValueError:
            continue
    raise ValueError(f"no BCH(255, k) can hold {k_payload} bits")


class BCHCode:
    def __init__(self, k_payload: int, n_channel: int = 256):
        self.k = int(k_payload)
        self.code = _parent_code(self.k)
        self.t = self.code.t
        self.n_used = 255 - (self.code.k - self.k)       # shortened codeword length
        self.n_channel = n_channel
        assert self.n_used <= n_channel

    def encode(self, payload: np.ndarray) -> np.ndarray:
        cw = np.asarray(self.code.encode(galois.GF2(payload.astype(np.uint8))), np.uint8)
        out = np.zeros(self.n_channel, np.uint8)
        out[: self.n_used] = cw                          # leftover channel bits stay 0, unused
        return out

    def decode(self, logits: np.ndarray):
        """Hard decision: keep only the sign. Returns (payload, ok)."""
        hard = (logits[: self.n_used] > 0).astype(np.uint8)
        msg, nerr = self.code.decode(galois.GF2(hard), errors=True)
        return np.asarray(msg, np.uint8), nerr >= 0      # nerr = -1 -> decoder knows it failed