import numpy as np

from . import crc as _crc


def polar_transform(u: np.ndarray) -> np.ndarray:
    x = np.array(u, dtype=np.uint8, copy=True)
    N, step = len(x), 1
    while step < N:
        for i in range(0, N, 2 * step):
            x[i : i + step] ^= x[i + step : i + 2 * step]
        step *= 2
    return x


def pw_reliability(N: int, beta: float = 2 ** 0.25) -> np.ndarray:
    n = int(np.log2(N))
    idx = np.arange(N)
    return sum(((idx >> j) & 1) * beta ** j for j in range(n))


class PolarCode:
    def __init__(self, k_payload: int, N: int = 256, list_size: int = 8,
                 crc_poly=_crc.CRC24C_5G):
        self.k, self.N, self.L = int(k_payload), N, list_size
        self.crc_poly = crc_poly
        self.k_info = self.k + max(crc_poly)            # payload + CRC bits
        order = np.argsort(pw_reliability(N))[::-1]     # most reliable first
        self.info_idx = np.sort(order[: self.k_info])
        self.frozen = np.ones(N, bool)
        self.frozen[self.info_idx] = False

    
    def encode(self, payload: np.ndarray) -> np.ndarray:
        u = np.zeros(self.N, np.uint8)
        u[self.info_idx] = _crc.attach(payload, self.crc_poly)
        return polar_transform(u)

    def decode(self, logits: np.ndarray, soft: bool = True):
        llr = -np.asarray(logits, np.float64)
        if not soft:
            llr = np.sign(llr)
        self._pm = np.zeros(1)                            # path metrics
        x_paths, _ = self._node(llr[None, :], 0)          # (paths, N) codewords

        for p in np.argsort(self._pm):                    # best path first
            block = polar_transform(x_paths[p])[self.info_idx]
            if _crc.check(block, self.crc_poly):
                return block[: self.k], True
        best = polar_transform(x_paths[np.argmin(self._pm)])[self.info_idx]
        return best[: self.k], False

    def _node(self, alpha: np.ndarray, start: int):
        P, m = alpha.shape
        if m == 1:
            return self._leaf(alpha[:, 0], start)

        h = m // 2
        a, b = alpha[:, :h], alpha[:, h:]
        # left child:  f(a, b) = sign(a) sign(b) min(|a|, |b|)    (min-sum)
        f = np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))
        beta_l, p1 = self._node(f, start)
        a, b = a[p1], b[p1]  # follow any list reshuffle
        # right child: g(a, b, βl) = b + (1 - 2βl) a
        g = b + (1.0 - 2.0 * beta_l) * a
        beta_r, p2 = self._node(g, start + h)
        beta_l = beta_l[p2]
        return np.concatenate([beta_l ^ beta_r, beta_r], axis=1), p1[p2]

    def _leaf(self, llr: np.ndarray, i: int):
        P = len(llr)
        if self.frozen[i]:
            self._pm = self._pm + np.where(llr < 0, np.abs(llr), 0.0)
            return np.zeros((P, 1), np.uint8), np.arange(P)
        
        pm0 = self._pm + np.where(llr < 0, np.abs(llr), 0.0)
        pm1 = self._pm + np.where(llr > 0, np.abs(llr), 0.0)
        pms = np.concatenate([pm0, pm1])
        keep = np.argsort(pms, kind="stable")[: min(2 * P, self.L)]
        self._pm = pms[keep]
        bits = (keep >= P).astype(np.uint8)
        return bits[:, None], keep % P