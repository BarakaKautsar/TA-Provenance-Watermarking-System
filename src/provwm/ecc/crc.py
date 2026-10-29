import numpy as np

CRC16_5G = (16, 12, 5, 0)          # gCRC16, exponents of the generator polynomial
CRC24C_5G = (24, 23, 21, 20, 17, 15, 13, 12, 8, 4, 2, 1, 0)   # gCRC24C, used with polar in 5G


def _generator(exponents) -> np.ndarray:
    deg = max(exponents)
    g = np.zeros(deg + 1, np.uint8)
    for e in exponents:
        g[deg - e] = 1                 # highest power first
    return g


def crc_bits(bits: np.ndarray, poly=CRC24C_5G) -> np.ndarray:
    """Remainder of bits(x) * x^deg divided by the generator polynomial."""
    g = _generator(poly)
    deg = len(g) - 1
    reg = np.concatenate([np.asarray(bits, np.uint8), np.zeros(deg, np.uint8)])
    for i in range(len(bits)):         # long division over GF(2)
        if reg[i]:
            reg[i : i + deg + 1] ^= g
    return reg[-deg:]


def attach(payload: np.ndarray, poly=CRC24C_5G) -> np.ndarray:
    return np.concatenate([np.asarray(payload, np.uint8), crc_bits(payload, poly)])


def check(block: np.ndarray, poly=CRC24C_5G) -> bool:
    deg = max(poly)
    return bool(np.array_equal(crc_bits(block[:-deg], poly), block[-deg:]))