import hashlib
import numpy as np

SEED = b"provwm-scrambler-v1"


def pattern(seed: bytes = SEED, n_bits: int = 256) -> np.ndarray:
    digest = hashlib.sha256(seed).digest()                      # 32 bytes = 256 bits
    bits = np.unpackbits(np.frombuffer(digest, dtype=np.uint8))
    assert n_bits <= bits.size, "SHA-256 gives at most 256 bits"
    return bits[:n_bits]


def scramble(bits: np.ndarray, seed: bytes = SEED) -> np.ndarray:
    bits = np.asarray(bits, np.uint8)
    return bits ^ pattern(seed, bits.size)


def descramble_logits(logits: np.ndarray, seed: bytes = SEED) -> np.ndarray:
    logits = np.asarray(logits, np.float64)
    return logits * (1.0 - 2.0 * pattern(seed, logits.size))