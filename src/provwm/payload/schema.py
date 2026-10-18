import numpy as np

from .version import VERSION_BITS
from .creator_hash import CREATOR_HASH_BITS
from .model_id import MODEL_ID_BITS
from .date import DATE_BITS
from .timestamp import TIMESTAMP_BITS
from .keywords import KEYWORDS_BITS 

# LOCKED payload layout (version 1): 104 bits, version-first.
LAYOUT_V1 = [
    ("version",      VERSION_BITS),        # 4
    ("creator_hash", CREATOR_HASH_BITS),   # 24
    ("model_id",     MODEL_ID_BITS),       # 10
    ("timestamp",    TIMESTAMP_BITS),      # 24
    ("keywords",     KEYWORDS_BITS),       # 42
]  # total 104

# LAYOUT_DATE = [
#     ("creator_hash", CREATOR_HASH_BITS),   # 24
#     ("model_id",     MODEL_ID_BITS),       # 10
#     ("date",         DATE_BITS),           # 15
#     ("keywords",     KEYWORDS_BITS),       # 42
# ]  # total 91

# LAYOUT_TIMESTAMP = [
#     ("creator_hash", CREATOR_HASH_BITS),   # 24
#     ("model_id",     MODEL_ID_BITS),       # 10
#     ("timestamp",    TIMESTAMP_BITS),      # 24
#     ("keywords",     KEYWORDS_BITS),       # 42
# ]  # total 100


def layout_bits(layout) -> int:
    return sum(width for _, width in layout)


def _int_to_bits(value: int, width: int) -> np.ndarray:
    if not 0 <= value < (1 << width):
        raise ValueError(f"value {value} does not fit in {width} bits")
    return np.array([(value >> (width - 1 - i)) & 1 for i in range(width)], dtype=np.uint8)


def _bits_to_int(bits: np.ndarray) -> int:
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def pack(fields: dict, layout=LAYOUT_V1) -> np.ndarray:
    expected = {name for name, _ in layout}
    missing = expected - fields.keys()
    extra = fields.keys() - expected
    if missing:
        raise ValueError(f"missing fields for this layout: {sorted(missing)}")
    if extra:
        raise ValueError(f"unexpected fields not in layout: {sorted(extra)}")

    chunks = [_int_to_bits(fields[name], width) for name, width in layout]
    return np.concatenate(chunks)


def unpack(bits: np.ndarray, layout=LAYOUT_V1) -> dict:
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    total = layout_bits(layout)
    if bits.size != total:
        raise ValueError(f"expected {total} bits for this layout, got {bits.size}")

    out = {}
    pos = 0
    for name, width in layout:
        out[name] = _bits_to_int(bits[pos:pos + width])
        pos += width
    return out