import numpy as np
from .creator_hash import CREATOR_HASH_BITS
from .model_id import MODEL_ID_BITS
from .date import DATE_BITS
from .timestamp import TIMESTAMP_BITS
from .keywords import KEYWORDS_BITS  # 3 x 14 = 42; defined in the keywords field module

LAYOUT_DATE = [
    ("creator_hash", CREATOR_HASH_BITS),   # 24
    ("model_id",     MODEL_ID_BITS),       # 10
    ("date",         DATE_BITS),           # 15
    ("keywords",     KEYWORDS_BITS),       # 42
]  # total 91

LAYOUT_TIMESTAMP = [
    ("creator_hash", CREATOR_HASH_BITS),   # 24
    ("model_id",     MODEL_ID_BITS),       # 10
    ("timestamp",    TIMESTAMP_BITS),      # 24
    ("keywords",     KEYWORDS_BITS),       # 42
]  # total 100


def layout_bits(layout) -> int:
    """Total data-block width for a layout."""
    return sum(width for _, width in layout)


def _int_to_bits(value: int, width: int) -> np.ndarray:
    """A non-negative int -> length-`width` uint8 array, MSB first."""
    if not 0 <= value < (1 << width):
        raise ValueError(f"value {value} does not fit in {width} bits")
    return np.array([(value >> (width - 1 - i)) & 1 for i in range(width)], dtype=np.uint8)


def _bits_to_int(bits: np.ndarray) -> int:
    """length-N uint8 array (MSB first) -> int."""
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def pack(fields: dict, layout=LAYOUT_DATE) -> np.ndarray:
    """Pack a dict of {field_name: int_value} into the data-block bit array.

    Each value must already be the field's encoded integer (from that field's
    encode_* function) and fit its declared width. Every field in the layout
    must be present; extra keys are rejected to catch typos.
    """
    expected = {name for name, _ in layout}
    missing = expected - fields.keys()
    extra = fields.keys() - expected
    if missing:
        raise ValueError(f"missing fields for this layout: {sorted(missing)}")
    if extra:
        raise ValueError(f"unexpected fields not in layout: {sorted(extra)}")

    chunks = [_int_to_bits(fields[name], width) for name, width in layout]
    return np.concatenate(chunks)


def unpack(bits: np.ndarray, layout=LAYOUT_DATE) -> dict:
    """Unpack a data-block bit array into {field_name: int_value}.

    The bit array length must match the layout exactly — a length mismatch
    means the wrong layout or a corrupted/unaligned payload, and raises.
    """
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