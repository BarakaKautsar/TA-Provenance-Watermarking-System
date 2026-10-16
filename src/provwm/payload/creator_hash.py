import hashlib

CREATOR_HASH_BITS = 24
_HASH_MASK = (1 << CREATOR_HASH_BITS) - 1  # 0xFFFFFF

_UNKNOWN_CREATOR = 0  # reserved sentinel for null/empty creator ID


def _raw_hash(creator_id: str) -> int:
    norm = creator_id.strip()
    digest = hashlib.sha256(norm.encode("utf-8")).digest()
    # take the top 3 bytes (first 24 bits), big-endian
    return int.from_bytes(digest[:3], "big") & _HASH_MASK


def encode_creator_hash(creator_id: str | None) -> int:
    if creator_id is None or creator_id.strip() == "":
        return _UNKNOWN_CREATOR
    return _raw_hash(creator_id)


def verify_creator(creator_id: str | None, stored_hash: int) -> bool:
    if not 0 <= stored_hash <= _HASH_MASK:
        raise ValueError(f"stored_hash {stored_hash} out of range for {CREATOR_HASH_BITS}-bit field")
    return encode_creator_hash(creator_id) == stored_hash