VERSION_BITS = 4
_MAX_VERSION = (1 << VERSION_BITS) - 1  # 15

CURRENT_VERSION = 1  # English prompts, 104-bit payload, 24-bit CRC, Pixelseal


def encode_version(version: int = CURRENT_VERSION) -> int:
    if not 0 <= version <= _MAX_VERSION:
        raise ValueError(f"version {version} out of range 0..{_MAX_VERSION}")
    return version


def decode_version(code: int) -> int:
    if not 0 <= code <= _MAX_VERSION:
        raise ValueError(f"code {code} out of range for {VERSION_BITS}-bit version field")
    return code