from datetime import datetime

from .epoch import EPOCH, _to_utc

TIMESTAMP_BITS = 24
_MAX_MINUTES = (1 << TIMESTAMP_BITS) - 1  # 16777215


def encode_timestamp(dt: datetime) -> int:
    dt = _to_utc(dt)
    minutes = int((dt - EPOCH).total_seconds() // 60)
    if not 0 <= minutes <= _MAX_MINUTES:
        raise ValueError(
            f"time {dt.isoformat()} is {minutes} minutes from epoch, "
            f"outside representable range 0..{_MAX_MINUTES} minutes"
        )
    return minutes


def decode_timestamp(code: int) -> datetime:
    if not 0 <= code <= _MAX_MINUTES:
        raise ValueError(f"code {code} out of range for {TIMESTAMP_BITS}-bit timestamp field")
    from datetime import timedelta
    return EPOCH + timedelta(minutes=code)