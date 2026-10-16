
from datetime import datetime

from .epoch import EPOCH, _to_utc

DATE_BITS = 15
_MAX_DAYS = (1 << DATE_BITS) - 1  # 32767


def encode_date(dt: datetime) -> int:
    dt = _to_utc(dt)
    days = (dt - EPOCH).days
    if not 0 <= days <= _MAX_DAYS:
        raise ValueError(
            f"date {dt.isoformat()} is {days} days from epoch, "
            f"outside representable range 0..{_MAX_DAYS} days"
        )
    return days


def decode_date(code: int) -> datetime:
    if not 0 <= code <= _MAX_DAYS:
        raise ValueError(f"code {code} out of range for {DATE_BITS}-bit date field")
    from datetime import timedelta
    return EPOCH + timedelta(days=code)