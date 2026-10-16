from datetime import datetime, timezone
#2020-01-01 UTC
EPOCH = datetime(2020, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)