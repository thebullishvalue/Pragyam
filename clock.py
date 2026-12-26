"""The date in India. The hosted server runs on UTC, whose date is yesterday's until 05:30 IST."""
from datetime import date, datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))


def today_ist() -> date:
    return datetime.now(IST).date()
